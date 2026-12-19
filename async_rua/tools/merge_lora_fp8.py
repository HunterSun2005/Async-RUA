"""Bounded-memory PEFT merge for BF16 safetensors, with optional serialized vLLM FP8."""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import resource
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class _Error:
    maximum: float = 0.
    squares: float = 0.
    count: int = 0

    def add(self, diff):
        import torch

        self.maximum = max(self.maximum, diff.abs().max().item())
        self.squares += diff.square().sum(dtype=torch.float64).item()
        self.count += diff.numel()

    def report(self):
        return {"max": self.maximum, "rms": math.sqrt(self.squares / max(1, self.count))}


def _adapter_map(keys, weights):
    mapping = defaultdict(dict)
    for key in keys:
        name = key.removeprefix("base_model.model.")
        pair = re.fullmatch(r"(.+)\.lora_([AB])(?:\.[^.]+)?\.weight", name)
        if pair:
            name, kind = pair[1]+".weight", pair[2]
        else:
            # PEFT modules_to_save (e.g. the full precision vision merger).
            name = re.sub(r"\.modules_to_save\.[^.]+\.", ".", name)
            kind = "replace"
        if name not in weights:
            raise ValueError(f"adapter tensor has no base weight: {key}")
        if kind in mapping[name]:
            raise ValueError(f"duplicate adapter tensor: {name}")
        mapping[name][kind] = key
    if not mapping or any(set(parts) not in ({"A", "B"}, {"replace"}) for parts in mapping.values()):
        raise ValueError("empty adapter, incomplete LoRA pair or conflicting replacement")
    return mapping


def _linear(name, shape):
    # Qwen visual blocks, embeddings, convolutions, norms and LM head stay in base dtype.
    excluded = {"visual", "vision_tower", "vision_model", "embed_tokens", "embed_positions",
                "lm_head", "embeddings", "wte", "wpe", "embed", "embedding"}
    return (len(shape) == 2 and name.endswith(".weight") and not excluded.intersection(name.split("."))
            and not any("norm" in p or "conv" in p for p in name.split(".")[:-1]))


def _groups(base, filenames, safe_open, max_bytes):
    """Partition even a single 47 GiB input shard without faulting its data pages."""
    for filename, names in filenames.items():
        if Path(filename).name != filename:
            raise ValueError("expected flat checkpoint shard names")
        with safe_open(base/filename, framework="pt", device="cpu") as src:
            group, size = [], 0
            for name in names:
                info = src.get_slice(name)
                if info.get_dtype().startswith("F8"):
                    raise ValueError("cannot merge an already quantized base")
                nbytes = math.prod(info.get_shape()) * {"BF16": 2, "F16": 2, "F32": 4}.get(info.get_dtype(), 8)
                if group and size+nbytes > max_bytes:
                    yield filename, group
                    group, size = [], 0
                group.append(name)
                size += nbytes
            if group:
                yield filename, group


def _convert(name, weight, pair, adapter, config, fp8, delta, error):
    import torch

    merged = weight
    if pair:
        if "replace" in pair:
            merged = adapter.get_tensor(pair["replace"]).float()
            if merged.shape != weight.shape:
                raise ValueError(f"bad projector shape: {name}")
            delta.add(merged-weight.float())
        else:
            a, b = (adapter.get_tensor(pair[k]).float() for k in "AB")
            rank = config["r"]
            if (a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank)):
                raise ValueError(f"incompatible LoRA shapes: {name}")
            diff = (b @ a).mul_(config["lora_alpha"]/rank)
            delta.add(diff)
            merged = diff.add_(weight.float())
        if not torch.isfinite(merged).all():
            raise ValueError(f"non-finite merged tensor: {name}")
    if not fp8 or not _linear(name, merged.shape):
        return {name: merged.to(weight.dtype)}
    maximum = merged.abs().max().float()
    if not torch.isfinite(maximum):
        raise ValueError(f"non-finite FP8 weight: {name}")
    scale = (maximum / 448. if maximum > 0 else torch.ones(())).reshape(1)
    quantized = (merged.float()/scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    error.add(quantized.float().mul_(scale).sub_(merged))
    return {name: quantized, name+"_scale": scale}


def merge_lora_fp8(base, adapter, output, *, quant="fp8_per_tensor", max_shard_bytes=1024**3):
    """Group and release input mmaps at each output boundary. Never hold two input shards."""
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("merge requires torch and safetensors (available in the repo .venv)") from exc
    if quant not in ("none", "fp8_per_tensor") or max_shard_bytes < 1:
        raise ValueError("invalid quantization or shard size")
    base, adapter, output = map(Path, (base, adapter, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError("use an empty output directory")
    index = "model.safetensors.index.json"
    if (base/index).is_file():
        weights = json.loads((base/index).read_text())["weight_map"]
    else:
        with safe_open(base/"model.safetensors", framework="pt", device="cpu") as src:
            weights = dict.fromkeys(src.keys(), "model.safetensors")
    filenames = defaultdict(list)
    for name, filename in weights.items():
        filenames[filename].append(name)
    config = json.loads((adapter/"adapter_config.json").read_text())
    if "alpha" in config and "lora_alpha" not in config:
        config["lora_alpha"] = config["alpha"]
    if (config.get("peft_type", "LORA") != "LORA" or config.get("r", 0) <= 0 or
            any(config.get(k) for k in ("use_dora", "use_rslora", "fan_in_fan_out",
                                        "rank_pattern", "alpha_pattern"))):
        raise ValueError("expected standard uniform-rank LoRA with alpha/r scaling")
    cfg_path = base/"config.json"
    model_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if model_cfg.get("quantization_config"):
        raise ValueError("use original unquantized base")
    groups = list(_groups(base, filenames, safe_open, max_shard_bytes))
    out_map, total_size, ignored = {}, 0, []
    delta, error = _Error(), _Error()
    fp8 = quant == "fp8_per_tensor"
    with safe_open(adapter/"adapter_model.safetensors", framework="pt", device="cpu") as lora:
        mapping = _adapter_map(lora.keys(), weights)
        output.mkdir(parents=True, exist_ok=True)
        for i, (filename, names) in enumerate(groups, 1):
            shard = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            tensors = {}
            with safe_open(base/filename, framework="pt", device="cpu") as src:
                for name in names:
                    weight = src.get_tensor(name)
                    if fp8 and weight.ndim == 2 and name.endswith(".weight") and not _linear(name, weight.shape):
                        ignored.append(name.removesuffix(".weight"))
                    tensors.update(_convert(name, weight, mapping.get(name), lora, config, fp8, delta, error))
                    del weight
                save_file(tensors, str(output/shard), metadata={"format": "pt"})
                out_map.update(dict.fromkeys(tensors, shard))
                total_size += sum(t.numel()*t.element_size() for t in tensors.values())
                del tensors
            gc.collect()
    for path in base.iterdir():
        if (path.is_file() and path.name not in ("config.json", index)
                and path.suffix in (".json", ".jinja", ".model", ".txt", ".tiktoken")
                and not path.name.endswith(".index.json")):
            shutil.copy2(path, output/path.name)
    if fp8:
        model_cfg["quantization_config"] = dict(quant_method="fp8", activation_scheme="dynamic",
                                                 ignored_layers=ignored)
    report = dict(quant=quant, shards_processed=len(filenames), output_shards=len(groups),
                  merged_tensors=len(mapping), quantized_tensors=len(out_map)-len(weights),
                  merge_delta=delta.report(), reconstruction_error=error.report(),
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for name, data in [("config.json", model_cfg), ("merge_report.json", report),
                       (index, dict(metadata={"total_size": total_size}, weight_map=out_map))]:
        (output/name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--quant", choices=("none", "fp8_per_tensor"), default="fp8_per_tensor")
    p.add_argument("--max-shard-mb", type=int, default=1024)
    args = vars(p.parse_args(argv))
    args["max_shard_bytes"] = args.pop("max_shard_mb") * 1024**2
    try:
        print(json.dumps(merge_lora_fp8(**args)))
    except RuntimeError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
