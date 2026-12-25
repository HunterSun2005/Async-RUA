"""Single-GPU or multi-GPU (torchrun + FSDP) Fast-RUA LoRA/QLoRA trainer.

--dry-run needs no GPU, PEFT or bitsandbytes. Pass --model /path/to/Fast-RUA-27B-Real
to audit the actual tokenizer, template and projection names.

Multi-GPU examples (24 GB RTX 4090 / 3090):
  # 8x24G Full BF16 LoRA (no 4-bit quantization loss; ~15.5 GiB/GPU peak)
  torchrun --nproc_per_node=8 -m async_rua.tools.train_qlora_v3 \\
    --official-sft --precision bf16 --optim adamw \\
    --model "$BASE" --dataset "$SFT/train.jsonl" --val-dataset "$SFT/validation.jsonl" \\
    --output "$OUT" --grad-accum-steps 2 --epochs 3 --eval-every-epochs 0.5 --lr 8e-5

  # 4x24G FSDP-QLoRA (NF4 with bf16 quant storage; ~13.8 GiB/GPU peak)
  torchrun --nproc_per_node=4 -m async_rua.tools.train_qlora_v3 \\
    --official-sft --precision nf4 --optim paged_adamw_8bit \\
    --model "$BASE" --dataset "$SFT/train.jsonl" --val-dataset "$SFT/validation.jsonl" \\
    --output "$OUT" --grad-accum-steps 4 --epochs 3 --eval-every-epochs 0.5 --lr 1e-4

Training requires Transformers with Qwen3_5 VLM support, PEFT, accelerate,
and the original BF16 checkpoint (plus bitsandbytes for --precision nf4 or
--optim paged_adamw_8bit). FlashAttention 2 is the default; use
--attn-implementation sdpa for native PyTorch attention.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import copy
import datetime
import functools
import gc
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3, PROTOCOL_V27
from async_rua.tools import check_metadata, estimate_tokens, read_jsonl, task_identity
from async_rua.tools.import_official import V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET


@dataclass(frozen=True)
class QLoRAConfigV3:
    r: int = 32
    alpha: int = 64
    dropout: float = .05
    max_seq_len: int = 6144
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    lr: float = 1e-4
    warmup_ratio: float = .03
    epochs: int = 2
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    freeze_vision_tower: bool = True
    unfreeze_projector: bool = True
    attn_implementation: str = "flash_attention_2"
    seed: int = 0
    precision: str = "nf4"
    distributed: str = "auto"
    fsdp_sharding: str = "full_shard"
    length_bucket_size: int = 64
    eval_every_epochs: float = 0.5
    save_every_epochs: float = 0.0
    weight_decay: float = 0.01
    mix_weights: dict[str, float] | None = None

    def __post_init__(self):
        if min(self.r, self.alpha, self.max_seq_len, self.epochs, self.grad_accum_steps) < 1:
            raise ValueError("rank, alpha, length, epochs and accumulation must be positive")
        if not (0 < self.lr < math.inf and 0 <= self.dropout < 1 and 0 <= self.warmup_ratio < 1):
            raise ValueError("invalid learning rate, dropout or warmup")
        if self.attn_implementation not in ("flash_attention_2", "sdpa"):
            raise ValueError("unsupported attention implementation")
        if self.micro_batch_size != 1 or self.optim not in ("paged_adamw_8bit", "adamw"):
            raise ValueError("expected one packed episode per micro-batch with paged_adamw_8bit or adamw")
        if self.precision not in ("nf4", "bf16"):
            raise ValueError("precision must be 'nf4' or 'bf16'")
        if self.distributed not in ("auto", "none", "fsdp"):
            raise ValueError("distributed must be 'auto', 'none' or 'fsdp'")
        if self.fsdp_sharding not in ("full_shard", "shard_grad_op", "hybrid_shard"):
            raise ValueError("unsupported fsdp_sharding strategy")
        if self.length_bucket_size < 0:
            raise ValueError("length_bucket_size must be non-negative")
        if not (math.isfinite(self.eval_every_epochs) and self.eval_every_epochs >= 0):
            raise ValueError("eval_every_epochs must be non-negative")
        if not (math.isfinite(self.save_every_epochs) and self.save_every_epochs >= 0):
            raise ValueError("save_every_epochs must be non-negative")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError("weight_decay must be non-negative")
        if self.mix_weights is not None:
            for k, v in self.mix_weights.items():
                if not isinstance(k, str) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                    raise ValueError("mix_weights values must be finite non-negative numbers")


def apply_mix_weights(records: list[dict], mix_weights, *, seed: int = 0):
    if not mix_weights:
        return list(records), {"applied": False, "input_packs": len(records), "output_packs": len(records)}
    allowed_prefixes = {"source", "suite", "aug", "augmentation", "dataset"}
    for key in mix_weights:
        if ":" in key:
            prefix = key.split(":", 1)[0]
            if prefix not in allowed_prefixes:
                raise ValueError(f"unknown mix_weights prefix: {prefix!r}")
    def matches(r, key):
        if ":" in key:
            prefix, val = key.split(":", 1)
            field = {"source":"source", "suite":"suite", "aug":"augmentation",
                     "augmentation":"augmentation", "dataset":"dataset"}.get(prefix)
            return field is not None and str(r.get(field)) == val
        return any(str(r.get(f)) == key for f in ("source", "suite", "augmentation"))
    out = []
    for idx, r in enumerate(records):
        weight = 1.0
        for k, v in mix_weights.items():
            if matches(r, k): weight *= float(v)
        whole, frac = int(math.floor(weight)), weight - math.floor(weight)
        copies = whole + (1 if frac and random.Random(f"mix/{seed}/{idx}/{r.get('episode_id','')}/{r.get('augmentation','')}").random() < frac else 0)
        out.extend([r] * copies)
    def counts(field):
        vals = sorted({r.get(field) for r in records} | {r.get(field) for r in out}, key=lambda x: str(x))
        return {str(v): {"before": sum(r.get(field)==v for r in records), "after": sum(r.get(field)==v for r in out)} for v in vals}
    return out, {"applied": True, "seed": seed, "mix_weights": dict(mix_weights),
                 "input_packs": len(records), "output_packs": len(out),
                 "by_source": counts("source"), "by_suite": counts("suite"),
                 "by_augmentation": counts("augmentation")}


PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"}
VISION = {"visual", "vision", "vision_tower", "vision_model", "vision_encoder", "vit"}
PROJECTORS = {"merger", "projector", "multi_modal_projector", "mm_projector"}


def discover_lora_targets(module_names, *, unfreeze_projector=False):
    """Use full paths so PEFT suffix matching cannot also select ViT projections."""
    targets = set()
    for name in module_names:
        parts = name.split(".")
        leaf = parts[-1]
        projector = bool(PROJECTORS.intersection(parts))
        if projector:
            if unfreeze_projector and (leaf.startswith("linear") or leaf.endswith("_proj") or leaf.isdigit()):
                targets.add(name)
        elif not VISION.intersection(parts) and (leaf in PROJECTIONS or leaf.startswith("in_proj")):
            targets.add(name)
    return sorted(targets)


def build_assistant_loss_mask(input_ids, messages, encode, loss_mask=None):
    """Return causal LM labels. Match every ChatML boundary *after* visual pad expansion.

    Supervise the action and its EOS only. Headers, fixed empty thinking blocks,
    user/S3 text, visual tokens and inter-message whitespace all have label -100.
    """
    eos, = encode("<|im_end|>")
    ends = [i for i, token in enumerate(input_ids) if token == eos]
    if len(ends) != len(messages):
        raise ValueError("unexpected ChatML boundary count")
    labels = [-100] * len(input_ids)
    previous = -1
    if loss_mask is None:
        loss_mask = [int(m["role"] == "assistant") for m in messages]
    for message, end, learn in zip(messages, ends, loss_mask, strict=True):
        if type(learn) is not int or learn not in (0, 1) or (learn and message["role"] != "assistant"):
            raise ValueError("bad assistant mask")
        if message["role"] == "assistant":
            answer = encode(message["content"].strip()) + [eos]
            start = end + 1 - len(answer)
            if start <= previous or list(input_ids[start:end+1]) != answer:
                raise ValueError("assistant tokens do not align with rendered template")
            if learn:
                labels[start:end+1] = answer
        previous = end
    if all(token == -100 for token in labels):
        raise ValueError("no assistant tokens")
    return labels


def _images(messages):
    for msg in messages:
        if isinstance(msg["content"], list):
            for block in msg["content"][1:]:
                url = block["image_url"]["url"]
                prefix = "data:image/jpeg;base64,"
                if not url.startswith(prefix):
                    raise ValueError("expected embedded JPEG")
                with Image.open(io.BytesIO(base64.b64decode(url[len(prefix):], validate=True))) as image:
                    if image.format != "JPEG" or image.size not in ((256, 256), (384, 384)):
                        raise ValueError("unexpected vision input")
                    yield image.convert("RGB")


def validate_pack(row, *, train=True, official_sft=False):
    from async_rua.scheduler.action_line_parser import parse_action_lines

    check_metadata(row, train=train, official_sft=official_sft)
    messages = row["messages"]
    sections = row["sections"]
    dataset = row.get("dataset")
    v27 = dataset == V27_SFT_DATASET
    v25 = dataset in (V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET)
    v26_prefix = AppendOnlyContextManagerV3("").get_static_prefix_hash()
    v27_prefix = AppendOnlyContextManagerV3("", prompt_profile="v27").get_static_prefix_hash()
    valid_prefixes = {v26_prefix}
    if v27:
        valid_prefixes = {v27_prefix}
    elif not v25:
        # Published v1 and v2 SFT packs retain the protocol shipped with their release.
        valid_prefixes.update(("2d04d30ae48c741939f6f1b2cfc440b7634a2e605ece1b0d6845be8e81097f82",
                               "8fa7c67802c404e654b4e614caa69112d3760492563515d55cf640cd4c4e27dc"))
    if (sections[:2] != ["S1", "S2"] or len(sections) != len(messages)
            or row["s1_sha256"] not in valid_prefixes
            or (v27 and messages[0]["content"] != PROTOCOL_V27)
            or hashlib.sha256(json.dumps(messages[0], ensure_ascii=False,
                                         separators=(",", ":")).encode()+b"\n").hexdigest() != row["s1_sha256"]):
        raise ValueError("S1 global prefix changed")
    roles = [m["role"] for m in messages]
    mask = [int(r == "assistant") for r in roles]
    if row.get("augmentation") == "observed_recovery":
        if (sections != ["S1", "S2", "S4", "S4", "S3", "S4", "S4", "S3"]
                or roles != ["system", "user", "user", "assistant", "user", "user", "assistant", "user"]
                or messages[4]["content"] != "s1 move failed"
                or row.get("recovery_verified") is not True
                or [t.get("outcome") for t in row["turns"]] != ["failed", "done"]
                or [t.get("vision_tier") for t in row["turns"]] != ["S2", "S2"]):
            raise ValueError("invalid observed recovery")
        failed, = parse_action_lines(messages[3]["content"])
        corrected, = parse_action_lines(messages[6]["content"])
        if (failed.name != "move" or corrected.name not in ("move", "release")
                or messages[7]["content"] != f"s2 {corrected.name} done"):
            raise ValueError("invalid recovery actions")
        mask[3] = 0
    elif any(m["content"] == "s1 move failed" for m in messages):
        raise ValueError("unmasked failure")
    supplied = row["loss_mask"]
    if (row["assistant_only"] is not True or len(supplied) != len(mask) or not any(supplied)
            or any(type(v) is not int or v not in (0, allowed) for v, allowed in zip(supplied, mask))
            or (not v25 and supplied != mask)):
        raise ValueError("bad assistant mask")
    turns = {t["assistant_index"]: t for t in row["turns"]}
    if (not turns or len(turns) != len(row["turns"])
            or list(turns) != [i for i, role in enumerate(roles) if role == "assistant"]):
        raise ValueError("missing or misaligned turns")
    digest = hashlib.sha256()
    for i, (message, section) in enumerate(zip(messages, sections)):
        wire = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode()+b"\n"
        digest.update(wire)
        content = message["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        n = 0 if isinstance(content, str) else len(content)-1
        if "<|im_" in text or "<|image_pad|>" in text:
            raise ValueError("embedded chat control token")
        if i == 0:
            continue
        if roles[i] == "assistant":
            if (section != "S4" or sections[i-1] != "S4" or roles[i-1] != "user"
                    or digest.hexdigest() != turns[i]["prefix_sha256"]):
                raise ValueError("append-only prefix changed")
            parse_action_lines(content)
        elif roles[i] != "user":
            raise ValueError("unexpected role")
        elif i == 1:
            if not text.startswith("Task ") or "\nS2 scene mm\n" not in text or n != 1:
                raise ValueError("invalid S2 task card")
        elif section == "S3":
            if n or len(text.splitlines()) != 1 or not (
                    text.endswith((" done", " failed")) or text.startswith("!FLUSH ")):
                raise ValueError("invalid S3 record")
        elif section == "S4" and i+1 in turns:
            tier = turns[i+1]["vision_tier"]
            if not text.startswith(tier+" queue=[") or n != {"S0": 0, "S1": 1, "S2": 2}[tier]:
                raise ValueError("invalid S4 vision delta")
        else:
            raise ValueError("invalid section order")


def _token_auditor(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    template = ImmutableSandboxedEnvironment().from_string((model/"chat_template.jinja").read_text())

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def audit(messages, images, loss_mask=None):
        text = template.render(messages=messages, enable_thinking=False, add_generation_prompt=False)
        image_id, = encode("<|image_pad|>")
        counts = iter((im.width//32)*(im.height//32) for im in images)
        ids = []
        for token in encode(text):
            count = next(counts, None) if token == image_id else 1
            if count is None:
                raise ValueError("image/template count mismatch")
            ids.extend([token] * count)
        if next(counts, None) is not None:
            raise ValueError("image/template count mismatch")
        labels = build_assistant_loss_mask(ids, messages, encode, loss_mask)
        return len(ids), sum(x != -100 for x in labels)
    return audit


_TOKEN_HINT_RE = re.compile(rb'"(?:total_tokens|estimated_tokens)"\s*:\s*(\d+)')
_WRAP_SUFFIXES = ("DecoderLayer", "VisionBlock", "EncoderLayer", "TransformerBlock")


def _index_jsonl_records(path) -> list[tuple[int, int]]:
    """Index JSONL byte offsets and approximate token lengths without decoding base64 frames."""
    records: list[tuple[int, int]] = []
    with Path(path).open("rb") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            match = _TOKEN_HINT_RE.search(line)
            length_hint = int(match.group(1)) if match else len(line)
            records.append((pos, length_hint))
    return records


def plan_epoch_steps(records, *, world_size: int = 1, grad_accum_steps: int = 16,
                     epoch: int = 0, seed: int = 0, bucket_size: int = 64) -> list[list[list[int]]]:
    """Build rank-synchronized, length-matched optimizer steps: steps[step][rank] -> [offset, ...]."""
    if world_size < 1 or grad_accum_steps < 1:
        raise ValueError("world_size and grad_accum_steps must be positive")
    if not records:
        return []
    rng = random.Random(seed + epoch * 1009)
    items = list(records)
    rng.shuffle(items)

    if world_size == 1:
        slots = [[off] for off, _ in items]
    else:
        if len(items) < world_size:
            items = [items[i % len(items)] for i in range(world_size)]
        else:
            usable = (len(items) // world_size) * world_size
            items = items[:usable]
        slots = []
        if bucket_size > 0:
            mega = bucket_size * world_size
            for start in range(0, len(items), mega):
                chunk = sorted(items[start:start + mega], key=lambda pair: pair[1], reverse=True)
                for j in range(0, len(chunk), world_size):
                    slots.append([off for off, _ in chunk[j:j + world_size]])
            rng.shuffle(slots)
        else:
            for j in range(0, len(items), world_size):
                slots.append([off for off, _ in items[j:j + world_size]])

    steps: list[list[list[int]]] = []
    for start in range(0, len(slots), grad_accum_steps):
        group = slots[start:start + grad_accum_steps]
        per_rank = [[slot[r] for slot in group] for r in range(world_size)]
        steps.append(per_rank)
    return steps


def plan_eval_shards(offsets, *, world_size: int = 1) -> list[list[tuple[int, bool]]]:
    """Pad evaluation shards to equal length across ranks; inactive padded slots carry zero weight."""
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if not offsets:
        return [[] for _ in range(world_size)]
    per_rank = math.ceil(len(offsets) / world_size)
    padded = [(offsets[i], True) if i < len(offsets) else (offsets[0], False)
              for i in range(per_rank * world_size)]
    return [padded[r::world_size] for r in range(world_size)]


def compute_eval_steps(steps_per_epoch: int, epochs: int, interval_epochs: float) -> list[int]:
    """Return sorted 1-based global optimizer step numbers for validation/checkpoint triggers."""
    total = steps_per_epoch * epochs
    if total <= 0:
        return []
    if interval_epochs <= 0:
        return [steps_per_epoch * e for e in range(1, epochs + 1)]
    step_span = interval_epochs * steps_per_epoch
    triggers = set()
    k = 1
    while True:
        step = min(total, max(1, round(k * step_span)))
        triggers.add(step)
        if step >= total:
            break
        k += 1
    triggers.add(total)
    return sorted(triggers)


def _estimate_peak_gib(cfg: QLoRAConfigV3, *, world_size: int = 1) -> float:
    if world_size == 1 and cfg.precision == "nf4":
        return round(18.5 + 2.5 * cfg.r / 32 + 7 * cfg.micro_batch_size * cfg.max_seq_len / 6144, 2)
    base_gib = 50.96 if cfg.precision == "bf16" else 17.62
    shard_div = world_size if (world_size > 1 and cfg.fsdp_sharding == "full_shard") else 1
    opt_div = world_size if world_size > 1 else 1
    overhead = 1.8 if world_size > 1 else 0.9
    act = 7.0 * cfg.micro_batch_size * cfg.max_seq_len / 6144
    return round(base_gib / shard_div + overhead + 2.5 * (cfg.r / 32) / opt_div + act, 2)


def _discover_fsdp_wrap_classes(model) -> set[type]:
    names: set[str] = set()
    for candidate in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ):
        if candidate is not None:
            names.update(getattr(candidate, "_no_split_modules", None) or ())
    found = {type(m) for m in model.modules() if type(m).__name__ in names}
    if not found:
        found = {type(m) for m in model.modules() if type(m).__name__.endswith(_WRAP_SUFFIXES)}
    if not found:
        raise ValueError("could not discover FSDP transformer block classes")
    return found


def _make_peft_fsdp_policy(wrap_classes: set[type]):
    """Wrap transformer blocks and separate trainable-only leaf modules (0 frozen grad buffers)."""
    from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

    cls_tuple = tuple(wrap_classes)

    def lambda_fn(module):
        if isinstance(module, cls_tuple):
            return True
        if not list(module.named_children()):
            direct = list(module.parameters(recurse=False))
            if direct and all(p.requires_grad for p in direct):
                return True
        return False

    return functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda_fn)


def _clean_fsdp_key(name: str) -> str:
    for token in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
        name = name.replace(token, "")
    return name


def _extract_fsdp_adapter_state(net, *, is_main: bool) -> dict:
    """Gather ONLY trainable adapter (LoRA + modules_to_save) tensors layer-by-layer onto CPU rank 0."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    units = [(name, mod) for name, mod in net.named_modules() if isinstance(mod, FSDP)]
    visited_ids: set[int] = set()
    extracted: dict = {}
    for mod_name, unit in reversed(units):
        owned_full: set[str] = set()
        for p_name, p in unit.named_parameters(recurse=True):
            if id(p) not in visited_ids:
                visited_ids.add(id(p))
                full = _clean_fsdp_key(f"{mod_name}.{p_name}" if mod_name else p_name)
                if "lora_" in full or "modules_to_save" in full:
                    owned_full.add(full)
        if not owned_full:
            continue
        with FSDP.summon_full_params(unit, recurse=False, writeback=False, rank0_only=True):
            if is_main:
                for p_name, p in unit.named_parameters(recurse=True):
                    full = _clean_fsdp_key(f"{mod_name}.{p_name}" if mod_name else p_name)
                    if full in owned_full:
                        extracted[full] = p.detach().cpu().clone()
    return extracted


def _save_fsdp_peft_adapter(peft_model, adapter_state: dict, target_dir: Path, adapter_name: str = "default") -> None:
    """Serialize gathered FSDP adapter weights on rank 0 without invoking FSDP state_dict() hooks."""
    from safetensors.torch import save_file

    peft_config = peft_model.peft_config[adapter_name]
    out_state: dict = {}
    lora_token = f".{adapter_name}."
    mts_token = f".modules_to_save.{adapter_name}."
    for key, tensor in adapter_state.items():
        if mts_token in key:
            clean_key = key.replace(mts_token, ".", 1)
        elif lora_token in key:
            clean_key = key.replace(lora_token, ".", 1)
        else:
            clean_key = key
        out_state[clean_key] = tensor.contiguous()
    if not out_state:
        raise ValueError("extracted FSDP adapter state dict is empty")
    save_file(out_state, str(target_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    prev_inf = peft_config.inference_mode
    peft_config.inference_mode = True
    try:
        peft_config.save_pretrained(str(target_dir))
    finally:
        peft_config.inference_mode = prev_inf


def _save_adapter_dir(net, processor, dest: Path, *, is_fsdp: bool, is_main: bool,
                      dist_mod=None, atomic_replace: bool = False) -> None:
    dest = Path(dest)
    if not is_fsdp:
        if is_main:
            if atomic_replace:
                dest.parent.mkdir(parents=True, exist_ok=True)
                stage = dest.parent / f".{dest.name}.tmp_{os.getpid()}"
                if stage.exists():
                    shutil.rmtree(stage)
                stage.mkdir(parents=True, exist_ok=True)
                net.save_pretrained(stage, safe_serialization=True)
                processor.save_pretrained(stage)
                if dest.exists():
                    shutil.rmtree(dest)
                stage.rename(dest)
            else:
                dest.mkdir(parents=True, exist_ok=True)
                net.save_pretrained(dest, safe_serialization=True)
                processor.save_pretrained(dest)
        return
    adapter_state = _extract_fsdp_adapter_state(net, is_main=is_main)
    if is_main:
        if atomic_replace:
            dest.parent.mkdir(parents=True, exist_ok=True)
            stage = dest.parent / f".{dest.name}.tmp_{os.getpid()}"
            if stage.exists():
                shutil.rmtree(stage)
            stage.mkdir(parents=True, exist_ok=True)
            _save_fsdp_peft_adapter(net.module, adapter_state, stage)
            processor.save_pretrained(stage)
            if dest.exists():
                shutil.rmtree(dest)
            stage.rename(dest)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            _save_fsdp_peft_adapter(net.module, adapter_state, dest)
            processor.save_pretrained(dest)
        del adapter_state
        gc.collect()
    if dist_mod is not None:
        dist_mod.barrier()


def _audit_dataset_split(path, *, cfg: QLoRAConfigV3, audit, train: bool, official_sft: bool):
    lengths, supervised, hashes, tasks = [], [], set(), set()
    for row in read_jsonl(path):
        validate_pack(row, train=train, official_sft=official_sft)
        if not train and row.get("split") == "train":
            raise ValueError("training split cannot be used as validation dataset")
        hashes.add(row["init_state_sha256"].lower())
        tasks.add(task_identity(row))
        messages = row["messages"]
        images = list(_images(messages))
        if audit:
            size, labels = audit(messages, images, row["loss_mask"])
        else:
            size = sum(5 + math.ceil(len((c if isinstance(c, str) else c[0]["text"]).encode())/3)
                       for c in (m["content"] for m in messages))
            size += sum(1 + (im.width//32)*(im.height//32) for im in images)
            labels = sum(estimate_tokens(m["content"])+1 for m, learn in zip(messages, row["loss_mask"]) if learn)
        if size > cfg.max_seq_len:
            raise ValueError(f"{row['episode_id']} length {size} exceeds {cfg.max_seq_len}")
        lengths.append(size)
        supervised.append(labels)
    if not lengths:
        raise ValueError(f"empty dataset: {path}")
    return lengths, supervised, hashes, tasks


def dry_run(dataset, cfg=None, model=None, *, official_sft=False, val_dataset=None, world_size=None):
    cfg = cfg or QLoRAConfigV3()
    ws = int(world_size) if world_size is not None else int(os.environ.get("WORLD_SIZE", "1"))
    if ws < 1:
        raise ValueError("world_size must be positive")
    audit = _token_auditor(Path(model)) if model else None
    lengths, supervised, train_hashes, train_tasks = _audit_dataset_split(
        dataset, cfg=cfg, audit=audit, train=True, official_sft=official_sft)

    val_info = {}
    if val_dataset is not None:
        v_lengths, v_sup, val_hashes, val_tasks = _audit_dataset_split(
            val_dataset, cfg=cfg, audit=audit, train=False, official_sft=official_sft)
        if (train_hashes & val_hashes) or (train_tasks & val_tasks):
            raise ValueError("cross-split leakage between train and validation datasets")
        val_info = dict(
            val_packs=len(v_lengths),
            val_tokens_p50=statistics.median(v_lengths),
            val_tokens_max=max(v_lengths),
            val_assistant_tokens=sum(v_sup),
        )

    names = [*PROJECTIONS, "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "visual.q_proj"]
    if model:
        if (Path(model)/"config.json").exists():
            _check_base(model)
        index = Path(model)/"model.safetensors.index.json"
        if index.exists():
            names = [k[:-7] for k in json.loads(index.read_text())["weight_map"] if k.endswith(".weight")]
        elif (Path(model)/"model.safetensors").exists():
            from safetensors import safe_open

            with safe_open(Path(model)/"model.safetensors", framework="pt", device="cpu") as weights:
                names = [k[:-7] for k in weights.keys() if k.endswith(".weight")]
        else:
            raise ValueError("missing checkpoint weight index or model.safetensors")
    targets = discover_lora_targets(names)
    leaves = {name.split(".")[-1] for name in targets}
    if not PROJECTIONS <= leaves or not any(s.startswith("in_proj") for s in leaves):
        raise ValueError("missing Attention, GDN or MLP LoRA targets")
    records = [(i, n) for i, n in enumerate(lengths)]
    steps_per_epoch = len(plan_epoch_steps(records, world_size=ws, grad_accum_steps=cfg.grad_accum_steps,
                                           epoch=0, seed=cfg.seed, bucket_size=cfg.length_bucket_size))
    eval_interval = cfg.eval_every_epochs if val_dataset is not None else cfg.save_every_epochs
    eval_steps = compute_eval_steps(steps_per_epoch, cfg.epochs, eval_interval)
    peak = _estimate_peak_gib(cfg, world_size=ws)
    return dict(packs=len(lengths), token_source="checkpoint" if audit else "estimated",
                tokens_p50=statistics.median(lengths), tokens_p90=sorted(lengths)[math.ceil(.9*len(lengths))-1],
                tokens_max=max(lengths), assistant_tokens=sum(supervised), lora_modules=len(targets),
                target_types=sorted(leaves), estimated_peak_gib=peak,
                world_size=ws, effective_batch_size=ws * cfg.micro_batch_size * cfg.grad_accum_steps,
                steps_per_epoch=steps_per_epoch, total_steps=steps_per_epoch * cfg.epochs,
                eval_steps=eval_steps, **val_info, config=asdict(cfg))


def _batch(processor, messages, limit, loss_mask=None):
    # Some Qwen processors rewrite image_url blocks in place while normalizing chat.
    text = processor.apply_chat_template(copy.deepcopy(messages), enable_thinking=False,
                                         tokenize=False, add_generation_prompt=False)
    batch = processor(text=[text], images=list(_images(messages)), return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    if len(ids) > limit:
        raise ValueError(f"episode too long ({len(ids)})")
    labels = build_assistant_loss_mask(ids, messages,
                                       lambda s: processor.tokenizer.encode(s, add_special_tokens=False), loss_mask)
    return batch, labels


def _check_base(model):
    config = json.loads((Path(model)/"config.json").read_text())
    if config.get("quantization_config") or "float8" in str(config.get("dtype")):
        raise ValueError("use an unquantized BF16 base")


def _evaluate_validation(net, processor, val_path: Path, val_shards, *, rank: int, device,
                         cfg: QLoRAConfigV3, official_sft: bool, is_fsdp: bool, dist_mod=None) -> tuple[float, int]:
    import torch

    net.eval()
    nll_sum = 0.0
    tok_count = 0
    shard = val_shards[rank]
    with Path(val_path).open("rb") as vfile, torch.no_grad():
        for offset, active in shard:
            vfile.seek(offset)
            row = json.loads(vfile.readline())
            validate_pack(row, train=False, official_sft=official_sft)
            if row.get("split") == "train":
                raise ValueError("training split cannot be used as validation dataset")
            batch, labels = _batch(processor, row["messages"], cfg.max_seq_len, row["loss_mask"])
            batch = batch.to(device)
            labels_t = torch.tensor(labels, device=device)
            selected = (labels_t != -100).nonzero().flatten()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**batch, logits_to_keep=selected - 1, use_cache=False).logits[0]
                loss = torch.nn.functional.cross_entropy(logits.float(), labels_t[selected], reduction="sum")
            if active:
                nll_sum += float(loss.item())
                tok_count += int(selected.numel())
            del batch, labels_t, logits, loss
    if is_fsdp and dist_mod is not None:
        stats = torch.tensor([nll_sum, float(tok_count)], dtype=torch.float64, device=device)
        dist_mod.all_reduce(stats, op=dist_mod.ReduceOp.SUM)
        nll_sum, tok_count = float(stats[0].item()), int(stats[1].item())
    net.train()
    return (nll_sum / max(1, tok_count)), tok_count


def _build_model_and_optimizer(model, cfg: QLoRAConfigV3, *, rank: int, local_rank: int,
                               world_size: int, is_fsdp: bool, device, dist_mod=None):
    # Prevent Transformers 5 from attempting network hub-kernel downloads during offline training.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText

    bnb = None
    if cfg.precision == "nf4" or cfg.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig

    # Transformers 5 matches module prefixes from the root, e.g. model.visual.blocks.0.
    skip = ["lm_head", "visual", "model.visual", "vision_tower", "model.vision_tower",
            *sorted(PROJECTORS), *("model." + k for k in sorted(PROJECTORS))]

    use_meta_bf16 = is_fsdp and cfg.precision == "bf16"
    if cfg.precision == "nf4":
        nf4_kwargs = dict(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=skip,
        )
        if is_fsdp:
            nf4_kwargs["bnb_4bit_quant_storage"] = torch.bfloat16
        nf4 = BitsAndBytesConfig(**nf4_kwargs)
        base = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, quantization_config=nf4, device_map={"": local_rank},
            attn_implementation=cfg.attn_implementation, local_files_only=True)
    elif use_meta_bf16 and rank != 0:
        model_cfg = AutoConfig.from_pretrained(model, local_files_only=True)
        fc_params = inspect.signature(AutoModelForImageTextToText.from_config).parameters
        fc_kwargs = dict(attn_implementation=cfg.attn_implementation)
        if "dtype" in fc_params:
            fc_kwargs["dtype"] = torch.bfloat16
        elif "torch_dtype" in fc_params:
            fc_kwargs["torch_dtype"] = torch.bfloat16
        with torch.device("meta"):
            base = AutoModelForImageTextToText.from_config(model_cfg, **fc_kwargs)
        for p in base.parameters():
            if p.dtype != torch.bfloat16:
                p.data = p.data.to(dtype=torch.bfloat16)
    else:
        load_kwargs = dict(
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation=cfg.attn_implementation,
            local_files_only=True,
        )
        if not is_fsdp:
            load_kwargs["device_map"] = {"": local_rank}
        base = AutoModelForImageTextToText.from_pretrained(model, **load_kwargs)

    base.config.use_cache = False
    # Freeze in place to retain the large non-quantized embeddings and ViT in BF16.
    base.requires_grad_(False)
    if cfg.gradient_checkpointing:
        if hasattr(base, "activation_checkpointing_enable"):
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    modules = dict(base.named_modules())
    if cfg.precision == "nf4" and bnb is not None and any(
            isinstance(m, bnb.nn.Linear4bit) and VISION.intersection(n.split("."))
            for n, m in modules.items()):
        raise ValueError("vision tower was unexpectedly quantized")
    targets = discover_lora_targets(n for n, m in modules.items() if isinstance(m, torch.nn.Linear))
    full_precision = PROJECTORS if cfg.freeze_vision_tower else VISION
    save = [n for n in modules if n.split(".")[-1] in full_precision]
    if cfg.freeze_vision_tower and not cfg.unfreeze_projector:
        save = []
    elif not save:
        raise ValueError("requested trainable vision modules not found")

    adapter = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                         target_modules=targets, modules_to_save=save or None, bias="none",
                         task_type="CAUSAL_LM")
    net = get_peft_model(base, adapter)
    if cfg.freeze_vision_tower and any(
            p.requires_grad and VISION.intersection(n.split(".")) and not PROJECTORS.intersection(n.split("."))
            for n, p in net.named_parameters()):
        raise ValueError("unexpected trainable ViT parameters")

    if is_fsdp:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy

        for p in net.parameters():
            if p.requires_grad and p.dtype != torch.bfloat16:
                p.data = p.data.to(dtype=torch.bfloat16)
        if cfg.precision == "nf4" and dist_mod is not None:
            # Ensure identical initial LoRA / merger weights across ranks before FSDP sharding.
            for p in net.parameters():
                if p.requires_grad:
                    dist_mod.broadcast(p.data, src=0)
        sharding_map = {
            "full_shard": ShardingStrategy.FULL_SHARD,
            "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
            "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
        }
        wrap_classes = _discover_fsdp_wrap_classes(net)
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )

        def _meta_init_fn(mod):
            # FSDP invokes param_init_fn per submodule; never call recursive mod.to()
            # on container modules whose children may still hold meta tensors.
            if (any(p.is_meta for p in mod.parameters(recurse=False))
                    or any(b.is_meta for b in mod.buffers(recurse=False))):
                return mod.to_empty(device=device, recurse=False)
            return mod

        net = FSDP(
            net,
            sharding_strategy=sharding_map[cfg.fsdp_sharding],
            auto_wrap_policy=_make_peft_fsdp_policy(wrap_classes),
            mixed_precision=mp_policy,
            device_id=local_rank,
            sync_module_states=use_meta_bf16,
            param_init_fn=_meta_init_fn if (use_meta_bf16 and rank != 0) else None,
            forward_prefetch=True,
            limit_all_gathers=True,
            use_orig_params=True,
        )
        if use_meta_bf16 and dist_mod is not None:
            # Sync non-persistent buffers (e.g. RotaryEmbedding inv_freq) initialized on meta.
            for _, buf in net.named_buffers():
                if buf.device != device:
                    buf.data = buf.data.to(device)
                dist_mod.broadcast(buf.data, src=0)
        torch.cuda.empty_cache()

    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    if cfg.optim == "paged_adamw_8bit":
        optimizer = bnb.optim.PagedAdamW8bit(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    return net, params, optimizer


def train(dataset, model, output, cfg, *, official_sft=False, val_dataset=None):
    import torch
    import torch.distributed as dist
    try:
        from transformers import AutoProcessor, get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError(__doc__) from exc
    if not torch.cuda.is_available():
        raise ValueError("training requires CUDA")
    _check_base(model)
    output = Path(output)
    if Path(model).resolve() == output.resolve():
        raise ValueError("adapter output must differ from the base checkpoint")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if cfg.distributed == "none" and world_size > 1:
        raise ValueError("WORLD_SIZE > 1 requires --distributed auto or fsdp")
    is_fsdp = (cfg.distributed == "fsdp") or (cfg.distributed == "auto" and world_size > 1)
    is_main = rank == 0

    created_pg = False
    if is_fsdp and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        pg_kwargs = dict(backend="nccl", timeout=datetime.timedelta(minutes=30))
        if "device_id" in inspect.signature(dist.init_process_group).parameters:
            pg_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(**pg_kwargs)
        created_pg = True
    elif not is_fsdp:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    # Pre-create PyTorch's CUDA JIT kernel cache dir so multi-rank launches don't race in mkdir().
    kernel_cache = Path(os.environ.get("TORCH_CUDA_KERNEL_CACHE_PATH") or (Path.home() / ".cache/torch/kernels"))
    kernel_cache.mkdir(parents=True, exist_ok=True)

    try:
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        if not hasattr(processor, "image_processor"):
            raise RuntimeError("install Transformers with Qwen3_5 multimodal processor support")

        train_path = Path(dataset)
        mix_manifest = None
        if cfg.mix_weights:
            mixed_path = output / "_mixed_train.jsonl"
            if is_main:
                raw = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                mixed, mix_manifest = apply_mix_weights(raw, cfg.mix_weights, seed=cfg.seed)
                output.mkdir(parents=True, exist_ok=True)
                tmp_path = output / f".{mixed_path.name}.{os.getpid()}.tmp"
                tmp_path.write_text(
                    "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in mixed),
                    encoding="utf-8",
                )
                os.replace(tmp_path, mixed_path)
                (output / "mix_manifest.json").write_text(json.dumps(mix_manifest, indent=2) + "\n", encoding="utf-8")
            if dist.is_initialized():
                dist.barrier()
            train_path = mixed_path
        records = _index_jsonl_records(train_path)
        if not records:
            raise ValueError("empty dataset")
        val_shards = None
        if val_dataset is not None:
            val_records = _index_jsonl_records(val_dataset)
            if not val_records:
                raise ValueError("empty validation dataset")
            val_shards = plan_eval_shards([off for off, _ in val_records], world_size=world_size)

        first_epoch_steps = plan_epoch_steps(
            records, world_size=world_size, grad_accum_steps=cfg.grad_accum_steps,
            epoch=0, seed=cfg.seed, bucket_size=cfg.length_bucket_size)
        steps_per_epoch = len(first_epoch_steps)
        total = cfg.epochs * steps_per_epoch
        if not total:
            raise ValueError("empty dataset")

        eval_interval = cfg.eval_every_epochs if val_dataset is not None else cfg.save_every_epochs
        eval_steps = set(compute_eval_steps(steps_per_epoch, cfg.epochs, eval_interval))
        save_steps = set(compute_eval_steps(
            steps_per_epoch, cfg.epochs,
            cfg.save_every_epochs if cfg.save_every_epochs > 0 else eval_interval))

        net, params, optimizer = _build_model_and_optimizer(
            model, cfg, rank=rank, local_rank=local_rank, world_size=world_size,
            is_fsdp=is_fsdp, device=device, dist_mod=dist if is_fsdp else None)

        # A one-step smoke run must actually update the adapter.
        warmup = min(total - 1, math.ceil(cfg.warmup_ratio * total))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total)

        metrics_path = output / "training_metrics.jsonl"
        if is_main:
            output.mkdir(parents=True, exist_ok=True)
        if is_fsdp:
            dist.barrier()

        best_val_loss = math.inf
        global_step = 0
        with train_path.open("rb") as data:
            for epoch in range(cfg.epochs):
                epoch_steps = first_epoch_steps if epoch == 0 else plan_epoch_steps(
                    records, world_size=world_size, grad_accum_steps=cfg.grad_accum_steps,
                    epoch=epoch, seed=cfg.seed, bucket_size=cfg.length_bucket_size)
                for step_ranks in epoch_steps:
                    group = step_ranks[rank]
                    optimizer.zero_grad(set_to_none=True)
                    losses = []
                    for micro_idx, offset in enumerate(group):
                        data.seek(offset)
                        row = json.loads(data.readline())
                        validate_pack(row, official_sft=official_sft)
                        batch, labels = _batch(processor, row["messages"], cfg.max_seq_len, row["loss_mask"])
                        batch = batch.to(device)
                        labels_t = torch.tensor(labels, device=device)
                        # Avoid materializing 6144 x 248320 logits for ignored tokens.
                        selected = (labels_t != -100).nonzero().flatten()
                        sync_ctx = (net.no_sync() if (is_fsdp and micro_idx + 1 < len(group))
                                    else contextlib.nullcontext())
                        with sync_ctx:
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                logits = net(**batch, logits_to_keep=selected - 1, use_cache=False).logits[0]
                                loss = torch.nn.functional.cross_entropy(logits.float(), labels_t[selected])
                            if not torch.isfinite(loss):
                                raise FloatingPointError("non-finite training loss")
                            (loss / len(group)).backward()
                        losses.append(loss.detach())
                        del batch, labels_t, logits, loss

                    if is_fsdp:
                        grad_norm = net.clip_grad_norm_(1.0)
                        if not torch.isfinite(grad_norm):
                            raise FloatingPointError("non-finite FSDP gradient norm")
                    else:
                        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)

                    optimizer.step()
                    scheduler.step()
                    global_step += 1

                    step_loss = torch.stack(losses).mean()
                    if is_fsdp:
                        dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
                    if is_main:
                        entry = dict(
                            event="train",
                            epoch=round(global_step / steps_per_epoch, 4),
                            step=global_step,
                            lr=float(scheduler.get_last_lr()[0]),
                            loss=float(step_loss.item()),
                            peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                        )
                        print(json.dumps(entry), flush=True)
                        with metrics_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(entry) + "\n")

                    need_eval = val_dataset is not None and global_step in eval_steps
                    need_save = (val_dataset is not None or cfg.save_every_epochs > 0) and global_step in save_steps
                    if need_eval:
                        val_loss, val_tokens = _evaluate_validation(
                            net, processor, Path(val_dataset), val_shards, rank=rank, device=device,
                            cfg=cfg, official_sft=official_sft, is_fsdp=is_fsdp,
                            dist_mod=dist if is_fsdp else None)
                        is_best = val_loss < best_val_loss
                        if is_best:
                            best_val_loss = val_loss
                        epoch_frac = global_step / steps_per_epoch
                        ckpt_dir = output / "checkpoints" / f"epoch_{epoch_frac:.2f}_step_{global_step:04d}"
                        _save_adapter_dir(net, processor, ckpt_dir, is_fsdp=is_fsdp, is_main=is_main,
                                          dist_mod=dist if is_fsdp else None, atomic_replace=True)
                        if is_best:
                            _save_adapter_dir(net, processor, output / "best", is_fsdp=is_fsdp, is_main=is_main,
                                              dist_mod=dist if is_fsdp else None, atomic_replace=True)
                            if is_main:
                                (output / "best_checkpoint.json").write_text(json.dumps(dict(
                                    step=global_step, epoch=round(epoch_frac, 4),
                                    val_loss=val_loss, val_tokens=val_tokens,
                                    checkpoint=str(ckpt_dir)), indent=2) + "\n")
                        if is_main:
                            ev = dict(
                                event="eval",
                                epoch=round(epoch_frac, 4),
                                step=global_step,
                                val_loss=val_loss,
                                val_tokens=val_tokens,
                                is_best=is_best,
                                checkpoint=str(ckpt_dir),
                                peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                            )
                            print(json.dumps(ev), flush=True)
                            with metrics_path.open("a", encoding="utf-8") as mf:
                                mf.write(json.dumps(ev) + "\n")
                    elif need_save:
                        epoch_frac = global_step / steps_per_epoch
                        ckpt_dir = output / "checkpoints" / f"epoch_{epoch_frac:.2f}_step_{global_step:04d}"
                        _save_adapter_dir(net, processor, ckpt_dir, is_fsdp=is_fsdp, is_main=is_main,
                                          dist_mod=dist if is_fsdp else None, atomic_replace=True)

                # Always refresh root output adapter at epoch boundaries without touching subdirs/logs.
                _save_adapter_dir(net, processor, output, is_fsdp=is_fsdp, is_main=is_main,
                                  dist_mod=dist if is_fsdp else None, atomic_replace=False)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    defaults = QLoRAConfigV3()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", "--input", required=True)
    p.add_argument("--val-dataset", type=Path, default=None,
                   help="Optional held-out validation JSONL for periodic val loss & best checkpoint selection")
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--official-sft", action="store_true",
                   help="Use only the separately exported Fast-RUA LIBERO-PRO training split")
    p.add_argument("--attn-implementation", choices=("flash_attention_2", "sdpa"),
                   default=defaults.attn_implementation)
    p.add_argument("--precision", choices=("nf4", "bf16"), default=defaults.precision,
                   help="nf4 for 1x48G or 4x24G FSDP-QLoRA; bf16 for 8x24G full-BF16 FSDP LoRA")
    p.add_argument("--optim", choices=("paged_adamw_8bit", "adamw"), default=defaults.optim)
    p.add_argument("--distributed", choices=("auto", "none", "fsdp"), default=defaults.distributed)
    p.add_argument("--fsdp-sharding", choices=("full_shard", "shard_grad_op", "hybrid_shard"),
                   default=defaults.fsdp_sharding)
    p.add_argument("--world-size", type=int, default=None,
                   help="Override world size for --dry-run planning estimates")
    p.add_argument("--mix-weights", default=None,
                   help="JSON object or path to a JSON file containing source/suite mix weights")
    for key in ("r", "alpha", "lr", "epochs", "grad_accum_steps", "max_seq_len", "seed", "dropout",
                "length_bucket_size", "eval_every_epochs", "save_every_epochs", "weight_decay"):
        default = getattr(defaults, key)
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = vars(p.parse_args(argv))
    dataset, val_dataset = args.pop("dataset"), args.pop("val_dataset")
    model, output = args.pop("model"), args.pop("output")
    dry = args.pop("dry_run")
    official_sft = args.pop("official_sft")
    world_size = args.pop("world_size")
    mix_arg = args.pop("mix_weights")
    if mix_arg:
        try:
            candidate = Path(mix_arg)
            text = candidate.read_text(encoding="utf-8") if candidate.suffix == ".json" and candidate.exists() else mix_arg
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("mix weights must be a JSON object")
            args["mix_weights"] = parsed
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            p.error(f"invalid --mix-weights: {exc}")
    if not dry and not (model and output):
        p.error("training requires --model and --output")
    cfg = QLoRAConfigV3(**args)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(json.dumps(dry_run(dataset, cfg, model, official_sft=official_sft,
                                 val_dataset=val_dataset, world_size=world_size)), flush=True)
    if not dry:
        train(dataset, model, output, cfg, official_sft=official_sft, val_dataset=val_dataset)


if __name__ == "__main__":
    main()
