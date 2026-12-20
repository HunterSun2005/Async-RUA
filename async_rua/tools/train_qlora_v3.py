"""Single-device Fast-RUA QLoRA. --dry-run needs no GPU, PEFT or bitsandbytes.

Pass --model /path/to/Fast-RUA-27B-Real to audit the actual tokenizer, template
and projection names. Training requires Transformers with Qwen3_5 VLM support,
PEFT, accelerate, bitsandbytes and the original BF16 checkpoint. FlashAttention 2
is the default. Use --attn-implementation sdpa for native PyTorch attention.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.tools import check_metadata, estimate_tokens, read_jsonl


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

    def __post_init__(self):
        if min(self.r, self.alpha, self.max_seq_len, self.epochs, self.grad_accum_steps) < 1:
            raise ValueError("rank, alpha, length, epochs and accumulation must be positive")
        if not (0 < self.lr < math.inf and 0 <= self.dropout < 1 and 0 <= self.warmup_ratio < 1):
            raise ValueError("invalid learning rate, dropout or warmup")
        if self.attn_implementation not in ("flash_attention_2", "sdpa"):
            raise ValueError("unsupported attention implementation")
        if self.micro_batch_size != 1 or self.optim != "paged_adamw_8bit":
            raise ValueError("expected one packed episode per paged AdamW8bit micro-batch")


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
    expected = AppendOnlyContextManagerV3("")
    if (sections[:2] != ["S1", "S2"] or len(sections) != len(messages)
            or messages[0] != expected.build_messages()[0]
            or row["s1_sha256"] != expected.get_static_prefix_hash()):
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
    if row["assistant_only"] is not True or row["loss_mask"] != mask or any(
            type(v) is not int for v in row["loss_mask"]):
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


def dry_run(dataset, cfg=None, model=None, *, official_sft=False):
    cfg = cfg or QLoRAConfigV3()
    lengths, supervised = [], []
    audit = _token_auditor(Path(model)) if model else None
    for row in read_jsonl(dataset):
        validate_pack(row, official_sft=official_sft)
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
        raise ValueError("empty dataset")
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
    # Planning estimate in GiB, including BF16 embeddings/ViT, optimizer and CUDA workspace.
    peak = 18.5 + 2.5 * cfg.r/32 + 7 * cfg.micro_batch_size * cfg.max_seq_len/6144
    return dict(packs=len(lengths), token_source="checkpoint" if audit else "estimated",
                tokens_p50=statistics.median(lengths), tokens_p90=sorted(lengths)[math.ceil(.9*len(lengths))-1],
                tokens_max=max(lengths), assistant_tokens=sum(supervised), lora_modules=len(targets),
                target_types=sorted(leaves), estimated_peak_gib=round(peak, 2), config=asdict(cfg))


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


def train(dataset, model, output, cfg, *, official_sft=False):
    import torch
    try:
        import bitsandbytes as bnb
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
            get_cosine_schedule_with_warmup,
        )
    except ImportError as exc:
        raise RuntimeError(__doc__) from exc
    if not torch.cuda.is_available():
        raise ValueError("training requires CUDA")
    _check_base(model)
    if Path(model).resolve() == Path(output).resolve():
        raise ValueError("adapter output must differ from the base checkpoint")
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    if not hasattr(processor, "image_processor"):
        raise RuntimeError("install Transformers with Qwen3_5 multimodal processor support")
    # Transformers 5 matches module prefixes from the root, e.g. model.visual.blocks.0.
    skip = ["lm_head", "visual", "model.visual", "vision_tower", "model.vision_tower",
            *sorted(PROJECTORS), *("model."+k for k in sorted(PROJECTORS))]
    nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             llm_int8_skip_modules=skip)
    base = AutoModelForImageTextToText.from_pretrained(
        model, dtype=torch.bfloat16, quantization_config=nf4, device_map={"": 0},
        attn_implementation=cfg.attn_implementation, local_files_only=True)
    base.config.use_cache = False
    # Freeze in place to retain the large non-quantized embeddings and ViT in BF16.
    base.requires_grad_(False)
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    modules = dict(base.named_modules())
    if any(isinstance(m, bnb.nn.Linear4bit) and VISION.intersection(n.split("."))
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
    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(params, lr=cfg.lr)
    with Path(dataset).open("rb") as data:
        offsets = []
        while True:
            pos = data.tell()
            line = data.readline()
            if not line:
                break
            if line.strip():
                offsets.append(pos)
        total = cfg.epochs * math.ceil(len(offsets)/cfg.grad_accum_steps)
        if not total:
            raise ValueError("empty dataset")
        # A one-step smoke run must actually update the adapter.
        warmup = min(total-1, math.ceil(cfg.warmup_ratio*total))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total)
        for epoch in range(cfg.epochs):
            rng.shuffle(offsets)
            for i in range(0, len(offsets), cfg.grad_accum_steps):
                group = offsets[i:i+cfg.grad_accum_steps]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for offset in group:
                    data.seek(offset)
                    row = json.loads(data.readline())
                    validate_pack(row, official_sft=official_sft)
                    batch, labels = _batch(processor, row["messages"], cfg.max_seq_len, row["loss_mask"])
                    batch = batch.to("cuda:0")
                    labels = torch.tensor(labels, device="cuda:0")
                    # Avoid materializing 6144 x 248320 logits for ignored tokens.
                    selected = (labels != -100).nonzero().flatten()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = net(**batch, logits_to_keep=selected-1, use_cache=False).logits[0]
                        loss = torch.nn.functional.cross_entropy(logits.float(), labels[selected])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite training loss")
                    (loss/len(group)).backward()
                    losses.append(loss.detach())
                    del batch, labels, logits, loss
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                print(json.dumps(dict(epoch=epoch+1, step=scheduler.last_epoch,
                                      loss=torch.stack(losses).mean().item(),
                                      peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))),
                      flush=True)
            net.save_pretrained(output, safe_serialization=True)
            processor.save_pretrained(output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", "--input", required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--official-sft", action="store_true",
                   help="Use only the separately exported Fast-RUA LIBERO-PRO training split")
    p.add_argument("--attn-implementation", choices=("flash_attention_2", "sdpa"),
                   default=QLoRAConfigV3().attn_implementation)
    for key in ("r", "alpha", "lr", "epochs", "grad_accum_steps", "max_seq_len", "seed", "dropout"):
        default = getattr(QLoRAConfigV3(), key)
        p.add_argument("--"+key.replace("_", "-"), type=type(default), default=default)
    args = vars(p.parse_args(argv))
    dataset, model, output = args.pop("dataset"), args.pop("model"), args.pop("output")
    dry = args.pop("dry_run")
    official_sft = args.pop("official_sft")
    if not dry and not (model and output):
        p.error("training requires --model and --output")
    cfg = QLoRAConfigV3(**args)
    print(json.dumps(dry_run(dataset, cfg, model, official_sft=official_sft)), flush=True)
    if not dry:
        train(dataset, model, output, cfg, official_sft=official_sft)


if __name__ == "__main__":
    main()
