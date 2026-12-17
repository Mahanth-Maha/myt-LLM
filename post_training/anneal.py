import argparse
import json
import math
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from myt_arch import DecoderOnlyTransformer

EOT_IDX = 100257
MAHAFILESEP = "<|maha_sep|>"
MAHAFILESEP_IDX = 100264
IM_START = "<|im_start|>"
IM_START_IDX = 100265
IM_END = "<|im_end|>"
IM_END_IDX = 100266
UNK_TOKEN = "<|unknown|>"
UNK_TOKEN_IDX = 100351


def get_encoder():
    base = tiktoken.get_encoding("cl100k_base")
    return tiktoken.Encoding(
        name="cl100k_maha_chat",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens={
            **base._special_tokens,
            MAHAFILESEP: MAHAFILESEP_IDX,
            IM_START: IM_START_IDX,
            IM_END: IM_END_IDX,
            UNK_TOKEN: UNK_TOKEN_IDX,
        },
    )


def packed_token_stream(enc, seq_len):
    fw = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))
    cosmo = iter(load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True))
    buf = []
    toggle = 0
    while True:
        try:
            if toggle % 2 == 0:
                row = next(fw)
            else:
                row = next(cosmo)
        except StopIteration:
            if toggle % 2 == 0:
                fw = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))
                row = next(fw)
            else:
                cosmo = iter(load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True))
                row = next(cosmo)
        toggle += 1
        text = str(row.get("text", "")).strip()
        if len(text) < 120:
            continue
        ids = enc.encode(text, disallowed_special=())
        buf.extend(ids)
        buf.append(EOT_IDX)
        while len(buf) >= seq_len + 1:
            chunk = buf[:seq_len + 1]
            buf = buf[seq_len:]
            yield chunk


def load_base(base_repo, device, dropout=0.0, init_ckpt=None):
    if init_ckpt:
        cfg_path = str(Path(init_ckpt) / "model_config.pt")
        ckpt_path = str(Path(init_ckpt) / "model.pt")
    else:
        cfg_path = hf_hub_download(repo_id=base_repo, filename="model_config.pt")
        ckpt_path = hf_hub_download(repo_id=base_repo, filename="model.pt")
    raw_cfg = torch.load(cfg_path, map_location="cpu", weights_only=False)
    cfg = dict(raw_cfg)
    cfg["dropout"] = dropout
    cfg["use_checkpoint"] = True
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("token_emb") for k in sd):
        sd = sd["model"]
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    model = DecoderOnlyTransformer(**cfg).to(dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(
        {k: v.to(dtype=torch.bfloat16) for k, v in sd.items()}, strict=False
    )
    missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device), raw_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--base_repo", type=str, default="myalla/myT-LLM-390M-v1")
    parser.add_argument("--init_ckpt", type=str, default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--micro_batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min_lr", type=float, default=1.5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--out_root", type=str, default="/content/sft_runs")
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda")
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    enc = get_encoder()
    model, raw_cfg = load_base(args.base_repo, device, dropout=0.0, init_ckpt=args.init_ckpt)
    if not use_bf16:
        model = model.to(dtype=torch.float32)
    compiled = torch.compile(model) if use_bf16 else model
    n_params = sum(p.numel() for p in model.parameters())
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_tokens = tokens_per_step * args.steps
    print(f"[anneal] model={args.base_repo} params={n_params:,} gpu={torch.cuda.get_device_name(0)} dtype={amp_dtype}")
    print(f"[anneal] steps={args.steps} tok_per_step={tokens_per_step:,} total_tokens={total_tokens:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )

    warmup = max(10, int(0.05 * args.steps))

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    stream = packed_token_stream(enc, args.seq_len)
    t0 = time.time()
    history = []
    model.train()

    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            seqs = [next(stream) for _ in range(args.micro_batch)]
            batch = torch.tensor(seqs, dtype=torch.long, device=device)
            x = batch[:, :-1]
            y = batch[:, 1:]
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = compiled(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                scaled = loss / args.grad_accum
            scaler.scale(scaled).backward()
            step_loss += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        avg_loss = step_loss / args.grad_accum
        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed = time.time() - t0
            tok_s = (step * tokens_per_step) / max(1.0, elapsed)
            print(f"[anneal] step={step}/{args.steps} loss={avg_loss:.4f} lr={lr:.2e} tok_s={tok_s:,.0f} elapsed={elapsed:.1f}s")
            history.append({"step": step, "loss": round(avg_loss, 5), "lr": lr, "elapsed_sec": round(elapsed, 1)})
        if step % 200 == 0 or step == args.steps:
            sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
            torch.save(sd, out_dir / "model.pt")
            torch.save(raw_cfg, out_dir / "model_config.pt")

    metrics = {
        "run_name": args.run_name,
        "base_repo": args.base_repo,
        "datasets": ["HuggingFaceFW/fineweb-edu:sample-10BT", "HuggingFaceTB/smollm-corpus:cosmopedia-v2"],
        "steps": args.steps,
        "total_tokens": total_tokens,
        "total_sec": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "final_loss": history[-1]["loss"],
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="ascii")
    print(f"[done] saved annealed checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
