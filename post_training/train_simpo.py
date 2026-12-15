import argparse
import json
import math
import random
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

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
DEFAULT_SYSTEM = "You are a helpful, concise assistant."


def get_chat_encoder():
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


def encode_text(enc, text):
    return enc.encode(text, allowed_special="all", disallowed_special=())


def build_pair(enc, prompt_text, chosen_text, rejected_text, max_len):
    prefix = (
        f"{IM_START}system\n{DEFAULT_SYSTEM}{IM_END}\n"
        f"{IM_START}user\n{prompt_text.strip()}{IM_END}\n"
        f"{IM_START}assistant\n"
    )
    p_ids = encode_text(enc, prefix)
    c_ids = encode_text(enc, f"{chosen_text.strip()}{IM_END}\n")
    r_ids = encode_text(enc, f"{rejected_text.strip()}{IM_END}\n")
    if len(p_ids) + len(c_ids) > max_len or len(p_ids) + len(r_ids) > max_len:
        return None
    if len(c_ids) < 4 or len(r_ids) < 4:
        return None
    chosen_in = p_ids + c_ids
    chosen_lab = [-100] * len(p_ids) + c_ids
    rej_in = p_ids + r_ids
    rej_lab = [-100] * len(p_ids) + r_ids
    return chosen_in, chosen_lab, rej_in, rej_lab


def load_ultrafeedback_pairs(enc, max_samples, max_len, seed):
    ds = load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="train", streaming=True)
    pairs = []
    for row in ds:
        chosen = row.get("chosen") or []
        rejected = row.get("rejected") or []
        if len(chosen) < 2 or len(rejected) < 2:
            continue
        p_txt = str(chosen[0].get("content", "")).strip()
        c_txt = str(chosen[1].get("content", "")).strip()
        r_txt = str(rejected[1].get("content", "")).strip()
        if not p_txt or not c_txt or not r_txt or c_txt == r_txt:
            continue
        item = build_pair(enc, p_txt, c_txt, r_txt, max_len)
        if item is not None:
            pairs.append(item)
            if len(pairs) >= max_samples:
                break
    random.Random(seed).shuffle(pairs)
    return pairs


class PairDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def pad_seqs(seqs, labs):
    ml = ((max(len(s) for s in seqs) + 63) // 64) * 64
    x = torch.full((len(seqs), ml), EOT_IDX, dtype=torch.long)
    y = torch.full((len(seqs), ml), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        n = len(s)
        x[i, :n] = torch.tensor(s, dtype=torch.long)
        y[i, :n] = torch.tensor(l, dtype=torch.long)
    return x, y


def collate_pairs(batch):
    c_in, c_lab = pad_seqs([b[0] for b in batch], [b[1] for b in batch])
    r_in, r_lab = pad_seqs([b[2] for b in batch], [b[3] for b in batch])
    return c_in, c_lab, r_in, r_lab


def avg_logprob(model, input_ids, labels):
    logits = model(input_ids)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * mask.float()
    counts = mask.float().sum(dim=-1).clamp(min=1.0)
    return tok_lp.sum(dim=-1) / counts


def load_ckpt(ckpt_dir, device):
    raw_cfg = torch.load(Path(ckpt_dir) / "model_config.pt", map_location="cpu", weights_only=False)
    cfg = dict(raw_cfg)
    cfg["dropout"] = 0.0
    cfg["use_checkpoint"] = True
    sd = torch.load(Path(ckpt_dir) / "model.pt", map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    model = DecoderOnlyTransformer(**cfg).to(dtype=torch.bfloat16)
    model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in sd.items()}, strict=False)
    return model.to(device), raw_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=4000)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--sft_weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_root", type=str, default="/content/sft_runs")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = get_chat_encoder()
    pairs = load_ultrafeedback_pairs(enc, args.max_samples, args.max_len, args.seed)
    print(f"[simpo] loaded {len(pairs)} preference pairs")

    loader = DataLoader(
        PairDataset(pairs),
        batch_size=args.micro_batch,
        shuffle=True,
        collate_fn=collate_pairs,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    model, raw_cfg = load_ckpt(args.init_ckpt, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    warmup = max(5, int(0.1 * total_steps))

    def get_lr(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    t0 = time.time()
    global_step = 0
    model.train()
    for ep in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_acc = 0.0
        run_n = 0
        for b_idx, (c_in, c_lab, r_in, r_lab) in enumerate(loader):
            c_in, c_lab = c_in.to(device, non_blocking=True), c_lab.to(device, non_blocking=True)
            r_in, r_lab = r_in.to(device, non_blocking=True), r_lab.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c_lp = avg_logprob(model, c_in, c_lab)
                r_lp = avg_logprob(model, r_in, r_lab)
                margin = args.beta * (c_lp - r_lp) - args.gamma
                simpo_loss = -F.logsigmoid(margin).mean()
                nll_loss = -c_lp.mean()
                loss = simpo_loss + args.sft_weight * nll_loss
                scaled = loss / args.grad_accum
            scaled.backward()
            run_loss += loss.item()
            run_acc += (c_lp > r_lp).float().mean().item()
            run_n += 1

            is_step = ((b_idx + 1) % args.grad_accum == 0) or (b_idx + 1 == len(loader))
            if is_step:
                lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 25 == 0 or global_step == total_steps:
                    print(
                        f"[simpo] ep={ep}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={run_loss/run_n:.4f} pref_acc={100*run_acc/run_n:.1f}% lr={lr:.2e} elapsed={time.time()-t0:.1f}s"
                    )
                    run_loss = 0.0
                    run_acc = 0.0
                    run_n = 0

    sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(sd, out_dir / "model.pt")
    torch.save(raw_cfg, out_dir / "model_config.pt")
    metrics = {
        "run_name": args.run_name,
        "init_ckpt": args.init_ckpt,
        "pairs": len(pairs),
        "total_sec": round(time.time() - t0, 1),
        "beta": args.beta,
        "gamma": args.gamma,
        "sft_weight": args.sft_weight,
        "lr": args.lr,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="ascii")
    print(f"[done] saved SimPO checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
