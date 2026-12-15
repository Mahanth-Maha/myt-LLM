import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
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

EVAL_PROMPTS = [
    {"id": "qa_fact", "messages": [{"role": "user", "content": "What is the capital of Japan and what is it known for? Answer in two sentences."}]},
    {"id": "explain_ml", "messages": [{"role": "user", "content": "Explain overfitting in machine learning in simple terms."}]},
    {"id": "list_format", "messages": [{"role": "user", "content": "List 3 benefits of regular exercise using bullet points."}]},
    {"id": "math_simple", "messages": [{"role": "user", "content": "A store has 24 apples. It sells 9 apples and buys 15 more. How many apples does it have now?"}]},
    {"id": "code_python", "messages": [{"role": "user", "content": "Write a Python function to check if a string is a palindrome."}]},
    {"id": "summarize", "messages": [{"role": "user", "content": "Summarize this in one sentence: Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to create oxygen and energy in the form of sugar."}]},
    {"id": "rewrite", "messages": [{"role": "user", "content": "Rewrite this sentence to sound more professional: Hey, send me the report asap, I need it."}]},
    {"id": "json_format", "messages": [{"role": "user", "content": "Return a JSON object with keys name, language, and year for Python created by Guido van Rossum in 1991."}]},
    {"id": "reasoning", "messages": [{"role": "user", "content": "If all roses are flowers and some flowers fade quickly, can we conclude that all roses fade quickly? Explain briefly."}]},
    {"id": "multiturn", "messages": [
        {"role": "user", "content": "Name one planet in our solar system with rings."},
        {"role": "assistant", "content": "Saturn is the most famous planet in our solar system with rings."},
        {"role": "user", "content": "What are its rings mostly made of?"}
    ]},
]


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


def decode_ids(enc, ids):
    valid = [
        i for i in ids
        if i <= 100255 or i in (EOT_IDX, MAHAFILESEP_IDX, IM_START_IDX, IM_END_IDX, UNK_TOKEN_IDX)
    ]
    return enc.decode(valid)


def normalize_messages(messages):
    out = []
    has_system = False
    for m in messages:
        role = m.get("role") or m.get("from") or ""
        content = m.get("content") or m.get("value") or ""
        role = role.strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "bot"):
            role = "assistant"
        elif role == "system":
            has_system = True
        else:
            continue
        content = str(content).strip()
        if not content:
            continue
        out.append({"role": role, "content": content})
    if not out:
        return []
    if not has_system:
        out = [{"role": "system", "content": DEFAULT_SYSTEM}] + out
    has_assistant = any(m["role"] == "assistant" for m in out)
    has_user = any(m["role"] == "user" for m in out)
    if not (has_assistant and has_user):
        return []
    return out


def tokenize_conversation(enc, messages, max_len):
    input_ids = []
    labels = []
    for m in messages:
        header = f"{IM_START}{m['role']}\n"
        body = f"{m['content']}{IM_END}\n"
        h_ids = encode_text(enc, header)
        b_ids = encode_text(enc, body)
        if m["role"] == "assistant":
            input_ids.extend(h_ids)
            labels.extend([-100] * len(h_ids))
            input_ids.extend(b_ids)
            labels.extend(b_ids)
        else:
            input_ids.extend(h_ids)
            labels.extend([-100] * len(h_ids))
            input_ids.extend(b_ids)
            labels.extend([-100] * len(b_ids))
    if len(input_ids) > max_len or len(input_ids) < 16:
        return None
    if all(x == -100 for x in labels):
        return None
    return input_ids, labels


def load_single_dataset(name, max_samples, enc, max_len, seed):
    rng = random.Random(seed)
    items = []
    if name == "smoltalk":
        ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        for row in ds:
            msgs = normalize_messages(row.get("messages", []))
            if not msgs:
                continue
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "openhermes":
        ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
        for row in ds:
            msgs = normalize_messages(row.get("conversations", []))
            if not msgs:
                continue
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "ultrachat":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = normalize_messages(row.get("messages", []))
            if not msgs:
                continue
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "alpaca":
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            instr = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if not instr or not out:
                continue
            user_text = f"{instr}\n\n{inp}" if inp else instr
            msgs = normalize_messages([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": out},
            ])
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "slimorca":
        ds = load_dataset("Open-Orca/SlimOrca-Dedup", split="train", streaming=True)
        for row in ds:
            msgs = normalize_messages(row.get("conversations", []))
            if not msgs:
                continue
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "sciq":
        ds = load_dataset("allenai/sciq", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            q = str(row.get("question", "")).strip()
            ans = str(row.get("correct_answer", "")).strip()
            sup = str(row.get("support", "")).strip()
            if not q or not ans:
                continue
            resp = f"{ans}. {sup}" if sup else ans
            msgs = normalize_messages([{"role": "user", "content": q}, {"role": "assistant", "content": resp}])
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            q = str(row.get("question_stem", "")).strip()
            choices = row.get("choices", {})
            labels_c = choices.get("label", [])
            texts_c = choices.get("text", [])
            key = str(row.get("answerKey", "")).strip()
            if not q or key not in labels_c:
                continue
            ans_txt = texts_c[labels_c.index(key)]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels_c, texts_c))
            user_txt = f"{q}\n{opts}"
            msgs = normalize_messages([{"role": "user", "content": user_txt}, {"role": "assistant", "content": f"The correct answer is {key}: {ans_txt}."}])
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    elif name == "csqa":
        ds = load_dataset("tau/commonsense_qa", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs:
            row = ds[idx]
            q = str(row.get("question", "")).strip()
            choices = row.get("choices", {})
            labels_c = choices.get("label", [])
            texts_c = choices.get("text", [])
            key = str(row.get("answerKey", "")).strip()
            if not q or key not in labels_c:
                continue
            ans_txt = texts_c[labels_c.index(key)]
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels_c, texts_c))
            user_txt = f"{q}\n{opts}"
            msgs = normalize_messages([{"role": "user", "content": user_txt}, {"role": "assistant", "content": f"The correct answer is {key}: {ans_txt}."}])
            tok = tokenize_conversation(enc, msgs, max_len)
            if tok is not None:
                items.append(tok)
                if len(items) >= max_samples:
                    break
    else:
        raise ValueError(f"Unknown dataset: {name}")
    rng.shuffle(items)
    return items


class SFTDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_batch(batch):
    max_len = max(len(x[0]) for x in batch)
    max_len = ((max_len + 63) // 64) * 64
    input_ids = torch.full((len(batch), max_len), EOT_IDX, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(labs, dtype=torch.long)
    return input_ids, labels


def load_base_model(base_repo, device, dropout=0.05, init_ckpt=None):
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
    with torch.no_grad():
        mean_emb = model.token_emb.weight[:100256].float().mean(dim=0).to(torch.bfloat16)
        model.token_emb.weight[IM_START_IDX].copy_(mean_emb)
        model.token_emb.weight[IM_END_IDX].copy_(model.token_emb.weight[EOT_IDX])
    model = model.to(device)
    return model, raw_cfg


@torch.no_grad()
def evaluate_sft(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    for input_ids, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids)
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100
        n_tok = mask.sum().item()
        if n_tok == 0:
            continue
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        preds = shift_logits.argmax(dim=-1)
        total_correct += (preds[mask] == shift_labels[mask]).sum().item()
        total_loss += loss.item()
        total_tokens += n_tok
    avg_loss = total_loss / max(1, total_tokens)
    acc = total_correct / max(1, total_tokens)
    return avg_loss, acc


@torch.no_grad()
def generate_chat(model, enc, messages, device, max_new=160, temp=0.0, top_p=0.9, repetition_penalty=1.1):
    model.eval()
    msgs = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
    prompt = ""
    for m in msgs:
        prompt += f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n"
    prompt += f"{IM_START}assistant\n"
    ids = torch.tensor([encode_text(enc, prompt)], dtype=torch.long, device=device)
    out = ids.clone()
    past_len = 0
    kv_caches = [dict() for _ in range(model.Nx_blocks)]
    stopped_cleanly = False
    for step in range(max_new):
        if step == 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model._forward_with_cache(out, 0, kv_caches)
            past_len = out.size(1)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model._forward_with_cache(out[:, -1:], past_len, kv_caches)
            past_len += 1
        next_logits = logits[:, -1, :].float()
        if repetition_penalty != 1.0:
            for tok_id in set(out[0].tolist()):
                if next_logits[0, tok_id] < 0:
                    next_logits[0, tok_id] *= repetition_penalty
                else:
                    next_logits[0, tok_id] /= repetition_penalty
        if temp <= 0.0:
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temp, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            sorted_probs[cdf - sorted_probs > top_p] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            picked = torch.multinomial(sorted_probs, num_samples=1)
            next_tok = sorted_idx.gather(-1, picked)
        tok_val = next_tok.item()
        if tok_val in (IM_END_IDX, EOT_IDX):
            stopped_cleanly = True
            break
        out = torch.cat([out, next_tok], dim=1)
    gen_ids = out[0, ids.size(1):].tolist()
    return decode_ids(enc, gen_ids).strip(), stopped_cleanly, len(gen_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--base_repo", type=str, default="myalla/myT-LLM-390M-v2")
    parser.add_argument("--init_ckpt", type=str, default=None)
    parser.add_argument("--datasets", type=str, required=True)
    parser.add_argument("--samples_per_dataset", type=int, default=12000)
    parser.add_argument("--val_size", type=int, default=400)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro_batch", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=2e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.05)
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
    ds_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    all_train = []
    all_val = []
    ds_counts = {}

    t_data = time.time()
    for dname in ds_names:
        items = load_single_dataset(dname, args.samples_per_dataset + args.val_size, enc, args.max_len, args.seed)
        v_n = min(args.val_size, max(50, len(items) // 20))
        val_part = items[:v_n]
        train_part = items[v_n:]
        all_val.extend(val_part)
        all_train.extend(train_part)
        ds_counts[dname] = {"train": len(train_part), "val": len(val_part)}
        print(f"[data] {dname}: train={len(train_part)} val={len(val_part)}")

    random.Random(args.seed).shuffle(all_train)
    print(f"[data] total train={len(all_train)} val={len(all_val)} loaded in {time.time() - t_data:.1f}s")

    train_loader = DataLoader(
        SFTDataset(all_train),
        batch_size=args.micro_batch,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        SFTDataset(all_val),
        batch_size=args.micro_batch,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=2,
        pin_memory=True,
    )

    model, raw_cfg = load_base_model(args.base_repo, device, dropout=args.dropout, init_ckpt=args.init_ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] loaded {args.base_repo} ({n_params:,} params) on {torch.cuda.get_device_name(0)}")

    base_val_loss, base_val_acc = evaluate_sft(model, val_loader, device)
    print(f"[eval] step=0 base_val_loss={base_val_loss:.4f} base_val_acc={base_val_acc*100:.2f}%")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def get_lr(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    history = [{"step": 0, "epoch": 0, "val_loss": round(base_val_loss, 5), "val_acc": round(base_val_acc, 5)}]
    best_val_loss = base_val_loss
    best_state = None
    global_step = 0
    t_train = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_steps = 0
        ep_t0 = time.time()

        for b_idx, (input_ids, labels) in enumerate(train_loader):
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            run_loss += loss.item()
            run_steps += 1

            is_step = ((b_idx + 1) % args.grad_accum == 0) or (b_idx + 1 == len(train_loader))
            if is_step:
                lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0 or global_step == total_steps:
                    avg_tr = run_loss / max(1, run_steps)
                    print(
                        f"[train] ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"train_loss={avg_tr:.4f} lr={lr:.2e} elapsed={time.time() - t_train:.1f}s"
                    )
                    run_loss = 0.0
                    run_steps = 0

        val_loss, val_acc = evaluate_sft(model, val_loader, device)
        ep_sec = time.time() - ep_t0
        print(
            f"[eval] ep={epoch}/{args.epochs} step={global_step} "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% ep_sec={ep_sec:.1f}s"
        )
        history.append({
            "step": global_step,
            "epoch": epoch,
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "ep_sec": round(ep_sec, 1),
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
            torch.save(best_state, out_dir / "model.pt")
            torch.save(raw_cfg, out_dir / "model_config.pt")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    else:
        save_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
        torch.save(save_sd, out_dir / "model.pt")
        torch.save(raw_cfg, out_dir / "model_config.pt")

    model.use_checkpoint = False
    samples = []
    clean_stops = 0
    for p in EVAL_PROMPTS:
        text, stopped, n_toks = generate_chat(model, enc, p["messages"], device, max_new=160, temp=0.0)
        if stopped:
            clean_stops += 1
        samples.append({
            "id": p["id"],
            "messages": p["messages"],
            "response": text,
            "stopped_cleanly": stopped,
            "gen_tokens": n_toks,
        })
        print(f"[sample:{p['id']}] stop={stopped} toks={n_toks} | {text[:120].replace(chr(10), ' ')}")

    save_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(save_sd, out_dir / "model.pt")
    torch.save(raw_cfg, out_dir / "model_config.pt")

    sft_cfg = {
        "run_name": args.run_name,
        "base_repo": args.base_repo,
        "datasets": ds_names,
        "dataset_counts": ds_counts,
        "max_len": args.max_len,
        "epochs": args.epochs,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "seed": args.seed,
        "special_tokens": {
            "eot": EOT_IDX,
            "maha_sep": MAHAFILESEP_IDX,
            "im_start": IM_START_IDX,
            "im_end": IM_END_IDX,
            "unknown": UNK_TOKEN_IDX,
        },
        "chat_template": "<|im_start|>{role}\n{content}<|im_end|>\n",
    }
    (out_dir / "sft_config.json").write_text(json.dumps(sft_cfg, indent=2), encoding="ascii")

    metrics = {
        "run_name": args.run_name,
        "base_repo": args.base_repo,
        "gpu": torch.cuda.get_device_name(0),
        "total_train_sec": round(time.time() - t_train, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "base_val_loss": round(base_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "final_val_acc": history[-1]["val_acc"],
        "clean_stop_rate": round(clean_stops / len(EVAL_PROMPTS), 3),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="ascii")
    (out_dir / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=True), encoding="ascii")
    print(f"[done] saved to {out_dir} | best_val_loss={best_val_loss:.4f} | stop_rate={clean_stops}/{len(EVAL_PROMPTS)}")


if __name__ == "__main__":
    main()
