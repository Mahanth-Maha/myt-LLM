import argparse
import sys
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F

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


def load_model(ckpt_dir, device="cuda"):
    cfg = torch.load(Path(ckpt_dir) / "model_config.pt", map_location="cpu", weights_only=False)
    cfg = dict(cfg)
    cfg["dropout"] = 0.0
    cfg["use_checkpoint"] = False
    sd = torch.load(Path(ckpt_dir) / "model.pt", map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    model = DecoderOnlyTransformer(**cfg).to(dtype=torch.bfloat16)
    model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in sd.items()}, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def reply(model, enc, messages, device="cuda", max_new=200, temp=0.6, top_p=0.9, repetition_penalty=1.1):
    prompt = f"{IM_START}system\n{DEFAULT_SYSTEM}{IM_END}\n"
    for m in messages:
        prompt += f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n"
    prompt += f"{IM_START}assistant\n"
    ids = torch.tensor([enc.encode(prompt, allowed_special="all", disallowed_special=())], dtype=torch.long, device=device)
    out = ids.clone()
    kv_caches = [dict() for _ in range(model.Nx_blocks)]
    past_len = 0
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
        if next_tok.item() in (IM_END_IDX, EOT_IDX):
            break
        out = torch.cat([out, next_tok], dim=1)
    gen_ids = [
        i for i in out[0, ids.size(1):].tolist()
        if i <= 100255 or i in (EOT_IDX, MAHAFILESEP_IDX, IM_START_IDX, IM_END_IDX, UNK_TOKEN_IDX)
    ]
    return enc.decode(gen_ids).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--max_new", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = get_chat_encoder()
    model = load_model(args.ckpt_dir, device=device)

    if args.prompt:
        print(reply(model, enc, [{"role": "user", "content": args.prompt}], device=device, max_new=args.max_new, temp=args.temp))
        return

    history = []
    while True:
        try:
            user_text = input("User> ").strip()
        except EOFError:
            break
        if not user_text or user_text.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user_text})
        ans = reply(model, enc, history, device=device, max_new=args.max_new, temp=args.temp)
        history.append({"role": "assistant", "content": ans})
        print(f"Assistant> {ans}\n")


if __name__ == "__main__":
    main()
