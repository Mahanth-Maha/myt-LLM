import argparse
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "prod"))

from architecture import DecoderOnlyTransformer
from tokenizer import ENDOFTEXT_IDX, MAHAFILESEP_IDX, UNK_TOKEN_IDX, get_encoder


def load_model(ckpt_dir, device="cuda", dtype="bf16"):
    cfg = torch.load(os.path.join(ckpt_dir, "model_config.pt"), map_location="cpu", weights_only=False)
    cfg = dict(cfg)
    cfg["dropout"] = 0.0
    cfg["use_checkpoint"] = False
    sd = torch.load(os.path.join(ckpt_dir, "model.pt"), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("token_emb") for k in sd):
        sd = sd["model"]
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    target_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    model = DecoderOnlyTransformer(**cfg).to(dtype=target_dtype)
    model.load_state_dict({k: v.to(dtype=target_dtype) for k, v in sd.items()}, strict=False)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--repetition-penalty", type=float, default=1.18)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    model = load_model(args.checkpoint, device=args.device)
    enc = get_encoder()
    ids = torch.tensor([enc.encode(args.prompt, allowed_special="all", disallowed_special=())], device=args.device)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    out = model.generate(
        ids,
        max_pred_tokens=args.max_tokens,
        temp=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        greedy=args.greedy,
        repetition_penalty=args.repetition_penalty,
        generator=gen,
    )
    valid = [t for t in out[0].tolist() if t <= 100255 or t in (ENDOFTEXT_IDX, MAHAFILESEP_IDX, UNK_TOKEN_IDX)]
    print(enc.decode(valid))


if __name__ == "__main__":
    main()
