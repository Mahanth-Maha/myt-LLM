import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lmeval import HFModelWrapper, MyTLLMWrapper


@torch.no_grad()
def evaluate_text(lm, text):
    ids = lm.encode(text)
    ctx = lm.ctx
    windows = [ids[i:i + ctx + 1] for i in range(0, len(ids) - 1, ctx) if len(ids) - i >= 2]
    bs = max(1, min(4, 900_000_000 // (2 * max(lm.vocab, 50257) * max(ctx, 1))))
    total_nll, n_tokens = 0.0, 0
    for j in range(0, len(windows), bs):
        batch_w = windows[j:j + bs]
        groups = [batch_w[:-1], batch_w[-1:]] if len(batch_w) > 1 and len(batch_w[-1]) != len(batch_w[0]) else [batch_w]
        for group in groups:
            t = torch.tensor(group, dtype=torch.long, device=lm.device)
            lg = lm.logits(t[:, :-1])
            for r in range(lg.size(0)):
                total_nll += F.cross_entropy(lg[r].float(), t[r, 1:], reduction="sum").item()
            n_tokens += t[:, 1:].numel()
    n_bytes = len(text.encode("utf-8"))
    loss = total_nll / n_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": total_nll / (math.log(2) * n_bytes),
        "n_tokens": n_tokens,
        "n_bytes": n_bytes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--hf-model", type=str, default=None)
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.checkpoint:
        lm = MyTLLMWrapper(args.checkpoint, device=args.device, dtype=args.dtype)
    elif args.hf_model:
        lm = HFModelWrapper(args.hf_model, revision=args.revision, device=args.device, dtype=args.dtype)
    else:
        raise ValueError("Specify either --checkpoint or --hf-model")

    if args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        text = "".join(ds["text"])

    metrics = evaluate_text(lm, text)
    print(json.dumps(metrics, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
