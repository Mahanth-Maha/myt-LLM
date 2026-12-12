import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from lm_eval import simple_evaluate
from lm_eval.api.model import LM
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "prod"))

from architecture import DecoderOnlyTransformer
from tokenizer import ENDOFTEXT_IDX, get_encoder


class MyTLLMWrapper:
    def __init__(self, ckpt_dir, device="cuda", dtype="bf16"):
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
        self.model = model.to(device).eval()
        self.device = device
        self.ctx = cfg["context_length"]
        self.vocab = cfg["vocab_size"]
        self.enc = get_encoder()
        self.eot = ENDOFTEXT_IDX
        self.bos = None
        self.prepend_bos = False
        self.n_params = sum(p.numel() for p in model.parameters())

    def encode(self, text):
        return self.enc.encode(text, allowed_special="all", disallowed_special=())

    def decode(self, ids):
        return self.enc.decode(ids)

    @torch.no_grad()
    def logits(self, ids):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            return self.model(ids)


class HFModelWrapper:
    def __init__(self, model_name, revision="main", device="cuda", dtype="bf16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        td = torch.bfloat16 if dtype == "bf16" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=td).to(device).eval()
        self.device = device
        c = self.model.config
        self.ctx = min(getattr(c, "max_position_embeddings", None) or getattr(c, "n_positions", 2048), 2048)
        self.vocab = getattr(c, "vocab_size", 50257)
        self.eot = self.tok.eos_token_id
        self.bos = self.tok.bos_token_id
        self.prepend_bos = (
            self.bos is not None
            and len(self.tok("Hi")["input_ids"]) > len(self.tok("Hi", add_special_tokens=False)["input_ids"])
            and self.tok("Hi")["input_ids"][0] == self.bos
        )
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return self.tok.decode(ids)

    @torch.no_grad()
    def logits(self, ids):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            return self.model(ids).logits


class HarnessLM(LM):
    def __init__(self, lm, logit_bytes_budget=900_000_000):
        super().__init__()
        self.lm = lm
        self.max_len = lm.ctx
        self.token_budget = max(self.max_len, min(12288, logit_bytes_budget // (2 * max(lm.vocab, 50257))))

    def _prefix(self):
        return [self.lm.eot] if self.lm.eot is not None else []

    def _encode_pair(self, ctx, cont):
        n_sp = len(ctx) - len(ctx.rstrip())
        if n_sp:
            cont, ctx = ctx[-n_sp:] + cont, ctx[:-n_sp]
        if not ctx:
            return self._prefix(), self.lm.encode(cont)
        whole = self.lm.encode(ctx + cont)
        c_ids = self.lm.encode(ctx)
        k_ids = whole[len(c_ids):]
        if len(k_ids) == 0:
            k_ids = self.lm.encode(cont)
        if self.lm.prepend_bos:
            c_ids = [self.lm.bos] + c_ids
        return c_ids, k_ids

    @torch.no_grad()
    def _score(self, items):
        order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
        out = [None] * len(items)
        i = 0
        while i < len(order):
            seq_len = max(1, len(items[order[i]][0]) - 1)
            bs = max(1, self.token_budget // seq_len)
            idx = order[i:i + bs]
            batch = torch.full((len(idx), seq_len), self.lm.eot or 0, dtype=torch.long)
            for r, j in enumerate(idx):
                ids = items[j][0][:-1]
                batch[r, :len(ids)] = torch.tensor(ids)
            logits = self.lm.logits(batch.to(self.lm.device))
            for r, j in enumerate(idx):
                ids, nc = items[j]
                length = len(ids)
                nc = min(nc, length - 1)
                lg = logits[r, length - 1 - nc:length - 1].float()
                tgt = torch.tensor(ids[length - nc:], device=lg.device)
                lp = F.log_softmax(lg, -1)
                out[j] = (lp.gather(1, tgt[:, None]).sum().item(), bool((lg.argmax(-1) == tgt).all().item()))
            del logits
            i += bs
        return out

    def loglikelihood(self, requests, disable_tqdm=False):
        items = []
        for req in requests:
            ctx, cont = req.args
            c_ids, k_ids = self._encode_pair(ctx, cont)
            ids = (c_ids + k_ids)[-(self.max_len + 1):]
            items.append((ids, min(len(k_ids), len(ids) - 1)))
        return self._score(items)

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        items, owner = [], []
        for r, req in enumerate(requests):
            (s,) = req.args
            toks = self.lm.encode(s)
            if not toks:
                continue
            pre = self.lm.eot if self.lm.eot is not None else toks[0]
            for ctx_w, cont_w in map(
                make_disjoint_window,
                get_rolling_token_windows(toks, prefix_token=pre, max_seq_len=self.max_len, context_len=1),
            ):
                items.append((list(ctx_w) + list(cont_w), len(cont_w)))
                owner.append(r)
        scores = self._score(items)
        tot = [0.0] * len(requests)
        for (lp, _), r in zip(scores, owner):
            tot[r] += lp
        return tot

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--hf-model", type=str, default=None)
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande", "lambada_openai", "wikitext"])
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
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

    wrapper = HarnessLM(lm)
    res = simple_evaluate(
        model=wrapper,
        tasks=args.tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        batch_size=1,
        log_samples=False,
    )
    payload = {"params": lm.n_params, "context_length": lm.ctx, "results": res["results"]}
    print(json.dumps(payload, indent=2, default=str))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(payload, f, indent=2, default=str)


if __name__ == "__main__":
    main()
