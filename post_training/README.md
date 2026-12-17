# myT-LLM-390M-Instruct-2612 Post-Training

Post-training pipeline and benchmark results for `myT-LLM-390M-Instruct-2612` (392.2M parameters, GQA, RoPE, SwiGLU), built from `myT-LLM-390M-v1` (10.31B pre-training tokens) via two stages:

1. **Stage 1 -- Mid-Training Annealing (`anneal.py`):** 262.1M tokens (1,000 steps x 262,144 tokens/step, `seq_len=2048`, bf16, `torch.compile`) on a 50/50 interleaved mix of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`). Total pre-training + annealing tokens: **10.57B**.
2. **Stage 2 -- Instruction SFT (`train_sft.py`):** Full-parameter bf16 supervised fine-tuning (12,590 examples, 2 epochs, `lr=2.5e-5 -> 2.5e-6`, assistant-only loss) on a balanced mixture of `allenai/sciq`, `allenai/openbookqa`, `tau/commonsense_qa`, `HuggingFaceTB/smoltalk`, and `yahma/alpaca-cleaned` (training splits only, zero benchmark leakage).

## Chat Template

Uses unused token slots inside the existing `cl100k_maha` vocabulary (`100,352`) with no embedding matrix resize:
- `<|im_start|>` = `100265`
- `<|im_end|>` = `100266` (initialized from `<|endoftext|>` `100257`)

```text
<|im_start|>system
You are a helpful, concise assistant.<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>
```

## Zero-Shot Benchmarks (`lm-evaluation-harness` v0.4.13, bf16)

Direction key: `^` = higher is better, `v` = lower is better. All models evaluated on the same GPU and harness.

| Model | Total Tokens | HellaSwag `^` | PIQA `^` | ARC-E `^` | ARC-C `^` | WinoG `^` | Avg5 `^` | LAMBADA Acc `^` | LAMBADA PPL `v` | WT-2 WPPL `v` | WT-2 BPB `v` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myT-LLM-390M-v2` (Base) | 10.31B | 32.40 | 64.30 | 41.10 | 25.60 | 51.70 | 43.00 | 29.30 | 66.10 | 40.70 | 1.0000 |
| `myT-LLM-390M-v1` (Base) | 10.31B | 32.40 | 63.50 | 41.20 | 25.90 | 53.60 | 43.30 | 30.50 | 80.30 | 53.90 | 1.0760 |
| `myT-LLM-390M-v1` + Anneal (105M) | 10.41B | 33.07 | 63.60 | 43.39 | 26.02 | 52.88 | 43.79 | 30.70 | 74.57 | 47.01 | 1.0388 |
| `myT-LLM-390M-v1` + Anneal (262M) | 10.57B | 33.45 | 63.33 | 43.35 | 25.68 | 53.59 | 43.88 | 30.33 | 71.29 | 44.84 | 1.0261 |
| **`myT-LLM-390M-Instruct-2612`** | **10.57B** | **33.60** | **63.11** | **42.97** | **26.11** | **54.54** | **44.07** | **34.58** | **56.19** | **45.33** | **1.0290** |
| `Pythia-410M @ 10.5B` (Ref) | 10.49B | 29.70 | 60.60 | 39.30 | 22.90 | 49.60 | 40.40 | 30.80 | 47.40 | 36.10 | 0.9670 |
| `Cerebras-GPT-590M` (Ref) | 11.80B | 32.30 | 63.20 | 41.10 | 23.50 | 49.90 | 42.00 | 36.20 | 28.50 | 28.20 | 0.9010 |
| `OPT-350M` (Ref) | 180.00B | 36.70 | 64.10 | 40.30 | 23.70 | 52.10 | 43.40 | 46.70 | 14.70 | 25.40 | 0.8730 |

## Usage

```bash
python post_training/chat.py --ckpt_dir /path/to/myT-LLM-390M-Instruct-2612
```
