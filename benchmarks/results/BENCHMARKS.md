# myT-LLM Evaluation Results

All `myT-LLM` models and open-source baselines were evaluated under identical conditions on a single RTX 4060 GPU (bf16 weights, fp32 log-softmax) using `lm-evaluation-harness` (v0.4.13) via `benchmarks/eval_lmeval.py` and non-overlapping sliding-window perplexity via `benchmarks/eval_perplexity.py`.

---

## 1. Zero-Shot Peer Comparison (Compute- & Scale-Matched Baselines)

Metrics: `acc_norm` (%) for HellaSwag, PIQA, ARC-Easy, ARC-Challenge; `acc` (%) for WinoGrande and LAMBADA-OpenAI; `Avg5` = unweighted mean of HellaSwag, PIQA, ARC-E, ARC-C, and WinoGrande; `BPB` = bits per byte (tokenizer-independent, lower is better).

| Model | Params | Tokens | HellaSwag | PIQA | ARC-E | ARC-C | WinoG | **Avg5** | LAMBADA acc | WikiText-2 BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **myT-LLM-390M-v1** | 392M | 10.3B | **32.4** | 63.5 | **41.2** | **25.9** | **53.6** | **43.3** | 30.5 | 1.076 |
| **myT-LLM-390M-v2** | 392M | 10.3B | **32.4** | **64.3** | 41.1 | 25.6 | 51.7 | **43.0** | 29.3 | 1.000 |
| **myT-LLM-390M-v3-web** | 392M | 10.3B | 29.3 | 63.7 | 38.4 | 22.1 | 50.9 | **40.9** | 28.9 | 1.034 |
| Cerebras-GPT-590M | 590M | 11.8B | 32.3 | 63.2 | 41.1 | 23.5 | 49.9 | 42.0 | **36.2** | **0.901** |
| GPT-2 | 124M | ~40GB | 31.2 | 62.2 | 39.9 | 22.5 | 52.0 | 41.6 | 30.7 | 0.980 |
| Pythia-410M (`step5000`) | 405M | 10.5B | 29.7 | 60.6 | 39.3 | 22.9 | 49.6 | 40.4 | 30.8 | 0.967 |
| Cerebras-GPT-256M | 256M | 5.1B | 28.6 | 61.5 | 37.5 | 21.8 | 50.7 | 40.0 | 29.2 | 0.973 |
| Pythia-160M | 162M | 300B | 30.3 | 59.8 | 36.6 | 22.2 | 51.0 | 40.0 | 12.0 | 1.104 |
| OPT-350M | 331M | 180B | 36.7 | 64.1 | 40.3 | 23.7 | 52.1 | 43.4 | 46.7 | 0.873 |

---

## 2. Extended Benchmark Table (All Evaluated Models & Baselines)

| Model | Params | Tokens | HellaSwag | PIQA | ARC-E | ARC-C | WinoG | **Avg5** | LAMBADA acc | LAMBADA ppl | WikiText-2 wppl | WikiText-2 BPB | WT-103 BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **myT-LLM-390M-v1** | 392.2M | 10.31B | 32.4 | 63.5 | 41.2 | 25.9 | 53.6 | **43.3** | 30.5 | 80.3 | 53.9 | 1.076 | 1.260 |
| **myT-LLM-390M-v2** | 392.2M | 10.31B | 32.4 | 64.3 | 41.1 | 25.6 | 51.7 | **43.0** | 29.3 | 66.1 | 40.7 | 1.000 | 1.123 |
| **myT-LLM-390M-v3-web** | 392.2M | 10.31B | 29.3 | 63.7 | 38.4 | 22.1 | 50.9 | **40.9** | 28.9 | 65.9 | 46.2 | 1.034 | 1.127 |
| myT-LLM-162M-Stories | 162.0M | – | 26.3 | 55.8 | 33.8 | 22.7 | 48.2 | 37.4 | 14.3 | 723.8 | 269.7 | 1.510 | 1.914 |
| myT-LLM-162M-Wiki | 162.0M | – | 26.0 | 52.3 | 27.9 | 23.5 | 50.5 | 36.0 | 10.9 | 45541.3 | 4302.3 | 2.257 | 2.240 |
| myT-LLM-162M-Books | 162.0M | – | 25.0 | 50.2 | 25.5 | 25.5 | 50.9 | 35.4 | 0.3 | 753333.3 | 11912.1 | 2.532 | 2.491 |
| myT-LLM-35M-Tiny | 35.1M | 6.50B | 25.4 | 52.0 | 28.3 | 23.5 | 51.7 | 36.2 | 0.1 | 151906.9 | 1042.2 | 1.875 | 2.359 |
| myT-LLM-1B (`step275`) | 1.00B | 0.59B | 25.6 | 51.4 | 28.5 | 23.0 | 50.0 | 35.7 | 0.1 | 193810.0 | 971.9 | 1.856 | 2.338 |
| Pythia-1B (`step256`) | 1.01B | 0.54B | 25.4 | 52.2 | 28.5 | 23.6 | 50.4 | 36.0 | 0.0 | 606788.3 | 1765.3 | 2.017 | 2.344 |
| Cerebras-GPT-256M | 256.0M | 5.10B | 28.6 | 61.5 | 37.5 | 21.8 | 50.7 | 40.0 | 29.2 | 56.7 | 36.8 | 0.973 | 1.079 |
| Pythia-160M | 162.3M | 300B | 30.3 | 59.8 | 36.6 | 22.2 | 51.0 | 40.0 | 12.0 | 105.7 | 59.8 | 1.104 | 1.229 |
| Pythia-410M (`step5000`) | 405.3M | 10.49B | 29.7 | 60.6 | 39.3 | 22.9 | 49.6 | 40.4 | 30.8 | 47.4 | 36.1 | 0.967 | 1.080 |
| GPT-2 | 124.4M | ~40GB | 31.2 | 62.2 | 39.9 | 22.5 | 52.0 | 41.6 | 30.7 | 38.5 | 37.8 | 0.980 | 1.076 |
| Cerebras-GPT-590M | 590.3M | 11.80B | 32.3 | 63.2 | 41.1 | 23.5 | 49.9 | 42.0 | 36.2 | 28.5 | 28.2 | 0.901 | 0.995 |
| OPT-350M | 331.2M | 180B | 36.7 | 64.1 | 40.3 | 23.7 | 52.1 | 43.4 | 46.7 | 14.7 | 25.4 | 0.873 | 0.979 |
| GPT-2 Medium | 354.8M | ~40GB | 39.4 | 66.5 | 43.7 | 25.0 | 53.3 | 45.6 | 41.3 | 17.8 | 27.1 | 0.890 | 0.975 |
| Cerebras-GPT-1.3B | 1.32B | 26.30B | 38.5 | 66.7 | 45.8 | 25.3 | 52.0 | 45.7 | 45.8 | 14.2 | 20.8 | 0.818 | 0.899 |
| Pythia-410M | 405.3M | 300B | 40.3 | 66.9 | 45.4 | 23.6 | 52.6 | 45.8 | 47.8 | 12.8 | 20.8 | 0.819 | 0.902 |
| Pythia-1B | 1.01B | 300B | 47.2 | 69.6 | 49.0 | 27.0 | 53.2 | 49.2 | 55.8 | 7.9 | 16.5 | 0.756 | 0.829 |
| SmolLM2-360M | 361.8M | 4,000B | 56.4 | 72.2 | 68.2 | 38.2 | 59.0 | 58.8 | 53.1 | 9.4 | 17.1 | 0.766 | 0.830 |

---

## 3. 390M Training Progression Across Milestones (1K → 9.5K Steps)

| Step | Tokens | v1 HellaSwag (%) | v1 LAMBADA (%) | v1 WT-103 BPB | v2 HellaSwag (%) | v2 LAMBADA (%) | v2 WT-103 BPB | v3-web HellaSwag (%) | v3-web LAMBADA (%) | v3-web WT-103 BPB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1.08B | 26.23 | 9.43 | 1.422 | 25.56 | 4.95 | 1.569 | 25.02 | 0.23 | 1.878 |
| 2,000 | 2.16B | 29.06 | 14.40 | 1.505 | 28.16 | 15.54 | 1.639 | 26.16 | 10.56 | 1.382 |
| 3,000 | 3.24B | 29.35 | 15.84 | 1.504 | 29.32 | 22.49 | 1.246 | 26.89 | 18.36 | 1.265 |
| 5,000 | 5.41B | 32.15 | 17.31 | 1.496 | 31.79 | 25.42 | 1.185 | 28.49 | 27.65 | 1.172 |
| 8,000 | 8.65B | 32.75 | 30.14 | 1.237 | 32.15 | 32.87 | 1.161 | 29.16 | 28.39 | 1.128 |
| 9,539 | 10.31B | 32.40 | 30.51 | 1.260 | 32.35 | 29.34 | 1.123 | 29.31 | 28.86 | 1.127 |

---

## 4. Architecture Ablation Summary (55 Controlled Runs)

| Study | Configuration | Validation Loss | Wall-Clock Time |
| --- | --- | ---: | ---: |
| Norm Placement (`08_02`) | LayerNorm + LayerNorm | 3.130 | – |
| Norm Placement (`08_02`) | LayerNorm + RMSNorm | 3.110 | – |
| Norm Placement (`08_02`) | RMSNorm + LayerNorm | 2.985 | – |
| Norm Placement (`08_02`) | **RMSNorm + RMSNorm (chosen)** | **2.945** | – |
| Activation (`08_03`) | Softplus / GELU / SiLU | 3.099 / 3.053 / 2.986 | – |
| Activation (`08_03`) | **SwiGLU (chosen)** / ReLU / GLU | **2.975** / 2.958 / 2.956 | – |
| Attention Kernel (`08_04`) | Manual Attention | 2.966 | 45.5 min |
| Attention Kernel (`08_04`) | SDPA FlashAttention | 2.566 | 47.7 min |
| Attention Kernel (`08_04`) | **SDPA FlashAttention + `torch.compile` (chosen)** | **2.500** | **29.4 min (-35%)** |
