<h1 align="center">🐦‍🔥 myT-LLM</h1>

<p align="center">
  <strong>From-Scratch Decoder-Only Foundation Language Models (35M – 1B Parameters)</strong><br/>
  <em>myT-LLM (pronounced "mighty-LLM")</em>
</p>

<p align="center">
  <b>Author:</b> <a href="https://mahanthyalla.in">Mahanth Yalla</a> &nbsp;|&nbsp; M.Tech Artificial Intelligence, Indian Institute of Science (IISc), Bengaluru
</p>

<p align="center">
  <a href="./paper/myT_LLM_Technical_Report.pdf"><img src="https://img.shields.io/badge/Technical_Report-PDF-b31b1b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Technical Report" /></a>
  <a href="https://mahanth-maha.github.io/myt-LLM/"><img src="https://img.shields.io/badge/Project_Page-Live-2563eb?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" /></a>
  <a href="https://huggingface.co/collections/myalla/myt-llm-6b1cd9826175265f252ca3e7"><img src="https://img.shields.io/badge/Hugging_Face-Collection-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Collection" /></a>
  <a href="./benchmarks/results/BENCHMARKS.md"><img src="https://img.shields.io/badge/Benchmarks-Full_Report-16a34a?style=for-the-badge" alt="Benchmarks" /></a>
  <img src="https://img.shields.io/badge/PyTorch-BF16_%7C_FlashAttn-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
</p>

<p align="center">
  <img src="./assets/images/myt_llm_banner.jpg" alt="myT-LLM Banner" width="100%" />
</p>

---

## Introduction

**myT-LLM** is an open-source family of decoder-only foundation language models built, ablated, pre-trained, and benchmarked completely from scratch in PyTorch. Continuing from [miniGPT](https://github.com/Mahanth-Maha/mahaMiniGPT), **myT-LLM** implements a modern LLaMA/Qwen-inspired Transformer architecture — **Grouped-Query Attention (GQA)**, **Rotary Positional Embeddings (RoPE)**, **Pre-RMSNorm**, **SwiGLU**, **SDPA FlashAttention**, and `torch.compile` — trained over **~450 AMD MI300X GPU-hours** across 55 architectural ablations and 35+ pre-training runs from **35M to 1.0B parameters**.

Evaluated on `lm-evaluation-harness` (zero-shot, identical harness and bf16 precision across all models), our flagship **392M-parameter models trained on 10.3B tokens** outperform **Cerebras-GPT-590M** (590M params, 11.8B tokens), token-matched **Pythia-410M @ 10.5B tokens**, **Cerebras-GPT-256M**, **GPT-2 (124M)**, and **Pythia-160M (300B tokens)** across zero-shot reasoning benchmarks, while matching **OPT-350M (180B tokens)** using **17× fewer training tokens**.

### Highlights

- **Strong Zero-Shot Efficiency**: `myT-LLM-390M-v1` achieves **43.3% 5-task average** (beating `Cerebras-GPT-590M` at **42.0%** on **5/5 tasks** and token-matched `Pythia-410M @ 10.5B` at **40.4%** by **+2.9%**), while `myT-LLM-390M-v2` achieves **43.0% Avg5**, **64.3% PIQA**, and **1.000 BPB** on WikiText-2.
- **55 Controlled Architecture Ablations**: Empirically verified Pre-RMSNorm (`3.130 → 2.945` val loss), SwiGLU (`2.975` vs GELU `3.053`), and SDPA FlashAttention + `torch.compile` (**35% faster** training: `45.5 min → 29.4 min`).
- **High-Throughput Single-GPU Stack**: Sustained **83K tokens/s** on 392M and **474K tokens/s** on 35M on a single AMD MI300X in bf16 with EMA weights (0.995), gradient accumulation, cosine LR scheduling, and async checkpointing.
- **Full Open Release**: Weights, training stack, clean evaluation scripts, milestone checkpoints, and the [Technical Report (PDF)](./paper/myT_LLM_Technical_Report.pdf).

---

## Model Release

| Model | Params | Architecture | Context | Tokens | Peak Throughput (MI300X) | Hugging Face |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **myT-LLM-390M-v2** *(Flagship)* | 392.2M | 24L, d=1024, 16H (4KV) | 2048 | 10.3B | 83K tok/s | [`myalla/myT-LLM-390M-v2`](https://huggingface.co/myalla/myT-LLM-390M-v2) |
| **myT-LLM-390M-v1** | 392.2M | 24L, d=1024, 16H (4KV) | 2048 | 10.3B | 83K tok/s | [`myalla/myT-LLM-390M-v1`](https://huggingface.co/myalla/myT-LLM-390M-v1) |
| **myT-LLM-390M-v3-web** | 392.2M | 24L, d=1024, 16H (4KV) | 2048 | 10.3B | 83K tok/s | [`myalla/myT-LLM-390M-v3-web`](https://huggingface.co/myalla/myT-LLM-390M-v3-web) |
| **myT-LLM-162M-Stories** | 162.0M | 12L, d=768, 12H (6KV) | 1024 | 4.2B | 214K tok/s | [`myalla/myT-LLM-162M-Stories`](https://huggingface.co/myalla/myT-LLM-162M-Stories) |
| **myT-LLM-162M-Wiki** | 162.0M | 12L, d=768, 12H (6KV) | 1024 | 6.2B | 214K tok/s | [`myalla/myT-LLM-162M-Wiki`](https://huggingface.co/myalla/myT-LLM-162M-Wiki) |
| **myT-LLM-162M-Books** | 162.0M | 12L, d=768, 12H (6KV) | 1024 | 3.5B | 214K tok/s | [`myalla/myT-LLM-162M-Books`](https://huggingface.co/myalla/myT-LLM-162M-Books) |
| **myT-LLM-35M-Tiny** | 35.1M | 12L, d=256, 8H (4KV) | 512 | 6.5B | 474K tok/s | [`myalla/myT-LLM-35M-Tiny`](https://huggingface.co/myalla/myT-LLM-35M-Tiny) |
| **myT-LLM-1B-Step275** *(Early Ckpt)* | 1.00B | 32L, d=1536, GQA | 1536 | 0.59B | 14.2K tok/s | [`myalla/myT-LLM-1B-Step275`](https://huggingface.co/myalla/myT-LLM-1B-Step275) |

---

## Benchmark Results

All models and baselines below were evaluated locally on the **same GPU (RTX 4060, bf16)** using the **exact same `lm-evaluation-harness` (v0.4.13)** evaluation script (`benchmarks/eval_lmeval.py`). Zero-shot accuracy (`acc_norm` for HellaSwag, PIQA, ARC-Easy, ARC-Challenge; `acc` for WinoGrande and LAMBADA-OpenAI).

<p align="center">
  <img src="./assets/images/benchmark_scorecard.png" alt="myT-LLM-390M Performance Scorecard" width="100%" />
</p>

| Model | Params | Tokens | HellaSwag | PIQA | ARC-E | ARC-C | WinoGrande | **Avg (5-Task)** | LAMBADA acc | WikiText-2 BPB ↓ |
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

> Full extended comparison (including GPT-2 Medium, Cerebras-GPT-1.3B, Pythia-410M/1B 300B, SmolLM2-360M, 2M-token held-out BPB, and milestone tables) is available in [`benchmarks/results/BENCHMARKS.md`](./benchmarks/results/BENCHMARKS.md) and the [Technical Report (PDF)](./paper/myT_LLM_Technical_Report.pdf).

<p align="center">
  <img src="./assets/images/benchmark_comparison.png" alt="myT-LLM-390M vs Peer Baselines" width="96%" />
</p>

### Scaling Across Training Milestones & Architecture Ablations

<p align="center">
  <img src="./assets/images/milestone_scaling.png" alt="390M Milestone Scaling" width="96%" />
</p>

<p align="center">
  <img src="./assets/images/ablations.png" alt="Architecture Ablation Studies" width="96%" />
</p>

---

## Quickstart

### 1. Generate Text

```bash
python benchmarks/generate.py \
  --checkpoint /path/to/myT-LLM-390M-v2 \
  --prompt "In machine learning, a neural network is" \
  --max-tokens 100 \
  --temperature 0.72 --top-p 0.92 --top-k 50 --repetition-penalty 1.18
```

### 2. Run Standard Zero-Shot Benchmarks

```bash
python benchmarks/eval_lmeval.py \
  --checkpoint /path/to/myT-LLM-390M-v2 \
  --tasks hellaswag piqa arc_easy arc_challenge winogrande lambada_openai wikitext
```

### 3. Evaluate Non-Overlapping Perplexity & Bits-Per-Byte

```bash
python benchmarks/eval_perplexity.py \
  --checkpoint /path/to/myT-LLM-390M-v2
```

### Example Outputs (`myT-LLM-390M`)

> **Prompt:** `In machine learning, a neural network is`  
> **myT-LLM-390M-v2:** *"...responsible for processing input from various sources such as visualizations, audio, and video. At its core, a neural network comprises three main components: an input layer, which contains the decision variable (often denoted by 'u'), and a corresponding output layer that receives inputs from other layers within the system."*

> **Prompt:** `The capital of France is`  
> **myT-LLM-390M-v3-web:** *"...the city of Paris, which has a population of 1.5 million people. In addition to its historical and cultural significance, it also offers an excellent opportunity for tourists who want to explore the region's rich history."*

More generations are in [`benchmarks/results/samples.txt`](./benchmarks/results/samples.txt).

---

## Architecture Highlights

| Component | Choice / Implementation | Reference |
| --- | --- | --- |
| **Model Type** | Decoder-only Transformer | Qwen / LLaMA lineage |
| **Normalization** | Pre-RMSNorm (`eps=1e-5`) | Zhang & Sennrich, 2019 |
| **Positional Encoding** | Rotary Positional Embeddings (RoPE, θ=10,000) | Su et al., 2021 |
| **Attention** | Grouped-Query Attention (GQA) + SDPA FlashAttention | Ainslie et al., 2023; Dao et al., 2022 |
| **Activation** | Fused SwiGLU (`silu(a) * b`) | Shazeer, 2020 |
| **Tokenizer** | `cl100k_maha` (cl100k_base BPE + custom special tokens, 100,352 vocab) | OpenAI tiktoken |
| **Optimizer & Schedule** | Fused AdamW (β₁=0.9, β₂=0.95, wd=0.1) + Cosine Decay & Warmup + EMA (0.995) | Hoffmann et al., 2022 |
| **Precision & Compilation** | BF16 + `torch.compile` (ROCm / CUDA) | PyTorch 2.x |

---

## Repository Structure

```text
myT-LLM/
├── assets/images/            # Banner, benchmark comparison, scaling & ablation plots
├── benchmarks/               # Clean evaluation & inference scripts + verified results
│   ├── eval_lmeval.py        # lm-evaluation-harness zero-shot evaluator
│   ├── eval_perplexity.py    # Non-overlapping sliding-window perplexity & BPB
│   ├── generate.py           # CLI text generation with KV-cache & sampling controls
│   └── results/              # BENCHMARKS.md, summary.json, samples.txt
├── paper/                    # LaTeX source & compiled Technical Report PDF
│   ├── myT_LLM_Technical_Report.tex
│   └── myT_LLM_Technical_Report.pdf
├── prod/                     # Production training & model stack (architecture, tokenizer, trainer, configs)
├── dev/                      # Progressive engineering stages (tokenization → scaling sweeps)
├── stage/                    # Archived training suites
└── Research/                 # Papers, notes, experimental insights
```

---

## Roadmap & Future Work

- **Instruction Post-Training (`myT-LLM-390M-Instruct`)**: Supervised Fine-Tuning (SFT) and DPO/ORPO preference alignment on curated chat/instruction datasets for clean conversational stopping and instruction following.
- **Full 1B Scaling**: Scaling `myT-LLM-1B` with optimized head geometry (`head_dim=64–128`) to a full 20B+ Chinchilla-optimal token budget.
- **Long-Context Extension**: NTK-aware RoPE scaling (already implemented in `prod/architecture.py`) for 4K–8K context windows.

---

## Citation

If you find **myT-LLM** or its technical report useful in your work, please cite:

```bibtex
@techreport{myalla2025mytllm,
  title   = {myT-LLM: Designing, Ablating, and Pre-Training Decoder-Only Foundation Language Models from Scratch},
  author  = {Mahanth Yalla},
  institution = {Indian Institute of Science (IISc), Bengaluru},
  year    = {2025},
  url     = {https://github.com/Mahanth-Maha/myt-LLM}
}
```

---

> *“Don't just use Transformers — understand them.”* — **myT-LLM Project**
