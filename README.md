# Adaptive Stride Tokenizer (StrideTok)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](assets/AdaptiveStrideTokenizer.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24947632.svg)](https://doi.org/10.5281/zenodo.24947632)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB.svg)](pyproject.toml)

Official PyTorch and Triton implementation for **[Adaptive Stride Tokenizer: Learning Discrete Variable-Length Sequence Compression Jointly with Downstream Tasks](assets/AdaptiveStrideTokenizer.pdf)**.

**StrideTok** is a compact, end-to-end neural interface that learns discrete, variable-length sequence compression directly from downstream task gradients without static offline vocabularies, auxiliary boundary networks, or boundary labels.

---

## Architecture

<p align="center">
  <img src="assets/tokenizer_arch.jpg" width="430" alt="Adaptive Stride Tokenizer Architecture">
</p>

At each input position, StrideTok constructs causal multi-scale representations for candidate chunks of lengths $1$ to $L$ at selector width $d_{\mathrm{sel}}$ and selects a discrete chunk length via straight-through Gumbel-Softmax routing. A batch-parallel Triton pointer-chasing pruner converts local stride choices into contiguous, non-overlapping chunks within a static token budget $K$, which a decoupled output embedding head maps to width $d_{\mathrm{out}}$. During training, **Pass 1** discovers the discrete stride trajectory without tracking gradients, and **Pass 2** replays coordinate-indexed draws from a stateless spatial PCG to differentiate only the $B \times K$ selected chunks.

---

## Empirical Highlights

### Emergent Segmentation Across English Text and Genomic DNA

Paired with an attention-free token-wise MLP classifier that prevents cross-token detokenization, neural selectors with fewer than 90,000 parameters outperform fixed and random routing baselines across all 24 real-world configurations on **AG News** (6.5× to 12.1× compression) and **Genomic Benchmarks** (5.2× to 11.8× compression).

<p align="center">
  <img src="results/figures/agnews_all_selectors_4x.png" width="100%" alt="AG News Tokenization Trajectories">
</p>

On held-out English news text ($L = 8, K = 96$), strictly local 8-character MLP and Conv selectors align roughly two-thirds of cuts directly with spaces or punctuation, compressing the 303-character article into 47 and 48 active chunks (6.45× and 6.31×) without boundary supervision.

<p align="center">
  <img src="results/figures/genomics_neural_selectors.png" width="100%" alt="Genomic DNA Tokenization Trajectories">
</p>

On unspaced DNA strands ($L = 8, K = 64$), the same module adapts stride dispersion to sequence structure, favoring sustained 5–8 bp spans on *Human Non-TATA Promoters* (251 bp) and wider stride variance mixing length-8 jumps with 1–4 bp steps on *Coding vs. Intergenomic* sequences (200 bp).

### Two-Pass Memory and Compute Scaling

<p align="center">
  <img src="assets/stridetok_relative_scaling.png" width="100%" alt="Two-Pass vs Single-Pass Scaling">
</p>

Decoupling Pass-1 trajectory discovery over $B \times S$ from Pass-2 differentiation over $B \times K$ bounds retained activation memory by $K$ rather than raw sequence length $S$. At $S = 32{,}768$ under 8× compression ($L = 16, K = 4{,}096$), two-pass sparse recomputation cuts retained tokenizer activation memory by **80.7%** and reduces total tokenizer training compute by **50.6%** (MLP) and **52.7%** (Conv) relative to single-pass execution.

---

## Installation

`stridetok` requires **Linux**, **Python ≥ 3.13**, an **NVIDIA GPU**, a CUDA-enabled build of **PyTorch (≥ 2.14.0)**, and **Triton (≥ 3.8.0)**.

**Install the core tokenizer package via `pip`:**
```bash
pip install "git+https://github.com/GurdeepSBhambra/adaptive-stride-tokenizer.git"
```

**Install with the `[experiments]` suite** (adds PyTorch Lightning, HuggingFace Datasets, Matplotlib, and tqdm to run all paper benchmarks and figure generators):
```bash
git clone https://github.com/GurdeepSBhambra/adaptive-stride-tokenizer.git
cd adaptive-stride-tokenizer
pip install -e ".[experiments]"
```

To replicate the exact pinned package versions from the paper (`torch==2.15.0`, `triton==3.9.0`, CUDA `13.2`), install from `requirements-lock.txt` before installing the package:
```bash
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

---

## Quickstart

```python
import torch
from stridetok import (
    AdaptiveStrideTokenizer,
    AdaptiveStrideTokenizerLoss,
    StatelessSpatialRandomNumberGenerator,
)

device = torch.device("cuda")
rng = StatelessSpatialRandomNumberGenerator(local_seed=42)

tokenizer = AdaptiveStrideTokenizer(
    vocab_size=102,
    chunk_length=16,
    padding_idx=0,
    pruner_steps=64,
    selector_d_model=128,
    out_d_model=256,
    selector_type="neural:CONV",  # "neural:MLP", "neural:CONV", "fixed:N", "random"
    rng=rng,
    device=device,
)
loss_fn = AdaptiveStrideTokenizerLoss(
    coverage_alpha=0.5,
    entropy_alpha=0.1,
    target_entropy=1.99,
)

token_ids = torch.randint(1, 102, (8, 512), dtype=torch.int32, device=device)
global_seed = torch.tensor([0], dtype=torch.int32, device=device)
temperature = torch.tensor(0.25, dtype=torch.float32, device=device)

indices, embeddings, valid_mask, selection_weights, divergence = tokenizer(
    token_ids=token_ids,
    global_seed=global_seed,
    gumbel_temperature=temperature,
)
target_lengths = (token_ids != 0).sum(dim=-1, dtype=torch.float32)
(cov_loss, ent_loss), shortfall, stride_mean, stride_std, _ = loss_fn(
    tokenizer_mask=selection_weights,
    target_lengths=target_lengths,
)
```

---

## Reproducing Paper Results

The `stridetok.experiments` subpackage contains the full training, evaluation, qualitative visualization, and memory/FLOP profiling suites. Pre-trained checkpoints (`saved_models/`) and logged metrics (`results/`) from the paper are included in the repository.

Run the complete benchmark pipeline via the CLI entry point (or `python -m stridetok.experiments`):
```bash
# Run classification suites, qualitative trajectory figures, and resource scaling benchmarks
stridetok-experiments --all --models-dir saved_models --output-dir results

# Or run individual stages independently:
stridetok-experiments --classification --models-dir saved_models --output-dir results
stridetok-experiments --figures --models-dir saved_models --output-dir results
stridetok-experiments --resources --output-dir results
```

---

## Disclaimer

This repository is released strictly as an open-source research artifact accompanying the paper. The codebase may be updated, refactored, or modified at any time without backward-compatibility guarantees. It is provided "as is" without active maintenance commitments; the author is unable to provide ongoing technical support, environment troubleshooting, issue triage, or pull-request reviews.

---

## Citation

```bibtex
@misc{bhambra2026stridetok,
  author    = {Bhambra, Gurdeep Singh},
  title     = {Adaptive Stride Tokenizer: Learning Discrete Variable-Length Sequence Compression Jointly with Downstream Tasks},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24947632},
  url       = {https://doi.org/10.5281/zenodo.24947632}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
