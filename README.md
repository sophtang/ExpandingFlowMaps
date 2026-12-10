<h1 align="center">Expanding Flow Maps</h1>

<p align="center"><strong>NeurIPS 2026</strong></p>

<p align="center">
  <a href="https://sophtang.github.io/">Sophia Tang</a><sup>1</sup>,
  <a href="https://www.chatterjeelab.com/">Pranam Chatterjee</a><sup>1,2</sup><br>
  <sup>1</sup> Department of Computer and Information Science, University of Pennsylvania<br>
  <sup>2</sup> Department of Bioengineering, University of Pennsylvania
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.21585"><img alt="arXiv 2607.21585" src="https://img.shields.io/badge/arXiv-2607.21585-b31b1b?logo=arxiv"></a>
  <a href="https://www.alphaxiv.org/abs/2607.21585"><img alt="alphaXiv" src="https://img.shields.io/badge/alphaXiv-Paper-5b55cc"></a>
  <a href="https://sophtang.github.io/expanding-flow-maps/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-555?logo=github"></a>
  <a href="https://huggingface.co/sophtang/ExpandingFlowMaps"><img alt="Hugging Face Checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffcc4d"></a>
</p>

<p align="center">
  <a href="https://sophtang.github.io/expanding-flow-maps/">
    <img src="assets/efm-large.gif" alt="An expanding flow map grows and denoises a sequence">
  </a>
</p>

[Setup](#setup) · [Training](#training) · [Inference](#inference) · [Language](#variable-length-language-modeling) · [Molecular graphs](#molecular-graph-generation) · [Molecular conformers](#molecular-conformer-generation) · [Checkpoints](#pretrained-checkpoints) · [Citation](#citation)

## TL;DR

EFlow learns where to insert new tokens and how to denoise the growing sequence. EFM distills transport along that expanding trajectory into a few sampling steps. The paper evaluates variable-length text, molecular graphs, and 3D conformers. This repository includes the language and QM9 molecular graph code.

## Setup

| Experiment | Code and setup |
| --- | --- |
| Variable-length language modeling | [Language setup](#language-setup) |
| QM9 molecular graph generation | [Graph setup and replay](graphs/README.md) |
| GEOM conformer generation | [Paper and experiment details](https://arxiv.org/abs/2607.21585) |

### Language setup

Run the commands from the repository root. The archived language recipes use Python 3.11, PyTorch 2.6 with CUDA 12.4, BF16 mixed precision, and one NVIDIA A100 80 GB per run. Installing FlashAttention from source requires a CUDA 12.4 toolkit with `nvcc` on your path and a compatible C++ compiler.

```bash
conda create -n expanding-flow-maps python=3.11 -y
conda activate expanding-flow-maps
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python -m pip install packaging psutil ninja wheel
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Results

### Variable-length language modeling

EFlow and EFM generate variable-length text on the One Billion Word Benchmark (LM1B) and OpenWebText. They start with an empty sequence and learn how many tokens to insert in each gap while denoising the growing sequence. EFM models a distribution over output lengths while maintaining competitive few-step generation quality. FLM and FMLM generate on fixed-width canvases.

We report GPT-2 Large generative perplexity and within-block token entropy, averaged over seeds 2 and 3. For each setting we evaluate, we score 200 packed blocks per seed on LM1B (128 BERT tokens per block) and 64 packed blocks per seed on OpenWebText (1,024 GPT-2 tokens per block). Our LM1B evaluations keep generated `[CLS]` tokens during packing and include them in both metrics. An NFE is one network forward pass, including passes used for growth. [Evaluation commands](#reproducing-the-tables)

#### Multi-step EFlow and FLM at matched NFEs

| NFEs | LM1B EFlow PPL | LM1B EFlow entropy | LM1B FLM PPL | LM1B FLM entropy | OWT EFlow PPL | OWT EFlow entropy | OWT FLM PPL | OWT FLM entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 91.37 | 4.277 | **84.52** | 4.288 | 83.48 | 5.413 | **61.93** | 5.332 |
| 512 | 91.09 | 4.280 | **87.96** | 4.298 | 86.01 | 5.427 | **69.83** | 5.402 |
| 256 | **85.38** | 4.270 | 92.72 | 4.311 | 86.33 | 5.435 | **84.48** | 5.489 |
| 128 | **81.40** | 4.260 | 99.29 | 4.330 | **91.07** | 5.470 | 106.30 | 5.596 |
| 64 | **60.69** | 4.193 | 111.30 | 4.356 | **113.13** | 5.555 | 156.59 | 5.716 |

At 1,024 NFEs on OpenWebText, EFlow averages 981.9 tokens before packing.

#### Few-step language generation

| Dataset | Steps | EFM PPL | EFM entropy | FMLM PPL (reported) | FMLM entropy (reported) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LM1B | 1 | 120.84 | 4.161 | **119.34** | 4.16 |
| LM1B | 2 | **101.41** | 4.226 | 110.19 | 4.21 |
| LM1B | 4 | **69.08** | 4.205 | 98.76 | 4.21 |
| OpenWebText | 1 | 170.15 | 5.147 | **168.30** | 5.17 |
| OpenWebText | 2 | **117.40** | 5.233 | 133.29 | 5.25 |
| OpenWebText | 4 | 113.62 | 5.361 | **111.31** | 5.26 |

FMLM scores follow the authors’ original protocol. We score EFM on packed text. Bold marks the lower listed perplexity in each comparison. [FMLM results](https://arxiv.org/html/2602.16813#S5.SS2)

The project page shows full packed blocks selected for readability from both datasets. [Packed generations](https://sophtang.github.io/expanding-flow-maps/#language-results)

#### Shared length propensity ablation for EFM

We evaluate the released LM1B and OpenWebText EFM checkpoints with one Beta-distributed propensity per document, shared across growth intervals. The sampler uses it to draw the total insertion count and allocates insertions to gaps using their learned relative means. We fit the Beta parameters to the first two moments of training lengths. Length Wasserstein-1 (W1) measures the distance in tokens between native lengths before packing and the lengths of 4,096 held-out examples per corpus. Values are averages over seeds 2 and 3. [Held-out length histograms](configs/heldout_length_histograms.json)

| Dataset | Steps | Gen-PPL off → on | Entropy off → on | Native length mean ± SD off → on | Length W1 off → on |
| --- | ---: | ---: | ---: | ---: | ---: |
| LM1B | 1 | 120.84 → 130.30 | 4.161 → 4.167 | 29.2 ± 4.7 → 31.3 ± 14.7 | 7.37 → 1.98 |
| LM1B | 2 | 101.41 → 104.37 | 4.226 → 4.223 | 29.7 ± 4.7 → 30.1 ± 14.8 | 7.36 → 1.49 |
| LM1B | 4 | 69.08 → 105.72 | 4.205 → 4.254 | 22.3 ± 4.5 → 30.4 ± 15.0 | 9.19 → 1.64 |
| OpenWebText | 1 | 170.15 → 168.88 | 5.147 → 5.143 | 620.8 ± 41.6 → 639.3 ± 181.3 | 139.38 → 21.94 |
| OpenWebText | 2 | 117.40 → 115.52 | 5.233 → 5.225 | 621.5 ± 29.5 → 623.9 ± 191.5 | 142.10 → 25.31 |
| OpenWebText | 4 | 113.62 → 102.02 | 5.361 → 5.315 | 684.3 ± 22.9 → 652.3 ± 189.0 | 146.65 → 32.59 |

Shared propensity reduces length W1 at every budget. Generative perplexity increases on LM1B and decreases on OpenWebText.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay lm1b --method efm --length-propensity
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay owt --method efm --length-propensity
python -m scripts.compare_length_propensity outputs/replay
```

### Molecular graph generation

On QM9, the model grows a graph by inserting atoms and jointly denoises atom and bond types. The 4- and 10-NFE settings use a distilled growth prefix followed by EFlow denoising. Our results use 10,000 attempts per seed on the CFM validation split. DeFoG uses its original test split, and CFM uses its published validation results. FCD is Fréchet ChemNet Distance. [QM9 setup and replay](graphs/README.md)

| Model | NFEs | Valid (%) ↑ | Unique (%) ↑ | FCD ↓ | Baseline | Baseline FCD ↓ |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| EFM | 1 | 72.8 | 98.1 | 1.334 | CFM | 2.14 |
| EFM | 2 | 83.0 | 98.0 | 0.857 | CFM | 0.49 |
| EFlow with distilled growth | 4 | 89.5 | 97.8 | 0.495 | DeFoG | 3.008 |
| EFlow with distilled growth | 10 | 90.4 | 97.9 | 0.455 | DeFoG | 1.630 |
| EFlow | 50 | 97.3 | 97.1 | 0.329 | DeFoG | 0.260 |
| EFlow | 100 | 97.6 | 97.0 | 0.365 | DeFoG | 0.134 |

### Molecular conformer generation

EFlow denoises the heavy-atom scaffold before inserting and resolving hydrogen atoms. The table reports paper means for coverage (COV) and average minimum RMSD (AMR), in recall (R) and precision (P). The coverage thresholds are 0.5 Å on GEOM-QM9 and 1.25 Å on GEOM-Drugs. +R adds 10 coordinate-refinement steps. The paper and project page provide the conformer protocol and additional results. [Paper](https://arxiv.org/abs/2607.21585) · [Project page](https://sophtang.github.io/expanding-flow-maps/)

| Dataset | Model | Steps | COV-R (%) ↑ | AMR-R (Å) ↓ | COV-P (%) ↑ | AMR-P (Å) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GEOM-QM9 | MSGEN | 1,000 | 88.36 | 0.2606 | 49.54 | 0.4934 |
| GEOM-QM9 | EFlow | 20 | 88.51 | 0.3849 | 53.07 | 0.5185 |
| GEOM-QM9 | EFlow+R | 30 | 88.87 | 0.3212 | 54.86 | 0.4876 |
| GEOM-QM9 | EFM | 4 | 83.62 | 0.4165 | 48.76 | 0.5412 |
| GEOM-QM9 | EFM+R | 14 | 87.79 | 0.3271 | 55.56 | 0.4889 |
| GEOM-Drugs | MSGEN | 1,000 | 85.06 | 0.9538 | 49.28 | 1.3140 |
| GEOM-Drugs | EFlow | 20 | 81.78 | 0.9971 | 55.88 | 1.2672 |
| GEOM-Drugs | EFlow+R | 30 | 85.80 | 0.9069 | 64.05 | 1.1663 |
| GEOM-Drugs | EFM | 4 | 81.26 | 1.0201 | 53.37 | 1.2883 |
| GEOM-Drugs | EFM+R | 14 | 87.97 | 0.9029 | 64.67 | 1.1575 |

## Language Datasets

| Dataset | Training examples | Tokenizer | Capacity |
| --- | --- | --- | ---: |
| LM1B | One sentence per example, using the official train and test splits | BERT uncased | 128 |
| OpenWebText | One document chunk per example, with 0.1% of documents held out before chunking | GPT-2 | 1,024 |

The LM1B builder detokenizes the source sentences, adds BERT boundary tokens, and right-pads. The OpenWebText builder recursively splits oversized documents at the paragraph delimiter closest to the midpoint, filters chunks shorter than 50 tokens, and adds GPT-2 EOS. It uses a dedicated pad ID of 50,257. [LM1B dataset](https://huggingface.co/datasets/billion-word-benchmark/lm1b) · [OpenWebText snapshot](https://huggingface.co/datasets/Skylion007/openwebtext/tree/b4325f019c648b1641a1784748667e8b74e5e064)

```bash
python -m scripts.prepare_data lm1b --data-dir data_cache
python -m scripts.prepare_data owt --data-dir data_cache
```

You can point `--data-dir` at an existing cache generated with the same preprocessing. Evaluation generates text from noise and only needs the checkpoints, tokenizers, and GPT-2 Large judge.

## Inference

Each sampling step advances one interval on the sampler’s time grid. Each network function evaluation (NFE) is one backbone forward pass, including any extra pass for growth.

Evaluate one seed of EFM at one, two, and four steps. The reports include GPT-2 Large generative perplexity, within-block token entropy, native lengths, and NFE counts. Add `--blocks 2` for a quick check.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.evaluate student \
  checkpoints/lm1b_efm.ckpt outputs/lm1b-efm.json \
  --seed 2 --steps 1 2 4 --match-training-width --measure-growth
```

For EFlow, the 64-NFE setting uses 43 sampling steps and 21 extra NFEs for growth. The conditional hazard and grid split determine how the NFE budget is spent.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.evaluate teacher \
  checkpoints/lm1b_eflow.ckpt outputs/lm1b-eflow-64.json \
  --seed 2 --steps 43 --conditional-hazard \
  --growth-grid-fraction 0.4883720930232558 --measure-growth
```

### Reproducing the tables

Run both seeds for EFlow and EFM using the four release checkpoints. Use `--method eflow` or `--method efm` to select a model. [Pretrained checkpoints](#pretrained-checkpoints)

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay lm1b
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay owt
python -m scripts.compare_replay outputs/replay --allow-partial
```

To reproduce the FLM columns in the multi-step table, download the upstream Lightning checkpoints and run `python -m scripts.replay lm1b --method flm --checkpoint-dir "$BASELINE_CHECKPOINT_DIR"` with the download directory. Repeat for `owt`. The few-step table uses the authors’ reported FMLM scores.

To evaluate EFM before the 500 additional updates, add `--milestones --training-checkpoint-dir "$TRAINING_CHECKPOINT_DIR"` to each replay command and `--milestones` to the comparison command. The training archive described below supplies the initialization checkpoints.

The default evaluation uses 200 packed 128-token blocks per seed and setting for LM1B and 64 packed 1,024-token blocks for OpenWebText. EFlow and FLM use the same NFE budgets. Native lengths and NFEs per scored block are available in the reports.

### Optional evaluation on 1,024 packed blocks

Lee et al. evaluated 1,024 generated sequences per model. To use the same scoring count with this release’s common packing, pass `--blocks 1024` for both the expanding models and their matched baselines. This scores 1,024 blocks per seed and budget, for 2,048 blocks across seeds 2 and 3. EFlow and EFM generate as many variable-length sequences as needed to fill those blocks. [FLM/FMLM paper, Section 5.1](https://arxiv.org/html/2602.16813#S5.SS1)

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay lm1b --blocks 1024
CUDA_VISIBLE_DEVICES=0 python -m scripts.replay lm1b --blocks 1024 --method flm fmlm \
  --checkpoint-dir "$BASELINE_CHECKPOINT_DIR"
```

Repeat with `owt` for OpenWebText. To evaluate only the few-step comparison, select `--method efm` and `--method fmlm` in the respective commands. These runs write to `outputs/replay-1024/`.

## Training

Set `TRAINING_CHECKPOINT_DIR` to the directory containing the archived starting weights and optimizer states listed below.

| Training archive filename | Purpose |
| --- | --- |
| `<corpus>_eflow_start.ckpt` | Initial base state at update 11,000 |
| `owt_eflow_retry.ckpt` | State at update 11,500 used for the OpenWebText retry |
| `<corpus>_eflow_base.ckpt` | Archived base state at update 12,500 for calibration |
| `<corpus>_efm_start.ckpt` | Full-state EFM resume and zero-additional-update replay |
| `<corpus>_efm_finetune.ckpt` | Initialization file referenced before the archived EFM launch restores training state |

Continue native EFlow to update 12,500, calibrate its insertion head for 75 updates with the denoiser frozen, then use that calibrated checkpoint as the single frozen EFM teacher. The calibration supervises per-gap counts and weights the aggregate remaining-count loss by 2.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.train lm1b base --data-dir data_cache \
  --training-checkpoint-dir "$TRAINING_CHECKPOINT_DIR"
CUDA_VISIBLE_DEVICES=0 python -m scripts.train lm1b eflow --data-dir data_cache \
  --base-checkpoint outputs/extended/lm1b/base/checkpoints/0-12500.ckpt
CUDA_VISIBLE_DEVICES=0 python -m scripts.train lm1b efm --data-dir data_cache \
  --training-checkpoint-dir "$TRAINING_CHECKPOINT_DIR" \
  --teacher-checkpoint outputs/extended/lm1b/eflow/checkpoints/0-75.ckpt
```

Substitute `owt` for `lm1b` in the commands and paths for OpenWebText. LM1B starts the base continuation from the archived update-11,000 checkpoint. The OpenWebText recipe reproduces the recorded retry from update 11,500 with CPU activation offload. To begin OpenWebText from the earlier provided state, pass `--base-start-checkpoint "$TRAINING_CHECKPOINT_DIR/owt_eflow_start.ckpt"` to the base stage.

The EFM recipe resumes all training state from the corpus-specific archive at update 875 for LM1B and 575 for OpenWebText. It resets the learning rate to `6e-7`, uses the calibrated teacher with 24 integration substeps per rollout, and weights the 1-, 2-, and 4-step budgets in a 5:4:1 ratio. The release uses the first +500 checkpoint for each corpus. The final output filenames are `0-1375.ckpt` for LM1B and `0-1075.ckpt` for OpenWebText.

To calibrate directly from the archived 12,500-update base, pass `--training-checkpoint-dir` to the calibration command in place of `--base-checkpoint`. The [training recipes](configs/recipes/) record the exact overrides. Add `--dry-run` to see the resolved command. The base continuation uses seed 11,000. Calibration and EFM use seed 1. Training can vary with hardware and library builds. The replay commands use the exact archived checkpoint bytes.

## Pretrained Checkpoints

Place the four EFlow and EFM Lightning checkpoints in `checkpoints/` for language replay. The EFlow checkpoints also serve as frozen teachers for EFM training. [Hugging Face checkpoints](https://huggingface.co/sophtang/ExpandingFlowMaps)

```bash
hf download sophtang/ExpandingFlowMaps --include "*.ckpt" "SHA256SUMS" --local-dir checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS)
```

| Dataset | Model | Checkpoint |Gen-PPL (entropy) |
| --- | --- | --- | ---: |
| LM1B | EFlow | `lm1b_eflow.ckpt` | 60.69 (4.193) at 64 NFEs |
| LM1B | EFM | `lm1b_efm.ckpt` | 69.08 (4.205) at four steps |
| OpenWebText | EFlow | `owt_eflow.ckpt` | 113.13 (5.555) at 64 NFEs |
| OpenWebText | EFM | `owt_efm.ckpt` | 113.62 (5.361) at four steps |

- FLM and FMLM use the original authors’ checkpoints. [Upstream release](https://github.com/david3684/flm#pretrained-checkpoints)
- QM9 uses separate graph checkpoints. [QM9 checkpoint inventory](graphs/README.md#camera-ready-replay)
- The training archive contains the starting weights and optimizer states. [Training instructions](#training)

## Citation

```bibtex
@article{tang2026expanding,
  title   = {Expanding Flow Maps},
  author  = {Tang, Sophia and Chatterjee, Pranam},
  journal = {Advances in Neural Information Processing Systems (NeurIPS 2026)},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.21585}
}
```

## Acknowledgements

We thank Mark III Systems for database and hardware support. This work was supported by NIH grant R35GM155282.

The language code builds on the FLM/FMLM implementation, and the molecular graph backbone adapts DeFoG. OpenWebText preprocessing follows the paragraph splitting described in FlexMDM. [FLM/FMLM](https://github.com/david3684/flm) · [DeFoG](https://github.com/manuelmlmadeira/DeFoG) · [FlexMDM](https://flexmdm.github.io/) · [Upstream attribution](NOTICE)

## License

The project code is available under the Apache License 2.0. The vendored DeFoG code retains its MIT license. [Apache License 2.0](LICENSE) · [DeFoG license](graphs/defog/LICENSE)
