# Speaker Recognition with Custom Conformer on VoxCeleb1

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Conformer%20%26%20Transformer-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Audio ML](https://img.shields.io/badge/Task-600--Class%20Speaker%20ID-0EA5E9)](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html)

A PyTorch speech-processing project for **600-speaker identification** from 40-dimensional log-mel spectrogram features extracted from **VoxCeleb1**. The repository progresses from a lightweight **Transformer Encoder baseline** to a **6-layer Conformer architecture implemented from scratch** featuring relative positional bias, depthwise-separable convolutions, attentive statistics pooling, and label smoothing.

---

## Architecture Progression

| Component | `01_transformer_baseline.ipynb` | `02_conformer_speaker_classifier.ipynb` |
|---|---|---|
| **Input Features** | 40-dim mel-spectrogram (`Dataset/*.pt`) | 40-dim mel-spectrogram (`Dataset/*.pt`) |
| **Encoder Architecture** | `nn.TransformerEncoder` | **Custom Conformer** (Macaron FFN + MHSA + Conv + FFN) |
| **Positional Encoding** | Standard (none explicit) | Learned **`RelativePositionBias`** (`max_rel_dist=512`) |
| **Local Context Module** | None | Depthwise-separable `Conv1d` (`kernel_size=31`, GLU, Swish) |
| **Model Width / Depth / Heads** | `d_model=80`, `nhead=2`, `dim_ff=128` | `d_model=256`, `nhead=8`, **`num_layers=6`**, `ff_mult=4` |
| **Pooling** | Mean pooling | **`AttentivePooling`** |
| **Loss Function** | Cross-Entropy | **`LabelSmoothingLoss`** |
| **Regularization** | `dropout=0.1` | `dropout=0.15` + AdamW weight decay |
| **Optimizer & Schedule** | AdamW (`lr=1e-3`), cosine warmup (4,000 steps) | AdamW (`lr=2e-4`), cosine warmup (8,000 steps) |
| **Recorded Validation Result** | **31.86%** acc at step 4,000 | Full HPC training run (see notebook) |

### Custom Conformer Modules Implemented in PyTorch
In [02_conformer_speaker_classifier.ipynb](02_conformer_speaker_classifier.ipynb), every core block is written cleanly from first principles:
- `Swish` activation
- `FeedForwardModule` (Macaron half-step residual feed-forward network)
- `RelativePositionBias` & `MultiHeadSelfAttention`
- `ConvolutionModule` (LayerNorm → Pointwise GLU Conv → Depthwise Conv1d k=31 → BatchNorm → Swish → Pointwise Conv)
- `ConformerBlock` & `ConformerEncoder` (6 stacked blocks + final LayerNorm)
- `AttentivePooling` (weighted temporal aggregation over utterance frames)
- `LabelSmoothingLoss`

---

## Repository Structure

```text
speaker-recognition-conformer-voxceleb/
├── 01_transformer_baseline.ipynb          # Transformer Encoder baseline (31.86% val acc @ 4k steps)
├── 02_conformer_speaker_classifier.ipynb  # From-scratch 6-layer Conformer + AttentivePooling
├── 03_conformer_smoke_test.ipynb          # Fast 20-step sanity-check harness (myDataset_Sample)
└── docs/
    └── HW04.pdf                           # Task specification
```

---

## Dataset Setup

The VoxCeleb1 preprocessed dataset (61,642 `.pt` mel-spectrogram tensors, ~6.6 GB) is excluded from version control. Place the extracted dataset under `./Dataset/` before running the notebooks:

```text
Dataset/
├── mapping.json
├── metadata.json
├── testdata.json
└── uttr-*.pt
```

> **Dataset Attribution:** VoxCeleb1 is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).

---

## Quick Start

```bash
git clone https://github.com/Lewis-Cheng/speaker-recognition-conformer-voxceleb.git
cd speaker-recognition-conformer-voxceleb

pip install torch numpy tqdm jupyter
```

1. **Sanity check (CPU/GPU, ~seconds):** Run `03_conformer_smoke_test.ipynb` (`d_model=128`, 2 layers, 20 steps) to verify data loading and tensor shapes.
2. **Baseline:** Run `01_transformer_baseline.ipynb`.
3. **Full Conformer:** Run `02_conformer_speaker_classifier.ipynb` on a CUDA-enabled GPU.

---

## Author
Authored by [Lewis Cheng](https://github.com/Lewis-Cheng).
