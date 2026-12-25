# MutStabPred

MutStabPred predicts changes in protein stability caused by single and double amino-acid substitutions from a wild-type sequence. Predictions are reported as ΔΔG in kcal/mol: negative values indicate stabilization and positive values indicate destabilization.

## Overview

![MutStabPred model architecture](figure/fig1.png)

**Figure 1. MutStabPred model architecture.** The model combines ESMFold folding representations with ProteinMPNN structure-conditioned residue representations. Pair-biased attention adds structural context to both branches.

- **Single mutations:** each branch scores candidate amino acids relative to the wild-type residue. The two prediction maps are combined to produce an L × 20 landscape.
- **Double mutations:** residue features at the two sites are combined with wild-type and mutant amino-acid embeddings. A shared site head and an order-averaged pair head predict the joint stability change. Training updates the final ProteinMPNN decoder LoRA and the double mutation head.

## Data and model weights

MutStabPred training/evaluation data and trained Single/Double checkpoints are available on [Zenodo](https://doi.org/10.5281/zenodo.24296834). ESMFold and ProteinMPNN pretrained weights are obtained directly from their official repositories, as described below.

Double prediction requires both the Single backbone checkpoint and the Double checkpoint.

```text
checkpoints/single/best.pt
checkpoints/double/best.pt
weights/esmfold/                         # model snapshot and tokenizer
weights/protein_mpnn/v_48_020.pt
```

### Official pretrained backbones

Obtain the pretrained backbones directly from their official repositories:

| Backbone | Official weights | Destination |
|---|---|---|
| ESMFold | [facebook/esmfold_v1](https://huggingface.co/facebook/esmfold_v1/tree/main) | `weights/esmfold/` |
| ProteinMPNN | [v_48_020.pt](https://github.com/dauparas/ProteinMPNN/blob/main/vanilla_model_weights/v_48_020.pt) | `weights/protein_mpnn/v_48_020.pt` |

Run from the repository root after installing the requirements. Download the ESMFold weights together with the configuration and tokenizer files.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='facebook/esmfold_v1', endpoint='https://huggingface.co', local_dir='weights/esmfold', allow_patterns=['config.json', 'pytorch_model.bin', 'special_tokens_map.json', 'tokenizer_config.json', 'vocab.txt'])"

mkdir -p weights/protein_mpnn
curl --fail --location \
  https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/vanilla_model_weights/v_48_020.pt \
  --output weights/protein_mpnn/v_48_020.pt
```

These commands use the official Hugging Face and GitHub endpoints. Model execution reads the downloaded files locally and does not trigger a download.

## Repository layout

```text
.
├── src/mutstabpred_final/
│   ├── single/              # backbones, attention and single mutation head
│   ├── double/              # double mutation model and prediction head
│   ├── data/                # single.py and double.py
│   ├── evaluation/
│   ├── training/
│   └── tools/
├── scripts/                 # training, evaluation and prediction
├── configs/                 # Single and Double settings
├── dataset/                 # JSONL data and caches
├── checkpoints/
├── weights/
├── outputs/
└── requirements.txt
```

## Installation

Conda environment: Python 3.13, PyTorch 2.11.0+cu128 and Transformers 4.48.1.

```bash
conda create -n mutstabpred python=3.13
conda activate mutstabpred
pip install -r requirements.txt
```

Pretrained models are loaded from local files. Place the ESMFold snapshot and ProteinMPNN weights at the paths above before running prediction.

## Input data

### Single mutations

Prediction takes a JSON object with a wild-type sequence and substitutions. Positions are **zero-based**.

```json
{"protein_id":"example","wt_sequence":"ACDE","mutations":[{"position":0,"wt":"A","mt":"V"}]}
```

Training and evaluation use JSONL records with the same fields and an experimental `target_ddg`. Each labeled record contains one substitution. Records are grouped by wild-type protein without changing their source order.

### Double mutations

Provide the wild-type sequence through `--sequence` and a JSONL file containing one mutation pair per line. Mutation strings use **one-based** positions.

```json
{"mutations":["A1V","C2S"]}
```

The wild-type amino acids must match the sequence. New prediction inputs require two different sites and non-identity substitutions. Training and evaluation read the prepared structure caches; their historical mutation handling is retained.

## Example: 7beta-HSDH

A 264-residue Rt7beta-HSDH wild-type sequence and the original list of 34 selected substitutions are provided in [examples/7beta-HSDH](examples/7beta-HSDH/README.md). The Single request demonstrates S30K. An optional Double request demonstrates input syntax; it is not an experimentally validated pair. The example README provides complete commands and provenance. These are prediction inputs, not a labeled benchmark.

## Prediction

Run the commands from the repository root. Relative paths are resolved against this directory.

### Single

- `--mode landscape`: provide `protein_id` and `wt_sequence`, without a mutation list. Returns all L × 20 scores, ordered by zero-based position and amino-acid order `ACDEFGHIKLMNPQRSTVWY`. This includes one zero-valued WT identity entry per site, or 19L non-identity substitutions.
- `--mode mutations`: provide a non-empty `mutations` list with zero-based `position`, `wt` and `mt`. Multiple substitutions are scored individually as single mutants and returned in input order; they are not combined into a multi-mutant. This is the default mode for existing commands.

Both modes encode the WT protein once and read the same prediction landscape. Outputs are JSON lists, using the existing `mutation` and `predicted_ddg` fields. Use distinct output paths.

```bash
# Rt7beta-HSDH: full landscape, 264 × 20 = 5,280 entries.
python scripts/predict_single.py --mode landscape \
  --checkpoint checkpoints/single/best.pt \
  --input examples/7beta-HSDH/landscape_request.json \
  --output outputs/7beta-HSDH_landscape.json

# The 34 selected substitutions from the original example.
python scripts/predict_single.py --mode mutations \
  --checkpoint checkpoints/single/best.pt \
  --input examples/7beta-HSDH/selected_request.json \
  --output outputs/7beta-HSDH_selected.json
```

The output lists the requested substitutions and their predicted ΔΔG values. Single prediction uses the first visible CUDA device when available, otherwise CPU.

### Double

```bash
SEQUENCE=$(python -c "from pathlib import Path; print(''.join(x.strip() for x in Path('examples/7beta-HSDH/wild_type.fasta').read_text().splitlines() if not x.startswith('>')))")

python scripts/predict_double.py \
  --single-checkpoint checkpoints/single/best.pt \
  --checkpoint checkpoints/double/best.pt \
  --sequence "$SEQUENCE" \
  --mutations-jsonl examples/7beta-HSDH/double_requests.jsonl \
  --device cuda:0 \
  --output outputs/7beta-HSDH_double.jsonl
```

Always provide `--mutations-jsonl` for a specified candidate set. Omitting it enumerates all double substitutions.

## Training and evaluation

### Single

The supplied configuration uses two training processes, MSE loss and at most 100 epochs. Checkpoints are selected by validation SCC. Early stopping is enabled with patience 20 (20 consecutive epochs without strict improvement).

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_single.py

python scripts/evaluate_single.py \
  --checkpoint checkpoints/single/best.pt \
  --data dataset/test_single.jsonl \
  --output outputs/single_metrics.json \
  --bootstrap-samples 1000
```

Training writes checkpoints to `checkpoints/trained_single/`. The `checkpoints/single/` path above is for the separately supplied pretrained Single checkpoint.

### Double

Double training uses MSE loss, validation SCC for checkpoint selection, and early stopping with patience 20 over at most 100 epochs.

```bash
python scripts/train_double.py \
  --config configs/double.yaml \
  --output-dir checkpoints/trained_double

python scripts/evaluate_double.py \
  --single-checkpoint checkpoints/single/best.pt \
  --checkpoint checkpoints/double/best.pt \
  --cache dataset/cache/double/test.pt \
  --split test \
  --device cuda:0 \
  --output-dir outputs/double_test
```

Training expects `train.pt`, `validation.pt` and `test.pt` under `dataset/cache/double/`. To prepare a structure cache from existing upstream features:

```bash
python scripts/prepare_double_cache.py \
  --single-checkpoint checkpoints/single/best.pt \
  --feature-cache dataset/cache/upstream_features/test.pt \
  --data dataset/test_double.jsonl \
  --split test \
  --output dataset/cache/double/test.pt \
  --device cuda:0
```

Use new output paths for each run. Evaluation and prediction scripts reject existing result files.


## Related resources

- [ESMFold](https://github.com/facebookresearch/esm)
- [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)

## Citation

Publication details will be added when available.

