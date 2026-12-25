# Rt7beta-HSDH example

This example uses the 264-residue wild-type sequence of Rt7beta-HSDH.

## Files

- `wild_type.fasta`: wild-type sequence, 264 amino acids.
- `single_request.json`: S30K, the first substitution in the original selected list; position is zero-based in this JSON input.
- `selected_mutations.csv`: all 34 original selected substitutions, using one-based mutation notation. Prediction values are not included.
- `double_requests.jsonl`: S30K/K44M, formed from the first two substitutions to demonstrate Double input syntax only. This pair is not presented as an experimentally validated mutant or a previously evaluated Double prediction.

## Single prediction

### Single prediction modes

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

Prepare the pretrained weights and published checkpoints as described in the main README. From the project root:

```bash
python scripts/predict_single.py \
  --checkpoint checkpoints/single/best.pt \
  --input examples/7beta-HSDH/single_request.json \
  --output outputs/7beta-HSDH_single.json
```

`single_request.json` contains one substitution (S30K); `selected_request.json` contains all 34 original selected substitutions. `landscape_request.json` contains only the protein identifier and WT sequence. To evaluate another selected substitution, replace its position, wild-type and mutant fields consistently. The 34-substitution CSV is a candidate list, not a labeled evaluation dataset and not a direct input to `predict_single.py`.

## Double prediction (input-format example)

The following Bash commands read the same WT sequence and predict the illustrative pair:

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
