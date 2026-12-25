"""Evaluate Double mutation predictions from structure caches."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import torch

from _project_paths import ROOT

from mutstabpred_final.double import DoublePredictor, OUTPUT_NAMES, load_double_model
from mutstabpred_final.data.double import DoubleProteins, load_d1_structure_cache
from mutstabpred_final.evaluation.double_metrics import evaluation_report


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-double-sha256", default=None,
                        help="required Double checkpoint identity; override with a reviewed candidate hash")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", "external"), required=True)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--device", required=True, help="explicit cpu or cuda:<logical-index>")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.chunk_size <= 0:
        parser.error("chunk size must be positive")
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("device must be cpu or cuda:<logical-index>")
    if args.device.startswith("cuda:") and not torch.cuda.is_available():
        parser.error("CUDA was explicitly requested but is unavailable")
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    metrics_path = output / f"{args.split}_metrics.json"
    predictions_path = output / f"{args.split}_predictions.jsonl"
    if any(path.exists() for path in (metrics_path, predictions_path)):
        raise FileExistsError("refusing to overwrite Double evaluation outputs")
    cache_path = args.cache if args.cache.is_absolute() else ROOT / args.cache
    payload = load_d1_structure_cache(cache_path, args.split)
    model, load_receipt = load_double_model(ROOT, args.single_checkpoint, args.checkpoint, args.device,
                                        expected_double_sha256=args.expected_double_sha256)
    predictor = DoublePredictor(model)
    prediction_parts = {name: [] for name in OUTPUT_NAMES}
    target_parts, row_index_parts = [], []
    for source in DoubleProteins(payload):
        protein = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value
                   for key, value in source.items()}
        encoded = model.encode(protein["sequence"], protein)
        count = len(protein["mutation_positions"])
        for start in range(0, count, args.chunk_size):
            stop = min(start + args.chunk_size, count)
            chunk = {"positions": protein["mutation_positions"][start:stop],
                     "wild_types": protein["wild_types"][start:stop],
                     "mutants": protein["mutants"][start:stop]}
            output_values = predictor.score_encoded(encoded, chunk, args.chunk_size)
            for name in OUTPUT_NAMES:
                prediction_parts[name].append(output_values[name])
            target_parts.append(protein["double_target"][start:stop].cpu())
            row_index_parts.append(protein["row_indices"][start:stop].cpu())
    if not row_index_parts:
        raise ValueError("Double evaluation cache has no mutation rows")
    order = torch.argsort(torch.cat(row_index_parts))
    values = {name: torch.cat(parts)[order] for name, parts in prediction_parts.items()}
    target = torch.cat(target_parts)[order]
    proteins = [str(row["protein_id"]) for row in payload["rows"]]
    report = evaluation_report(values["double_prediction"], target, proteins,
                               bootstrap_samples=0, seed=42,
                               classification_threshold=0.0, stabilizing_threshold=-0.5,
                               top_k=(10, 30), target_name="ddg")
    report.update({"experiment": "double", "split": args.split,
                   "checkpoint_epoch": load_receipt["double_checkpoint_epoch"],
                   "checkpoint_selected_by": "validation sample-micro Spearman only",
                   "test_role": "adaptive_diagnostic" if args.split == "test" else "evaluation",
                   "bootstrap_samples": 0, "checkpoint_sha256": load_receipt["double_checkpoint_sha256"]})
    output.mkdir(parents=True, exist_ok=True)
    temp_predictions = predictions_path.with_suffix(predictions_path.suffix + ".tmp")
    with temp_predictions.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(payload["rows"]):
            result = {"sample_id": str(row["sample_id"]), "protein_id": str(row["protein_id"]),
                      "position_i": int(row["position_i"]), "position_j": int(row["position_j"]),
                      "target_ddg": float(target[index])}
            for name, vector in values.items():
                value = float(vector[index])
                result[name] = value if math.isfinite(value) else None
            stream.write(json.dumps(result, allow_nan=False) + "\n")
    os.replace(temp_predictions, predictions_path)
    _atomic_json(metrics_path, report)
    return 0


if __name__ == "__main__":
    main()
