"""Predict stability changes for specified double substitutions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import torch

from _project_paths import ROOT

from mutstabpred_final.double import (DoublePredictor, OUTPUT_NAMES, double_mutation_chunks,
                                     load_double_model, parse_double_mutations_jsonl)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="pinned Double best.pt")
    parser.add_argument("--expected-double-sha256", default=None,
                        help="required Double checkpoint identity; override with a reviewed candidate hash")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--mutations-jsonl", type=Path)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--device", required=True, help="explicit cpu or cuda:<logical-index>")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    sequence = args.sequence.upper()
    if args.chunk_size <= 0 or not sequence or any(aa not in AMINO_ACIDS for aa in sequence):
        parser.error("invalid chunk size or noncanonical WT sequence")
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("device must be cpu or cuda:<logical-index>")
    if args.device.startswith("cuda:") and not torch.cuda.is_available():
        parser.error("CUDA was explicitly requested but is unavailable")
    output = args.output.resolve()
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest.exists():
        raise FileExistsError("refusing to overwrite Double prediction output")
    output.parent.mkdir(parents=True, exist_ok=True)
    model, load_receipt = load_double_model(ROOT, args.single_checkpoint, args.checkpoint, args.device,
                                        expected_double_sha256=args.expected_double_sha256)
    predictor = DoublePredictor(model)
    if args.mutations_jsonl:
        selected = parse_double_mutations_jsonl(args.mutations_jsonl, sequence)
        chunks = ({key: value[start:start + args.chunk_size] for key, value in selected.items()}
                  for start in range(0, len(selected["positions"]), args.chunk_size))
        mode, expected = "provided_list", len(selected["positions"])
    else:
        chunks = double_mutation_chunks(sequence, args.chunk_size)
        mode = "exhaustive_i_lt_j_non_wt"
        expected = len(sequence) * (len(sequence) - 1) // 2 * 361
    encoded = predictor.encode(sequence)
    temporary = output.with_suffix(output.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for chunk in chunks:
            values = predictor.score_encoded(encoded, chunk, args.chunk_size)
            for index, (i, j) in enumerate(chunk["positions"].tolist()):
                mi, mj = (int(value) for value in chunk["mutants"][index])
                row = {"position_i": i, "position_j": j,
                       "mutation_i": f"{sequence[i]}{i + 1}{AMINO_ACIDS[mi]}",
                       "mutation_j": f"{sequence[j]}{j + 1}{AMINO_ACIDS[mj]}"}
                for name in OUTPUT_NAMES:
                    value = float(values[name][index])
                    row[name] = value if math.isfinite(value) else None
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
    if count != expected:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Double prediction count mismatch: {count} != {expected}")
    os.replace(temporary, output)
    sequence_sha = hashlib.sha256(sequence.encode()).hexdigest()
    d1_sha = load_receipt["double_checkpoint_sha256"]
    _atomic_json(manifest, {
        "format": "mutstabpred_double_prediction_v1", "model_type": "double",
        "mode": mode, "sequence_sha256": sequence_sha, "sequence_length": len(sequence),
        "prediction_count": count, "chunk_size": args.chunk_size, "device": args.device,
        "single_checkpoint": load_receipt["single"], "double_checkpoint_sha256": d1_sha,
        "double_checkpoint_epoch": load_receipt["double_checkpoint_epoch"],
        "trainable_scope": load_receipt["trainable_scope"],
        "single_references_used_for_prediction": False,
        "ordering": "position_i,position_j,mutant_i,mutant_j; i<j; non-WT only",
    })
    return 0


if __name__ == "__main__":
    main()
