"""Prepare structure caches for Double training and evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch

from _project_paths import ROOT

from mutstabpred_final.single.checkpoint import load_single_backbone
from mutstabpred_final.data.double import build_d1_structure_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test", "external"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, receipt = load_single_backbone(ROOT, args.single_checkpoint, args.device)
    result = build_d1_structure_cache(model, args.data, args.feature_cache,
                                      args.single_checkpoint, args.split, args.output)
    print({"single": receipt, "cache": result})


if __name__ == "__main__":
    main()
