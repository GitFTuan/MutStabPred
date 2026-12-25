
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import torch

from ..config import load_config
from ..tools.checkpoint import convert_state_dict
from .model import SingleMutationModel



def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_single_backbone(root: Path, checkpoint: Path | None = None, device="cpu"):
    """Load the Single checkpoint and verify tensor shapes, dtypes and values."""
    root = Path(root).resolve()
    checkpoint = Path(checkpoint) if checkpoint is not None else root / (
        "checkpoints/single/best.pt")
    checkpoint = checkpoint if checkpoint.is_absolute() else (root / checkpoint)
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    digest = _sha256(checkpoint)
    release = json.loads((root / "checkpoints/release_manifest.json").read_text())["models"]["single"]
    if digest != release["sha256"]:
        raise ValueError(f"Single checkpoint SHA256 mismatch: {digest}")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(state.get("config"), dict):
        raise ValueError("Single checkpoint lacks its resolved configuration")
    source = state.get("model")
    if state.get("checkpoint_format") != "mutstabpred_single_inference_v1":
        raise ValueError("Expected a Single inference checkpoint")
    if not isinstance(source, dict) or len(source) != release["tensors"]:
        raise ValueError(f"Single architecture tensor count mismatch: expected {release['tensors']}")
    config = load_config()
    config["model"]["protein_backbone"]["weights"] = str(root / "weights/esmfold")
    config["model"]["inverse_folding_backbone"]["weights"] = str(root / "weights/protein_mpnn/v_48_020.pt")
    model = SingleMutationModel(config=config)
    mapped = convert_state_dict(source, model.state_dict())
    target_state = model.state_dict()
    dtype_mismatches = [key for key, value in mapped.items()
                        if target_state[key].dtype != value.dtype]
    if dtype_mismatches:
        raise ValueError(f"Single checkpoint dtype mismatch: {dtype_mismatches[:20]}")
    model.load_state_dict(mapped, strict=True)
    loaded_state = model.state_dict()
    value_mismatches = [key for key, value in mapped.items()
                        if not torch.equal(loaded_state[key], value)]
    if value_mismatches:
        raise ValueError(f"Single checkpoint value mismatch after strict load: {value_mismatches[:20]}")
    model.requires_grad_(False)
    model.to(device).eval()
    return model, {
        "checkpoint_path": checkpoint.as_posix(), "checkpoint_sha256": digest,
        "source_tensor_count": len(source), "mapped_tensor_count": len(mapped),
        "strict_load": True, "dtype_conversion_count": 0,
        "value_equal_tensor_count": len(mapped), "value_mismatch_keys": [],
        "missing_keys": [], "unexpected_keys": [], "device": str(device),
    }
