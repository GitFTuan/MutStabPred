"""Protein-grouped double mutation data and structure caches."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import torch

CACHE_FORMAT = "mutstabpred_double_structure_v1"
SPLITS = ("train", "validation", "test", "external")
FEATURE_CACHE_FORMAT = "mutstabpred_single_features_v1"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {amino: index for index, amino in enumerate(AMINO_ACIDS)}


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_d1_feature_cache(path: Path, split: str):
    """Read the Single feature cache consumed only by Double structure-cache preparation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("format") != FEATURE_CACHE_FORMAT or payload.get("split") != split or
        payload.get("backbone") != "single" or
        payload.get("dimensions") != {"fold_residue": 256, "inverse_residue": 256}):
        raise ValueError("Double input feature-cache identity mismatch")
    provenance = payload.get("provenance", {})
    required = {"cache_schema", "single_checkpoint", "single_sha256", "single_config_sha256",
                "reference_checkpoint", "reference_sha256", "data", "data_sha256", "feature_point", "dtype"}
    if not required.issubset(provenance) or provenance.get("cache_schema") != FEATURE_CACHE_FORMAT:
        raise ValueError("Double input feature cache lacks required provenance")
    if provenance.get("feature_point") != "structurally_enhanced_residues" or provenance.get("dtype") != "float32":
        raise ValueError("Double input feature cache point/dtype mismatch")
    proteins, rows = payload.get("proteins"), payload.get("rows")
    if not isinstance(proteins, list) or not proteins or not isinstance(rows, list) or not rows:
        raise ValueError("Double input feature cache is empty or malformed")
    fields = {"sample_id", "protein_id", "protein_index", "position_i", "position_j", "wt_i", "mt_i",
              "wt_j", "mt_j", "y1_hat", "y2_hat", "double_target"}
    for protein_index, protein in enumerate(proteins):
        if int(protein.get("length", -1)) <= 0 or not protein.get("protein_id"):
            raise ValueError("Double feature cache protein identity/length invalid")
    for row in rows:
        if not fields.issubset(row):
            raise ValueError("Double feature cache row lacks required fields")
        pindex = int(row["protein_index"])
        if not 0 <= pindex < len(proteins) or str(row["protein_id"]) != str(proteins[pindex]["protein_id"]):
            raise ValueError("Double feature cache row/protein identity mismatch")
        length = int(proteins[pindex]["length"])
        if not (0 <= int(row["position_i"]) < length and 0 <= int(row["position_j"]) < length):
            raise ValueError("Double feature cache row position out of bounds")
        if int(row["position_i"]) == int(row["position_j"]):
            raise ValueError("Double feature cache contains same-site double mutation")
        for key in ("wt_i", "wt_j", "mt_i", "mt_j"):
            if not 0 <= int(row[key]) < 20:
                raise ValueError(f"Double feature cache amino-acid index invalid: {key}")
        if not all(math.isfinite(float(row[key])) for key in
                   ("y1_hat", "y2_hat", "double_target")):
            raise ValueError("Double feature cache has nonfinite prediction or target")
    return payload


def read_double_protein_groups(path: Path):
    """Group the frozen Double JSONL input in first-seen protein order."""
    groups = OrderedDict()
    pid_sequences = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sequence = str(row["wt_sequence"]).upper()
            protein_id = str(row["protein_id"])
            mutations = row.get("mutations")
            if not sequence or any(amino not in AA_INDEX for amino in sequence):
                raise ValueError(f"{path}:{line_number} has invalid WT sequence")
            if not isinstance(mutations, list) or len(mutations) != 2:
                raise ValueError(f"{path}:{line_number} must contain exactly two mutations")
            for mutation in mutations:
                position, wt, mutant = int(mutation["position"]), str(mutation["wt"]).upper(), str(mutation["mt"]).upper()
                if (not 0 <= position < len(sequence) or sequence[position] != wt or
                    wt not in AA_INDEX or mutant not in AA_INDEX or mutant == wt):
                    raise ValueError(f"{path}:{line_number} mutation does not match WT sequence")
            positions = [int(mutation["position"]) for mutation in mutations]
            if positions[0] == positions[1]:
                raise ValueError(f"{path}:{line_number} double mutation uses one site twice")
            if protein_id in pid_sequences and pid_sequences[protein_id] != sequence:
                raise ValueError(f"protein {protein_id} has inconsistent WT sequences")
            pid_sequences[protein_id] = sequence
            groups.setdefault((protein_id, sequence), []).append(row)
    if not groups:
        raise ValueError("Double data file has no records")
    return [(protein_id, sequence, rows) for (protein_id, sequence), rows in groups.items()]


def _align_feature_rows(groups, feature_cache):
    if len(groups) != len(feature_cache["proteins"]):
        raise ValueError("Double raw-data and Single feature-cache protein counts differ")
    rows_by_protein = [[] for _ in groups]
    for row in feature_cache["rows"]:
        protein_index = int(row["protein_index"])
        rows_by_protein[protein_index].append(row)
    counts = [len(rows) for rows in rows_by_protein]
    if counts != [len(rows) for _, _, rows in groups]:
        raise ValueError("Double raw-data and feature-cache rows per protein differ")
    for protein_index, (protein_id, sequence, rows) in enumerate(groups):
        cached_protein = feature_cache["proteins"][protein_index]
        if str(cached_protein["protein_id"]) != protein_id or int(cached_protein["length"]) != len(sequence):
            raise ValueError("Double raw-data and feature-cache protein order/identity differ")
        cached_rows = rows_by_protein[protein_index]
        for raw, cached in zip(rows, cached_rows):
            muts = raw["mutations"]
            expected = (int(muts[0]["position"]), int(muts[1]["position"]),
                        AA_INDEX[str(muts[0]["wt"]).upper()], AA_INDEX[str(muts[0]["mt"]).upper()],
                        AA_INDEX[str(muts[1]["wt"]).upper()], AA_INDEX[str(muts[1]["mt"]).upper()])
            observed = tuple(int(cached[key]) for key in
                             ("position_i", "position_j", "wt_i", "mt_i", "wt_j", "mt_j"))
            if observed != expected or str(cached["protein_id"]) != protein_id:
                raise ValueError("Double feature-cache rows differ from frozen source data order/content")
            if float(cached["double_target"]) != float(raw["target_ddg"]):
                raise ValueError("Double feature-cache DDG target differs from source data")


@torch.no_grad()
def build_d1_structure_cache(model, data_path: Path, feature_cache_path: Path,
                             single_checkpoint: Path, split: str, output_path: Path):
    """Build Double structure inputs from Single and cached features."""
    if split not in SPLITS:
        raise ValueError(f"unsupported Double cache split: {split}")
    data_path, feature_cache_path, single_checkpoint, output_path = map(
        Path, (data_path, feature_cache_path, single_checkpoint, output_path))
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite Double structure cache: {output_path}")
    if output_path.parent.exists() and any(output_path.parent.iterdir()):
        raise FileExistsError(f"refusing to write into non-empty Double cache directory: {output_path.parent}")
    feature = load_d1_feature_cache(feature_cache_path, split)
    checkpoint_sha = _sha256_file(single_checkpoint)
    single_state = torch.load(single_checkpoint, map_location="cpu", mmap=True, weights_only=False)
    release = single_state.get("checkpoint_format") == "mutstabpred_single_inference_v1"
    source_config = single_state["provenance"]["source_config"] if release else single_state["config"]
    if release:
        checkpoint_sha = single_state["provenance"]["source_sha256"]
    if feature["provenance"]["single_sha256"] != checkpoint_sha:
        raise ValueError("Single feature cache does not derive from the supplied Single checkpoint")
    if feature["provenance"]["data_sha256"] != _sha256_file(data_path):
        raise ValueError("Single feature cache does not derive from the supplied data file")
    config_sha = _sha256_json(source_config)
    if feature["provenance"]["single_config_sha256"] != config_sha:
        raise ValueError("Single feature cache Single configuration hash mismatch")
    groups = read_double_protein_groups(data_path)
    _align_feature_rows(groups, feature)
    proteins = []
    model.eval()
    for index, (protein_id, sequence, _) in enumerate(groups):
        values = model._encode_intermediates([sequence])
        structures = values["structures"]
        if not structures or structures.get("pair_state") is None:
            raise RuntimeError("Double structure cache requires Single ESMFold pair_state")
        length = len(sequence)
        positions = structures["positions"]
        if positions.ndim == 5:
            positions = positions[-1] if positions.shape[0] <= 8 else positions[:, -1]
        if positions.ndim != 4 or positions.shape[1] < length or positions.shape[2] < 4 or positions.shape[3] != 3:
            raise ValueError(f"unexpected Single structure positions shape: {tuple(positions.shape)}")
        positions = positions[:, :, :4].detach().float().cpu()
        length = len(sequence)
        cached = {"protein_id": protein_id, "sequence": sequence,
                  "mask": values["mask"][0, :length].detach().bool().cpu(),
                  "fold_residues": values["fold_residues"][0, :length].detach().float().cpu(),
                  "positions": positions[0, :length],
                  "pair_state": structures["pair_state"][-1, 0, :length, :length].detach().float().cpu()
                      if structures["pair_state"].ndim == 5 else structures["pair_state"][0, :length, :length].detach().float().cpu()}
        for key in ("residue_confidence", "esm_state"):
            tensor = structures.get(key)
            cached[key] = None if tensor is None else tensor[0, :length].detach().float().cpu()
        cached["shapes"] = {key: list(value.shape) for key, value in cached.items() if isinstance(value, torch.Tensor)}
        expected = feature["proteins"][index]
        if protein_id != str(expected["protein_id"]) or length != int(expected["length"]):
            raise ValueError("Double structure cache protein identity/order drift")
        proteins.append(cached)
    inverse_config = source_config["model"]["inverse"]
    payload = {"format": CACHE_FORMAT, "split": split, "dtype": "float32", "proteins": proteins,
               "rows": feature["rows"], "provenance": {
                   "single_checkpoint": str(single_checkpoint), "single_sha256": checkpoint_sha,
                   "single_config_sha256": config_sha, "data": str(data_path),
                   "data_sha256": _sha256_file(data_path), "feature_cache": str(feature_cache_path),
                   "feature_cache_sha256": _sha256_file(feature_cache_path),
                   "feature_point": "cached_fold_and_structure_online_inverse",
                   "dtype": "float32", "inverse_checkpoint": inverse_config.get("checkpoint")}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary)
    load_d1_structure_cache(temporary, split)
    try:
        temporary.replace(output_path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return {"output_path": output_path.as_posix(), "output_sha256": _sha256_file(output_path),
            "proteins": len(proteins), "rows": len(feature["rows"]), "status": "PASS"}


def load_d1_structure_cache(path: Path, split: str):
    path = Path(path)
    if split not in SPLITS:
        raise ValueError(f"unsupported Double data split: {split}")
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != CACHE_FORMAT or payload.get("split") != split:
        raise ValueError("Double cache identity mismatch")
    if payload.get("dtype") != "float32":
        raise ValueError("Double cache must use float32")
    proteins = payload.get("proteins")
    rows = payload.get("rows")
    if not isinstance(proteins, list) or not isinstance(rows, list):
        raise ValueError("Double cache proteins and rows must be lists")
    seen = set()
    for protein in proteins:
        protein_id = str(protein["protein_id"])
        if protein_id in seen:
            raise ValueError("Double cache contains duplicate proteins")
        seen.add(protein_id)
        sequence = str(protein["sequence"]).upper()
        if not sequence or any(amino not in AA_INDEX for amino in sequence):
            raise ValueError("Double cache contains an invalid WT sequence")
        length = len(sequence)
        tensors = (("fold_residues", protein["fold_residues"], (length, 256)),
                   ("mask", protein["mask"], (length,)),
                   ("positions", protein["positions"], (length, 4, 3)))
        for name, tensor, shape in tensors:
            expected_dtype = torch.bool if name == "mask" else torch.float32
            if tensor.shape != shape or tensor.dtype != expected_dtype:
                raise ValueError(f"Double cached {name} shape/dtype mismatch")
        if protein["pair_state"].ndim != 3 or protein["pair_state"].shape[:2] != (length, length) or protein["pair_state"].shape[-1] != 128 or protein["pair_state"].dtype != torch.float32:
            raise ValueError("Double cached pair-state shape/dtype mismatch")
        for name in ("residue_confidence", "esm_state"):
            value = protein.get(name)
            if value is not None and (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.shape[0] != length):
                raise ValueError(f"Double cached {name} shape/dtype mismatch")
    provenance = payload.get("provenance", {})
    required_provenance = {"single_sha256", "single_config_sha256", "data_sha256",
                           "data", "feature_cache_sha256", "feature_point", "dtype"}
    if not required_provenance.issubset(provenance) or provenance.get("dtype") != "float32":
        raise ValueError("Double cache provenance is incomplete or has the wrong dtype")
    expected_data_name = {"train": "train_double.jsonl", "validation": "val_double.jsonl",
                          "test": "test_double.jsonl", "external": "external_double.jsonl"}[split]
    if Path(str(provenance["data"]).replace("\\", "/")).name != expected_data_name:
        raise ValueError("Double cache data provenance does not match its split")
    for row in rows:
        protein_index = int(row["protein_index"])
        if protein_index < 0 or protein_index >= len(proteins):
            raise ValueError("Double row references an unknown protein index")
        length = len(proteins[protein_index]["sequence"])
        if not (0 <= int(row["position_i"]) < length and 0 <= int(row["position_j"]) < length):
            raise ValueError("Double mutation position lies outside WT sequence")
        protein = proteins[protein_index]
        for position_key, wild_type_key in (("position_i", "wt_i"), ("position_j", "wt_j")):
            position, wild_type = int(row[position_key]), int(row[wild_type_key])
            if not 0 <= wild_type < len(AMINO_ACIDS) or AA_INDEX[protein["sequence"][position]] != wild_type:
                raise ValueError("Double mutation WT identity disagrees with cached sequence")
    return payload


def assert_compatible_d1_caches(caches):
    if len(caches) != 3:
        raise ValueError("Double requires exactly train, validation, and test caches")
    provenance = caches[0]["provenance"]
    protein_sets = [{str(protein["protein_id"]) for protein in cache["proteins"]} for cache in caches]
    for left_index, left in enumerate(protein_sets):
        for right in protein_sets[left_index + 1:]:
            overlap = left & right
            if overlap:
                raise ValueError(f"Double protein leakage: {sorted(overlap)[:3]}")
    for cache in caches[1:]:
        for key in ("single_sha256", "single_config_sha256", "feature_point", "dtype"):
            if cache["provenance"].get(key) != provenance.get(key):
                raise ValueError(f"Double cache provenance mismatch for {key}")


class DoubleProteins:
    """Group cached tensors by protein for mutation chunking."""
    def __init__(self, payload):
        self.payload = payload
        self.rows_by_protein = {index: [] for index in range(len(payload["proteins"]))}
        for row_index, row in enumerate(payload["rows"]):
            self.rows_by_protein[int(row["protein_index"])].append((row_index, row))

    def __len__(self):
        return len(self.payload["proteins"])

    def __getitem__(self, index):
        source = self.payload["proteins"][index]
        items = self.rows_by_protein[index]
        rows = [row for _, row in items]
        return {
            **source,
            "mutation_positions": torch.tensor([[r["position_i"], r["position_j"]] for r in rows], dtype=torch.long),
            "wild_types": torch.tensor([[r["wt_i"], r["wt_j"]] for r in rows], dtype=torch.long),
            "mutants": torch.tensor([[r["mt_i"], r["mt_j"]] for r in rows], dtype=torch.long),
            "single_reference_i": torch.tensor([r["y1_hat"] for r in rows]),
            "single_reference_j": torch.tensor([r["y2_hat"] for r in rows]),
            "double_target": torch.tensor([r["double_target"] for r in rows]),
            "row_indices": torch.tensor([row_index for row_index, _ in items]),
        }
