"""Double mutation model with last-decoder LoRA and a symmetric prediction head."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch
from torch import nn


OUTPUT_NAMES = ("double_prediction", "site_contribution_i", "site_contribution_j",
                "site_contribution_sum", "joint_ab", "joint_ba",
                "joint_contribution", "additive_reference")


@dataclass(frozen=True)
class DoubleHeadConfig:
    residue_dim: int = 256
    amino_acid_dim: int = 32
    mutation_dim: int = 64
    adapter_bottleneck: int = 64
    fusion_input_dim: int = 128
    fusion_dim: int = 64
    site_hidden_dim: int = 64
    joint_input_dim: int = 128
    joint_hidden_dim: int = 128
    joint_bottleneck: int = 64
    dropout: float = 0.1

    def __post_init__(self):
        expected = (256, 32, 64, 64, 128, 64, 64, 128, 128, 64, 0.1)
        actual = (self.residue_dim, self.amino_acid_dim, self.mutation_dim,
                  self.adapter_bottleneck, self.fusion_input_dim, self.fusion_dim,
                  self.site_hidden_dim, self.joint_input_dim, self.joint_hidden_dim,
                  self.joint_bottleneck, self.dropout)
        if actual != expected:
            raise ValueError(f"Double C2 head contract mismatch: expected {expected}, got {actual}")


class _BranchMutationEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.adapter = nn.ModuleDict({"norm": nn.LayerNorm(256), "down": nn.Linear(256, 64),
                                      "activation": nn.GELU(), "dropout": nn.Dropout(0.1),
                                      "up": nn.Linear(64, 256)})
        nn.init.zeros_(self.adapter["up"].weight)
        nn.init.zeros_(self.adapter["up"].bias)
        self.mutation = nn.ModuleDict({"residue_norm": nn.LayerNorm(256),
                                       "amino_acid": nn.Embedding(20, 32),
                                       "network": nn.Sequential(
                                           nn.Linear(256 + 3 * 32, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.1),
                                           nn.Linear(64, 64), nn.GELU())})

    def forward(self, residue, wild_type, mutant):
        adapted = residue + self.adapter["up"](self.adapter["dropout"](
            self.adapter["activation"](self.adapter["down"](self.adapter["norm"](residue)))))
        wild = self.mutation["amino_acid"](wild_type)
        target = self.mutation["amino_acid"](mutant)
        return self.mutation["network"](torch.cat([self.mutation["residue_norm"](adapted), wild, target, target-wild], -1))


class SymmetricDoubleHead(nn.Module):
    """Site contributions and an order-averaged pair contribution."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or DoubleHeadConfig()
        if not isinstance(self.config, DoubleHeadConfig):
            raise TypeError("SymmetricDoubleHead requires fixed DoubleHeadConfig")
        # Branch encoders, fusion and prediction heads.
        modules = {"esm": _BranchMutationEncoder(self.config), "mpnn": _BranchMutationEncoder(self.config),
                   "fusion": nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.1))}
        site = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1))
        joint = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(.1),
                              nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(site[-1].weight)
        nn.init.zeros_(site[-1].bias)
        nn.init.zeros_(joint[-1].weight)
        nn.init.zeros_(joint[-1].bias)
        modules["site_decoder"], modules["joint_decoder"] = site, joint
        self.layers = nn.ModuleDict(modules)

    def forward(self, *, single_reference_i, single_reference_j, fold_site_i, fold_site_j,
                inverse_site_i, inverse_site_j, wt_i, mt_i, wt_j, mt_j):
        esm, mpnn, fusion = (self.layers[k] for k in ("esm", "mpnn", "fusion"))
        zi = fusion(torch.cat([esm(fold_site_i, wt_i, mt_i), mpnn(inverse_site_i, wt_i, mt_i)], -1))
        zj = fusion(torch.cat([esm(fold_site_j, wt_j, mt_j), mpnn(inverse_site_j, wt_j, mt_j)], -1))
        site = self.layers["site_decoder"]
        site_i, site_j = site(zi).squeeze(-1), site(zj).squeeze(-1)
        joint = self.layers["joint_decoder"]
        joint_ab, joint_ba = joint(torch.cat([zi, zj], -1)).squeeze(-1), joint(torch.cat([zj, zi], -1)).squeeze(-1)
        joint_mean = (joint_ab + joint_ba) * .5
        site_sum = site_i + site_j
        return {"double_prediction": joint_mean + site_sum, "site_contribution_i": site_i,
                "site_contribution_j": site_j, "site_contribution_sum": site_sum,
                "joint_ab": joint_ab, "joint_ba": joint_ba, "joint_contribution": joint_mean,
                "additive_reference": single_reference_i + single_reference_j}

    def forward_protein(self, *, fold_residues, inverse_residues, positions, wild_types, mutants,
                        single_reference_i, single_reference_j):
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape [N,2]")
        if wild_types.shape != positions.shape or mutants.shape != positions.shape:
            raise ValueError("wild_types and mutants must match positions [N,2]")
        if single_reference_i.shape != positions.shape[:1] or single_reference_j.shape != positions.shape[:1]:
            raise ValueError("single references must have shape [N]")
        if positions.numel() and (positions.min() < 0 or positions.max() >= len(fold_residues)):
            raise IndexError("double mutation lies outside the WT representation")
        return self(single_reference_i=single_reference_i, single_reference_j=single_reference_j,
                    fold_site_i=fold_residues[positions[:,0]], fold_site_j=fold_residues[positions[:,1]],
                    inverse_site_i=inverse_residues[positions[:,0]], inverse_site_j=inverse_residues[positions[:,1]],
                    wt_i=wild_types[:,0], mt_i=mutants[:,0], wt_j=wild_types[:,1], mt_j=mutants[:,1])


@dataclass(frozen=True)
class DecoderLoRAConfig:
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.1
    adapted_decoder_index: int = 2
    decoder_layer_count: int = 3
    targets: tuple[str, ...] = ("W1", "W2", "W3", "dense.W_in", "dense.W_out")

    def __post_init__(self):
        if (self.rank, self.alpha, self.dropout, self.adapted_decoder_index, self.decoder_layer_count) != (16, 16, .1, 2, 3):
            raise ValueError("Double is fixed to rank/alpha 16, dropout .1, decoder index 2 of 3")
        if self.targets != ("W1", "W2", "W3", "dense.W_in", "dense.W_out"):
            raise ValueError("Double decoder LoRA target list is fixed by the behavior contract")


class DoubleMutationModel(nn.Module):
    """Single backbone with trainable final-decoder LoRA and a double mutation head."""
    def __init__(self, backbone, config=None, head=None):
        super().__init__()
        self.config = config or DecoderLoRAConfig()
        layers = backbone.inverse.model.decoder_layers
        if len(layers) != self.config.decoder_layer_count:
            raise ValueError(f"Double requires exactly {self.config.decoder_layer_count} ProteinMPNN decoder blocks")
        self.components = nn.ModuleDict({"backbone": backbone,
                                      "head": head or SymmetricDoubleHead()})
        self.configure_trainable_scope()

    @property
    def backbone(self): return self.components["backbone"]
    @property
    def head(self): return self.components["head"]

    def configure_trainable_scope(self):
        for parameter in self.parameters(): parameter.requires_grad_(False)
        for parameter in self.head.parameters(): parameter.requires_grad_(True)
        layer = self.backbone.inverse.model.decoder_layers[self.config.adapted_decoder_index]
        targets = set(self.config.targets)
        matched = set()
        for name, module in layer.named_modules():
            if hasattr(module, "lora_a") and hasattr(module, "lora_b"):
                if name in targets:
                    module.lora_a.weight.requires_grad_(True)
                    module.lora_b.weight.requires_grad_(True)
                    matched.add(name)
        if matched != targets:
            raise ValueError(f"Double LoRA target mapping mismatch: missing={sorted(targets-matched)} unexpected={sorted(matched-targets)}")
        names = [name for name, p in self.named_parameters() if p.requires_grad]
        allowed = ("components.head.", "components.backbone.inverse.model.decoder_layers.2.")
        invalid = [name for name in names if not name.startswith(allowed) or
                   (name.startswith(allowed[1]) and "lora_" not in name)]
        if invalid: raise ValueError(f"Double trainable scope mismatch: {invalid}")
        return names

    def encode(self, sequence, protein=None):
        if protein is None:
            # Encode both branches, including pair-biased attention.
            values = self.backbone._encode_intermediates([sequence])
            return {"fold_residues": values["fold_residues"][0],
                    "inverse_residues": values["inverse_residues"][0]}
        cached = {}
        for key in ("positions", "pair_state", "residue_confidence", "esm_state"):
            value = protein.get(key)
            if value is None:
                continue
            if value.ndim in (1, 2, 3) and value.shape[0] != 1:
                value = value.unsqueeze(0)
            cached[key] = value
        inverse, inverse_mask = self.backbone.inverse.encode([sequence], cached)
        fold = protein["fold_residues"].unsqueeze(0) if protein["fold_residues"].ndim == 2 else protein["fold_residues"]
        mask = protein["mask"].unsqueeze(0) if protein["mask"].ndim == 1 else protein["mask"]
        length = min(inverse.shape[1], fold.shape[1], mask.shape[1])
        mask = mask[:, :length].bool() & inverse_mask[:, :length]
        inverse = inverse[:, :length]
        inverse = self.backbone.inverse_branch_project(inverse)
        inverse = self.backbone.inverse_branch_norm(inverse)
        inverse = self.backbone.inverse_branch_to_hidden(inverse)
        inverse = self.backbone.structural_enhancer(inverse, mask, cached)
        return {"fold_residues": fold[:, :length][0] * mask[0].unsqueeze(-1),
                "inverse_residues": inverse[0] * mask[0].unsqueeze(-1)}

    def forward_encoded(self, encoded, protein, chunk):
        return self.head.forward_protein(
            fold_residues=encoded["fold_residues"], inverse_residues=encoded["inverse_residues"],
            positions=protein["mutation_positions"][chunk], wild_types=protein["wild_types"][chunk],
            mutants=protein["mutants"][chunk], single_reference_i=protein["single_reference_i"][chunk],
            single_reference_j=protein["single_reference_j"][chunk])


def build_double_optimizer_groups(model, head_learning_rate=1e-4, lora_learning_rate=3e-4):
    head, lora = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (lora if "decoder_layers" in name else head).append(parameter)
    if not head or not lora:
        raise ValueError("Double requires nonempty C2 head and final decoder LoRA optimizer groups")
    return [{"params": head, "lr": head_learning_rate, "group_name": "head"},
            {"params": lora, "lr": lora_learning_rate, "group_name": "mpnn_decoder_lora"}]


def load_double_trainable_state(model, state):
    """Load the Double head/LoRA tensors; reject missing or extra trainables."""
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    observed = set(state)
    if observed != expected:
        raise ValueError(f"Double trainable checkpoint keys drift: missing={sorted(expected-observed)}, "
                         f"unexpected={sorted(observed-expected)}")
    complete_state = model.state_dict()
    for name, value in state.items():
        if tuple(value.shape) != tuple(complete_state[name].shape):
            raise ValueError(f"Double trainable checkpoint shape mismatch for {name}")
        complete_state[name] = value
    model.load_state_dict(complete_state, strict=True)
    return {"loaded_trainable_parameter_tensors": len(observed),
            "loaded_trainable_parameters": sum(dict(model.named_parameters())[name].numel() for name in observed),
            "strict_trainable_scope": True}


def load_double_model(root: Path, single_checkpoint: Path | None, double_checkpoint: Path,
                  device="cpu", expected_double_sha256=None):
    """Load the two pinned checkpoints separately and strictly restore Double trainables."""
    from ..single.checkpoint import load_single_backbone
    root = Path(root).resolve()
    double_checkpoint = Path(double_checkpoint)
    double_checkpoint = double_checkpoint if double_checkpoint.is_absolute() else root / double_checkpoint
    double_checkpoint = double_checkpoint.resolve()
    if not double_checkpoint.is_file():
        raise FileNotFoundError(double_checkpoint)
    digest = hashlib.sha256(double_checkpoint.read_bytes()).hexdigest()
    release = json.loads((root / "checkpoints/release_manifest.json").read_text())["models"]["double"]
    expected_double_sha256 = expected_double_sha256 or release["sha256"]
    if digest != expected_double_sha256:
        raise ValueError(f"Double checkpoint SHA256 mismatch: {digest}")
    backbone, single_receipt = load_single_backbone(root, single_checkpoint, device)
    state = torch.load(double_checkpoint, map_location="cpu", weights_only=False)
    release = state.get("checkpoint_format") == "mutstabpred_double_inference_v1"
    if not release:
        raise ValueError("Expected a Double inference checkpoint; export the training checkpoint first")
    if state.get("model_type") != "double":
        raise ValueError("Checkpoint does not contain a Double model")
    if state.get("single_checkpoint_sha256") != single_receipt["checkpoint_sha256"]:
        raise ValueError("Double checkpoint requires a different Single checkpoint")
    lora = state["config"]["model"]["decoder_lora"]
    if (lora["rank"], lora["alpha"], lora["dropout"], lora["targets"]) != (
            16, 16, 0.1, ["W1", "W2", "W3", "dense.W_in", "dense.W_out"]):
        raise ValueError("Double checkpoint LoRA configuration mismatch")
    model = DoubleMutationModel(backbone).to(device)
    trainable_receipt = load_double_trainable_state(model, state.get("trainable_state_dict", {}))
    model.eval()
    return model, {"single": single_receipt, "double_checkpoint_path": double_checkpoint.as_posix(),
                   "double_checkpoint_sha256": digest, "double_checkpoint_epoch": int(state["provenance"]["source_epoch"]),
                   "trainable_scope": trainable_receipt}


_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {amino: index for index, amino in enumerate(_AMINO_ACIDS)}


def double_mutation_chunks(sequence: str, chunk_size: int = 4096):
    """Yield exhaustive i<j non-WT substitutions in the reference canonical order."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    sequence = sequence.upper()
    if not sequence or any(amino not in _AA_INDEX for amino in sequence):
        raise ValueError("WT sequence must contain only the 20 standard amino acids")
    positions, wild_types, mutants = [], [], []
    for first in range(len(sequence)):
        first_wt = _AA_INDEX[sequence[first]]
        for second in range(first + 1, len(sequence)):
            second_wt = _AA_INDEX[sequence[second]]
            for first_mt in range(20):
                if first_mt == first_wt:
                    continue
                for second_mt in range(20):
                    if second_mt == second_wt:
                        continue
                    positions.append((first, second))
                    wild_types.append((first_wt, second_wt))
                    mutants.append((first_mt, second_mt))
                    if len(positions) == chunk_size:
                        yield {"positions": torch.tensor(positions, dtype=torch.long),
                               "wild_types": torch.tensor(wild_types, dtype=torch.long),
                               "mutants": torch.tensor(mutants, dtype=torch.long)}
                        positions, wild_types, mutants = [], [], []
    if positions:
        yield {"positions": torch.tensor(positions, dtype=torch.long),
               "wild_types": torch.tensor(wild_types, dtype=torch.long),
               "mutants": torch.tensor(mutants, dtype=torch.long)}


class DoublePredictor:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def encode(self, sequence):
        self.model.eval()
        return self.model.encode(sequence)

    @torch.no_grad()
    def score_encoded(self, encoded, mutation_specs, chunk_size=4096):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        device = next(self.model.head.parameters()).device
        outputs = {name: [] for name in OUTPUT_NAMES}
        positions, wild_types, mutants = (mutation_specs[key] for key in ("positions", "wild_types", "mutants"))
        for start in range(0, len(positions), chunk_size):
            stop = min(start + chunk_size, len(positions))
            pos, wt, mt = (value[start:stop].to(device) for value in (positions, wild_types, mutants))
            missing_reference = torch.full((len(pos),), float("nan"), device=device)
            result = self.model.head.forward_protein(
                fold_residues=encoded["fold_residues"], inverse_residues=encoded["inverse_residues"],
                positions=pos, wild_types=wt, mutants=mt,
                single_reference_i=missing_reference, single_reference_j=missing_reference)
            for name in outputs:
                outputs[name].append(result[name].detach().cpu())
        return {name: torch.cat(parts) if parts else torch.empty(0) for name, parts in outputs.items()}

    @torch.no_grad()
    def predict(self, sequence, mutation_specs, chunk_size=4096):
        return self.score_encoded(self.encode(sequence), mutation_specs, chunk_size)


def parse_double_mutations_jsonl(path: Path, sequence: str):
    """Parse two 1-based WT mutations per line and canonicalize their site order."""
    path, sequence = Path(path), sequence.upper()
    parsed_rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        items = value.get("mutations")
        if not isinstance(items, list) or len(items) != 2:
            raise ValueError(f"{path}:{line_number} requires two mutation strings")
        mutations = []
        for text in items:
            if not isinstance(text, str) or len(text) < 3 or not text[1:-1].isdigit():
                raise ValueError(f"invalid mutation at {path}:{line_number}")
            position = int(text[1:-1]) - 1
            if not 0 <= position < len(sequence) or sequence[position] != text[0]:
                raise ValueError(f"mutation WT/position mismatch at {path}:{line_number}")
            if text[0] not in _AA_INDEX or text[-1] not in _AA_INDEX or text[-1] == text[0]:
                raise ValueError(f"mutation target is invalid at {path}:{line_number}")
            mutations.append((position, _AA_INDEX[text[0]], _AA_INDEX[text[-1]]))
        if mutations[0][0] == mutations[1][0]:
            raise ValueError("double mutations require distinct positions")
        mutations.sort()
        parsed_rows.append({"positions": (mutations[0][0], mutations[1][0]),
                            "wild_types": (mutations[0][1], mutations[1][1]),
                            "mutants": (mutations[0][2], mutations[1][2])})
    if not parsed_rows:
        raise ValueError("mutation list is empty")
    return {key: torch.tensor([row[key] for row in parsed_rows], dtype=torch.long)
            for key in ("positions", "wild_types", "mutants")}
