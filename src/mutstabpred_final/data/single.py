"""Megascale single-mutant records grouped by WT protein, preserving source row order."""
import json
from collections import OrderedDict
from pathlib import Path
import torch
from torch.utils.data import Dataset
from ..single.backbones import ALPHABET

AA_INDEX={aa:i for i,aa in enumerate(ALPHABET)}

def validate_record(row):
    sequence=str(row["wt_sequence"]).upper()
    if not sequence: raise ValueError("wild-type sequence cannot be empty")
    for mutation in row["mutations"]:
        position=int(mutation["position"]); wt=str(mutation["wt"]).upper(); mt=str(mutation["mt"]).upper()
        if position < 0 or position >= len(sequence): raise ValueError(f"mutation position {position} outside sequence length {len(sequence)}")
        if sequence[position] != wt: raise ValueError(f"wild-type mismatch at zero-based position {position}: record={wt}, sequence={sequence[position]}")
        if wt not in AA_INDEX or mt not in AA_INDEX: raise ValueError(f"unsupported amino acid in mutation {mutation}")
        if len(row["mutations"]) != 1: raise ValueError("single data accepts one substitution per row")
    target=row.get("target_ddg")
    if target is None: raise ValueError("single record has no target_ddg")
    return sequence

class SingleProteinDataset(Dataset):
    """One item per (protein_id, WT sequence), with all rows retained in input order."""
    def __init__(self, path):
        self.path=Path(path)
        groups=OrderedDict()
        seen={}
        with self.path.open(encoding="utf-8") as stream:
            for line_number,line in enumerate(stream,1):
                if not line.strip(): continue
                row=json.loads(line)
                sequence=validate_record(row)
                pid=str(row["protein_id"])
                if pid in seen and seen[pid] != sequence: raise ValueError(f"protein {pid} has inconsistent WT sequences")
                seen[pid]=sequence
                groups.setdefault((pid,sequence),[]).append(row)
        self.groups=[(pid,seq,rows) for (pid,seq),rows in groups.items()]
    def __len__(self): return len(self.groups)
    def __getitem__(self,index):
        pid,sequence,rows=self.groups[index]
        return {"protein_id":pid,"wt_sequence":sequence,"samples":rows}

def collate_single_proteins(groups):
    samples=[sample for group in groups for sample in group["samples"]]
    if not groups: raise ValueError("cannot collate an empty protein batch")
    return {
        "encoded_protein_id":[group["protein_id"] for group in groups],
        "wt_sequence":[group["wt_sequence"] for group in groups],
        "mutations":[sample["mutations"][0] for sample in samples],
        "protein_index":[group_index for group_index,group in enumerate(groups) for _ in group["samples"]],
        "protein_id":[str(sample["protein_id"]) for sample in samples],
        "target":torch.tensor([float(sample["target_ddg"]) for sample in samples],dtype=torch.float32),
        "samples_per_protein":[len(group["samples"]) for group in groups],
    }
