"""Predict a Single landscape or a specified set of substitutions."""
import argparse
import json
from pathlib import Path
from _project_paths import ROOT
import torch
from mutstabpred_final.config import load_config
from mutstabpred_final.single.model import SingleMutationModel
from mutstabpred_final.single.head import AMINO_ACIDS, AA_INDEX
from mutstabpred_final.data.single import validate_record
from mutstabpred_final.tools.checkpoint import convert_state_dict


def prepare_request(request, mode):
    sequence = str(request["wt_sequence"]).upper()
    if not sequence or any(aa not in AMINO_ACIDS for aa in sequence):
        raise ValueError("wt_sequence must contain only the 20 standard amino acids")
    protein_id = str(request.get("protein_id", "input"))
    if mode == "landscape":
        if request.get("mutations"):
            raise ValueError("landscape input must omit mutations; use --mode mutations for specified replacements")
        mutations = [{"position": i, "wt": wt, "mt": aa}
                     for i, wt in enumerate(sequence) for aa in AMINO_ACIDS]
    else:
        mutations = request.get("mutations")
        if not isinstance(mutations, list) or not mutations:
            raise ValueError("mutations mode requires a non-empty mutations list")
        for mutation in mutations:
            validate_record({"wt_sequence": sequence, "mutations": [mutation], "target_ddg": 0.0})
    return protein_id, sequence, mutations


@torch.no_grad()
def predict(model, request, mode):
    protein_id, sequence, mutations = prepare_request(request, mode)
    # Encode the WT protein once; both modes use the same prediction map.
    landscape = model.landscape([sequence])["prediction_landscape"][0].detach().cpu()
    if tuple(landscape.shape) != (len(sequence), 20):
        raise ValueError("Single landscape shape must be [L, 20]")
    return [{"protein_id": protein_id, "wt_sequence": sequence,
             "mutation": mutation,
             "predicted_ddg": float(landscape[int(mutation["position"]), AA_INDEX[str(mutation["mt"]).upper()]]),
             "unit": "kcal/mol"} for mutation in mutations]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("landscape", "mutations"), default="mutations")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    request = json.loads(args.input.read_text(encoding="utf-8"))
    prepare_request(request, args.mode)
    model = SingleMutationModel(config=load_config())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(convert_state_dict(checkpoint.get("model", checkpoint), model.state_dict()), strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    result = predict(model, request, args.mode)
    text = json.dumps(result, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
