"""Evaluate Single mutation predictions."""
import argparse,json
from pathlib import Path


import torch
from torch.utils.data import DataLoader
from mutstabpred_final.config import load_config
from mutstabpred_final.data.single import SingleProteinDataset,collate_single_proteins
from mutstabpred_final.evaluation.metrics import evaluate_predictions
from mutstabpred_final.single.model import SingleMutationModel
from mutstabpred_final.tools.checkpoint import convert_state_dict

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",type=Path,required=True); p.add_argument("--data-mode",choices=("single",),default="single"); p.add_argument("--data",type=Path,default=None); p.add_argument("--output",type=Path,default=None); p.add_argument("--bootstrap-samples",type=int,default=None)
    a=p.parse_args(); cfg=load_config(); split=a.data or Path(cfg["data"]["test"])
    samples=cfg["optimization"]["bootstrap_samples"] if a.bootstrap_samples is None else a.bootstrap_samples
    model=SingleMutationModel(config=cfg)
    checkpoint=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    state=convert_state_dict(checkpoint.get("model",checkpoint),model.state_dict())
    model.load_state_dict(state,strict=True); device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    dataset=SingleProteinDataset(split); loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=int(cfg["data"]["num_workers"]),collate_fn=collate_single_proteins)
    pred=[]
    truth=[]
    ids=[]
    with torch.no_grad():
        for batch in loader: pred.append(model(batch).cpu()); truth.append(batch["target"]); ids.extend(batch["protein_id"])
    result=evaluate_predictions(torch.cat(pred),torch.cat(truth),ids,int(samples),int(cfg["seed"]))
    result.update(split=str(split),bootstrap_samples=int(samples),checkpoint=str(a.checkpoint))
    text=json.dumps(result,indent=2,allow_nan=True)
    if a.output:
        if a.output.exists(): raise FileExistsError(f"refusing to overwrite output: {a.output}")
        a.output.write_text(text+"\n",encoding="utf-8")
    else: print(text)
if __name__=="__main__":
    main()