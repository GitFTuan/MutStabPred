"""Train the Single model."""
import argparse,json,math,os,random,sys
from pathlib import Path
from _project_paths import ROOT
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader,Sampler
from mutstabpred_final.config import load_config
from mutstabpred_final.data.single import SingleProteinDataset,collate_single_proteins
from mutstabpred_final.single.model import SingleMutationModel
from mutstabpred_final.training.optim import build_optimizer,build_scheduler
from mutstabpred_final.evaluation.metrics import evaluate_predictions

class ExactDistributedSampler(Sampler):
    """Seeded rank-strided sampler without padding or duplicated proteins."""
    def __init__(self,dataset,replicas,rank,seed=42): self.dataset=dataset; self.replicas=replicas; self.rank=rank; self.seed=seed; self.epoch=0
    def set_epoch(self,epoch): self.epoch=epoch
    def __iter__(self):
        g=torch.Generator().manual_seed(self.seed+self.epoch)
        return iter(torch.randperm(len(self.dataset),generator=g).tolist()[self.rank::self.replicas])
    def __len__(self): return max(0,(len(self.dataset)-self.rank+self.replicas-1)//self.replicas)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval()
    predictions=[]
    targets=[]
    ids=[]
    for batch in loader:
        predictions.append(model(batch).detach().cpu()); targets.append(batch["target"]); ids.extend(batch["protein_id"])
    return evaluate_predictions(torch.cat(predictions),torch.cat(targets),ids,bootstrap_samples=0)

def main():
    parser=argparse.ArgumentParser()
    args=parser.parse_args()
    cfg=load_config()
    seed=int(cfg["seed"]); seed_all(seed)
    train_cfg=cfg["optimization"]; data_cfg=cfg["data"]
    world=int(os.environ.get("WORLD_SIZE","1")); rank=int(os.environ.get("RANK","0")); local_rank=int(os.environ.get("LOCAL_RANK","0"))
    expected=int(train_cfg["distributed"]["world_size"])
    if world != expected: raise RuntimeError(f"launcher world_size={world} must equal contract world_size={expected}")
    if world>1 and not torch.distributed.is_initialized():
        backend="nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend,init_method="env://")
    distributed=world>1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank); device=torch.device("cuda",local_rank)
    else: device=torch.device("cpu")
    root=Path.cwd(); paths={k:root/v for k,v in (("train",data_cfg["train"]),("validation",data_cfg["validation"]),("test",data_cfg["test"]))}
    datasets={key:SingleProteinDataset(path) for key,path in paths.items()}
    sampler=ExactDistributedSampler(datasets["train"],world,rank,seed) if distributed else None
    loader=DataLoader(datasets["train"],batch_size=int(data_cfg["batch_size_proteins"]),shuffle=sampler is None,sampler=sampler,
                      num_workers=int(data_cfg["num_workers"]),collate_fn=collate_single_proteins)
    validation=DataLoader(datasets["validation"],batch_size=1,shuffle=False,num_workers=int(data_cfg["num_workers"]),collate_fn=collate_single_proteins)
    test=DataLoader(datasets["test"],batch_size=1,shuffle=False,num_workers=int(data_cfg["num_workers"]),collate_fn=collate_single_proteins)
    model=SingleMutationModel(config=cfg).to(device)
    wrapped=DistributedDataParallel(model,device_ids=[local_rank] if device.type=="cuda" else None,
         find_unused_parameters=bool(train_cfg["distributed"]["find_unused_parameters"])) if distributed else model
    optimizer=build_optimizer(model,cfg)
    scheduler=build_scheduler(optimizer,cfg)
    amp=device.type=="cuda" and train_cfg["precision"]=="amp_when_cuda_available"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    output=Path(train_cfg["output_dir"])
    if rank==0 and output.exists() and any(output.iterdir()): raise FileExistsError(f"refusing to write into non-empty output directory: {output}")
    if rank==0: output.mkdir(parents=True,exist_ok=True)
    if distributed: torch.distributed.barrier()
    best=-math.inf
    stale=0
    for epoch in range(int(train_cfg["epochs"])):
        if sampler: sampler.set_epoch(epoch)
        wrapped.train()
        join=wrapped.join() if distributed else None
        if join: join.__enter__()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            use_amp=amp
            with torch.autocast(device_type=device.type,enabled=use_amp):
                prediction=wrapped(batch); target=batch["target"].to(device)
                loss=torch.nn.functional.mse_loss(prediction,target,reduction="mean")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if join: join.__exit__(None,None,None)
        if distributed: torch.distributed.barrier()
        if rank==0:
            val=evaluate(model,validation,device)
            test_metrics=evaluate(model,test,device) if train_cfg["evaluate_test_each_epoch"] else None
            score=float(val["sample_micro"]["spearman"])
        else: val=test_metrics=None; score=0.0
        metric=torch.tensor([score],device=device,dtype=torch.float64)
        if distributed: torch.distributed.broadcast(metric,src=0)
        score=float(metric.item())
        if not math.isfinite(score): raise RuntimeError("validation SCC is non-finite; cannot select a checkpoint")
        scheduler.step(score)
        improved=score>best
        stale=0 if improved else stale+1
        if improved: best=score
        if rank==0 and improved:
            best=score
            state={"model_type":"production_single","model":model.state_dict(),"epoch":epoch+1,
                   "config":cfg,"metrics":val,"selection_metric":"spearman","selection_value":score,
                   "test_role":"adaptive_diagnostic","test_metrics":test_metrics,
                   "trainable_parameter_manifest":model.trainable_manifest()}
            torch.save(state,output/"best.pt")
            print(json.dumps({"epoch":epoch+1,"validation_spearman":score,"best_checkpoint":str(output/"best.pt")}),flush=True)
        if stale >= int(train_cfg["early_stopping_patience"]):
            if rank==0: print(json.dumps({"status":"early_stopped","epoch":epoch+1,"patience":20}),flush=True)
            break
    if distributed: torch.distributed.destroy_process_group()
if __name__=="__main__": 
    main()
