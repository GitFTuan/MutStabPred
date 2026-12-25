"""AdamW parameter groups and learning-rate scheduling."""
import torch

def build_optimizer(model,config):
    cfg=config["optimization"]; rates=cfg["learning_rates"]
    groups={"pretrained":[],"lora":[],"head":[]}
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        key="lora" if "lora_" in name.lower() else ("pretrained" if name.startswith(("fold.","inverse.")) and "lora_" not in name.lower() else "head")
        groups[key].append(p)
    params=[{"params":values,"lr":float(rates[name]),"group_name":name} for name,values in groups.items() if values]
    if not params: raise ValueError("SingleMutationModel has no trainable parameters")
    options=cfg.get("optimizer_parameters",{})
    return torch.optim.AdamW(params,lr=float(rates["head"]),weight_decay=float(cfg["weight_decay"]),
                             betas=tuple(options.get("betas",(.9,.999))),eps=float(options.get("epsilon",1e-8)),
                             amsgrad=bool(options.get("amsgrad",False)))

def build_scheduler(optimizer,config):
    cfg=config["optimization"]["scheduler"]
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode=cfg["mode"],factor=float(cfg["factor"]),
        patience=int(cfg["patience"]),threshold=float(cfg["threshold"]),threshold_mode=cfg["threshold_mode"],
        cooldown=int(cfg["cooldown"]),min_lr=float(cfg["minimum_learning_rate"]),eps=float(cfg["epsilon"]))