"""Manuscript regression and stabilizing-mutation classification metrics."""
import math
import torch

def _average_ranks(values):
    order=torch.argsort(values,stable=True)
    ranks=torch.empty_like(values,dtype=torch.float32)
    sorted_values=values[order]
    start=0
    while start<values.numel():
        end=start+1
        while end<values.numel() and sorted_values[end]==sorted_values[start]: end+=1
        ranks[order[start:end]]=(start+end-1)/2; start=end
    return ranks

def regression_metrics(prediction,target):
    pred=prediction.detach().float().cpu().flatten()
    truth=target.detach().float().cpu().flatten()
    if not pred.numel() or pred.numel()!=truth.numel(): raise ValueError("predictions and targets must be non-empty and equal length")
    if not torch.isfinite(pred).all() or not torch.isfinite(truth).all():
        raise ValueError("predictions and targets must be finite")
    err=pred-truth
    result={"mae":err.abs().mean().item(),"rmse":err.square().mean().sqrt().item()}
    if pred.numel()>1 and pred.std()>0 and truth.std()>0:
        result["pearson"]=torch.corrcoef(torch.stack([pred,truth]))[0,1].item()
        result["spearman"]=torch.corrcoef(torch.stack([_average_ranks(pred),_average_ranks(truth)]))[0,1].item()
    else: result.update(pearson=math.nan,spearman=math.nan)
    return result

def evaluate_predictions(prediction,target,protein_ids,bootstrap_samples=0,seed=42):
    if bootstrap_samples != 0: raise ValueError("bootstrap_samples must remain 0")
    prediction=prediction.detach().float().cpu().flatten()
    target=target.detach().float().cpu().flatten()
    if len(protein_ids)!=target.numel(): raise ValueError("protein_ids must match predictions")
    result={"n":int(target.numel()),"sample_micro":performance_metrics(prediction,target),"protein_macro":{},
            "definitions":{"classification_positive":"ddg < 0", "classification_score":"-predicted_ddg",
                           "aupr_method":"average_precision"}}
    groups={}
    for i,pid in enumerate(protein_ids): groups.setdefault(str(pid),[]).append(i)
    result["n_proteins"]=len(groups)
    if groups:
        per=[performance_metrics(prediction[idx],target[idx]) for idx in groups.values()]
        result["protein_macro"]={key:sum(row[key] for row in per if math.isfinite(row[key]))/sum(math.isfinite(row[key]) for row in per) if any(math.isfinite(row[key]) for row in per) else math.nan for key in per[0]}
    return result

def _binary_auroc(score, positive):
    positive_count, negative_count = int(positive.sum()), int((~positive).sum())
    ranks = _average_ranks(score) + 1
    return float((ranks[positive].sum() - positive_count * (positive_count + 1) / 2) /
                 (positive_count * negative_count))

def _average_precision(score, positive):
    order = torch.argsort(score, descending=True, stable=True)
    scores, labels = score[order], positive[order].float()
    total = float(labels.sum())
    cumulative, average_precision, previous_recall, start = 0.0, 0.0, 0.0, 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and scores[end] == scores[start]: end += 1
        cumulative += float(labels[start:end].sum())
        recall, precision = cumulative / total, cumulative / end
        average_precision += (recall - previous_recall) * precision
        previous_recall, start = recall, end
    return average_precision

def classification_metrics(prediction,target):
    prediction=prediction.detach().float().cpu().flatten()
    target=target.detach().float().cpu().flatten()
    if prediction.numel()!=target.numel() or not target.numel():
        raise ValueError("predictions and targets must be non-empty and equal length")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("predictions and targets must be finite")
    positive=target < 0
    positives,negatives=int(positive.sum()),int((~positive).sum())
    return {"cls_auroc":_binary_auroc(-prediction,positive) if positives and negatives else math.nan,
            "cls_auprc":_average_precision(-prediction,positive) if positives else math.nan}

def performance_metrics(prediction,target):
    return {**regression_metrics(prediction,target),**classification_metrics(prediction,target)}
