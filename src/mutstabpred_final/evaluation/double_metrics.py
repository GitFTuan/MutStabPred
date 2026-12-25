"""Selected Double DDG metrics without bootstrap or alternate task branches."""
import math
from collections import defaultdict

import torch
from mutstabpred_final.evaluation.metrics import performance_metrics


def _nanmean(values):
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan


def _groups(protein_ids):
    result = defaultdict(list)
    for index, protein_id in enumerate(protein_ids): result[str(protein_id)].append(index)
    return result


def _protein_macro(prediction, target, protein_ids):
    groups = _groups(protein_ids)
    rows = [performance_metrics(prediction[idx], target[idx]) for idx in groups.values()]
    result = {name: _nanmean([float(row[name]) for row in rows]) for name in rows[0]} if rows else {}
    return result


def _retrieval(prediction, target, protein_ids, threshold, top_k):
    groups, per_k = _groups(protein_ids), defaultdict(list)
    for indices in groups.values():
        pred, truth = prediction[indices], target[indices]
        positives = truth <= threshold
        if len(indices) <= 1 or not positives.any(): continue
        relevance = (threshold - truth).clamp_min(0)
        order, ideal = torch.argsort(pred), torch.argsort(relevance, descending=True)
        for requested_k in top_k:
            k = min(int(requested_k), len(indices)); selected = order[:k]
            hits = int(positives[selected].sum())
            discounts = 1 / torch.log2(torch.arange(k, dtype=torch.float32) + 2)
            dcg, ideal_dcg = (relevance[selected] * discounts).sum(), (relevance[ideal[:k]] * discounts).sum()
            per_k[requested_k].append({"recall": hits/int(positives.sum()),
                "ndcg": float(dcg/ideal_dcg) if ideal_dcg > 0 else math.nan})
    return {f"top_{k}": {**{key: _nanmean([row[key] for row in rows]) for key in ("recall", "ndcg")},
                          "evaluated_proteins": len(rows)} for k, rows in ((k, per_k[k]) for k in top_k)}


def evaluation_report(prediction, target, protein_ids, bootstrap_samples=0, confidence=0.95,
                      seed=42, classification_threshold=0.0,
                      stabilizing_threshold=-0.5,
                      top_k=(10, 30), target_name="ddg"):
    if target_name != "ddg":
        raise ValueError("Double production evaluation is fixed to DDG")
    if bootstrap_samples != 0:
        raise ValueError("Double production bootstrap_samples must remain 0")
    if classification_threshold != 0.0 or stabilizing_threshold != -0.5 or tuple(top_k) != (10, 30):
        raise ValueError("manuscript thresholds are classification ddg < 0, retrieval ddg <= -0.5, k=(10,30)")
    prediction = prediction.detach().float().cpu().flatten()
    target = target.detach().float().cpu().flatten()
    if prediction.numel() != target.numel() or not prediction.numel():
        raise ValueError("prediction and target must be non-empty and have equal length")
    if len(protein_ids) != prediction.numel():
        raise ValueError("protein_ids must match the number of predictions")
    return {
        "definitions": {
            "ddg_unit": "kcal/mol", "positive_ddg": "destabilizing",
            "classification_positive": "ddg < 0",
            "classification_score": "-predicted_ddg", "aupr_method": "average_precision",
            "retrieval_positive": f"ddg <= {stabilizing_threshold}",
            "retrieval_order": "predicted_ddg_ascending",
            "ndcg_relevance": "max(-0.5 - experimental_ddg, 0)",
            "ndcg_gain": "linear", "ndcg_discount": "1/log2(rank+1)",
        },
        "sample_micro": performance_metrics(prediction, target),
        "protein_macro": _protein_macro(prediction, target, protein_ids),
        "stabilizing_retrieval": _retrieval(prediction, target, protein_ids, stabilizing_threshold, top_k),
        "counts": {"samples": prediction.numel(), "proteins": len(set(protein_ids))},
    }
