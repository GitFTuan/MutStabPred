"""Train the Double model."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from _project_paths import ROOT

from mutstabpred_final.double import (DecoderLoRAConfig, DoubleMutationModel,
                                      build_double_optimizer_groups, load_double_trainable_state)
from mutstabpred_final.data.double import DoubleProteins, assert_compatible_d1_caches, load_d1_structure_cache
from mutstabpred_final.single.checkpoint import load_single_backbone
from mutstabpred_final.evaluation.double_metrics import evaluation_report


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _atomic_torch(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _validate_config(config):
    if config.get("task") != {"mutation_type": "double", "target": "ddg", "unit": "kcal/mol",
                              "positive_means": "destabilizing"}:
        raise ValueError("Double production task differs from pinned Double DDG contract")
    training = config.get("optimization", {})
    required = {"maximum_epochs": 100, "loss": "mse", "early_stopping_enabled": True,
                "protein_loss_reduction": "sample_mean", "weight_decay": 0.01,
                "early_stopping_patience": 20, "evaluate_test_each_epoch": True,
                "test_role": "adaptive_diagnostic", "bootstrap_samples": 0}
    for key, expected in required.items():
        if training.get(key) != expected:
            raise ValueError(f"Double production optimization.{key} drift: {training.get(key)!r}")
    if config.get("seed") != 42 or config.get("data", {}).get("protein_batch_size") != 1 or config["data"].get("mutation_chunk_size") != 4096:
        raise ValueError("Double seed or protein/chunk batching differs from pinned contract")
    model = config.get("model", {})
    if (model.get("adapted_decoder_block") != 2 or model.get("decoder_layers") != 3 or
        model.get("upstream_checkpoint_sha256") != json.loads((ROOT / "checkpoints/release_manifest.json").read_text())["models"]["single"]["sha256"] or
        model.get("preserve_upstream_as_separate_checkpoint") is not True):
        raise ValueError("Double must adapt decoder block 2 of 3")
    lora = model.get("decoder_lora", {})
    if (lora.get("initialization") != "inherited_from_upstream_checkpoint_do_not_reinitialize" or
        (lora.get("rank"), lora.get("alpha"), lora.get("dropout"), lora.get("scale")) != (16, 16, 0.1, 1.0) or
        lora.get("bias") is not False or lora.get("base_weights_trainable") is not False or
        lora.get("base_biases_trainable") is not False or
        lora.get("targets") != ["W1", "W2", "W3", "dense.W_in", "dense.W_out"]):
        raise ValueError("Double decoder LoRA mapping/initialization contract drift")
    mutation = model.get("mutation_encoder", {})
    if (mutation.get("residue_dim"), mutation.get("adapter_bottleneck"),
        mutation.get("amino_acid_embedding_dim"), mutation.get("mutation_dim"),
        mutation.get("dropout"), mutation.get("feature_order")) != (
            256, 64, 32, 64, 0.1,
            ["normalized_residue", "wt_embedding", "mt_embedding", "mt_minus_wt_embedding"]):
        raise ValueError("Double mutation encoder contract drift")
    head = model.get("prediction_head", {})
    if (head.get("type") != "symmetric_pair_plus_site_contributions" or
        head.get("joint_ordering") != "average_forward_and_swapped_site_order" or
        head.get("final_formula") != "joint_mean_plus_site_i_plus_site_j" or
        head.get("single_reference_inputs") != {"diagnostic_only": True, "used_in_final_prediction": False}):
        raise ValueError("Double C2 prediction head behavior contract drift")
    if config.get("data", {}).get("structure_cache", {}).get("format") != "mutstabpred_double_structure_v1":
        raise ValueError("Double structure-cache format drift")
    if config.get("data", {}).get("mutation_position_indexing") != "zero_based_internal_from_one_based_notation":
        raise ValueError("Double mutation position indexing contract drift")
    if training.get("checkpoint_selection") != {"metric": "validation_sample_micro_spearman",
                                                  "direction": "max", "strict_improvement": True}:
        raise ValueError("Double checkpoint selection contract drift")
    if training.get("scheduler", {}).get("type") != "ReduceLROnPlateau" or training["scheduler"].get("monitor") != "validation_sample_micro_spearman" or training["scheduler"].get("mode") != "max":
        raise ValueError("Double scheduler contract drift")
    if training.get("learning_rates") != {"prediction_head": 0.0001, "decoder_lora": 0.0003}:
        raise ValueError("Double optimizer learning-rate groups drift")
    if (training.get("chunk_loss_weighting") != "chunk_sample_count_divided_by_total_protein_mutation_count" or
        training.get("optimizer_step_frequency") != "once_per_protein" or
        training.get("protein_order") != "seeded_torch_randperm_of_seed_plus_one_based_epoch"):
        raise ValueError("Double chunk-loss, optimizer-step, or protein-order contract drift")
    if training.get("optimizer") != "AdamW" or training.get("optimizer_parameters") != {
        "betas": [0.9, 0.999], "epsilon": 1e-8, "amsgrad": False}:
        raise ValueError("Double AdamW parameters drift")
    if training.get("precision") != "amp_when_cuda_available":
        raise ValueError("Double precision policy drift")
    if training.get("scheduler") != {
        "type": "ReduceLROnPlateau", "monitor": "validation_sample_micro_spearman", "mode": "max",
        "factor": 0.5, "patience": 5, "threshold": 0.0001, "threshold_mode": "rel",
        "cooldown": 0, "minimum_learning_rate": 0.000001, "epsilon": 0.00000001}:
        raise ValueError("Double scheduler settings drift")
    if config.get("evaluation") != {"bootstrap_samples": 0, "test_role": "adaptive_diagnostic",
                                    "classification_threshold": 0.0,
                                    "stabilizing_threshold": -0.5, "top_k": [10, 30]}:
        raise ValueError("Double evaluation contract drift")
    return training


def _move_protein(protein, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in protein.items()}


def _backward_protein(model, protein, chunk_size, scaler, use_amp):
    count = len(protein["mutation_positions"])
    if not count:
        raise ValueError("Double cache includes a protein with no double-mutant rows")
    encoded = model.encode(protein["sequence"], protein)
    total = 0.0
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        chunk = slice(start, stop)
        chunk_count = stop - start
        with torch.amp.autocast("cuda", enabled=use_amp):
            output = model.forward_encoded(encoded, protein, chunk)
            loss = F.mse_loss(output["double_prediction"], protein["double_target"][chunk],
                                reduction="mean") * (chunk_count / count)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite Double training loss")
        scaler.scale(loss).backward(retain_graph=stop < count)
        total += float(loss.detach())
    return total


@torch.no_grad()
def _evaluate(model, payload, device, chunk_size, config):
    model.eval()
    predictions, targets, row_indices = [], [], []
    for source in DoubleProteins(payload):
        protein = _move_protein(source, device)
        encoded = model.encode(protein["sequence"], protein)
        count = len(protein["mutation_positions"])
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            output = model.forward_encoded(encoded, protein, slice(start, stop))
            predictions.append(output["double_prediction"].float().cpu())
            targets.append(protein["double_target"][start:stop].float().cpu())
            row_indices.append(protein["row_indices"][start:stop].cpu())
    if not predictions:
        raise ValueError("Double evaluation cache contains no rows")
    order = torch.argsort(torch.cat(row_indices))
    prediction, target = torch.cat(predictions)[order], torch.cat(targets)[order]
    protein_ids = [str(row["protein_id"]) for row in payload["rows"]]
    report = evaluation_report(
        prediction, target, protein_ids, bootstrap_samples=0, seed=42,
        classification_threshold=0.0, stabilizing_threshold=-0.5,
        top_k=(10, 30), target_name="ddg")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/double.yaml")
    parser.add_argument("--single-checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    training = _validate_config(config)
    single_checkpoint = args.single_checkpoint or ROOT / config["model"]["upstream_checkpoint"]
    cache_dir = args.cache_dir or ROOT / config["data"]["structure_cache"]["train"].rsplit("/", 1)[0]
    if not single_checkpoint.is_absolute(): single_checkpoint = ROOT / single_checkpoint
    if not cache_dir.is_absolute(): cache_dir = ROOT / cache_dir
    caches = {split: load_d1_structure_cache(cache_dir / f"{split}.pt", split)
              for split in ("train", "validation", "test")}
    assert_compatible_d1_caches([caches[s] for s in ("train", "validation", "test")])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    backbone, single_receipt = load_single_backbone(ROOT, single_checkpoint, device)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    lora = config["model"]["decoder_lora"]
    model = DoubleMutationModel(backbone, DecoderLoRAConfig(
        rank=int(lora["rank"]), alpha=int(lora["alpha"]), dropout=float(lora["dropout"]))).to(device)
    names = model.configure_trainable_scope()
    optimizer = torch.optim.AdamW(
        build_double_optimizer_groups(model, config["optimization"]["learning_rates"]["prediction_head"],
                            config["optimization"]["learning_rates"]["decoder_lora"]),
        weight_decay=float(training["weight_decay"]))
    scheduler_config = training["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=scheduler_config["mode"], factor=float(scheduler_config["factor"]),
        patience=int(scheduler_config["patience"]), threshold=float(scheduler_config["threshold"]),
        threshold_mode=scheduler_config["threshold_mode"], cooldown=int(scheduler_config["cooldown"]),
        min_lr=[float(scheduler_config["minimum_learning_rate"])] * len(optimizer.param_groups),
        eps=float(scheduler_config["epsilon"]))
    use_amp = device.type == "cuda" and config["optimization"]["precision"] == "amp_when_cuda_available"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    resolved = {**config, "experiment_id": "double_finetuning",
                "single_checkpoint": single_receipt, "cache_provenance": {s: c["provenance"] for s, c in caches.items()},
                "trainable_parameter_names": names, "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "device": str(device), "test_role": "adaptive_diagnostic"}
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    last, best = output / "checkpoint/last.pt", output / "checkpoint/best.pt"
    if output.exists() and not args.resume and [item for item in output.iterdir() if item.name != "train.log"]:
        raise FileExistsError(f"refusing to overwrite Double output: {output}")
    start, best_value, best_epoch, stale, history = 1, -math.inf, None, 0, []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state.get("checkpoint_format") != "mutstabpred_double_training_v1" or state.get("config") != resolved:
            raise ValueError("Double resume checkpoint/config mismatch")
        load_double_trainable_state(model, state["trainable_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start = int(state["current_epoch"]) + 1
        best_value, best_epoch = float(state["best_validation_spearman"]), state["best_epoch"]
        stale, history = int(state["early_stopping_state"]["patience_counter"]), state["epoch_history"]
        _restore_rng(state["rng_states"])
    else:
        output.mkdir(parents=True, exist_ok=True)
        _atomic_json(output / "resolved_config.json", resolved)
    status = {"experiment": "double", "status": "running", "pid": os.getpid(),
              "last_epoch": start - 1, "best_epoch": best_epoch,
              "best_validation_spearman": best_value, "test_role": "adaptive_diagnostic"}
    _atomic_json(output / "status.json", status)
    dataset = DoubleProteins(caches["train"])
    for epoch in range(start, int(training["maximum_epochs"]) + 1):
        model.train()
        losses = []
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch))
        for protein_index in order.tolist():
            optimizer.zero_grad(set_to_none=True)
            protein = _move_protein(dataset[protein_index], device)
            losses.append(_backward_protein(model, protein, int(config["data"]["mutation_chunk_size"]),
                                            scaler, use_amp))
            scaler.step(optimizer)
            scaler.update()
        validation = _evaluate(model, caches["validation"], device,
                               int(config["data"]["mutation_chunk_size"]), config)
        value = float(validation["sample_micro"]["spearman"])
        improved = math.isfinite(value) and value > best_value
        scheduler.step(value)
        if improved: best_value, best_epoch, stale = value, epoch, 0
        else: stale += 1
        test = _evaluate(model, caches["test"], device, int(config["data"]["mutation_chunk_size"]), config)
        record = {"epoch": epoch, "train_loss": sum(losses) / len(losses),
                  "learning_rate": [group["lr"] for group in optimizer.param_groups],
                  "validation": validation, "test": test, "validation_improved": improved,
                  "best_epoch": best_epoch, "best_validation_spearman": best_value,
                  "early_stopping_counter": stale, "test_role": "adaptive_diagnostic"}
        history.append(record)
        state = {"checkpoint_format": "mutstabpred_double_training_v1",
                 "experiment": "double", "config": resolved,
                 "trainable_state_dict": {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad},
                 "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                 "scaler_state_dict": scaler.state_dict(), "rng_states": _rng_state(),
                 "current_epoch": epoch, "best_epoch": best_epoch,
                 "best_validation_spearman": best_value,
                 "early_stopping_state": {"patience": int(training["early_stopping_patience"]), "patience_counter": stale},
                 "epoch_history": history, "validation_metrics": validation,
                 "diagnostic_test_metrics": test}
        _atomic_torch(last, state)
        if improved: _atomic_torch(best, state)
        metric_path = output / "epoch_metrics.jsonl"
        temp_metrics = metric_path.with_suffix(".jsonl.tmp")
        temp_metrics.write_text("".join(json.dumps(item, allow_nan=True) + "\n" for item in history), encoding="utf-8")
        os.replace(temp_metrics, metric_path)
        status.update(last_epoch=epoch, best_epoch=best_epoch, best_validation_spearman=best_value,
                      early_stopping_counter=stale)
        _atomic_json(output / "status.json", status)
        if args.stop_after_epoch == epoch:
            status["status"] = "interrupted"; _atomic_json(output / "status.json", status); return 0
        if stale >= int(training["early_stopping_patience"]): break
    status["status"] = "trained"
    _atomic_json(output / "status.json", status)
    return 0


if __name__ == "__main__":
    main()
