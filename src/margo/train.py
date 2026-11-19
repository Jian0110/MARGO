"""Shared CLI: explicit modality, unit-safe partitions, validation-only selection."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data import ManifestDataset
from .modalities import build_model


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    ds = ManifestDataset(args.manifest, args.modality, args.expression, args.contract)
    ix = {k: [i for i,r in enumerate(ds.rows) if r["split"] == k] for k in ["train", "val", "test"]}
    if not all(ix.values()):
        raise ValueError("Explicit nonempty train, val and test sets are required")
    classes = sorted({ds.rows[i]["label"] for i in ix["train"]})
    if classes != list(range(len(classes))) or len(classes) < 2:
        raise ValueError("Training labels must cover contiguous classes starting at zero")
    if any(r["label"] not in classes for r in ds.rows):
        raise ValueError("Validation/test contains unseen class")
    model = build_model(args.modality, len(classes),
                        ds.genes.shape[1] if ds.genes is not None else None,
                        ds.pathway_mask).to(device)
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory; existing runs are not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), actual_device=device, classes=len(classes),
                  manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest())
    (out/"config.json").write_text(json.dumps(config, indent=2))
    loaders = {k: DataLoader(Subset(ds, v), batch_size=args.batch_size,
                            shuffle=k == "train", num_workers=0) for k,v in ix.items()}
    counts = torch.bincount(torch.tensor([ds.rows[i]["label"] for i in ix["train"]]), minlength=len(classes)).float()
    weight = (counts.sum()/(len(classes)*counts)).sqrt()
    weight = (weight/weight.mean()).to(device)

    def forward(batch):
        return model(gene=batch["gene"].to(device) if "gene" in batch else None,
                     patch=batch["patch"].to(device) if "patch" in batch else None)

    def evaluate(split):
        model.eval()
        total, losses, predictions = 0, 0., []
        with torch.no_grad():
            for batch in loaders[split]:
                logits = forward(batch)["logits"]
                target = batch["label"].to(device)
                losses += F.cross_entropy(logits, target, reduction="sum").item()
                total += len(target)
                predictions.extend(zip(batch["index"].tolist(), logits.softmax(1).cpu().tolist()))
        return losses/total, predictions

    stages = ["anchor", "fusion"] if args.modality == "multimodal" else [args.modality]
    history = []
    for stage in stages:
        if args.modality == "multimodal":
            model.set_stage(stage)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=1e-4)
        best, ref, bad, saved = float("inf"), float("inf"), 0, None
        for epoch in range(1, args.epochs+1):
            model.train()
            total_loss, total = 0., 0
            for batch in loaders["train"]:
                opt.zero_grad()
                result = forward(batch)
                target = batch["label"].to(device)
                loss = F.cross_entropy(result["logits"], target, weight=weight)
                if stage == "fusion":
                    loss = loss + .25*F.cross_entropy(result["image_logits"], target, weight=weight) + .01*result["gate"].mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                opt.step()
                total_loss += loss.item()*len(target)
                total += len(target)
            val, _ = evaluate("val")
            if val < best:
                best = val
                saved = copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
            if epoch <= args.min_epochs or val < ref-1e-4:
                ref, bad = val, 0
            else:
                bad += 1
            history.append(dict(stage=stage, epoch=epoch, train_loss=total_loss/total, validation_CE=val))
            print(json.dumps(history[-1]), flush=True)
            if epoch >= args.min_epochs and bad >= args.patience:
                break
        model.load_state_dict(saved)
        torch.save(dict(model=saved, config=config, stage=stage), out/(stage+".pt"))
    # Test is read only after all validation-selected stages have finished.
    test_ce, predictions = evaluate("test")
    with (out/"test_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["spot_id", "truth", "unit"]+[f"prob_{i}" for i in classes])
        for i, prob in predictions:
            row = ds.rows[i]
            writer.writerow([row["spot_id"], row["label"], row["unit"]]+prob)
    with (out/"history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader();writer.writerows(history)
    (out/"acceptance.json").write_text(json.dumps(dict(
        passed=True, modality=args.modality, test_CE=test_ce,
        test_spots=len(predictions), selection="validation CE only",
        stages=stages, preprocessing_contract=ds.contract), indent=2))
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modality", choices=["gene", "image", "multimodal"], required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--expression")
    p.add_argument("--contract")
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min-epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not 1 <= args.min_epochs <= args.epochs or args.batch_size < 1 or args.patience < 1:
        p.error("Invalid epoch, patience or batch-size bounds")
    train(args)


if __name__ == "__main__":
    main()
