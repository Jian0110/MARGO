"""Manifest-based aligned inputs for standalone or multimodal experiments."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class ManifestDataset(Dataset):
    """Expression must already follow a saved train-fitted preprocessing contract."""

    def __init__(self, manifest, modality, expression=None, contract=None):
        self.path = Path(manifest).resolve()
        self.modality = modality
        with self.path.open(newline="") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError("Empty manifest")
        for row in self.rows:
            if not {"spot_id", "label", "split", "unit"}.issubset(row):
                raise ValueError("Manifest needs spot_id, label, split and unit")
            row["label"] = int(row["label"])
            if row["label"] < 0 or row["split"] not in {"train", "val", "test"}:
                raise ValueError("Invalid label or split")
        ids = [r["spot_id"] for r in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate spot IDs")
        # Refuse image/spot leakage across partitions within the stated unit.
        units = {}
        image_splits = {}
        for row in self.rows:
            units.setdefault(row["unit"], set()).add(row["split"])
            if modality != "gene":
                if not row.get("image_path"):
                    raise ValueError("Image-bearing modes need image_path")
                p = Path(row["image_path"])
                p = (self.path.parent/p).resolve() if not p.is_absolute() else p.resolve()
                if not p.is_file():
                    raise ValueError(f"Missing image: {p}")
                if p in image_splits and image_splits[p] != row["split"]:
                    raise ValueError("Same image appears in multiple partitions")
                image_splits[p] = row["split"]
                row["image_path"] = str(p)
        if any(len(v) != 1 for v in units.values()):
            raise ValueError("A unit crosses train/val/test; use patient/slide-safe units")
        self.genes = None
        self.pathway_mask = None
        self.contract = None
        if modality != "image":
            if expression is None or contract is None:
                raise ValueError("Expression and preprocessing contract are required")
            self.contract = json.loads(Path(contract).read_text())
            if self.contract.get("fit_split") != "train":
                raise ValueError("Preprocessing must be fitted on train only")
            train_ids = sorted(r["spot_id"] for r in self.rows if r["split"] == "train")
            if sorted(self.contract.get("train_spot_ids", [])) != train_ids:
                raise ValueError("Preprocessing contract train IDs differ from manifest")
            with np.load(expression, allow_pickle=False) as z:
                if ids != z["spot_id"].astype(str).tolist():
                    raise ValueError("Expression spot order differs from manifest")
                self.genes = torch.from_numpy(z["gene"].astype(np.float32).copy())
                self.pathway_mask = torch.from_numpy(z["pathway_mask"].astype(np.float32).copy())
                names = z["gene_names"].astype(str).tolist()
            if self.genes.ndim != 2 or len(self.genes) != len(ids):
                raise ValueError("Invalid expression dimensions")
            if names != self.contract.get("gene_names") or len(names) != self.genes.shape[1]:
                raise ValueError("Gene order differs from preprocessing contract")
            if self.pathway_mask.shape != (50, len(names)):
                raise ValueError("Hallmark mask must have 50 rows and one column per gene")
            if not torch.isfinite(self.genes).all() or not torch.isfinite(self.pathway_mask).all():
                raise ValueError("Nonfinite expression or mask")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        result = {"label": torch.tensor(self.rows[i]["label"]), "index": i}
        if self.genes is not None:
            result["gene"] = self.genes[i]
        if self.modality != "gene":
            with Image.open(self.rows[i]["image_path"]) as image:
                array = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)).copy()
            patch = torch.from_numpy(array).permute(2, 0, 1).float()/255
            mean = torch.tensor([.485, .456, .406])[:, None, None]
            std = torch.tensor([.229, .224, .225])[:, None, None]
            result["patch"] = (patch-mean)/std
        return result
