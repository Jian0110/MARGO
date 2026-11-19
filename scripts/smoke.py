"""Synthetic technical smoke, not biological performance evidence."""
import argparse
from argparse import Namespace
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from margo.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.025, 0)
    with tempfile.TemporaryDirectory(prefix="margo_smoke_") as directory:
        root = Path(directory)
        rng = np.random.default_rng(0)
        rows = []
        for i in range(18):
            split = "train" if i < 10 else "val" if i < 14 else "test"
            path = f"synthetic_{i}.png"
            Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(root/path)
            rows.append(dict(spot_id=f"s{i}", label=i % 2, split=split, unit=split, image_path=path))
        with (root/"manifest.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        names = [f"synthetic_gene_{i}" for i in range(24)]
        np.savez(root/"expression.npz", gene=rng.standard_normal((18, 24)).astype("float32"),
                 spot_id=[r["spot_id"] for r in rows], gene_names=names,
                 pathway_mask=np.zeros((50, 24), dtype="float32"))
        (root/"contract.json").write_text(json.dumps(dict(
            fit_split="train", gene_names=names,
            train_spot_ids=[r["spot_id"] for r in rows if r["split"] == "train"])))
        passed = []
        for mode in ["gene", "image", "multimodal"]:
            train(Namespace(modality=mode, manifest=str(root/"manifest.csv"),
                            expression=str(root/"expression.npz") if mode != "image" else None,
                            contract=str(root/"contract.json") if mode != "image" else None,
                            output=str(root/mode), device=args.device, seed=0,
                            epochs=1, min_epochs=1, patience=1, batch_size=4))
            acceptance = json.loads((root/mode/"acceptance.json").read_text())
            assert acceptance["passed"] and acceptance["test_spots"] == 4
            passed.append(mode)
        print(json.dumps(dict(passed=True, technical_smoke_only=True,
                              device=args.device, modalities=passed, torch=torch.__version__)))


if __name__ == "__main__":
    main()
