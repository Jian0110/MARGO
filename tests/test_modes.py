from argparse import Namespace
import csv
import json
import os

import numpy as np
from PIL import Image
import pytest
import torch

from margo.data import ManifestDataset
from margo.modalities import build_model
from margo.train import train


@pytest.fixture
def inputs(tmp_path):
    rng = np.random.default_rng(4)
    rows = []
    for i in range(18):
        split = "train" if i < 10 else "val" if i < 14 else "test"
        image = f"synthetic_{i}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(tmp_path/image)
        rows.append(dict(spot_id=f"s{i}", label=i % 2, split=split,
                         unit=split+"_unit", image_path=image))
    manifest = tmp_path/"manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    names = [f"g{i}" for i in range(24)]
    np.savez(tmp_path/"expression.npz", gene=rng.standard_normal((18, 24)).astype("float32"),
             spot_id=[r["spot_id"] for r in rows], gene_names=names,
             pathway_mask=np.zeros((50, 24), dtype="float32"))
    (tmp_path/"contract.json").write_text(json.dumps(dict(
        fit_split="train", gene_names=names,
        train_spot_ids=[r["spot_id"] for r in rows if r["split"] == "train"])))
    return tmp_path


@pytest.mark.parametrize("modality", ["gene", "image", "multimodal"])
def test_end_to_end(inputs, modality):
    args = Namespace(modality=modality, manifest=str(inputs/"manifest.csv"),
                     expression=str(inputs/"expression.npz") if modality != "image" else None,
                     contract=str(inputs/"contract.json") if modality != "image" else None,
                     output=str(inputs/modality), device=os.getenv("MARGO_TEST_DEVICE", "cpu"),
                     seed=0, epochs=1, min_epochs=1, patience=1, batch_size=4)
    model = train(args)
    result = json.loads((inputs/modality/"acceptance.json").read_text())
    assert result["passed"] and result["test_spots"] == 4
    assert (inputs/modality/"test_predictions.csv").is_file()
    if modality == "multimodal":
        assert all(not p.requires_grad for p in model.molecular.parameters())
    if modality == "image":
        assert not any("molecular" in key or "gate" in key for key in model.state_dict())


def test_bad_alignment(inputs):
    with np.load(inputs/"expression.npz") as z:
        arrays = {k:z[k] for k in z.files}
    arrays["spot_id"] = arrays["spot_id"][::-1]
    np.savez(inputs/"bad.npz", **arrays)
    with pytest.raises(ValueError, match="spot order"):
        ManifestDataset(inputs/"manifest.csv", "gene", inputs/"bad.npz", inputs/"contract.json")


def test_modes_require_real_inputs():
    image = build_model("image", 4)
    with pytest.raises(ValueError, match="RGB"):
        image()
    with pytest.raises(ValueError, match="require genes"):
        build_model("multimodal", 2)


def test_unit_leakage(inputs):
    manifest = inputs/"manifest.csv"
    rows = list(csv.DictReader(manifest.open()))
    rows[-1]["unit"] = "train_unit"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError, match="unit crosses"):
        ManifestDataset(manifest, "image")
