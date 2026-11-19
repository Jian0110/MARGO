# MARGO

MARGO is a gene-anchored multimodal classifier for spatial transcriptomic regions.
The molecular anchor combines Hallmark-guided query attention with a direct MLP
readout of the **same selected gene vector**. An H&E branch learns a gated
class-logit residual while the molecular anchor is frozen.

## Training Stages

1. Train the molecular anchor using spot-level class labels.
2. Freeze the molecular anchor and train the H&E encoder, residual head and gate.

The gate is one scalar per spot: `a = 0.3 * sigmoid(MLP([e, h]))`.
The final logits are the molecular logits plus `a * image_residual`.
The bound constrains the gate, not the absolute residual magnitude.
Labels supervise losses only, and are not model inputs at inference.

## Install and Verify

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/smoke.py --device cpu
```

The package is `margo`; the distribution is `margo-st`. The implementation keeps
the original molecular and correction state-dictionary keys for checkpoint reuse.
See [migration notes](docs/MIGRATION.md) for compatibility and provenance.

## Explicit Modality Inputs

| Mode | Required input | Training |
| --- | --- | --- |
| `multimodal` | Selected gene expression and aligned H&E patches | Molecular anchor, then frozen-anchor fusion |
| `gene` | Selected gene expression only | Molecular anchor only |
| `image` | Labeled H&E patches only | Standalone CNN, projection and classifier |

Image-only mode requires no expression matrix or Hallmark mask. It is a new
standalone training configuration, not missing-gene inference through a previously
trained multimodal checkpoint. Single-modality efficacy must be evaluated separately.

```bash
python -m margo.train --modality image --manifest patches.csv --output results/he_run
python -m margo.train --modality gene --manifest spots.csv --expression expression.npz --contract preprocessing.json --output results/gene_run
python -m margo.train --modality multimodal --manifest spots.csv --expression expression.npz --contract preprocessing.json --output results/joint_run
```

The manifest needs `spot_id,label,split,unit`; image-bearing modes also need
`image_path` (relative paths resolve from the manifest directory). Use `unit` for
patient IDs when known, otherwise slide IDs and report cross-slide evaluation.
Do not share a unit between train, val and test. Images are RGB patches resized to
64 x 64 and normalized using the fixed ImageNet channel constants. This is not a
whole-slide segmentation or patch extraction pipeline.

Gene NPZ keys are `gene`, `spot_id`, `gene_names`, and `pathway_mask` (50 x G).
The preprocessing JSON must contain `fit_split: "train"`, matching `gene_names`
and `train_spot_ids`. This checks declared alignment and provenance; it does not
independently prove how an external expression matrix was generated. Do not pass
raw counts or globally standardized values as if they satisfied this contract.

Default per-stage budget: at most 50 epochs, minimum 10, patience 15 on unweighted
validation CE with min delta 1e-4. Training CE uses train-only square-root inverse
class-frequency weights. Test predictions are exported after stage selection.
The portable trainer is a new runner, not a claim of exact replay of historical
experiments (which used their recorded microbatch/accumulation and kernel settings).

The smoke script uses synthetic inputs only. Use `--device mps` on Apple Silicon
or `--device cuda` on a suitable GPU to verify a real training step per modality.
It is not evidence of classification performance on biological data.

## Data and Evaluation

Preprocessing is fitted on the training partition only. The selected gene order,
normalization statistics, spot IDs and split membership must be saved and reused.
H&E patches must match spot IDs. Histology features and expression are not
interchangeable. Existing experiments are not replaced by migration smoke tests.

Research software, not a clinically validated diagnostic tool.
