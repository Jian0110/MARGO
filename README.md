# MARGO

**Identifying tissue regions in spatial transcriptomics with or without matched H&E**

MARGO is a supervised PyTorch model for assigning a tissue label to each
spatial transcriptomics spot. It supports binary localization (for example,
tumor versus non-tumor) and multiclass annotation of predefined tissue regions.
Gene expression alone is sufficient for prediction. When matched histology
is available, a second training stage learns how to adjust the molecular prediction.

[Framework](#framework) · [Quick start](#quick-start) · [Inputs](#inputs) · [Training](#training) · [Version history](#version-history)

## Framework

[![MARGO Figure 1: input modes, two-stage learning and spatial tissue predictions](docs/assets/Figure1.png)](docs/assets/Figure1.png)

**Figure 1.** (a) Gene-only and multimodal inputs. (b) Molecular learning
and optional H&E refinement. (c) Spatial predictions in BRCA, LUAD and RCC.

**Stage I: complementary molecular evidence.** Both branches read the same
selected genes. The query encoder uses 50 learned queries to aggregate gene
tokens. Self-attention models interactions among queries before pooling and
classification. A parallel MLP reads the expression vector directly. Adding
their class logits gives `g = query_logits + direct_logits`. Gene-only inference
stops here.

The encoder adds `2 * pathway_mask` to attention scores before softmax.
This Hallmark-derived bias does not exclude other genes. Learned query
representations are not measurements of pathway activity.

**Stage II: optional multimodal fusion.** The molecular branch is frozen.
A CNN encodes each matched H&E patch into features `h`. The image branch
predicts a class-specific residual, while the pooled molecular features `e`
and image features determine a scalar weight for each spot:

```text
a = 0.3 * sigmoid(MLP(concat(e, h)))
z = g + a * r(h)
```

The constant 0.3 bounds the gate, not the magnitude of the correction.
The separate image-only baseline does not use either molecular branch.

## Quick start

Install from the repository root. The distribution is `margo-st`; import it as
`margo`. Conda manages the environment and dependencies. The editable install
registers this local project without resolving dependencies a second time.

```bash
git clone https://github.com/Jian0110/MARGO.git
cd MARGO
conda create -n margo -c conda-forge python=3.11 pytorch numpy pillow pytest pip "setuptools>=68" wheel -y
conda run -n margo python -m pip install --no-deps --no-build-isolation -e .
conda run -n margo python -m pytest -q tests/test_model.py tests/test_modes.py
conda run -n margo python scripts/smoke.py --device cpu
conda run -n margo python -m margo.train --help
```

The smoke test runs all three modes on synthetic inputs. Look for
`"passed": true`. This checks execution, not biological performance.
Use `--device mps` or `--device cuda` only with a compatible PyTorch build.

## Inputs

| Mode | Required input | Training |
| --- | --- | --- |
| `multimodal` | Selected gene expression and aligned H&E patches | Molecular anchor, then frozen-anchor fusion |
| `gene` | Selected gene expression only | Molecular anchor only |
| `image` | Labeled H&E patches only | Standalone CNN, projection and classifier |

Example manifest (illustrative rows only; include all classes in training):

```csv
spot_id,label,split,unit,image_path
P01_A,0,train,P01,patches/P01_A.png
P02_B,1,train,P02,patches/P02_B.png
P03_C,0,val,P03,patches/P03_C.png
P04_D,1,test,P04,patches/P04_D.png
```

Use unique spot IDs and integer labels starting at zero with no gaps.
Omit `image_path` for gene-only runs. Labels are training and evaluation
targets, not inference features.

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

## Training

Replace the example paths with your prepared files. Use a new or empty
output directory for each run. The seed below is illustrative.

```bash
# Gene expression only
conda run -n margo python -m margo.train --modality gene \
  --manifest spots.csv --expression expression.npz --contract preprocessing.json \
  --seed 0 --output results/gene_run

# Gene expression and aligned H&E patches
conda run -n margo python -m margo.train --modality multimodal \
  --manifest spots.csv --expression expression.npz --contract preprocessing.json \
  --seed 0 --output results/joint_run

# Standalone H&E baseline
conda run -n margo python -m margo.train --modality image \
  --manifest patches.csv --seed 0 --output results/he_run
```

Default per-stage budget: at most 50 epochs, minimum 10, patience 15 on unweighted
validation CE with min delta 1e-4. Training CE uses train-only square-root inverse
class-frequency weights. Test predictions are exported after stage selection.
The portable trainer is a new runner, not a claim of exact replay of historical
experiments (which used their recorded microbatch/accumulation and kernel settings).

### Outputs

| File | Contents |
| --- | --- |
| `config.json` | Run configuration |
| `<stage>.pt` | Selected checkpoint for each training stage |
| `history.csv` | Training and validation history |
| `test_predictions.csv` | Spot ID, true label, unit and per-class probabilities |
| `acceptance.json` | Run checks |

Join predictions to the original spatial coordinates by `spot_id` for plotting.
The trainer does not discover unknown anomaly classes or extract tissue
patches from whole-slide images.

## Version history

| Git revision | Changes |
| --- | --- |
| [v20261230](https://github.com/Jian0110/MARGO/tree/v20261230) · `28a6f4d` | Explicit gene-only and H&E-only training alongside multimodal training, with aligned manifest inputs. Python package version: `0.2.0`. |
| [c7672d5](https://github.com/Jian0110/MARGO/commit/c7672d5) | Checkpoint-compatible molecular and correction modules and migration verification. |

See [migration notes](docs/MIGRATION.md) for checkpoint compatibility.
The Git tag identifies a repository snapshot, not a package version on PyPI.

## License

See [LICENSE](LICENSE). Research use: MARGO is not a clinically validated diagnostic tool.
