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
```

The package is `margo`; the distribution is `margo-st`. The implementation keeps
the original molecular and correction state-dictionary keys for checkpoint reuse.
See [migration notes](docs/MIGRATION.md) for compatibility and provenance.

## Data and Evaluation

Preprocessing is fitted on the training partition only. The selected gene order,
normalization statistics, spot IDs and split membership must be saved and reused.
H&E patches must match spot IDs. Histology features and expression are not
interchangeable. Existing experiments are not replaced by migration smoke tests.

Research software, not a clinically validated diagnostic tool.
