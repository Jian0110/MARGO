# MARGO Migration

The public API is `margo.MARGO`. The current formal architecture is the
Hallmark-query / direct-readout molecular anchor and frozen-anchor H&E correction,
not the earlier SurvPath-style experimental implementation.

Historical experiment directories, logs, data and checkpoints remain unchanged.
Old project paths are retained as compatibility symbolic links after directory
renaming. Historical names inside immutable experiment records are provenance,
not active project branding. Third-party baseline sources keep their own names.

The refactored `Molecular` and `Correction` modules preserve state-dictionary
names and tensor shapes from the formal worker. Migration verification compares
forward outputs and gradients against that worker on identical inputs and weights.
No disease-trained parameters are transferred between datasets by migration.

Checkpoints saved with `torch.save` must only be loaded from trusted sources.
The repository intentionally excludes datasets, private server configuration,
trained weights, historical caches and logs.
