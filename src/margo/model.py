"""Formal MARGO architecture with checkpoint-compatible submodule names."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Molecular(nn.Module):
    """Pathway queries and direct readout access the same selected genes."""

    def __init__(self, n, mask, c, arm="joint"):
        super().__init__()
        if mask.shape != (50, n):
            raise ValueError("Hallmark mask must have shape (50, n_genes)")
        if arm not in {"joint", "control", "mlp_only"}:
            raise ValueError("Unknown molecular arm")
        self.identity = nn.Parameter(torch.randn(n, 32) * .02)
        self.value = nn.Parameter(torch.randn(n, 32) * .02)
        self.query = nn.Parameter(torch.randn(50, 32) * .02)
        self.register_buffer("prior", mask * 2)
        self.interaction = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=.1, batch_first=True)
        self.head = nn.Linear(32, c)
        self.arm = arm
        self.readout = nn.Sequential(
            nn.Linear(n, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, c))
        if arm == "joint":
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)

    def embedding(self, x):
        tokens = self.identity[None] + x[:, :, None] * self.value[None]
        attention = torch.softmax(
            torch.einsum("pd,bgd->bpg", F.normalize(self.query, dim=-1),
                         F.normalize(tokens, dim=-1)) * math.sqrt(32)
            + self.prior, dim=-1)
        return self.interaction(
            torch.einsum("bpg,bgd->bpd", attention, tokens)).mean(1)

    def forward(self, x):
        if self.arm == "mlp_only":
            return self.readout(x)
        logits = self.head(self.embedding(x))
        return logits + self.readout(x) if self.arm == "joint" else logits


class Correction(nn.Module):
    """H&E features generate a bounded scalar gate and class-logit residual."""

    def __init__(self, c):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GELU())
        self.emb = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128),
                                 nn.GELU(), nn.Dropout(.1))
        self.image_head = nn.Linear(128, c)
        self.residual_head = nn.Linear(128, c)
        self.gate = nn.Sequential(
            nn.Linear(160, 64), nn.GELU(), nn.Dropout(.1),
            nn.Linear(64, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -3.)

    def image_features(self, patch):
        return self.emb(self.cnn(patch).flatten(2).mean(2))

    def forward(self, g, e, patch):
        h = self.image_features(patch)
        a = .3 * torch.sigmoid(self.gate(torch.cat([e, h], 1)))
        return g + a * self.residual_head(h), self.image_head(h), a


class MARGO(nn.Module):
    """Two-stage model; inputs are preprocessed selected genes and RGB patches."""

    def __init__(self, n_genes, pathway_mask, num_classes=2):
        super().__init__()
        self.molecular = Molecular(n_genes, pathway_mask, num_classes)
        self.correction = Correction(num_classes)
        self.stage = "anchor"
        self.set_stage("anchor")

    def set_stage(self, stage):
        if stage not in {"anchor", "fusion"}:
            raise ValueError("stage must be anchor or fusion")
        self.stage = stage
        self.molecular.requires_grad_(stage == "anchor")
        self.correction.requires_grad_(stage == "fusion")
        if stage == "fusion":
            self.molecular.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.stage == "fusion":
            self.molecular.eval()
        return self

    def forward(self, gene, patch=None):
        g = self.molecular(gene)
        if self.stage == "anchor":
            return {"logits": g, "gene_logits": g}
        if patch is None:
            raise ValueError("Fusion requires aligned H&E patches")
        e = self.molecular.embedding(gene)
        fused, image, gate = self.correction(g, e, patch)
        return {"logits": fused, "gene_logits": g,
                "image_logits": image, "gate": gate}

    def load_formal_weights(self, anchor, fusion=None):
        """Pass state dictionaries from the original anchor/fusion checkpoints."""
        self.molecular.load_state_dict(anchor)
        if fusion is not None:
            self.correction.load_state_dict(fusion)
            self.set_stage("fusion")
