"""Explicit modality selection; no silent missing-modality substitution."""
from torch import nn
from .model import Molecular, Correction, MARGO


class GeneClassifier(nn.Module):
    def __init__(self, n_genes, pathway_mask, num_classes):
        super().__init__()
        self.molecular = Molecular(n_genes, pathway_mask, num_classes)

    def forward(self, gene=None, patch=None):
        if gene is None:
            raise ValueError("gene mode requires expression")
        return {"logits": self.molecular(gene)}


class HEClassifier(nn.Module):
    """Standalone H&E classifier using the same CNN/projection architecture."""
    def __init__(self, num_classes):
        super().__init__()
        template = Correction(num_classes)
        self.cnn = template.cnn
        self.emb = template.emb
        self.head = template.image_head

    def forward(self, gene=None, patch=None):
        if patch is None:
            raise ValueError("image mode requires RGB patches")
        h = self.emb(self.cnn(patch).flatten(2).mean(2))
        return {"logits": self.head(h)}


def build_model(modality, num_classes, n_genes=None, pathway_mask=None):
    if num_classes < 2:
        raise ValueError("Classification requires at least two classes")
    if modality == "image":
        return HEClassifier(num_classes)
    if modality not in {"gene", "multimodal"}:
        raise ValueError("modality must be gene, image or multimodal")
    if n_genes is None or pathway_mask is None:
        raise ValueError("Gene-bearing modes require genes and Hallmark mask")
    if modality == "gene":
        return GeneClassifier(n_genes, pathway_mask, num_classes)
    return MARGO(n_genes, pathway_mask, num_classes)
