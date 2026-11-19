import pytest
import torch
from margo import MARGO


@pytest.mark.parametrize("classes", [2, 4])
def test_stages(classes):
    torch.manual_seed(3)
    model = MARGO(24, torch.zeros(50, 24), classes)
    gene = torch.randn(4, 24)
    patch = torch.randn(4, 3, 64, 64)
    torch.nn.functional.cross_entropy(model(gene)["logits"], torch.arange(4) % classes).backward()
    assert model.molecular.identity.grad is not None
    model.zero_grad(set_to_none=True)
    model.set_stage("fusion").train()
    before = {k: v.clone() for k, v in model.molecular.state_dict().items()}
    output = model(gene, patch)
    assert output["logits"].shape == (4, classes)
    assert ((output["gate"] > 0) & (output["gate"] < .3)).all()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad))
    output["logits"].sum().backward()
    opt.step()
    assert not model.molecular.training
    assert all(p.grad is None for p in model.molecular.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.molecular.state_dict().items())
    with pytest.raises(ValueError):
        model(gene)


def test_checkpoint_roundtrip():
    a = MARGO(12, torch.zeros(50, 12)).eval().set_stage("fusion")
    b = MARGO(12, torch.zeros(50, 12)).eval()
    b.load_formal_weights(a.molecular.state_dict(), a.correction.state_dict())
    x, p = torch.randn(3, 12), torch.randn(3, 3, 64, 64)
    assert torch.equal(a(x, p)["logits"], b(x, p)["logits"])
