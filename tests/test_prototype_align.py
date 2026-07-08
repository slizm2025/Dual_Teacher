import torch

from dinoteacher.engine.prototype_align import (
    PrototypeBank,
    PrototypeNetwork,
    batch_class_prototypes,
    prototype_alignment_loss,
)


def test_batch_prototypes_are_confidence_weighted():
    # Eq. (9): p_k = sum_n s_kn * f_n / sum_n s_kn
    feats = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    scores = torch.tensor([0.9, 0.1, 0.5])
    classes = torch.tensor([0, 0, 1])

    protos, conf = batch_class_prototypes(feats, scores, classes, num_classes=3)

    expected_c0 = (0.9 * feats[0] + 0.1 * feats[1]) / 1.0
    assert torch.allclose(protos[0], expected_c0)
    assert torch.allclose(protos[1], feats[2])
    assert torch.allclose(conf, torch.tensor([1.0, 0.5, 0.0]))
    assert torch.all(protos[2] == 0)


def test_bank_ema_update_matches_eq10():
    bank = PrototypeBank(num_classes=1, dim=2, momentum=0.9)
    f1 = torch.tensor([[1.0, 0.0]])
    bank.update(f1, torch.tensor([1.0]), torch.tensor([0]))
    assert torch.allclose(bank.prototypes[0], f1[0])
    assert torch.allclose(bank.confidence, torch.tensor([1.0]))

    # Second update: p = (a'*m*p + s*p_new) / (a'*m + s), m = a'*m + s
    f2 = torch.tensor([[0.0, 1.0]])
    bank.update(f2, torch.tensor([0.5]), torch.tensor([0]))
    expected_p = (0.9 * 1.0 * f1[0] + 0.5 * f2[0]) / (0.9 * 1.0 + 0.5)
    assert torch.allclose(bank.prototypes[0], expected_p)
    assert torch.allclose(bank.confidence, torch.tensor([0.9 * 1.0 + 0.5]))


def test_frozen_bank_ignores_updates():
    bank = PrototypeBank(num_classes=1, dim=2)
    bank.update(torch.tensor([[1.0, 0.0]]), torch.tensor([1.0]), torch.tensor([0]))
    bank.freeze()
    before = bank.prototypes.clone()
    bank.update(torch.tensor([[5.0, 5.0]]), torch.tensor([1.0]), torch.tensor([0]))
    assert torch.allclose(bank.prototypes, before)


def test_alignment_loss_masks_invalid_classes_and_backprops():
    protos_a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)
    protos_b = torch.tensor([[1.0, 0.0], [1.0, 0.0], [9.0, 9.0]])
    valid_a = torch.tensor([True, True, False])
    valid_b = torch.tensor([True, True, True])

    loss = prototype_alignment_loss(protos_a, valid_a, protos_b, valid_b)

    # class 0 aligned (1-cos=0), class 1 orthogonal (1-cos=1), class 2 masked out
    assert torch.allclose(loss, torch.tensor(0.5), atol=1e-5)
    loss.backward()
    assert protos_a.grad is not None
    assert torch.all(protos_a.grad[2] == 0)

    # No overlap -> loss skipped
    none_loss = prototype_alignment_loss(
        protos_a.detach(), torch.tensor([True, False, False]),
        protos_b, torch.tensor([False, True, True]),
    )
    assert none_loss is None


def test_prototype_network_flattens_roi_features():
    net = PrototypeNetwork(in_dim=8, hidden_dim=16, out_dim=4)
    roi_feats = torch.randn(5, 2, 2, 2)  # flattened to (5, 8)
    out = net(roi_feats)
    assert out.shape == (5, 4)
