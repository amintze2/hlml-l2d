import numpy as np
import torch
from model import L2DPop, l2d_loss, system_accuracy, vote_correct


def test_loss_matches_hand_computation():
    logits = torch.log(torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]]))
    loss = l2d_loss(logits, torch.tensor([0.8, 0.0]), torch.tensor([0.5, 1.0]))
    r1 = -(0.2 * np.log(0.2) + 0.8 * np.log(0.5)) - 0.5 * np.log(0.3)
    r2 = -np.log(0.6) - np.log(0.3)
    assert abs(loss.item() - (r1 + r2) / 2) < 1e-5


def test_zero_weight_pushes_deferral_down():
    logits = torch.zeros(4, 3, requires_grad=True)
    l2d_loss(logits, torch.full((4,), 0.5), torch.zeros(4)).backward()
    assert (logits.grad[:, 2] > 0).all()  # descent lowers g_perp


def test_classifier_ignores_z():
    m, e = L2DPop(8, 3, 4), torch.randn(5, 8)
    a, b = m(e, torch.zeros(5, 3)), m(e, torch.ones(5, 3))
    assert torch.equal(a[:, :2], b[:, :2]) and not torch.equal(a[:, 2], b[:, 2])


def test_vote_correct_and_accuracy():
    q, vote = np.array([0.9, 0.9, 0.9]), np.array([0, 1, 2])
    w = vote_correct(q, vote)
    np.testing.assert_allclose(w, [0.1, 0.0, 0.9])
    g = np.array([[0, 1, 1.], [0, 1, 0.], [1, 0, 0.]])  # tie defers; predict hate; predict not hate
    acc, defer = system_accuracy(g, q, w)
    np.testing.assert_allclose(acc, [0.1, 0.9, 0.1]); assert defer.tolist() == [True, False, False]
