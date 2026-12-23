"""Step 9: L2D network and loss."""
import torch
import torch.nn as nn


class L2DPop(nn.Module):
    """The classifier sees only e(x); the deferral head sees [e(x); z]."""

    def __init__(self, d_embed, d_z, hidden=64):
        super().__init__()
        self.classifier = nn.Linear(d_embed, 2)
        self.deferral = nn.Sequential(nn.Linear(d_embed + d_z, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, e_x, z):
        return torch.cat([self.classifier(e_x), self.deferral(torch.cat([e_x, z], dim=1))], dim=1)


def l2d_loss(logits, q_hate, w_defer):
    """logits (B, 3) for [not hate, hate, defer]; q_hate, w_defer (B,)."""
    logp = torch.log_softmax(logits, dim=1)
    return -((1 - q_hate) * logp[:, 0] + q_hate * logp[:, 1] + w_defer * logp[:, 2]).mean()


def vote_correct(q_hate, vote):
    """P(truth = vote): q for yes (2), 1-q for no (0), 0 for unclear (1). numpy in/out."""
    return q_hate * (vote == 2) + (1 - q_hate) * (vote == 0)


def system_accuracy(g, q_hate, w_defer):
    """Expected accuracy per row, and the deferral mask. g is (R, 3) numpy."""
    defer = g[:, 2] >= g[:, :2].max(axis=1)
    pred_hate = g[:, 1] > g[:, 0]
    clf = q_hate * pred_hate + (1 - q_hate) * ~pred_hate
    return w_defer * defer + clf * ~defer, defer
