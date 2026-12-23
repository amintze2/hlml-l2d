import numpy as np
from crowd_truth import fit_pooled, loo_posterior, posterior


def test_em_recovers_parameters():
    rng = np.random.default_rng(0)
    rho, pi = np.array([0.65, 0.35]), np.array([[0.85, 0.07, 0.08], [0.15, 0.10, 0.75]])
    t = rng.choice(2, size=30000, p=rho)
    J = rng.integers(1, 6, size=len(t))
    C = np.stack([rng.multinomial(j, pi[k]) for j, k in zip(J, t)])
    r, p, q = fit_pooled(C)
    np.testing.assert_allclose(r, rho, atol=0.03)
    np.testing.assert_allclose(p, pi, atol=0.03)
    assert ((q[:, 1] > 0.5) == t).mean() > 0.8  # classes not swapped


def test_loo_removes_own_vote():
    rho, pi = np.array([0.6, 0.4]), np.array([[0.8, 0.1, 0.1], [0.2, 0.1, 0.7]])
    np.testing.assert_allclose(loo_posterior([[2, 0, 1]], [2], rho, pi), posterior(np.array([[2., 0, 0]]), rho, pi))
    np.testing.assert_allclose(loo_posterior([[0, 0, 1]], [2], rho, pi)[0], rho)  # only vote -> prior
