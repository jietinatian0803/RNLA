import numpy as np

from rnla.power_iteration import left_power_iteration, right_power_iteration


def test_left_power_iteration_shape():
    rng = np.random.default_rng(0)

    A = rng.standard_normal((100, 50))
    Omega = rng.standard_normal((50, 10))

    Y = left_power_iteration(A, Omega, n_iter=2)

    assert Y.shape == (100, 10)


def test_right_power_iteration_shape():
    rng = np.random.default_rng(0)

    A = rng.standard_normal((100, 50))
    Omega = rng.standard_normal((50, 10))

    Y = right_power_iteration(A, Omega, n_iter=2)

    assert Y.shape == (50, 10)


def test_left_power_iteration_zero_iter_matches_AOmega_span():
    rng = np.random.default_rng(0)

    A = rng.standard_normal((80, 40))
    Omega = rng.standard_normal((40, 8))

    Y = left_power_iteration(A, Omega, n_iter=0, normalize=False)

    assert np.allclose(Y, A @ Omega)


def test_right_power_iteration_zero_iter_matches_Omega_span():
    rng = np.random.default_rng(0)

    A = rng.standard_normal((80, 40))
    Omega = rng.standard_normal((40, 8))

    Y = right_power_iteration(A, Omega, n_iter=0, normalize=False)

    assert np.allclose(Y, Omega)


def test_power_iteration_reduces_energy_tail():
    rng = np.random.default_rng(0)

    m, n = 120, 80
    rank = 10

    U, _ = np.linalg.qr(rng.standard_normal((m, n)), mode="reduced")
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    singular_values = np.exp(-np.linspace(0, 6, n))

    A = U @ np.diag(singular_values) @ V.T
    Omega = rng.standard_normal((n, rank))

    Y0 = left_power_iteration(A, Omega, n_iter=0)
    Y2 = left_power_iteration(A, Omega, n_iter=2)

    Q0, _ = np.linalg.qr(Y0, mode="reduced")
    Q2, _ = np.linalg.qr(Y2, mode="reduced")

    err0 = np.linalg.norm(A - Q0 @ (Q0.T @ A), ord="fro")
    err2 = np.linalg.norm(A - Q2 @ (Q2.T @ A), ord="fro")

    assert err2 <= err0