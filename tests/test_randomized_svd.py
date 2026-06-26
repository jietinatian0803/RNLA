import numpy as np
from rnla.randomized_svd import randomized_svd


def test_randomized_svd_shapes():
    A = np.random.randn(100, 50)
    U, S, Vt = randomized_svd(A, rank=10, random_state=0)

    assert U.shape == (100, 10)
    assert S.shape == (10,)
    assert Vt.shape == (10, 50)


def test_randomized_svd_error_reasonable():
    rng = np.random.default_rng(0)
    m, n, k = 200, 100, 10

    U0, _, Vt0 = np.linalg.svd(rng.standard_normal((m, n)), full_matrices=False)
    singular_values = np.exp(-np.linspace(0, 5, n))
    A = U0 @ np.diag(singular_values) @ Vt0

    U, S, Vt = randomized_svd(A, rank=k, oversampling=10, n_iter=2, random_state=0)
    A_rand = U @ np.diag(S) @ Vt

    U_exact, S_exact, Vt_exact = np.linalg.svd(A, full_matrices=False)
    A_best = U_exact[:, :k] @ np.diag(S_exact[:k]) @ Vt_exact[:k, :]

    err_rand = np.linalg.norm(A - A_rand, ord="fro")
    err_best = np.linalg.norm(A - A_best, ord="fro")

    assert err_rand / err_best < 1.5