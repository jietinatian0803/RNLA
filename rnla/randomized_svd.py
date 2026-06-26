import numpy as np


def randomized_svd(A, rank, oversampling=10, n_iter=1, random_state=None):
    A = np.asarray(A)
    m, n = A.shape

    if rank <= 0:
        raise ValueError("rank must be positive.")
    if rank > min(m, n):
        raise ValueError("rank must be <= min(m, n).")

    rng = np.random.default_rng(random_state)
    ell = min(rank + oversampling, n)

    Omega = rng.standard_normal(size=(n, ell))
    Y = A @ Omega

    for _ in range(n_iter):
        Y = A @ (A.T @ Y)

    Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ A

    U_hat, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_hat

    return U[:, :rank], S[:rank], Vt[:rank, :]