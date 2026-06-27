import numpy as np


def _validate_inputs(A, X, n_iter):
    """
    Validate common inputs for power iteration utilities.
    """
    A = np.asarray(A)
    X = np.asarray(X)

    if A.ndim != 2:
        raise ValueError("A must be a 2D array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if n_iter < 0:
        raise ValueError("n_iter must be nonnegative.")

    return A, X


def left_power_iteration(A, Omega, n_iter=1, normalize=True):
    """
    Compute

        Y = (A A^*)^q A Omega

    where q = n_iter.

    This is the standard power iteration used in randomized SVD
    and randomized range finding.

    Parameters
    ----------
    A : ndarray, shape (m, n)
        Input matrix.
    Omega : ndarray, shape (n, ell)
        Random test matrix.
    n_iter : int, default=1
        Number of power iterations q.
    normalize : bool, default=True
        If True, orthonormalize the intermediate matrix after each iteration
        for numerical stability.

    Returns
    -------
    Y : ndarray, shape (m, ell)
        Sample matrix approximating the dominant column space of A.
    """
    A, Omega = _validate_inputs(A, Omega, n_iter)

    m, n = A.shape

    if Omega.shape[0] != n:
        raise ValueError(
            "Omega has incompatible shape. "
            f"Expected Omega.shape[0] == {n}, got {Omega.shape[0]}."
        )

    Y = A @ Omega

    if normalize:
        Y, _ = np.linalg.qr(Y, mode="reduced")

    for _ in range(n_iter):
        Y = A.T @ Y

        if normalize:
            Y, _ = np.linalg.qr(Y, mode="reduced")

        Y = A @ Y

        if normalize:
            Y, _ = np.linalg.qr(Y, mode="reduced")

    return Y


def right_power_iteration(A, Omega, n_iter=1, normalize=True):
    """
    Compute

        Y = (A^* A)^q Omega

    where q = n_iter.

    This is the power iteration used in powerURV to approximate
    dominant right singular directions.

    Parameters
    ----------
    A : ndarray, shape (m, n)
        Input matrix.
    Omega : ndarray, shape (n, ell)
        Initial test matrix.
    n_iter : int, default=1
        Number of power iterations q.
    normalize : bool, default=True
        If True, orthonormalize the intermediate matrix after each iteration
        for numerical stability.

    Returns
    -------
    Y : ndarray, shape (n, ell)
        Matrix approximating the dominant right singular subspace of A.
    """
    A, Omega = _validate_inputs(A, Omega, n_iter)

    m, n = A.shape

    if Omega.shape[0] != n:
        raise ValueError(
            "Omega has incompatible shape. "
            f"Expected Omega.shape[0] == {n}, got {Omega.shape[0]}."
        )

    Y = Omega

    if normalize:
        Y, _ = np.linalg.qr(Y, mode="reduced")

    for _ in range(n_iter):
        Y = A @ Y

        if normalize:
            Y, _ = np.linalg.qr(Y, mode="reduced")

        Y = A.T @ Y

        if normalize:
            Y, _ = np.linalg.qr(Y, mode="reduced")

    return Y