"""Eigenface computation (Turk & Pentland 1991, "Calculating Eigenfaces").

Shapes follow src/data.py:
  A    : (N2, M) difference images Phi_i as columns (N2 = 10304)
  mean : (N2,)   average face Psi
  U    : (N2, M') eigenfaces u_l as orthonormal columns
  omega: (M', n) weights, one column per image
"""

import numpy as np


def mean_face(X):
    """Average face Psi = (1/M) sum Gamma_i. X: (N2, M) images as columns -> (N2,)."""
    return X.mean(axis=1)


def difference_matrix(X, mean):
    """A = [Phi_1 ... Phi_M], Phi_i = Gamma_i - Psi. X: (N2, M) -> (N2, M)."""
    return X - mean[:, None]


def compute_eigenfaces(X, n_components=None, tol=1e-10):
    """Eigenfaces of the training images, with the M x M trick (Eq. 4-6).

    Instead of the (N2 x N2) covariance C = A A^T, the (M x M) matrix L = A^T A is
    diagonalized: L v_l = mu_l v_l  =>  C (A v_l) = mu_l (A v_l), so u_l = A v_l
    are eigenvectors of C with the same eigenvalues. They are sorted by
    eigenvalue, normalized to unit length and the largest n_components are kept.

    With M images only M-1 eigenvalues are non-zero (the Phi_i sum to zero), so
    eigenvectors with eigenvalue <= tol * largest are dropped.

    Args:
        X: (N2, M) training images as columns (output of data.to_matrix)
        n_components: M'; None keeps all meaningful ones (M - 1)

    Returns:
        mean: (N2,) average face
        U: (N2, M') eigenfaces as orthonormal columns
        eigvals: (M',) eigenvalues of A A^T, largest first. Divide by M for the
                 variance along each eigenface (C = (1/M) A A^T in Eq. 3).
    """
    mean = mean_face(X)
    A = difference_matrix(X, mean)

    L = A.T @ A                          # (M, M), L_mn = Phi_m^T Phi_n
    mu, V = np.linalg.eigh(L)            # ascending order
    order = np.argsort(mu)[::-1]
    mu, V = mu[order], V[:, order]

    keep = mu > tol * mu[0]
    mu, V = mu[keep], V[:, keep]

    U = A @ V                            # Eq. 6: u_l = sum_k v_lk Phi_k
    U /= np.linalg.norm(U, axis=0)       # ||A v_l|| = sqrt(mu_l)

    if n_components is not None:
        U, mu = U[:, :n_components], mu[:n_components]
    return mean, U, mu


def compute_eigenfaces_direct(X, n_components=None):
    """Same as compute_eigenfaces, but diagonalizing C = A A^T (N2 x N2) directly.

    Only for comparison/timing; slow and memory-hungry for full-size images.
    """
    mean = mean_face(X)
    A = difference_matrix(X, mean)
    mu, U = np.linalg.eigh(A @ A.T)
    mu, U = mu[::-1], U[:, ::-1]
    k = X.shape[1] - 1 if n_components is None else n_components
    return mean, U[:, :k], mu[:k]


def project(X, mean, U):
    """Eq. 7: omega_k = u_k^T (Gamma - Psi). X: (N2,) or (N2, n) -> (M',) or (M', n)."""
    if X.ndim == 1:
        return U.T @ (X - mean)
    return U.T @ (X - mean[:, None])


def reconstruct(omega, mean, U):
    """Image from weights: Gamma_f = Psi + sum_k omega_k u_k = Psi + Phi_f."""
    if omega.ndim == 1:
        return mean + U @ omega
    return mean[:, None] + U @ omega


def explained_variance_ratio(eigvals):
    """Fraction of total training variance captured by each eigenface."""
    return eigvals / eigvals.sum()


def rms_error(X, mean, U):
    """Per-image RMS pixel error between images and their reconstructions.

    X: (N2, n) -> (n,), in pixel units (0-255 scale).
    """
    X_hat = reconstruct(project(X, mean, U), mean, U)
    return np.sqrt(((X - X_hat) ** 2).mean(axis=0))
