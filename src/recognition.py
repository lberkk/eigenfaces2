"""Face recognition with eigenfaces (Turk & Pentland 1991, "Using Eigenfaces to
Classify a Face Image" and "Summary of Eigenface Recognition Procedure").

Distances are squared, as in Eq. 8 and Eq. 9, so the thresholds theta_class and
theta_face are on the same squared scale.
"""

import numpy as np

from .data import to_matrix
from .eigenfaces import compute_eigenfaces, project, reconstruct

UNKNOWN = -1     # near face space, but not near any known face class
NOT_FACE = -2    # far from face space


def class_vectors(omega, labels):
    """Omega_k: average weight vector of each person's training images.

    omega: (M', n), labels: (n,) -> (classes (K,), Omega (M', K))
    """
    classes = np.unique(labels)
    Omega = np.stack([omega[:, labels == k].mean(axis=1) for k in classes], axis=1)
    return classes, Omega


def class_distances(omega, Omega):
    """Eq. 8: eps_k^2 = ||Omega - Omega_k||^2. omega: (M', n), Omega: (M', K) -> (K, n)."""
    return ((omega[:, None, :] - Omega[:, :, None]) ** 2).sum(axis=0)


def face_space_distance(X, mean, U):
    """Eq. 9: eps^2 = ||Phi - Phi_f||^2, distance from face space. X: (N2, n) -> (n,)."""
    Phi = X - mean[:, None]
    Phi_f = reconstruct(project(X, mean, U), mean, U) - mean[:, None]
    return ((Phi - Phi_f) ** 2).sum(axis=0)


def classify(eps_k, eps, classes, theta_class=np.inf, theta_face=np.inf):
    """The four cases of the paper.

    1. near face space, near a class  -> that person's label
    2. near face space, far from all  -> UNKNOWN
    3, 4. far from face space         -> NOT_FACE

    Args:
        eps_k: (K, n) squared class distances (Eq. 8)
        eps: (n,) squared distances from face space (Eq. 9)
        classes: (K,) labels of the columns of Omega
        theta_class, theta_face: thresholds; inf disables a rejection

    Returns:
        pred: (n,) int labels, UNKNOWN or NOT_FACE
    """
    nearest = eps_k.argmin(axis=0)
    pred = classes[nearest].astype(int)
    pred[eps_k.min(axis=0) >= theta_class] = UNKNOWN
    pred[eps >= theta_face] = NOT_FACE
    return pred


class EigenfaceRecognizer:
    """Train / classify in one object; works on (n, 112, 92) image stacks.

    window: optional (112, 92) mask (e.g. data.gaussian_window()) multiplied into
            every image, training and test alike.
    """

    def __init__(self, n_components=7, window=None):
        self.n_components = n_components
        self.window = window

    def _matrix(self, images):
        if self.window is not None:
            images = images * self.window
        return to_matrix(images)

    def fit(self, images, labels):
        X = self._matrix(images)
        self.mean_, self.U_, self.eigvals_ = compute_eigenfaces(X, self.n_components)
        self.classes_, self.Omega_ = class_vectors(project(X, self.mean_, self.U_), labels)
        return self

    def distances(self, images):
        """(eps_k (K, n), eps (n,)) for a stack of images."""
        X = self._matrix(images)
        omega = project(X, self.mean_, self.U_)
        return class_distances(omega, self.Omega_), face_space_distance(X, self.mean_, self.U_)

    def predict(self, images, theta_class=np.inf, theta_face=np.inf):
        eps_k, eps = self.distances(images)
        return classify(eps_k, eps, self.classes_, theta_class, theta_face)
