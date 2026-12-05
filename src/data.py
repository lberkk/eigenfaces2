"""Data loading and preprocessing.

Shared conventions:
  images : (n, 112, 92) float64, pixel values 0-255
  labels : (n,) int, subject id 0-39 (s1 -> 0)
  A      : (10304, n), each column is one image (N^2 x M in the paper)
"""

from pathlib import Path

import numpy as np
from PIL import Image

IMG_SHAPE = (112, 92)


def load_att_faces(root="data/att_faces"):
    """Read the AT&T (ORL) faces from root/s1..s40/1..10.pgm.

    Returns:
        images: (400, 112, 92) float64, pixel values 0-255
        labels: (400,) int, subject id 0-39 (s1 -> 0)
    """
    root = Path(root)
    images, labels = [], []
    person_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("s")),
        key=lambda p: int(p.name[1:])
    )

    for person_dir in person_dirs:
        label = int(person_dir.name[1:]) - 1
        files = sorted(person_dir.glob("*.pgm"), key=lambda f: int(f.stem))
        for f in files:
            img = np.asarray(Image.open(f), dtype=np.float64)
            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels, dtype=int)


def to_matrix(images):
    """Flatten each image and stack them as columns: (n, 112, 92) -> (10304, n)."""
    return images.reshape(len(images), -1).T


def to_images(A, shape=IMG_SHAPE):
    """Inverse of to_matrix: (10304, n) -> (n, 112, 92)."""
    return A.T.reshape(-1, *shape)


def split_dataset(images, labels, n_train=4, n_unknown=5, seed=0):
    """Split into train / test / unknown sets.

    - n_unknown subjects are left out of training entirely; all their images go to X_unknown.
    - For every other subject, n_train images go to training and the rest to testing.

    Returns:
        dict with keys X_train, y_train, X_test, y_test, X_unknown, y_unknown
    """
    rng = np.random.default_rng(seed)
    people = np.unique(labels)

    unknown_people = rng.choice(people, size=n_unknown, replace=False)

    train_idx, test_idx, unknown_idx = [], [], []

    for p in people:
        idx = np.where(labels == p)[0]
        if p in unknown_people:
            unknown_idx.extend(idx)
        else:
            idx = rng.permutation(idx)
            train_idx.extend(idx[:n_train])
            test_idx.extend(idx[n_train:])

    train_idx = np.array(train_idx, dtype=int)
    test_idx = np.array(test_idx, dtype=int)
    unknown_idx = np.array(unknown_idx, dtype=int)

    return {
        "X_train": images[train_idx], "y_train": labels[train_idx],
        "X_test": images[test_idx], "y_test": labels[test_idx],
        "X_unknown": images[unknown_idx], "y_unknown": labels[unknown_idx],
    }


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def gaussian_window(shape=IMG_SHAPE, sigma_y=40.0, sigma_x=30.0):
    """2D gaussian window centered on the image ("Eliminating the Background").

    The window is a weighting mask, not a probability density: its peak is 1, so
    the center of the face is kept as is and the borders (background, hair) are
    attenuated. Apply it with `images * w` (broadcasts over the first axis).

    The center is ((H-1)/2, (W-1)/2), so the window is exactly symmetric for even
    sizes. The gaussian is separable, so it is built as the outer product of two
    1D gaussians.

    Returns:
        w: (H, W) float64, values in (0, 1]
    """
    H, W = shape
    y = np.arange(H) - (H - 1) / 2
    x = np.arange(W) - (W - 1) / 2
    gy = np.exp(-y**2 / (2 * sigma_y**2))
    gx = np.exp(-x**2 / (2 * sigma_x**2))
    return np.outer(gy, gx)


def _border_value(img):
    """Median of the outermost pixels, used to fill areas outside the image."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return float(np.median(border))


def rescale(img, s):
    """Scale the image content by s around the center; the output stays the same size.

    s > 1 zooms in (head looks bigger, the center is cropped), s < 1 zooms out
    (head looks smaller, the empty border is filled with the median border value).
    """
    H, W = img.shape
    new_h, new_w = max(1, round(H * s)), max(1, round(W * s))
    pil = Image.fromarray(img.astype(np.float32), mode="F")
    scaled = np.asarray(pil.resize((new_w, new_h), Image.BILINEAR), dtype=np.float64)

    out = np.full((H, W), _border_value(img))
    # Overlap of the scaled image and the output canvas, both centered.
    top, left = (new_h - H) // 2, (new_w - W) // 2
    sy0, sx0 = max(top, 0), max(left, 0)
    dy0, dx0 = max(-top, 0), max(-left, 0)
    h, w = min(H, new_h), min(W, new_w)
    out[dy0:dy0 + h, dx0:dx0 + w] = scaled[sy0:sy0 + h, sx0:sx0 + w]
    return out


def change_lighting(img, gain=1.0, gradient=0.0, gamma=1.0):
    """Simulate a lighting change; the output is clipped to 0-255.

    gain     : global brightness factor (1 = unchanged)
    gradient : strength of a left-to-right linear ramp, i.e. light coming from one
               side; the factor goes from (1 - gradient) on the left to
               (1 + gradient) on the right. Negative values light the left side.
    gamma    : gamma correction applied to img / 255 (1 = unchanged)
    """
    W = img.shape[1]
    out = 255.0 * (img / 255.0) ** gamma
    ramp = 1.0 + gradient * np.linspace(-1.0, 1.0, W)
    out = out * gain * ramp[None, :]
    return np.clip(out, 0.0, 255.0)


def intensity_normalizer(reference):
    """Return f(img) that matches an image's mean / std to the reference set's average.

    Photos from another camera differ in brightness and contrast from the AT&T
    images, and plain eigenfaces are sensitive to that (notebook 4.2). Use f on
    own / webcam images; the reference (AT&T) images stay as they are.
    """
    mu = reference.mean(axis=(1, 2)).mean()
    sd = reference.std(axis=(1, 2)).mean()

    def f(img):
        return np.clip((img - img.mean()) / (img.std() + 1e-8) * sd + mu, 0.0, 255.0)
    return f


# ---------------------------------------------------------------------------
# Extra images: own photos and non-faces
# ---------------------------------------------------------------------------

# Approximate eye centers (x, y) in the 92x112 AT&T images, estimated from the
# mean face. Used as the alignment target for own photos.
ATT_EYES = ((28.0, 51.0), (63.0, 51.0))


def _center_crop_to_aspect(pil, aspect=IMG_SHAPE[1] / IMG_SHAPE[0]):
    """Crop the largest centered region with width/height == aspect."""
    w, h = pil.size
    if w / h > aspect:
        new_w = round(h * aspect)
        left = (w - new_w) // 2
        return pil.crop((left, 0, left + new_w, h))
    new_h = round(w / aspect)
    top = (h - new_h) // 2
    return pil.crop((0, top, w, top + new_h))


def align_face(gray, eyes, target_eyes=ATT_EYES, shape=IMG_SHAPE):
    """Warp a grayscale image so its eye centers land on target_eyes.

    Similarity transform (rotation, uniform scale, shift) computed from the two
    eye centers ((x_left, y_left), (x_right, y_right)) in gray's pixel coords.

    Args:
        gray: (h, w) array or PIL image in mode "L"
    Returns:
        (112, 92) float64, 0-255
    """
    H, W = shape
    pil = gray if isinstance(gray, Image.Image) else Image.fromarray(np.asarray(gray, dtype=np.uint8))
    (x1, y1), (x2, y2) = eyes
    (u1, v1), (u2, v2) = target_eyes
    # Map output coords to input coords: p_in = s * R(theta) * (p_out - t_out) + t_in
    d_in = np.array([x2 - x1, y2 - y1], dtype=float)
    d_out = np.array([u2 - u1, v2 - v1], dtype=float)
    s = np.linalg.norm(d_in) / np.linalg.norm(d_out)
    theta = np.arctan2(d_in[1], d_in[0]) - np.arctan2(d_out[1], d_out[0])
    c, sn = s * np.cos(theta), s * np.sin(theta)
    R = np.array([[c, -sn], [sn, c]])
    offset = np.array([x1, y1]) - R @ np.array([u1, v1])
    coeffs = (R[0, 0], R[0, 1], offset[0], R[1, 0], R[1, 1], offset[1])
    out = pil.transform((W, H), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return np.asarray(out, dtype=np.float64)


def prepare_photo(path, eyes=None, box=None, target_eyes=ATT_EYES, shape=IMG_SHAPE):
    """Turn an arbitrary photo into a (112, 92) grayscale face image, 0-255.

    Exactly one of these alignments is used:
      eyes : ((x_left, y_left), (x_right, y_right)) eye centers in the photo, in
             pixels; see align_face.
      box  : (left, top, right, bottom) crop in the photo, then resized.
      None : largest centered crop with the right aspect ratio, then resized.
    """
    H, W = shape
    pil = Image.open(path).convert("L")
    if eyes is not None:
        return align_face(pil, eyes, target_eyes, shape)
    pil = pil.crop(box) if box is not None else _center_crop_to_aspect(pil)
    return np.asarray(pil.resize((W, H), Image.LANCZOS), dtype=np.float64)


def load_folder(root, shape=IMG_SHAPE):
    """Load every image in root (sorted by name) as (n, 112, 92) float64, 0-255.

    Images that are not already 112x92 are center-cropped and resized.
    Returns (images, names); images is empty with shape (0, 112, 92) if there are none.
    """
    exts = {".png", ".jpg", ".jpeg", ".pgm", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in Path(root).glob("*") if p.suffix.lower() in exts)
    images = [prepare_photo(f, shape=shape) for f in files]
    images = np.array(images) if images else np.empty((0, *shape))
    return images, [f.stem for f in files]


def make_nonfaces(out_dir="data/nonfaces", n=8, seed=0, shape=IMG_SHAPE):
    """Save n non-face images (112x92 grayscale PNG) to out_dir.

    Random crops of scikit-learn's two bundled sample photos (a building and a
    flower), plus one image of uniform noise. Returns the images as (n, 112, 92).
    """
    from sklearn.datasets import load_sample_images

    H, W = shape
    rng = np.random.default_rng(seed)
    photos = [Image.fromarray(im).convert("L") for im in load_sample_images().images]

    out = []
    for i in range(n - 1):
        pil = photos[i % len(photos)]
        crop_h = int(rng.integers(H, pil.size[1] + 1))
        crop_w = round(crop_h * W / H)
        left = int(rng.integers(0, pil.size[0] - crop_w + 1))
        top = int(rng.integers(0, pil.size[1] - crop_h + 1))
        crop = pil.crop((left, top, left + crop_w, top + crop_h)).resize((W, H), Image.LANCZOS)
        out.append(np.asarray(crop, dtype=np.float64))
    out.append(rng.uniform(0, 255, size=shape))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(out):
        Image.fromarray(img.astype(np.uint8)).save(out_dir / f"nonface_{i:02d}.png")
    return np.array(out)
