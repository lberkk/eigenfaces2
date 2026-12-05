"""Live eigenface recognition from the computer's camera.

    python -m src.live --enroll levent      # capture own face images into data/own/
    python -m src.live                      # live recognition

Locating the face: the paper finds the head by motion; here OpenCV's Haar
detector gives a face box. The eye positions inside that box were calibrated on
the AT&T images (FACE_BOX_EYES), so each detection is warped with
data.align_face to the same framing as the training faces; small shifts and
scales of the box are then tried and the crop closest to face space is kept
(the paper's multiscale idea). Everything after detection (eigenfaces, Eq. 7-9,
thresholds) is our own code.

Keys (recognition): q quit · 1 / 2 lower/raise theta_class · 3 / 4 lower/raise theta_face
Keys (enroll):      space save one image · a toggle auto capture · q quit
"""

import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .data import (load_att_faces, load_folder, split_dataset, align_face, intensity_normalizer,
                   IMG_SHAPE)
from .eigenfaces import project, reconstruct
from .recognition import EigenfaceRecognizer, UNKNOWN, NOT_FACE

ROOT = Path(__file__).resolve().parent.parent

# Eye centers relative to the Haar face box (x / w, y / h), measured on all 400
# AT&T images: the detector's box maps to ATT_EYES at these fractions.
FACE_BOX_EYES = ((0.314, 0.384), (0.703, 0.384))

DETECT_WIDTH = 480          # frames are downscaled to this width for detection
PANEL_SCALE = 2             # crop / projection shown at 2x


# ---------------------------------------------------------------------------
# Face extraction
# ---------------------------------------------------------------------------

def make_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_largest_face(detector, gray):
    """(x, y, w, h) of the largest face in full-frame coords, or None."""
    f = DETECT_WIDTH / gray.shape[1]
    small = cv2.resize(gray, None, fx=f, fy=f)
    faces = detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return x / f, y / f, w / f, h / f


def crop_face(gray, box):
    """Warp the detected face to a (112, 92) AT&T-style image, 0-255."""
    x, y, w, h = box
    eyes = tuple((x + rx * w, y + ry * h) for rx, ry in FACE_BOX_EYES)
    return align_face(gray, eyes)


def refine_crop(gray, box, rec, norm, shifts=(-0.05, 0.0, 0.05), scales=(0.92, 1.0, 1.08)):
    """Try small shifts / scales of the box and keep the crop closest to face space.

    The paper's answer to misjudged head size ("Scale (Head Size) and Orientation
    Invariance"): scale the input to several sizes and use the one with the
    smallest distance to face space. The Haar box jitters by a few percent from
    frame to frame, which plain eigenfaces are very sensitive to.

    Returns (crop, box) of the best candidate; crop is already normalized.
    """
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    boxes = [(cx + dx * w - w * s / 2, cy + dy * h - h * s / 2, w * s, h * s)
             for s in scales for dx in shifts for dy in shifts]
    crops = np.array([norm(crop_face(gray, b)) for b in boxes])
    _, eps = rec.distances(crops)
    best = int(eps.argmin())
    return crops[best], boxes[best]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def parse_own_name(stem):
    """'<person>_<session>_<nn>' -> (person, session); old '<person>_<nn>' -> (person, 1)."""
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit():
        return "_".join(parts[:-2]), int(parts[-2])
    return stem.rsplit("_", 1)[0], 1


def load_training(own_dir, norm):
    """AT&T faces + own faces.

    Own files are named <person>_<session>_<nn>.png. Every enrollment session
    becomes its own face class, all shown under the same name: one person can
    have several classes, as in the paper's "Multiple Views" section. A single
    class vector averaged over very different conditions (e.g. night and day
    lighting) lies far from both, so the person would not be recognized.

    Returns images, labels, names (label -> display name), sessions per person.
    """
    images, labels = load_att_faces(ROOT / "data/att_faces")
    names = {k: f"AT&T s{k + 1}" for k in range(40)}

    own, own_files = load_folder(own_dir)
    keys = [parse_own_name(n) for n in own_files]
    classes = sorted(set(keys))
    if own_files:
        own_labels = np.array([40 + classes.index(k) for k in keys])
        own = np.array([norm(img) for img in own])
        images = np.concatenate([images, own])
        labels = np.concatenate([labels, own_labels])
        names.update({40 + i: person for i, (person, _) in enumerate(classes)})
    sessions = {}
    for person, session in keys:
        sessions.setdefault(person, Counter())[session] += 1
    return images, labels, names, sessions


def calibrate_thresholds(images, labels, n_components, unknown_rate=0.2, face_quantile=0.99):
    """Pick theta_class / theta_face on a held-out split (as in notebook 3.2-3.3).

    theta_class: known test faces are labelled unknown at about unknown_rate.
    theta_face : face_quantile of the test faces' distance from face space.
    """
    sp = split_dataset(images, labels, n_train=4, n_unknown=5, seed=0)
    rec = EigenfaceRecognizer(n_components).fit(sp["X_train"], sp["y_train"])
    eps_k, eps = rec.distances(sp["X_test"])
    return np.quantile(eps_k.min(0), 1 - unknown_rate), np.quantile(eps, face_quantile)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

GREEN, ORANGE, RED, WHITE = (80, 200, 80), (40, 150, 245), (60, 60, 230), (255, 255, 255)


def put(img, text, org, color=WHITE, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def to_bgr(img112, scale=PANEL_SCALE):
    u8 = np.clip(img112, 0, 255).astype(np.uint8)
    u8 = cv2.resize(u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def side_panel(frame_h, crop, proj):
    """Column with the aligned crop and its projection onto face space (Figure 3/4 style)."""
    H, W = IMG_SHAPE[0] * PANEL_SCALE, IMG_SHAPE[1] * PANEL_SCALE
    panel = np.zeros((frame_h, W, 3), np.uint8)
    put(panel, "input", (5, 22), scale=0.5)
    if crop is not None:
        panel[30:30 + H] = to_bgr(crop)
    if proj is not None:
        panel[60 + H:60 + 2 * H] = to_bgr(proj)
        put(panel, "projection", (5, 52 + H), scale=0.5)
    return panel


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            "Camera could not be opened. On macOS, allow camera access for your terminal / IDE in "
            "System Settings > Privacy & Security > Camera, then restart it.")
    return cap


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def enroll(person, own_dir, camera, target=10, interval=0.7):
    """Save aligned face crops as own_dir/<person>_<session>_<nn>.png.

    Each run is a new session, i.e. a new face class of the same person.
    """
    own_dir.mkdir(parents=True, exist_ok=True)
    sessions = [parse_own_name(p.stem)[1] for p in own_dir.glob("*.png")
                if parse_own_name(p.stem)[0] == person]
    session = max(sessions, default=0) + 1
    count = start = 0
    # A model of the AT&T faces only, used to refine each crop (see refine_crop)
    att = load_att_faces(ROOT / "data/att_faces")
    norm = intensity_normalizer(att[0])
    base = EigenfaceRecognizer(40).fit(*att)
    detector, cap = make_detector(), open_camera(camera)
    auto, last = False, 0.0
    print(f"Enrolling '{person}' into {own_dir}. space: save, a: auto capture, q: quit")
    print("Vary expression and head tilt slightly between captures; keep a frontal view.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect_largest_face(detector, gray)
        crop = None
        if box is not None:
            crop, box = refine_crop(gray, box, base, norm)

        key = cv2.waitKey(1) & 0xFF
        save = crop is not None and (key == ord(" ") or (auto and time.time() - last > interval))
        if save:
            path = own_dir / f"{person}_{session}_{count:02d}.png"
            cv2.imwrite(str(path), crop.astype(np.uint8))
            count, last = count + 1, time.time()
            if auto and count - start >= target:
                auto = False
        if key == ord("a"):
            auto, last = not auto, time.time()
        if key == ord("q"):
            break

        if box is not None:
            x, y, w, h = map(int, box)
            cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
        put(frame, f"{person}, session {session}: {count} images" + ("  [AUTO]" if auto else ""), (10, 30))
        put(frame, "space: save   a: auto   q: quit", (10, frame.shape[0] - 15), scale=0.5)
        panel = side_panel(frame.shape[0], crop, None)
        cv2.imshow("eigenfaces - enroll", np.hstack([frame, panel]))

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} images for '{person}' as session {session} (a separate face class).")


def recognize(own_dir, camera, n_components, normalize=True):
    norm = intensity_normalizer(load_att_faces(ROOT / "data/att_faces")[0]) if normalize else (lambda x: x)
    images, labels, names, own_sessions = load_training(own_dir, norm)
    theta_class, theta_face = calibrate_thresholds(images, labels, n_components)
    rec = EigenfaceRecognizer(n_components).fit(images, labels)
    print(f"Trained on M = {len(images)} images, {len(np.unique(labels))} face classes, M' = {n_components}")
    if own_sessions:
        for person, c in own_sessions.items():
            print(f"Own: {person}: " + ", ".join(f"session {k}: {n} images" for k, n in sorted(c.items())))
    else:
        print("Own people: none (run with --enroll NAME first)")
    print(f"theta_class = {theta_class:.3g}, theta_face = {theta_face:.3g}")

    detector, cap = make_detector(), open_camera(camera)
    history = deque(maxlen=7)        # majority vote over recent frames
    t_prev = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect_largest_face(detector, gray)

        crop = proj = None
        if box is None:
            history.clear()
            put(frame, "no face detected", (10, 30), ORANGE)
        else:
            crop, box = refine_crop(gray, box, rec, norm)
            eps_k, eps = rec.distances(crop[None])
            d_min, e = eps_k[:, 0].min(), eps[0]
            if e >= theta_face:
                pred = NOT_FACE
            elif d_min >= theta_class:
                pred = UNKNOWN
            else:
                pred = int(rec.classes_[eps_k[:, 0].argmin()])
            history.append(pred)
            vote = Counter(history).most_common(1)[0][0]

            if vote == NOT_FACE:
                text, color = "not a face", RED
            elif vote == UNKNOWN:
                text, color = "unknown person", ORANGE
            else:
                text, color = names[vote], GREEN
            x, y, w, h = map(int, box)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            put(frame, text, (x, max(25, y - 10)), color, 0.8)
            put(frame, f"eps^2 face space {e:.3g} / {theta_face:.3g}", (10, 30),
                RED if e >= theta_face else WHITE, 0.55)
            put(frame, f"min eps_k^2       {d_min:.3g} / {theta_class:.3g}", (10, 55),
                ORANGE if d_min >= theta_class else WHITE, 0.55)

            omega = project(crop.ravel(), rec.mean_, rec.U_)
            proj = reconstruct(omega, rec.mean_, rec.U_).reshape(IMG_SHAPE)

        t = time.time()
        fps, t_prev = 1 / max(t - t_prev, 1e-6), t
        put(frame, f"{fps:4.1f} fps   1/2 theta_class -/+   3/4 theta_face -/+   q quit",
            (10, frame.shape[0] - 15), scale=0.5)
        cv2.imshow("eigenfaces - live", np.hstack([frame, side_panel(frame.shape[0], crop, proj)]))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("1"):
            theta_class /= 1.15
        if key == ord("2"):
            theta_class *= 1.15
        if key == ord("3"):
            theta_face /= 1.15
        if key == ord("4"):
            theta_face *= 1.15

    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enroll", metavar="NAME", help="capture face images of NAME into data/own/")
    ap.add_argument("--count", type=int, default=10, help="images per auto capture (enroll)")
    ap.add_argument("--own-dir", type=Path, default=ROOT / "data/own")
    ap.add_argument("--camera", type=int, default=0, help="camera index")
    ap.add_argument("-m", "--components", type=int, default=40, help="M', number of eigenfaces")
    ap.add_argument("--no-normalize", action="store_true",
                    help="do not match own/live image brightness to the AT&T images")
    args = ap.parse_args()

    if args.enroll:
        enroll(args.enroll, args.own_dir, args.camera, target=args.count)
    else:
        recognize(args.own_dir, args.camera, args.components, normalize=not args.no_normalize)


if __name__ == "__main__":
    main()
