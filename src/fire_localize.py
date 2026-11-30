"""Fire-seeking crops: park the square on orange/red pixels instead of fixed 0 / 0.5 / 1.0 cuts."""

import cv2
import numpy as np

from multicrop import CROP_SIZE, crop_features, load_rgb


def fire_prior_mask(rgb):
    """Cheap HSV prior for flames: red-orange-yellow, reasonably saturated and bright."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    return (((h <= 22) | (h >= 170)) & (s >= 70) & (v >= 90)).astype(np.uint8)


def _square_origins(h, w, n_pos=17):
    m = min(h, w)
    if h >= w:
        ys = np.unique(np.round(np.linspace(0, h - m, n_pos)).astype(int))
        return [(int(y), 0) for y in ys], m
    xs = np.unique(np.round(np.linspace(0, w - m, n_pos)).astype(int))
    return [(0, int(x)) for x in xs], m


def fire_window_scores(mask, n_pos=17):
    h, w = mask.shape
    origins, m = _square_origins(h, w, n_pos)
    integ = cv2.integral(mask)
    scored = []
    for y, x in origins:
        mass = int(integ[y + m, x + m] - integ[y, x + m] - integ[y + m, x] + integ[y, x])
        scored.append((mass, y, x, m))
    scored.sort(reverse=True)
    return scored


def nms_windows(scored, k=3, min_frac=0.25):
    """Keep up to k squares that are not almost the same window."""
    if not scored:
        return []
    m = scored[0][3]
    gap = max(1, int(m * min_frac))
    kept = []
    for mass, y, x, side in scored:
        if any(abs(y - ky) + abs(x - kx) < gap for _, ky, kx, _ in kept):
            continue
        kept.append((mass, y, x, side))
        if len(kept) == k:
            break
    return kept


def take_square(img, y, x, m, size=CROP_SIZE):
    return cv2.resize(img[y:y + m, x:x + m], (size, size), interpolation=cv2.INTER_AREA)


def fire_guided_crops(img, k=3, n_pos=17, size=CROP_SIZE):
    """k squares along the long side, ranked by fire-prior mass (not fixed start/mid/end)."""
    mask = fire_prior_mask(img)
    kept = nms_windows(fire_window_scores(mask, n_pos=n_pos), k=k)
    if len(kept) < k:
        origins, m = _square_origins(*img.shape[:2], n_pos=3)
        for y, x in origins:
            if len(kept) >= k:
                break
            if all(abs(y - ky) + abs(x - kx) >= m // 4 for _, ky, kx, _ in kept):
                kept.append((0, y, x, m))
    return [take_square(img, y, x, m, size) for _, y, x, m in kept[:k]]


def fire_heatmap(img, tile=32):
    """Downsampled fire-prior map for plots (0-1)."""
    mask = fire_prior_mask(img).astype(np.float32)
    small = cv2.resize(mask, (max(1, img.shape[1] // tile), max(1, img.shape[0] // tile)), interpolation=cv2.INTER_AREA)
    heat = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    mx = heat.max()
    return heat / mx if mx > 0 else heat


def grid_patches(img, n_long=5, size=CROP_SIZE):
    """Overlapping squares along the long side, for a classifier heatmap at test time."""
    h, w = img.shape[:2]
    origins, m = _square_origins(h, w, n_pos=n_long)
    patches, boxes = [], []
    for y, x in origins:
        patches.append(take_square(img, y, x, m, size))
        boxes.append((y, x, m))
    return patches, boxes


def build_fire_guided_features(paths, k=3):
    from multicrop import crop_features

    groups = [[], [], [], []]
    image_ids = []
    for i, path in enumerate(paths):
        img = load_rgb(path)
        for crop in fire_guided_crops(img, k=k):
            for g, f in zip(groups, crop_features(crop)):
                g.append(f)
            image_ids.append(i)
    return [np.array(g, dtype=np.float32) for g in groups], np.array(image_ids)
