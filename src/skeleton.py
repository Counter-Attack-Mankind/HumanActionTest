import numpy as np

COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def filter_points(raw, threshold):
    if raw is None:
        return np.zeros((33, 3), np.float32)
    points = raw[:, :3].copy()
    points[:, 2] = np.minimum(raw[:, 2], raw[:, 3])
    visible = np.isfinite(raw).all(1) & (points[:, 2] >= threshold)
    visible &= ((points[:, :2] >= 0) & (points[:, :2] <= 1)).all(1)
    points[~visible] = 0
    return points


def normalize(points):
    # PreNormalize2D(fix) + GenSkeFeat(j) on already image-relative x,y.
    joints = points[COCO].copy()
    valid = joints[:, 2] > 0.01
    joints[valid, :2] = joints[valid, :2] * 2 - 1
    joints[~valid, :2] = 0
    return joints


def uniform_indices(n):
    """PYSKL UniformSample test indices for one clip, p_interval=1."""
    if n == 100:
        return np.arange(100)
    rng = np.random.RandomState(255)
    rng.rand()  # ratio
    rng.randint(1)  # offset
    if n < 200:
        skip = np.zeros(101, dtype=int)
        skip[rng.choice(101, n-100, replace=False)] = 1
        return np.arange(100) + skip.cumsum()[:-1]
    edges = np.arange(101)*n//100
    return edges[:-1] + rng.randint(np.diff(edges))


def format_clip(history, window, gap):
    # Align to at least 100 time bins before sampling, avoiding short-clip wraparound.
    stamps = np.array([t for t, _ in history])
    n = max(100, len(stamps))
    grid = np.linspace(stamps[-1] - window, stamps[-1], n)[uniform_indices(n)]
    right = np.searchsorted(stamps, grid).clip(0, len(stamps)-1)
    left = (right - 1).clip(0)
    idx = np.where(abs(grid-stamps[left]) < abs(stamps[right]-grid), left, right)
    batch = np.zeros((1, 2, 100, 17, 3), np.float32)
    batch[0, 0] = np.stack([j for _, j in history])[idx]
    coverage = np.mean(abs(stamps[idx]-grid) <= gap)
    return batch, coverage
