"""Non-overlapping text labels for scatter plots (volcano, MA, fold-change scatter).

A small force-directed "repel" in normalised plot coordinates (0-1 on both axes): labels push
each other and nearby points away and are pulled back to their point. Used by both the
interactive and the static plots so labels land in the same places.
"""

from __future__ import annotations

import numpy as np


def repel(x: np.ndarray, y: np.ndarray, texts: list[str], *, xlim: tuple[float, float],
          ylim: tuple[float, float], obstacles: tuple[np.ndarray, np.ndarray] | None = None,
          char_w: float = 0.011, line_h: float = 0.03, iterations: int = 250, seed: int = 0) -> np.ndarray:
    """Return label centre positions in data coordinates, shape (n, 2).

    ``char_w`` and ``line_h`` are the size of one character / one line as a fraction of the
    axis width / height. ``obstacles`` are other points (data coordinates) labels should avoid.
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, 2))
    x0, x1 = xlim
    y0, y1 = ylim
    sx = (x1 - x0) or 1.0
    sy = (y1 - y0) or 1.0
    px = (np.asarray(x, float) - x0) / sx
    py = (np.asarray(y, float) - y0) / sy
    w = np.array([max(len(t), 2) * char_w for t in texts])
    h = np.full(n, line_h)
    rng = np.random.default_rng(seed)
    # start above-right / above-left depending on side, small jitter
    side = np.where(px > 0.5, -1.0, 1.0) * np.where(np.abs(px - 0.5) < 0.1, 0, 1)
    lx = px + side * (w / 2 + 0.01) + rng.uniform(-0.01, 0.01, n)
    ly = py + h * 1.2 + rng.uniform(-0.01, 0.01, n)
    ox = oy = np.zeros(0)
    if obstacles is not None and len(obstacles[0]):
        ox = (np.asarray(obstacles[0], float) - x0) / sx
        oy = (np.asarray(obstacles[1], float) - y0) / sy
        if len(ox) > 3000:  # keep it fast on 20k-gene volcanoes: nearby points matter most
            keep = rng.choice(len(ox), 3000, replace=False)
            ox, oy = ox[keep], oy[keep]
    allx = np.concatenate([px, ox])
    ally = np.concatenate([py, oy])
    # labels at exactly the same height or side (e.g. both stopped at the edge) are pushed opposite ways
    tie = np.where(np.arange(n)[:, None] > np.arange(n)[None, :], 1e-6, -1e-6)
    for it in range(iterations):
        fx = np.zeros(n)
        fy = np.zeros(n)
        # label-label overlap
        dx = lx[:, None] - lx[None, :]
        dy = ly[:, None] - ly[None, :]
        ovx = (w[:, None] + w[None, :]) / 2 + 0.006 - np.abs(dx)  # small gap between labels
        ovy = (h[:, None] + h[None, :]) / 2 + 0.006 - np.abs(dy)
        overlap = (ovx > 0) & (ovy > 0)
        np.fill_diagonal(overlap, False)
        push_y = np.where(overlap & (ovy <= ovx * 2), np.sign(dy + tie) * ovy, 0)
        push_x = np.where(overlap & (ovy > ovx * 2), np.sign(dx + tie) * ovx, 0)
        fx += push_x.sum(axis=1) * 0.5
        fy += push_y.sum(axis=1) * 0.5
        # label-point overlap (points act as small boxes)
        if len(allx):
            ddx = lx[:, None] - allx[None, :]
            ddy = ly[:, None] - ally[None, :]
            inx = (w[:, None] / 2 + 0.004) - np.abs(ddx)
            iny = (h[:, None] / 2 + 0.006) - np.abs(ddy)
            hit = (inx > 0) & (iny > 0)
            fy += np.where(hit, np.sign(ddy + 1e-9) * iny, 0).sum(axis=1) * 0.3
            fx += np.where(hit, np.sign(ddx + 1e-9) * inx, 0).sum(axis=1) * 0.1
        # spring back to the anchor, but keep a minimum distance
        ax_ = px - lx
        ay_ = py - ly
        dist = np.hypot(ax_, ay_)
        pull = np.clip(dist - 0.06, 0, None) * 0.05
        fx += ax_ / np.clip(dist, 1e-6, None) * pull
        fy += ay_ / np.clip(dist, 1e-6, None) * pull
        step = 1.0 if it < iterations * 0.7 else 0.5
        lx += np.clip(fx, -0.03, 0.03) * step
        ly += np.clip(fy, -0.03, 0.03) * step
        lx = np.clip(lx, w / 2, 1 - w / 2)
        ly = np.clip(ly, h / 2, 1 - h / 2)
    # whatever still overlaps (crowded points at an edge) is stacked downwards, highest label first
    done: list[int] = []
    for i in np.argsort(-ly, kind="stable"):
        y_new = ly[i]
        for j in sorted(done, key=lambda k: -ly[k]):
            if abs(lx[i] - lx[j]) < (w[i] + w[j]) / 2 and abs(y_new - ly[j]) < (h[i] + h[j]) / 2:
                y_new = ly[j] - (h[i] + h[j]) / 2 - 0.004
        if y_new >= h[i] / 2:
            ly[i] = y_new
        done.append(int(i))
    return np.column_stack([lx * sx + x0, ly * sy + y0])
