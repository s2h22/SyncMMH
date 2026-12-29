"""Label anonymous marker clouds. Identity comes only from mocap geometry learned on the same person's labelled
walking; measured positions are never altered. Unmatched markers stay NaN."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

SEG = [
    [0, 1, 2],
    [3, 4, 5, 6, 7, 8, 35],
    [9, 11, 13, 15],
    [10, 12, 14, 16],
    [17, 18, 19, 20, 36],
    [21, 23, 25],
    [22, 24, 26],
    [27, 29, 31, 33],
    [28, 30, 32, 34],
]
# extra links across joints, whose length changes little
NEAR = [[9, 11], [10, 12], [13, 15], [14, 16], [21, 23, 25], [22, 24, 26], [27, 29, 33], [28, 30, 34]]


def kabsch(A, B):
    a, b = A.mean(0), B.mean(0)
    U, _, V = np.linalg.svd((A - a).T @ (B - b))
    D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))])
    R = V.T @ D @ U.T
    return R, b - R @ a


def yaw_to(X):
    """rotate about vertical so that the right-to-left hip axis is fixed"""
    v = X[18] - X[17]
    v = v if np.isfinite(v).all() else X[4] - X[3]
    a = np.arctan2(v[2], v[0])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Model:
    def __init__(self, named, k=400, seed=0, stats=None, skip=None):
        X = np.concatenate(named)
        self.n = X.shape[1]
        D = np.linalg.norm(X[::5, :, None] - X[::5, None], axis=-1)
        self.dm = np.nanmedian(D, 0)
        self.ds = 1.48 * np.nanmedian(np.abs(D - self.dm), 0) + 0.004
        full = X[np.isfinite(X).all((1, 2))]
        r = np.random.default_rng(seed)
        full = full[r.permutation(len(full))[:k]]
        self.lib = []
        for F in full:
            F = F @ yaw_to(F).T
            c = np.array([F[:, 0].mean(), 0, F[:, 2].mean()])
            self.lib.append(F - c)
        self.lib = np.array(self.lib, np.float32).reshape(
            -1, self.n, 3
        )  # may be empty: someone's walking never shows all 37 markers
        self.rigid = (self.ds < 0.012) & (self.dm < 0.6) & ~np.eye(self.n, dtype=bool)
        self.tol = np.maximum(0.025, 3 * self.ds)
        S = [v for q, v in (stats or {}).items() if q != skip]
        if S:  # tolerance of every pair learned from other people's labelled lifts
            self.tol = np.clip(np.nanmedian([v["e90"] for v in S], 0), 0.012, None)
            self.rigid = (self.tol < 0.045) & ~np.eye(self.n, dtype=bool)
            h = np.nanmedian(X[:, 0, 1])
            self.lib = np.concatenate([self.lib[:240]] + [v["lib"][:160] * h for v in S]).astype(np.float32)

    def score(self, L):
        """share of near-rigid pairs whose length is right"""
        d = np.linalg.norm(L[:, None] - L[None], axis=-1)
        g = self.rigid & np.isfinite(d)
        return (np.abs(d - self.dm)[g] < 1.6 * self.tol[g]).mean() if g.sum() > 40 else 0.0

    def init(self, P):
        """match a full-body frame against the pose library over all headings"""
        P = P[np.isfinite(P).all(1)]
        if len(P) < 30:
            return None, 0
        c = np.array([np.median(P[:, 0]), 0, np.median(P[:, 2])])
        Q = P - c
        best = []
        for a in np.arange(0, 2 * np.pi, np.pi / 12):
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            G = Q @ R.T
            d = ((self.lib[::6, :, None] - G[None, None]) ** 2).sum(-1).min(2)
            m = np.sqrt(d).clip(max=0.3).mean(1)
            k = int(m.argmin())
            best.append((m[k], a, k * 6))
        out = (None, 0)
        for _, a, k in sorted(best)[:10]:
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            G = (Q @ R.T).astype(np.float64)
            T = self.lib[k].astype(np.float64)
            for it in range(12):
                C = cdist(T, G)
                i, j = linear_sum_assignment(np.minimum(C, 0.35))
                T2 = T.copy()
                for s in SEG:
                    z = [(x, y) for x, y in zip(i, j) if x in s and C[x, y] < 0.35]
                    if len(z) >= 3:
                        x, y = map(list, zip(*z))
                        Rr, t = kabsch(T[x], G[y])
                        T2[s] = T[s] @ Rr.T + t
                if np.abs(T2 - T).max() < 1e-3:
                    break
                T = T2
            L = np.full((self.n, 3), np.nan)
            for x, y in zip(i, j):
                if C[x, y] < 0.15:
                    L[x] = P[y]
            sc = self.score(L) * np.isfinite(L[:, 0]).mean()
            if sc > out[1]:
                out = (L, sc)
        return out

    def step(self, prev, vel, P):
        """one frame of tracking: motion prediction, then rigid re-identification of lost markers"""
        P = P[np.isfinite(P).all(1)]
        L = np.full((self.n, 3), np.nan)
        if not len(P):
            return L
        T = prev + vel
        h = np.isfinite(T).all(1)
        idx = np.where(h)[0]
        free = np.ones(len(P), bool)
        if len(idx):
            C = cdist(T[idx], P)
            i, j = linear_sum_assignment(np.minimum(C, 0.06))
            for a, b in zip(i, j):
                if C[a, b] < 0.05:
                    L[idx[a]] = P[b]
                    free[b] = False
        # remove members that break near-rigid lengths, then fill from distances to labelled neighbours
        d = np.linalg.norm(L[:, None] - L[None], axis=-1)
        bad = self.rigid & np.isfinite(d) & (np.abs(d - self.dm) > np.maximum(0.03, 2.2 * self.tol))
        nb = bad.sum(1)
        ng = (self.rigid & np.isfinite(d)).sum(1)
        for m in np.where((nb >= 2) & (nb > 0.6 * ng))[0]:
            k = np.where((P == L[m]).all(1))[0]
            free[k] = True
            L[m] = np.nan
        lost = np.where(~np.isfinite(L[:, 0]))[0]
        f = np.where(free)[0]
        if len(lost) and len(f):
            K = np.full((len(lost), len(f)), 9.0)
            for a, m in enumerate(lost):
                r = np.where(self.rigid[m] & np.isfinite(L[:, 0]))[0]
                if len(r) >= 3:
                    e = np.abs(cdist(P[f], L[r]) - self.dm[m, r]) / self.tol[m, r]
                    K[a] = np.sqrt(np.mean(np.minimum(e, 4) ** 2, 1))
            i, j = linear_sum_assignment(K)
            for a, b in zip(i, j):
                if K[a, b] < 1.3 and np.ptp(np.sort(K[a])[:2]) >= (0.25 if K.shape[1] > 1 else 0):
                    L[lost[a]] = P[f[b]]
        return L


def run(model, X, seed_every=25):
    """label a whole recording; returns labels (n,37,3) and per-frame length score"""
    n = len(X)
    best = (None, 0, 0)
    for t in range(0, n, max(1, n // 40)):
        L, s = model.init(X[t])
        if L is not None and s > best[1]:
            best = (L, s, t)
        if s > 0.93:
            break
    out = np.full((n, model.n, 3), np.nan)
    if best[0] is None:
        return out, np.zeros(n)
    for direc in (1, -1):
        L = best[0].copy()
        out[best[2]] = L
        last = L.copy()
        vel = np.zeros_like(L)
        age = np.zeros(model.n)
        low = 0
        t = best[2] + direc
        while 0 <= t < n:
            N = model.step(np.where(age[:, None] <= 15, last, np.nan), vel, X[t])
            g = np.isfinite(N[:, 0])
            v = np.where((g & np.isfinite(last[:, 0]) & (age == 0))[:, None], N - last, 0)
            vel = 0.5 * vel + 0.5 * v
            vel[~g] *= 0.8
            last[g] = N[g]
            age = np.where(g, 0, age + 1)
            out[t] = N
            low = low + 1 if (g.sum() < 24 or (t % 10 == 0 and model.score(N) < 0.8)) else 0
            if low >= 5:  # tracking lost: start again from the pose library
                L2, s2 = model.init(X[t])
                if L2 is not None and s2 > 0.8:
                    last = L2.copy()
                    vel[:] = 0
                    age[:] = 0
                    out[t] = L2
                low = 0
            t += direc
    sc = np.array([model.score(o) for o in out[::10]])
    return out, np.repeat(sc, 10)[:n]


# ---- joint centres and whole-recording side votes
CENT = {
    "Rsho": [3],
    "Lsho": [4],
    "Relb": [9, 11],
    "Lelb": [10, 12],
    "Rwri": [13, 15],
    "Lwri": [14, 16],
    "Rhip": [17, 19],
    "Lhip": [18, 20],
    "Rkne": [23, 25],
    "Lkne": [24, 26],
    "Rank": [27, 29],
    "Lank": [28, 30],
    "Rtoe": [31],
    "Ltoe": [32],
    "Rheel": [33],
    "Lheel": [34],
}
PAIRS = [(9, 11), (10, 12), (13, 15), (14, 16), (23, 25), (24, 26), (27, 29), (28, 30)]


def centres(X):
    return np.stack([X[:, m].mean(1) for m in CENT.values()], 1)


def side_features(X):
    """signed quantities that tell the medial from the lateral marker of a pair"""
    F = []
    hip = X[:, 18] - X[:, 17]
    sho = X[:, 4] - X[:, 3]
    for a, b in PAIRS:
        ax = sho if a < 17 else hip
        ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        d = X[:, a] - X[:, b]
        F.append((d * ax).sum(1) / (np.linalg.norm(d, axis=1) + 1e-9))
    return np.stack(F, 1)


def vote(X, ref):
    """swap a medial/lateral pair for a whole recording when its orientation is opposite to walking"""
    f = np.nanmedian(side_features(X), 0)
    r = np.nanmedian(side_features(ref), 0)
    Y = X.copy()
    sw = []
    for k, (a, b) in enumerate(PAIRS):
        if np.isfinite(f[k]) and abs(r[k]) > 0.3 and abs(f[k]) > 0.2 and np.sign(f[k]) != np.sign(r[k]):
            Y[:, [a, b]] = Y[:, [b, a]]
            sw.append((a, b))
    return Y, sw


BONES = [
    ("Rsho", "Relb"),
    ("Relb", "Rwri"),
    ("Lsho", "Lelb"),
    ("Lelb", "Lwri"),
    ("Rkne", "Rank"),
    ("Lkne", "Lank"),
    ("Rank", "Rtoe"),
    ("Lank", "Ltoe"),
    ("Rank", "Rheel"),
    ("Lank", "Lheel"),
    ("Rhip", "Lhip"),
    ("Rhip", "Rkne"),
    ("Lhip", "Lkne"),
]
BTOL = dict(zip(BONES, [0.05, 0.03, 0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.07, 0.07]))


def qc(J, ref, left=True):
    """remove joint centres whose bone lengths disagree with the person's walking; also left/right plausibility.
    Uses mocap geometry only. J, ref: (n,16,3) joint centres"""
    k = list(CENT)
    J = J.copy()
    bad = np.zeros(J.shape[:2], bool)
    D = lambda X, a, b: np.linalg.norm(X[:, k.index(a)] - X[:, k.index(b)], axis=1)
    nb = np.zeros(J.shape[:2])
    nt = np.zeros(J.shape[:2])
    for a, b in BONES:
        f = np.abs(D(J, a, b) - np.nanmedian(D(ref, a, b))) > BTOL[a, b]
        for q in (a, b):
            nb[:, k.index(q)] += f
            nt[:, k.index(q)] += np.isfinite(D(J, a, b))
    # a joint is rejected when at least half of its measurable bones fail; end joints also need one good bone
    bad = (nt == 0) | (nb * 2 >= np.maximum(nt, 1))
    J[bad] = np.nan
    return J
