"""Wspólne narzędzia do audytu zbioru: hashe percepcyjne, klastry duplikatów (union-find)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

PHASH_THR = 6  # odległość Hamminga pHash (64 bit)
DHASH_THR = 10  # dHash jako druga, niezależna miara (zmniejsza liczbę fałszywych trafień)


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.rglob("*.jpg") if p.is_file())


def class_of(path: Path) -> str:
    return path.parent.name


def _hash_one(path: Path) -> tuple[int, int, int, int, int]:
    try:
        with Image.open(path) as src:
            im = src.convert("RGB")
            w, h = im.size
            ph = int(str(imagehash.phash(im)), 16)
            dh = int(str(imagehash.dhash(im)), 16)
        return ph, dh, w, h, path.stat().st_size
    except Exception:  # uszkodzony plik zgłaszamy jako zerowy rozmiar
        return 0, 0, 0, 0, 0


def compute_hashes(paths: Sequence[Path], workers: int = 2) -> dict[str, np.ndarray]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_hash_one, paths, chunksize=32))
    arr = np.array(rows, dtype=np.uint64)
    return {
        "phash": arr[:, 0],
        "dhash": arr[:, 1],
        "width": arr[:, 2].astype(np.int64),
        "height": arr[:, 3].astype(np.int64),
        "bytes": arr[:, 4].astype(np.int64),
    }


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int16)
    return _POP8[x.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.int16)


def duplicate_pairs(
    phash: np.ndarray, dhash: np.ndarray, p_thr: int = PHASH_THR, d_thr: int = DHASH_THR
) -> list[tuple[int, int, int, int]]:
    """Pary (i, j, d_phash, d_dhash) spełniające oba progi. O(n^2) wektorowo, n rzędu kilku tysięcy."""
    n = len(phash)
    out: list[tuple[int, int, int, int]] = []
    for i in range(n - 1):
        dp = popcount64(phash[i + 1 :] ^ phash[i])
        idx = np.nonzero(dp <= p_thr)[0]
        if idx.size == 0:
            continue
        dd = popcount64(dhash[i + 1 + idx] ^ dhash[i])
        for k, d2 in zip(idx, dd, strict=True):
            if d2 <= d_thr:
                out.append((i, i + 1 + int(k), int(dp[k]), int(d2)))
    return out


class UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def clusters(n: int, pairs: Iterable[tuple[int, int, int, int]]) -> dict[int, list[int]]:
    uf = UnionFind(n)
    for i, j, *_ in pairs:
        uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return {r: m for r, m in groups.items() if len(m) > 1}


def _gray(path: Path, size: int = 64) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)


def pixel_similarity(a: Path, b: Path) -> tuple[float, float]:
    """(średnia różnica bezwzględna 0-255, korelacja Pearsona) po zmniejszeniu do 64x64 w skali szarości.

    Prawdziwe duplikaty (także po rekompresji/skalowaniu) mają małą różnicę i korelację ~1.
    Zdjęcia studyjne na jednolitym tle są kolizjami pHash, ale ich piksele różnią się wyraźnie.
    """
    ga, gb = _gray(a), _gray(b)
    mad = float(np.abs(ga - gb).mean())
    sa, sb = ga.std(), gb.std()
    corr = (
        0.0
        if sa < 1e-6 or sb < 1e-6
        else float(((ga - ga.mean()) * (gb - gb.mean())).mean() / (sa * sb))
    )
    return mad, corr


def is_true_duplicate(mad: float, corr: float) -> bool:
    return mad <= 8.0 and corr >= 0.97
