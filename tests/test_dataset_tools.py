import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tools = _load("dataset_tools")
splits = _load("make_splits")
clipv = _load("clip_verify")
audit = _load("audit_dataset")


def test_popcount_and_pairs():
    a = np.array([0, 0b1111, (1 << 63) | 1], dtype=np.uint64)
    assert list(tools.popcount64(a)) == [0, 4, 2]
    ph = np.array([0, 1, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    pairs = tools.duplicate_pairs(ph, ph.copy(), 2, 2)
    assert [(i, j) for i, j, *_ in pairs] == [(0, 1)]


def test_clusters_union_find():
    cl = tools.clusters(6, [(0, 1, 0, 0), (1, 2, 0, 0), (4, 5, 0, 0)])
    assert sorted(map(sorted, cl.values())) == [[0, 1, 2], [4, 5]]


def test_pixel_similarity_distinguishes(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    Image.fromarray(base).save(tmp_path / "a.jpg", quality=95)
    Image.fromarray(base).save(tmp_path / "b.jpg", quality=60)  # ta sama treść, inna kompresja
    other = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    Image.fromarray(other).save(tmp_path / "c.jpg", quality=95)
    mad, corr = tools.pixel_similarity(tmp_path / "a.jpg", tmp_path / "b.jpg")
    assert tools.is_true_duplicate(mad, corr)
    mad2, corr2 = tools.pixel_similarity(tmp_path / "a.jpg", tmp_path / "c.jpg")
    assert not tools.is_true_duplicate(mad2, corr2)


def test_label_rank_and_exterior():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
    assert list(clipv.label_rank(probs, np.array([0, 0]))) == [0, 2]
    names = ["exterior", "interior", "wheel"]
    vp = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
    assert list(clipv.is_exterior(vp, names)) == [True, False]


def test_suspicion_levels():
    rank = np.array([0, 5, 5, 0])
    knn = np.array([0.9, 0.1, 0.8, 0.05])
    assert list(audit.suspicion_level(rank, knn)) == ["ok", "high", "medium", "medium"]


def test_knn_agreement_ignores_own_group():
    emb = np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = np.array([0, 0, 1, 1])
    groups = np.array([0, 1, 2, 3])
    agree = audit.knn_agreement(emb, labels, groups, k=1)
    assert list(agree) == [1.0, 1.0, 1.0, 1.0]
    groups2 = np.array([0, 0, 2, 3])  # 0 i 1 to ta sama grupa duplikatów: nie liczą się nawzajem
    agree2 = audit.knn_agreement(emb, labels, groups2, k=1)
    assert agree2[0] == 0.0


def test_split_counts_and_determinism():
    assert splits.split_counts(60, 6, 12) == (6, 12)
    v, t = splits.split_counts(25, 6, 12)
    assert v + t == 10 and t >= v
    files = {"a": [f"a{i}" for i in range(40)], "b": [f"b{i}" for i in range(40)]}
    s1 = splits.split_per_class(files, 6, 12, 42)
    assert s1 == splits.split_per_class(files, 6, 12, 42)
    for parts in s1.values():
        all_f = parts["train"] + parts["val"] + parts["test"]
        assert len(all_f) == len(set(all_f)) == 40
        assert (len(parts["val"]), len(parts["test"])) == (6, 12)


def _row(fn, **kw):
    base = dict(
        filename=fn,
        label="x",
        dup_extra_copy="0",
        dup_conflict="0",
        low_res="0",
        tiny_file="0",
        bad_aspect="0",
    )
    return base | {k: str(v) for k, v in kw.items()}


def test_select_kept_rules():
    rows = [
        _row("ok"),
        _row("extra", dup_extra_copy=1),
        _row("conf", dup_conflict=1),
        _row("small", low_res=1),
        _row("wide", bad_aspect=1),
        _row("dec"),
    ]
    kept, stats = splits.select_kept(rows, None, True)
    assert [r["filename"] for r in kept] == ["ok", "wide", "dec"]
    assert stats["dup_conflict"] == 1 and stats["low_quality"] == 1
    kept2, _ = splits.select_kept(rows, {"dec"}, True)
    assert [r["filename"] for r in kept2] == ["ok", "conf", "wide"]
