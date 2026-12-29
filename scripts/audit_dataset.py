"""Audyt zbioru zdjęć: duplikaty (z weryfikacją pikseli), jakość, spójność etykiet (CLIP + kNN).

Etap A (bez GPU):  python scripts/audit_dataset.py
Etap B (z CLIP):   python scripts/audit_dataset.py --clip --device cuda

Wynik w dataset/audit/: audit_report.csv, summary.json, review.html (strona do przeglądu
podejrzanych zdjęć z eksportem listy do usunięcia). Skrypt nie usuwa i nie zmienia żadnych zdjęć
ani CSV; decyzje stosuje scripts/make_splits.py.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset_tools import (
    class_of,
    clusters,
    compute_hashes,
    duplicate_pairs,
    list_images,
    pixel_similarity,
)

ROOT = Path(__file__).resolve().parents[1]
MIN_SIDE = 300
MIN_BYTES = 15_000
MAX_ASPECT = 2.2
MIN_ASPECT = 0.7
KNN_K = 10
KNN_HIGH = 0.3
KNN_MEDIUM = 0.15
# prawdziwy duplikat po weryfikacji pikseli (kolizje pHash zdjęć studyjnych odrzucamy)
MAD_MAX = 9.0
CORR_MIN = 0.97


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def true_duplicate_clusters(
    paths: list[Path], phash: np.ndarray, dhash: np.ndarray
) -> list[list[int]]:
    pairs = duplicate_pairs(phash, dhash, 8, 14)
    verified = []
    for i, j, dp, dd in pairs:
        mad, corr = pixel_similarity(paths[i], paths[j])
        if mad <= MAD_MAX and corr >= CORR_MIN:
            verified.append((i, j, dp, dd))
    return list(clusters(len(paths), verified).values())


def knn_agreement(
    emb: np.ndarray, labels: np.ndarray, groups: np.ndarray, k: int = KNN_K
) -> np.ndarray:
    """Odsetek k najbliższych sąsiadów (wg kosinusa) z tą samą etykietą; pomija własną grupę duplikatów."""
    n = len(emb)
    out = np.zeros(n, dtype=np.float32)
    for s in range(0, n, 512):
        sim = emb[s : s + 512] @ emb.T
        for r in range(sim.shape[0]):
            sim[r, groups == groups[s + r]] = -np.inf  # własna grupa (w tym ona sama) nie liczy się
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        out[s : s + sim.shape[0]] = (labels[top] == labels[s : s + sim.shape[0], None]).mean(axis=1)
    return out


def suspicion_level(rank: np.ndarray, knn: np.ndarray, top_k: int = 3) -> np.ndarray:
    """'high': etykieta poza top-k CLIP i sąsiedzi się nie zgadzają; 'medium': jedno z dwóch."""
    not_in_top = rank >= top_k
    out = np.full(len(rank), "ok", dtype=object)
    out[not_in_top | (knn < KNN_MEDIUM)] = "medium"
    out[not_in_top & (knn < KNN_HIGH)] = "high"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "dataset" / "images"))
    ap.add_argument("--out", default=str(ROOT / "dataset" / "audit"))
    ap.add_argument("--clip", action="store_true", help="włącz etap B (wymaga open_clip_torch)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clip-model", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = list_images(Path(args.images))
    n = len(paths)
    print(f"Zdjęć: {n}")

    cache = out / "hashes.npz"
    h = None
    if cache.exists():
        z = np.load(cache)
        if list(z["paths"]) == [str(p) for p in paths]:
            h = {k: z[k] for k in ("phash", "dhash", "width", "height", "bytes")}
    if h is None:
        print("Hashowanie…")
        h = compute_hashes(paths, workers=args.workers)
        np.savez(cache, paths=np.array([str(p) for p in paths]), **h)

    classes = sorted({class_of(p) for p in paths})
    cidx = {c: i for i, c in enumerate(classes)}
    labels = np.array([cidx[class_of(p)] for p in paths])

    print("Duplikaty (z weryfikacją pikseli)…")
    dup_clusters = true_duplicate_clusters(paths, h["phash"], h["dhash"])
    group = np.arange(n)
    dup_conflict = np.zeros(n, dtype=bool)
    dup_extra = np.zeros(n, dtype=bool)  # kolejne kopie w tej samej klasie (do usunięcia)
    for cid, members in enumerate(dup_clusters):
        group[members] = n + cid
        if len({labels[m] for m in members}) > 1:
            dup_conflict[members] = True
        else:
            dup_extra[members[1:]] = True

    w, hh, b = h["width"], h["height"], h["bytes"]
    aspect = w / np.maximum(hh, 1)
    low_res = np.minimum(w, hh) < MIN_SIDE
    tiny_file = b < MIN_BYTES
    bad_aspect = (aspect > MAX_ASPECT) | (aspect < MIN_ASPECT)

    rank = np.zeros(n, dtype=int)
    p_label = np.full(n, np.nan)
    knn = np.full(n, np.nan)
    top3: list[str] = [""] * n
    suggested = [""] * n
    non_exterior = np.zeros(n, dtype=bool)
    view_name = [""] * n
    level = np.full(n, "n/a", dtype=object)

    if args.clip:
        from clip_verify import ClipVerifier, is_exterior, label_rank, load_classes

        verifier = ClipVerifier(
            device=args.device, **({"model_name": args.clip_model} if args.clip_model else {})
        )
        class_names = [f"{m} {c}" for m, c in verifier.classes]
        slugs = [
            f"{m.lower()}_{c.lower()}".replace(" ", "_").replace("-", "_")
            for m, c in load_classes()
        ]
        if sorted(slugs) != classes:
            sys.exit("Foldery w dataset/images nie zgadzają się z classes.json")
        clip_labels = np.array([slugs.index(class_of(p)) for p in paths])

        print("Embeddingi CLIP…")
        emb, ok = verifier.encode_images(paths)
        np.save(out / "clip_embeddings.npy", emb.astype(np.float16))
        probs = verifier.class_probs(emb)
        rank = label_rank(probs, clip_labels)
        p_label = probs[np.arange(n), clip_labels]
        knn = knn_agreement(emb, clip_labels, group)
        level = suspicion_level(rank, knn)
        vp = verifier.view_probs(emb)
        non_exterior = ~is_exterior(vp, verifier.view_names)
        for i in range(n):
            order = np.argsort(-probs[i])[:3]
            top3[i] = "; ".join(f"{class_names[j]} {probs[i, j]:.2f}" for j in order)
            suggested[i] = class_names[order[0]]
            view_name[i] = verifier.view_names[int(vp[i].argmax())]
        level[~ok] = "high"

    rows = []
    for i, p in enumerate(paths):
        rows.append(
            {
                "filename": rel(p),
                "label": class_of(p),
                "dup_group": int(group[i]) if group[i] >= n else "",
                "dup_conflict": int(dup_conflict[i]),
                "dup_extra_copy": int(dup_extra[i]),
                "low_res": int(low_res[i]),
                "tiny_file": int(tiny_file[i]),
                "bad_aspect": int(bad_aspect[i]),
                "clip_rank_of_label": int(rank[i]) if args.clip else "",
                "clip_p_label": round(float(p_label[i]), 4) if args.clip else "",
                "knn_agree": round(float(knn[i]), 2) if args.clip else "",
                "suspicion": level[i],
                "non_exterior": int(non_exterior[i]),
                "view": view_name[i],
                "clip_top3": top3[i],
                "clip_suggested": suggested[i],
            }
        )
    with open(out / "audit_report.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    summary = {
        "images": n,
        "duplicate_clusters": len(dup_clusters),
        "conflicting_duplicates_images": int(dup_conflict.sum()),
        "same_class_extra_copies": int(dup_extra.sum()),
        "low_res": int(low_res.sum()),
        "tiny_file": int(tiny_file.sum()),
        "bad_aspect": int(bad_aspect.sum()),
    }
    if args.clip:
        summary |= {
            "clip_top1_agrees_with_label": float((rank == 0).mean()),
            "clip_label_in_top3": float((rank < 3).mean()),
            "suspicion_counts": dict(Counter(level.tolist())),
            "non_exterior": int(non_exterior.sum()),
            "worst_classes_by_top1": sorted(
                ((c, float((rank[labels == cidx[c]] == 0).mean())) for c in classes),
                key=lambda x: x[1],
            )[:10],
        }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_review_html(out, paths, rows, dup_clusters, args.clip)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Raport: {out / 'audit_report.csv'}\nPrzegląd: {out / 'review.html'}")


def _card(r: dict, checked: bool, tag: str) -> str:
    fn = html.escape(r["filename"])
    src = "../../" + fn  # review.html leży w dataset/audit/
    info = [f"<b>{html.escape(r['label'])}</b>"]
    if r["clip_top3"]:
        info.append(f"CLIP: {html.escape(r['clip_top3'])}")
        info.append(f"kNN: {r['knn_agree']}, ranga etykiety: {r['clip_rank_of_label']}")
    if r["view"] and r["view"] != "exterior":
        info.append(f"ujęcie: {html.escape(r['view'])}")
    return (
        f'<div class="card"><label><input type="checkbox" class="rm" data-f="{fn}"'
        f'{" checked" if checked else ""}> usuń</label> <span class="tag">{html.escape(tag)}</span>'
        f'<img loading="lazy" src="{src}"><div class="meta">{"<br>".join(info)}</div></div>'
    )


def write_review_html(out: Path, paths, rows, dup_clusters, has_clip: bool) -> None:
    by_name = {r["filename"]: r for r in rows}
    sections: list[tuple[str, list[str]]] = []

    conflicts = [
        [rows[m] for m in members]
        for members in dup_clusters
        if len({rows[m]["label"] for m in members}) > 1
    ]
    sections.append(
        (
            "Duplikaty z różnymi etykietami (to samo zdjęcie w kilku klasach; zostaw odznaczone tylko to z poprawną klasą)",
            [
                '<div class="group">'
                + "".join(_card(r, True, f"grupa {r['dup_group']}") for r in g)
                + "</div>"
                for g in conflicts
            ],
        )
    )
    if has_clip:
        high = [r for r in rows if r["suspicion"] == "high"]
        med = [r for r in rows if r["suspicion"] == "medium"]
        ne = [r for r in rows if r["non_exterior"] and r["suspicion"] not in ("high",)]
        sections.append(
            ("Wysokie podejrzenie błędnej etykiety", [_card(r, True, "wysokie") for r in high])
        )
        sections.append(
            (
                "Średnie podejrzenie (sprawdź; domyślnie zostają)",
                [_card(r, False, "średnie") for r in med],
            )
        )
        sections.append(
            (
                "Ujęcie inne niż zewnętrzne (wnętrze, detal, rysunek)",
                [_card(r, False, "ujęcie") for r in ne],
            )
        )
    lowq = [r for r in rows if r["low_res"] or r["tiny_file"] or r["bad_aspect"]]
    sections.append(
        (
            "Niska jakość (mała rozdzielczość / plik / dziwne proporcje)",
            [_card(r, False, "jakość") for r in lowq],
        )
    )

    body = "".join(
        f"<h2>{html.escape(t)} ({len(cards)})</h2><div class='grid'>{''.join(cards)}</div>"
        for t, cards in sections
    )
    page = f"""<!doctype html><html lang="pl"><meta charset="utf-8"><title>Przegląd zbioru</title>
<style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}}
.card{{width:230px;background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px;font-size:12px}}
.card img{{width:100%;height:150px;object-fit:contain;background:#f0f0f0}}
.group{{display:flex;gap:6px;border:2px solid #e0a800;padding:4px;border-radius:8px}}
.tag{{float:right;color:#888}}.meta{{margin-top:4px;color:#444}}
#bar{{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ccc;z-index:5}}
</style><body>
<div id="bar"><b>Zaznaczone do usunięcia: <span id="cnt">0</span></b>
<button onclick="exportList()">Pobierz decyzje (decisions.txt)</button>
<span style="color:#666"> Zaznaczenie = usuń zdjęcie ze zbioru. Plik zapisz w dataset/audit/decisions.txt.</span></div>
{body}
<script>
const boxes=[...document.querySelectorAll('.rm')];
function upd(){{document.getElementById('cnt').textContent=new Set(boxes.filter(b=>b.checked).map(b=>b.dataset.f)).size}}
boxes.forEach(b=>b.addEventListener('change',()=>{{
  boxes.filter(x=>x.dataset.f===b.dataset.f).forEach(x=>x.checked=b.checked);upd()}}));
function exportList(){{
  const s=[...new Set(boxes.filter(b=>b.checked).map(b=>b.dataset.f))].sort().join('\\n')+'\\n';
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{{type:'text/plain'}}));
  a.download='decisions.txt';a.click()}}
upd();
</script></body></html>"""
    (out / "review.html").write_text(page, encoding="utf-8")
    _ = by_name, paths


if __name__ == "__main__":
    main()
