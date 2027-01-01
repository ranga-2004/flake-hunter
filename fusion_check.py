"""
What did affirmative fusion add, and was it right?

Uses the predictions TRAIN.bat already saved, so nothing is trained or run on the GPU.
Networks are added in order of their validation score, best first. An outline from a later
network is kept only if it overlaps nothing kept so far (IoU < 0.5).

Double-click FUSION.bat, or:  py fusion_check.py
"""
import json
import os
import pickle
import sys

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO

import flake_dl as F


def fuse(networks):
    """networks: list of {image id: [(layer, contour, confidence, rle)]}, best first."""
    out = {}
    for img in networks[0]:
        kept = []
        for net in networks:
            new = net.get(img, [])
            if kept and new:
                iou = mu.iou([r for *_, r in new], [r for *_, r in kept], [0] * len(kept))
                new = [o for o, row in zip(new, iou) if row.max() < 0.5]
            kept = kept + list(new)
        out[img] = kept
    return out


def main(runs):
    pk, gf = os.path.join(runs, "_Graphene_deep-learning_preds.pkl"), os.path.join(runs, "_Graphene_gt_subset.json")
    for p in (pk, gf):
        if not os.path.exists(p): sys.exit(f"Missing {p}\nRun TRAIN.bat first: it saves the predictions this needs.")
    with open(pk, "rb") as h: _, methods = pickle.load(h)
    nets = {n.replace("U-Net ", ""): dict(rows) for n, rows in methods.items() if n.startswith("U-Net")}
    names = list(nets)                                        # saved best validation score first
    if len(names) < 2: sys.exit("Fusion needs at least two trained networks.")
    with open(gf) as f: gt = F._fix_gt(json.load(f))
    layer_of_cat = {c["id"]: F.layer_of(c) for c in gt["categories"]}; cat_of = {v: k for k, v in layer_of_cat.items()}
    layers = sorted(cat_of)
    G = COCO(); G.dataset = gt
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): G.createIndex()
    truth = {}
    for a in gt["annotations"]: truth.setdefault((a["image_id"], layer_of_cat[a["category_id"]]), []).append(G.annToRLE(a))

    def score(d):
        preds = [{"image_id": i, "category_id": cat_of.get(k, k), "segmentation": r, "score": float(s)}
                 for i, o in d.items() for k, _, s, r in o]
        res = F.coco_scores(gf, preds); by = {F.layer_of({"name": n, "id": 0}): v for n, v in res.items()}
        ap = [by[l]["AP50"] for l in layers if by.get(l) and by[l]["AP50"] is not None]
        ar = [by[l]["AR50"] for l in layers if by.get(l) and by[l]["AR50"] is not None]
        return by, float(np.mean(ap)), float(np.mean(ar)), len(preds)

    sets = [(n, [n]) for n in names] + [(" + ".join(names[:k]), names[:k]) for k in range(2, len(names) + 1)]
    if len(names) == 3: sets.insert(4, (f"{names[0]} + {names[2]}", [names[0], names[2]]))
    out = ["# Affirmative fusion, step by step", "", "Networks in order of validation score: " + ", ".join(names), "",
           "| Networks | " + " | ".join(f"{l}L AP50 | {l}L AR50" for l in layers) + " | mean AP50 | mean AR50 | outlines |",
           "|---" * (2 * len(layers) + 4) + "|"]
    f1 = lambda v: "–" if v is None else f"{v:.1f}"
    for label, use in sets:
        print("  scoring", label, "…", flush=True)
        by, ap, ar, n = score(fuse([nets[u] for u in use]))
        out.append(f"| {label} | " + " | ".join(f"{f1(by[l]['AP50'])} | {f1(by[l]['AR50'])}" for l in layers) + f" | {ap:.1f} | {ar:.1f} | {n} |")

    # which of the outlines each later network adds are real, newly found flakes?
    out += ["", "## What each extra network added", "",
            "An added outline is right if it matches a labelled flake of the same layer number (IoU at least 0.5) that the networks before it had missed.", "",
            "| Added by | layer | outlines added | right | wrong | share right |", "|---|---|---|---|---|---|"]
    for k in range(1, len(names)):
        before, after = fuse([nets[u] for u in names[:k]]), fuse([nets[u] for u in names[:k + 1]])
        add = {l: 0 for l in layers}; right = {l: 0 for l in layers}
        for img in after:
            for l in layers:
                t = truth.get((img, l), []); old = [r for q, _, _, r in before[img] if q == l]
                new = sorted([(s, r) for q, _, s, r in after[img][len(before[img]):] if q == l], key=lambda z: -z[0])
                add[l] += len(new)
                if not new or not t: continue
                found = set(np.flatnonzero((mu.iou(old, t, [0] * len(t)) >= 0.5).any(0)).tolist()) if old else set()
                for (_, r), row in zip(new, mu.iou([r for _, r in new], t, [0] * len(t))):
                    j = [j for j in np.argsort(-row) if row[j] >= 0.5 and j not in found]
                    if j: found.add(int(j[0])); right[l] += 1
        for l in layers + ["all"]:
            a = sum(add.values()) if l == "all" else add[l]; r = sum(right.values()) if l == "all" else right[l]
            out.append(f"| {names[k]} | {l if l == 'all' else str(l) + 'L'} | {a} | {r} | {a - r} | {'–' if not a else f'{100 * r / a:.0f}%'} |")
    dst = os.path.join(runs, "Graphene_fusion.md")
    with open(dst, "w", encoding="utf-8") as f: f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out) + f"\n\nSaved: {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(F.HERE, "runs"))
