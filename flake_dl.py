"""
flake_dl.py — deep-learning flake detection for Flake Hunter
=============================================================
The imec SEM-defect recipe (Dehaerne, Dey, Halder et al.: a deep detector on several
ResNet backbones, a focal loss for class imbalance, an ensemble of the backbones, and
per-class AP on held-out data) applied to optical images of exfoliated 2D flakes,
trained and tested on the public 2DMatGMM datasets (Uslu et al., Mach. Learn.: Sci.
Technol. 5, 015027 (2024); data: doi.org/10.5281/zenodo.8042835, CC-BY 4.0).

  • network   U-Net segmentation (segmentation_models_pytorch), one class per layer number
  • input     optical contrast (I - I_bg) / I_bg — flake_hunter.contrast_input, shared with
              the app, so training and inference see the same thing
  • loss      focal + Dice (the background/flake imbalance is ~10^4 : 1)
  • ensemble  ResNet18 / 34 / 50 backbones: probability averaging, and imec's "affirmative"
              fusion (best model's flakes + the others' non-overlapping ones)
  • metrics   per-class AP50 / AR50 (COCO, IoU 0.5) on their test split, next to the
              2DMatGMM detector and Flake Hunter's colour-contrast detector
  • export    ONNX for Flake Hunter (Hunt tab → Detector → Deep learning)

Not ported: imec's learned SEM denoiser. Low-dose SEM is shot-noise limited; a 20x optical
image is not, and 2DMatGMM gets by with a 5x5 median. `--median` adds that filter as an
ablation; a learned denoiser is worth adding only if 1L recall turns out to be noise-limited.

Windows + NVIDIA GPU (e.g. RTX 4060), from the FlakeHunter folder:
  py -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  py -m pip install segmentation-models-pytorch pycocotools onnx onnxruntime
  py flake_dl.py download --material Graphene                 # 565 MB from Zenodo
  py flake_dl.py train --material Graphene --encoder resnet34 --smoke   # 2-min check
  py flake_dl.py train --material Graphene --encoder resnet18
  py flake_dl.py train --material Graphene --encoder resnet34
  py flake_dl.py train --material Graphene --encoder resnet50
  git clone https://github.com/Jaluus/2DMatGMM ..\\2DMatGMM  &  py -m pip install numba
  py flake_dl.py evaluate --material Graphene --gmm_repo ..\\2DMatGMM
  py flake_dl.py export --material Graphene
Results land in runs/: <material>_results.md (send me that file) and .json.
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import pickle
import random
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))      # data/ and runs/ live next to this file,
sys.path.insert(0, HERE)                              # so it works from any terminal folder
from flake_hunter import (background_bgr, contrast_input, instances_from_classmap, INPUT_SCALE,   # noqa: E402
                          DetectionConfig, FlakeHunterPipeline, GmmEngine)

ZENODO = "https://zenodo.org/records/8042835/files/{}_Dataset.zip?download=1"
ENCODERS = ("resnet18", "resnet34", "resnet50")
MIN_AREA = 200          # px — the 2DMatGMM detector's size threshold
# 2DMatGMM paper, Table 1 (their GMM detector on their test split), for reference
PAPER = {"Graphene": {"AP50": [48.5, 55.0, 58.1, 58.0], "AR50": [89.2, 80.3, 84.6, 88.4]},
         "WSe2":     {"AP50": [62.1, 57.1, 52.8],       "AR50": [70.5, 66.9, 80.7]}}


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _image_dirs(root: Path) -> list[Path]:
    """Every folder under root that directly holds image files."""
    out = []
    for dp, _, files in os.walk(root):
        if any(os.path.splitext(f)[1].lower() in IMG_EXT for f in files): out.append(Path(dp))
    return out


MATERIALS = ("graphene", "wse2")


def _other(rel: str, material: str) -> bool:
    """True if a path belongs to a different material than the one asked for."""
    return any(m in rel for m in MATERIALS if m != material.lower()) and material.lower() not in rel


def run_name(a) -> str:
    """Name of one training run, e.g. Graphene_resnet18, or Graphene_resnet18_s2 for random start 2."""
    return f"{a.material}_{a.encoder}{'_median' if a.median else ''}{f'_s{a.seed}' if a.seed else ''}"


def default_models(a) -> list[str]:
    """Finished models of one kind: plain ones, or the --median ablation. Never a mix of both, or repeats."""
    found = [p for p in sorted(glob.glob(os.path.join(a.out, f"{a.material}_*.pt")))
             if not p.endswith("_smoke.pt") and not re.search(r"_s\d+\.pt$", p)]
    want = bool(getattr(a, "median", False))
    use = [p for p in found if p.endswith("_median.pt") == want]
    left = len(found) - len(use)
    if left: print(f"  (leaving out {left} {'plain' if want else 'median-filter'} model(s); "
                   f"{'drop' if want else 'add'} --median to use those)")
    return use


def _split_dir(d: Path, split: str, masks: bool, dirs=None) -> Path | None:
    """
    The folder of a split's images or masks, whatever it is called: train_images,
    train/images, images/train, train_semantic_masks, …
    """
    best = None
    for p in (dirs if dirs is not None else _image_dirs(d)):
        if d != p and d not in p.parents: continue
        rel = "/".join(p.relative_to(d).parts).lower() if p != d else ""
        is_mask = "mask" in rel or "label" in rel or "annot" in rel
        if split not in rel or is_mask != masks: continue
        if masks and "instance" in rel and "semantic" not in rel: continue
        key = (0 if "semantic" in rel else 1, len(p.parts), rel)
        if best is None or key < best[0]: best = (key, p)
    return best[1] if best else None


def _tree(root: Path, limit=40) -> str:
    rows = []
    for dp, dn, files in os.walk(root):
        dn.sort()
        rel = os.path.relpath(dp, root)
        rows.append(f"  {rel}/  ({len(files)} files" +
                    (f", e.g. {sorted(files)[0]}" if files else "") + ")")
        if len(rows) >= limit: rows.append("  …"); break
    return "\n".join(rows)


def material_dir(root: str, material: str) -> Path:
    """The dataset folder: the smallest one that holds train images, train masks and test images."""
    r = Path(root)
    if not r.exists(): sys.exit(f"No data folder {r} — run:  py flake_dl.py download --material {material}")
    dirs = [p for p in _image_dirs(r) if not _other(str(p.relative_to(r)).lower(), material)]
    cands = set()
    for p in dirs:
        for q in [p, *p.parents]:
            if q == r.parent: break
            if q in cands or q == p: continue
            if _split_dir(q, "train", False, dirs) and _split_dir(q, "train", True, dirs) and \
               _split_dir(q, "test", False, dirs): cands.add(q)
    if not cands:
        sys.exit(f"No '{material}' dataset found under {r}. What is there:\n{_tree(r)}\n"
                 f"If that is empty, run:  py flake_dl.py download --material {material}\n"
                 "Otherwise paste me this list.")
    named = [q for q in cands if material.lower() in str(q.relative_to(r)).lower()]
    pool = named or list(cands)
    return max(pool, key=lambda q: len(q.parts))           # innermost folder that has everything


def _fetch(url: str, dest: str, tries: int = 20):
    """
    Resumable download with visible progress: a browser-like User-Agent, a 60 s stall
    timeout, and HTTP Range requests to continue a partial .part file after a stall
    or a Ctrl+C (just run the same command again).
    """
    part = dest + ".part"
    for attempt in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (FlakeHunter flake_dl.py)",
            **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:          # server ignored the range: start over
                    have = 0
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else None
                mode = "ab" if have else "wb"
                t0, last, got = time.time(), 0.0, 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk: break
                        f.write(chunk); got += len(chunk)
                        now = time.time()
                        if now - last > 1.0:
                            last = now; done = have + got
                            pct = f" ({100*done/total:5.1f} %)" if total else ""
                            print(f"\r  {done/1e6:8.1f}" + (f" / {total/1e6:.1f}" if total else "")
                                  + f" MB{pct}  {got/1e6/max(1e-6, now-t0):5.1f} MB/s   ", end="", flush=True)
            done = os.path.getsize(part)
            if total is None or done >= total:
                os.replace(part, dest); print(f"\r  {done/1e6:8.1f} MB — done.{' ' * 30}"); return
            print(f"\n  connection closed early at {done/1e6:.1f} MB — resuming …")
        except (OSError, TimeoutError) as e:
            print(f"\n  download stalled or failed ({e}); retry {attempt}/{tries} in 5 s — "
                  "progress so far is kept")
            time.sleep(5)
    sys.exit("Download kept failing. Get the zip in a browser instead (see the message above) "
             f"and put it at {dest}")


def download(material: str, root: str):
    os.makedirs(root, exist_ok=True)
    try:
        d = material_dir(root, material)
        print(f"Dataset already unpacked: {d}"); return
    except SystemExit:
        pass
    z = os.path.join(root, f"{material}_Dataset.zip")
    if not os.path.exists(z):
        url = ZENODO.format(material)
        print(f"Downloading {material} dataset from Zenodo (about "
              f"{'565' if material == 'Graphene' else '200'} MB) …\n"
              f"  If this crawls, download it in a browser instead:\n    {url}\n"
              f"  save it as {os.path.abspath(z)} and run this command again.")
        _fetch(url, z)
    dest = os.path.join(root, material)
    print(f"Unzipping into {dest} …")
    try:
        with zipfile.ZipFile(z) as f: f.extractall(dest)
        for inner in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
            print(f"  unpacking {os.path.relpath(inner, dest)} …")
            with zipfile.ZipFile(inner) as f: f.extractall(os.path.dirname(inner))
    except zipfile.BadZipFile:
        os.replace(z, z + ".bad")
        sys.exit(f"{z} is incomplete or corrupt (renamed to .bad) — run the command again.")
    d = material_dir(root, material); dirs = _image_dirs(d)
    n = lambda sp: len(os.listdir(_split_dir(d, sp, False, dirs)))
    print(f"Ready: {d}  ({n('train')} train, {n('test')} test images)")


def _keep(d: Path, dirs):
    """Drop sub-folders of a different material (d itself was chosen for this one)."""
    mats = [m for m in MATERIALS if m in str(d).lower()] or None
    if mats: return dirs
    return [p for p in dirs if not any(m in str(p.relative_to(d)).lower() for m in MATERIALS[1:])
            or any(MATERIALS[0] in x.lower() for x in p.relative_to(d).parts)]


def _files(p: Path | None) -> list[str]:
    if p is None: return []
    return sorted(str(p / f) for f in os.listdir(p) if os.path.splitext(f)[1].lower() in IMG_EXT)


def pairs(d: Path, split: str):
    """(image, semantic mask) paths, matched by file name (masks may carry a suffix)."""
    dirs = _keep(d, _image_dirs(d))
    idir, mdir = _split_dir(d, split, False, dirs), _split_dir(d, split, True, dirs)
    masks = {Path(p).stem: p for p in _files(mdir)}; out = []
    for p in _files(idir):
        st = Path(p).stem
        m = masks.get(st) or next((masks[k] for k in masks if k.startswith(st) or st.startswith(k)), None)
        if m: out.append((p, m))
    if not out:
        sys.exit(f"No image/mask pairs for '{split}' (images: {idir}, masks: {mdir}). Paste me this:\n{_tree(d)}")
    return out


def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3: m = m[..., 0]
    return m.astype(np.uint8)


_ANN_CACHE: dict = {}


def test_annotations(d: Path) -> str:
    """The COCO file covering the test images (preferring the > 300 px version, as in the paper)."""
    if str(d) in _ANN_CACHE: return _ANN_CACHE[str(d)]
    names = {Path(p).name for p in _files(_split_dir(d, "test", False))}
    best = None
    for j in glob.glob(str(d / "**" / "*.json"), recursive=True):
        try:
            with open(j, encoding="utf-8") as f: c = json.load(f)
        except (OSError, ValueError): continue
        if not isinstance(c, dict) or not {"images", "annotations", "categories"} <= set(c): continue
        hit = len(names & {Path(i["file_name"]).name for i in c["images"]})
        if not hit: continue
        b = os.path.basename(j).lower()
        key = (hit, "300" in b, "full" not in b, "test" in b)
        if best is None or key > best[0]: best = (key, j)
    if best is None:
        have = "\n".join(f"  {os.path.relpath(p, d)}" for p in glob.glob(str(d / "**" / "*.json"), recursive=True)) or "  (no .json files)"
        sys.exit(f"No COCO annotation file for the test images under {d}. JSON files there:\n{have}\nPaste me this list.")
    _ANN_CACHE[str(d)] = best[1]
    return best[1]


def layer_of(cat: dict) -> int:
    """Layer number of a COCO category ('1', '1L', …), falling back to its id."""
    m = re.match(r"\s*(\d+)", str(cat["name"]))
    return int(m.group(1)) if m else int(cat["id"])


def class_names(d: Path) -> list[str]:
    with open(test_annotations(d)) as f: cats = json.load(f)["categories"]
    return ["background"] + [f"{i}L" for i in range(1, max(layer_of(c) for c in cats) + 1)]


def preprocess(img: np.ndarray, median: bool) -> np.ndarray:
    if median: img = cv2.medianBlur(img, 5)
    return contrast_input(img) * INPUT_SCALE


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  (torch imported lazily, so `evaluate --skip_dl` and tests run without it)
# ══════════════════════════════════════════════════════════════════════════════

def _torch():
    try:
        import torch, segmentation_models_pytorch as smp       # noqa: E401
    except ImportError:
        sys.exit("Needs PyTorch + segmentation-models-pytorch — see the install lines at the top.")
    return torch, smp


class TileSet:
    """
    Random training crops. 70 % are picked to contain a flake of a class chosen uniformly,
    so rare classes (4L) are seen as often as common ones. Each image is decoded once per
    `per_image` crops, and only the crop is normalised, so the loader keeps up with the GPU.
    Torch-free and picklable (Windows DataLoader workers).
    """

    def __init__(self, items, n_classes, crop=512, length=1600, flake_bias=0.7, median=False,
                 seed=0, per_image=4):
        self.items, self.crop, self.length, self.K = items, crop, length, n_classes
        self.bias, self.median, self.seed, self.per_image = flake_bias, median, seed, per_image
        self.has = {k: [] for k in range(1, n_classes)}         # class -> images containing it
        self.bg = []                                            # substrate colour per image
        for i, (ip, mp) in enumerate(items):
            for v in np.unique(read_mask(mp)):
                if 0 < v < n_classes: self.has[int(v)].append(i)
            self.bg.append(background_bgr(self._read(ip)))
        self.classes = [k for k, v in self.has.items() if v]
        self._r = None; self._np = None; self._cur = None; self._left = 0

    def __len__(self): return self.length

    def _read(self, path):
        img = cv2.imread(path)
        return cv2.medianBlur(img, 5) if self.median else img

    def _next_image(self, i=None):
        i = self._r.randrange(len(self.items)) if i is None else i
        self._cur = (i, self._read(self.items[i][0]), read_mask(self.items[i][1]))
        self._left = self.per_image

    def __getitem__(self, idx):
        if self._r is None:                                     # once per worker process
            s0 = self.seed * 100003 + idx                       # each worker's first idx differs, every run's doesn't
            self._r = random.Random(s0); self._np = np.random.default_rng(s0)
        r = self._r
        want = r.choice(self.classes) if self.classes and r.random() < self.bias else 0
        if self._left <= 0 or (want and not (self._cur[2] == want).any()):
            self._next_image(r.choice(self.has[want]) if want else None)
        self._left -= 1
        i, img, m = self._cur
        H, W = m.shape; c = min(self.crop, H, W)
        y0, x0 = r.randrange(H - c + 1), r.randrange(W - c + 1)
        if want:
            ys, xs = np.nonzero(m[::4, ::4] == want)
            if len(ys):
                j = r.randrange(len(ys))
                y0 = int(np.clip(4 * ys[j] - r.randrange(c), 0, H - c))
                x0 = int(np.clip(4 * xs[j] - r.randrange(c), 0, W - c))
        x = contrast_input(img[y0:y0 + c, x0:x0 + c], self.bg[i]) * INPUT_SCALE
        y = m[y0:y0 + c, x0:x0 + c]
        # flips/rotations; small per-channel gain ~ oxide-thickness changes; sensor noise
        if r.random() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
        if r.random() < 0.5: x, y = x[::-1], y[::-1]
        k = r.randrange(4); x, y = np.rot90(x, k), np.rot90(y, k)
        x = x * self._np.normal(1.0, 0.05, 3).astype(np.float32)
        x = x + self._np.normal(0.0, abs(r.gauss(0, 0.05)), x.shape).astype(np.float32)
        return (np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32),
                np.ascontiguousarray(np.where(y < self.K, y, 0).astype(np.int64)))


def build_model(smp, encoder, n_classes, pretrained=True):
    try:
        return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                        in_channels=3, classes=n_classes)
    except Exception as e:
        if not pretrained: raise
        sys.exit(f"Could not get the ImageNet weights for {encoder} ({type(e).__name__}: {e}).\n"
                 "They are downloaded once from huggingface.co — check the internet connection and retry.")


def train(a):
    torch, smp = _torch()
    d = material_dir(a.data, a.material); names = class_names(d); K = len(names)
    items = pairs(d, "train")
    seen = set()
    for _, mp in items[:: max(1, len(items) // 20)]: seen |= set(np.unique(read_mask(mp)).tolist())
    if max(seen) >= K:
        sys.exit(f"Mask values {sorted(seen)} don't fit classes {names} — tell me, the masks use another encoding.")
    random.Random(1).shuffle(items)
    n_val = max(4, len(items) // 10)
    val, tr = items[:n_val], items[n_val:]
    if a.batch is None: a.batch = 4 if a.encoder == "resnet50" else 8        # fits an 8 GB GPU
    if a.steps is None: a.steps = max(50, 1600 // a.batch)                   # ~1600 crops per epoch
    torch.manual_seed(a.seed)
    steps, epochs = (20, 1) if a.smoke else (a.steps, a.epochs)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{a.material}: {len(tr)} train / {len(val)} val images · classes {names} · {a.encoder} on {dev}")
    if dev.type == "cpu": print("  (no CUDA GPU found — this will be slow; check the torch install line)")
    done = os.path.join(a.out, run_name(a) + ".done")
    if os.path.exists(done) and not a.smoke and not a.force:
        print(f"  {run_name(a)} is already trained ({done}) — skipping. Use --force to retrain."); return
    print("  indexing training images …", flush=True)
    ds = TileSet(tr, K, a.crop, steps * a.batch, median=a.median, seed=a.seed)
    print("  images per class: " + ", ".join(f"{names[k]} {len(v)}" for k, v in ds.has.items()))
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                                     persistent_workers=a.workers > 0, pin_memory=dev.type == "cuda",
                                     drop_last=True)
    if dev.type == "cuda": torch.backends.cudnn.benchmark = True
    model = build_model(smp, a.encoder, K).to(dev)
    focal = smp.losses.FocalLoss("multiclass", gamma=2.0)
    dice = smp.losses.DiceLoss("multiclass", from_logits=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=epochs * steps + 1, pct_start=0.1)
    amp = dev.type == "cuda"
    try:    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError): scaler = torch.cuda.amp.GradScaler(enabled=amp)
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, f"{a.material}_{a.encoder}_smoke.pt" if a.smoke else run_name(a) + ".pt")
    best = -1.0; t0 = time.time()
    try:
        for ep in range(1, epochs + 1):
            model.train(); run = 0.0; te = time.time()
            for i, (x, y) in enumerate(dl, 1):
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                    out = model(x)
                loss = focal(out.float(), y) + dice(out.float(), y)     # losses in float32
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                run += loss.item()
                if i % 25 == 0 or i == 1:
                    pace = (time.time() - t0) / max(1, (ep - 1) * steps + i) if ep > 1 else (time.time() - te) / i
                    left = (epochs * steps - (ep - 1) * steps - i) * pace
                    print(f"\r  epoch {ep}/{epochs}  step {i}/{steps}  loss {run/i:.3f}  "
                          f"{i/(time.time()-te):.1f} it/s  ~{left/60:.0f} min left   ", end="", flush=True)
            miou = validate(torch, model, val, K, dev, a.median, limit=4 if a.smoke else None)
            note = ""
            if miou > best:
                best = miou; note = "  ← saved"
                torch.save({"state_dict": model.state_dict(), "encoder": a.encoder, "classes": names,
                            "input_scale": INPUT_SCALE, "median": a.median, "val_miou": miou, "seed": a.seed,
                            "epoch": ep, "smoke": a.smoke}, ck)
            print(f"\repoch {ep:3d}/{epochs}  loss {run/max(1, i):.4f}  val flake-mIoU {miou:.3f}"
                  f"  [{(time.time()-t0)/60:.1f} min]{note}{' ' * 25}", flush=True)
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"\nGPU ran out of memory at batch {a.batch}. Rerun with --batch {max(1, a.batch // 2)}.")
    print(f"Best val flake-mIoU {best:.3f} → {ck}")
    if not a.smoke:
        with open(done, "w") as f: json.dump({"val_miou": best, "epochs": epochs, "checkpoint": ck}, f)
    if a.smoke: print("Set-up works. Now run the three full trainings (without --smoke).")


def _pad32(x):
    H, W = x.shape[:2]
    return np.pad(x, ((0, (-H) % 32), (0, (-W) % 32), (0, 0)), mode="reflect"), H, W


def to_tensor(torch, img, dev, median=False):
    x, H, W = _pad32(preprocess(img, median))
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(dev), H, W


def softmax_t(torch, model, t, H, W, dev):
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        return torch.softmax(model(t).float(), 1)[0, :, :H, :W]


def class_map(torch, p):
    """KxHxW probabilities on the GPU -> (uint8 class map, float32 confidence) in RAM."""
    conf, cls = p.max(0)
    return cls.to(torch.uint8).cpu().numpy(), conf.cpu().numpy()


def probs(torch, models, img, dev, median=False):
    """Mean softmax over models -> KxHxW float32."""
    t, H, W = to_tensor(torch, img, dev, median)
    acc = sum(softmax_t(torch, m, t, H, W, dev) for m in models)
    return (acc / len(models)).cpu().numpy()


def validate(torch, model, val, K, dev, median, limit=None):
    model.eval(); inter = np.zeros(K); union = np.zeros(K)
    for p, mp in val[:limit]:
        t, H, W = to_tensor(torch, cv2.imread(p), dev, median)
        pred, _ = class_map(torch, softmax_t(torch, model, t, H, W, dev)); gt = read_mask(mp)
        c = np.bincount((gt.astype(np.int64) * K + pred).ravel(), minlength=K * K).reshape(K, K)
        inter += np.diag(c); union += c.sum(0) + c.sum(1) - np.diag(c)
    ok = union[1:] > 0
    return float((inter[1:][ok] / union[1:][ok]).mean()) if ok.any() else 0.0


def load_models(torch, smp, paths, dev):
    out = []
    for p in paths:
        ck = torch.load(p, map_location=dev, weights_only=False)
        m = build_model(smp, ck["encoder"], len(ck["classes"]), pretrained=False)
        m.load_state_dict(ck["state_dict"]); out.append((m.to(dev).eval(), ck))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def _rle(cnt, shape):
    """
    Filled contour -> COCO RLE without drawing a full-size mask: rasterise inside the bounding
    box, then write the runs at their full-image, column-major positions (exact, ~20x faster).
    """
    from pycocotools import mask as mu
    H, W = shape; x, y, w, h = cv2.boundingRect(cnt)
    m = np.zeros((h, w), np.uint8); cv2.drawContours(m, [cnt], -1, 1, -1, offset=(-x, -y))
    cols, rows = np.nonzero(m.T)                                  # column-major order
    pos = (cols.astype(np.int64) + x) * H + rows + y
    if len(pos) == 0:
        counts = np.array([H * W])
    else:
        brk = np.flatnonzero(np.diff(pos) != 1)
        starts = pos[np.r_[0, brk + 1]]; ends = pos[np.r_[brk, len(pos) - 1]] + 1
        counts = np.empty(2 * len(starts) + 1, np.int64)
        counts[0] = starts[0]; counts[1::2] = ends - starts
        counts[2:-1:2] = starts[1:] - ends[:-1]; counts[-1] = H * W - ends[-1]
        if counts[-1] == 0: counts = counts[:-1]
    return mu.frPyObjects([{"counts": counts.tolist(), "size": [H, W]}], H, W)[0]


def _fix_gt(gt):
    """pycocotools needs 'iscrowd' and 'area' on every annotation."""
    from pycocotools import mask as mu
    hw = {i["id"]: (i["height"], i["width"]) for i in gt["images"]}
    for x in gt["annotations"]:
        x.setdefault("iscrowd", 0)
        if "area" not in x:
            seg = x["segmentation"]; h, w = hw[x["image_id"]]
            r = mu.merge(mu.frPyObjects(seg, h, w)) if isinstance(seg, list) else seg
            x["area"] = float(mu.area(r))
    return gt


def coco_scores(gt_file, preds, class_agnostic=False):
    """Per-category AP50 / AR50 (%) with pycocotools (segm, IoU 0.5, maxDets 100)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    with open(gt_file) as f: gt = _fix_gt(json.load(f))
    # fresh dicts: loadRes() writes bbox/area/id into the ones it is given
    preds = [{"image_id": x["image_id"], "category_id": x["category_id"],
              "segmentation": dict(x["segmentation"]), "score": x["score"]} for x in preds]
    if class_agnostic:
        gt = dict(gt); gt["categories"] = [{"id": 1, "name": "flake"}]
        gt["annotations"] = [dict(x, category_id=1) for x in gt["annotations"]]
        preds = [dict(x, category_id=1) for x in preds]
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(); G.dataset = gt; G.createIndex()
        if not preds:
            n = {c["id"]: sum(x["category_id"] == c["id"] for x in gt["annotations"]) for c in gt["categories"]}
            return {c["name"]: ({"AP50": 0.0, "AR50": 0.0} if n[c["id"]] else {"AP50": None, "AR50": None})
                    for c in gt["categories"]}
        D = G.loadRes(preds); E = COCOeval(G, D, "segm"); E.evaluate(); E.accumulate()
    out = {}
    for ki, cid in enumerate(E.params.catIds):
        pr = E.eval["precision"][0, :, ki, 0, 2]; rc = E.eval["recall"][0, ki, 0, 2]
        name = next(c["name"] for c in gt["categories"] if c["id"] == cid)
        out[name] = {"AP50": round(100 * float(pr[pr > -1].mean()), 1) if (pr > -1).any() else None,
                     "AR50": round(100 * float(rc), 1) if rc > -1 else None}
    return out


def evaluate(a):
    d = material_dir(a.data, a.material); gt_file = test_annotations(d)
    with open(gt_file) as f: gt = json.load(f)
    ids = {Path(im["file_name"]).name: im["id"] for im in gt["images"]}
    cat_of = {layer_of(c): c["id"] for c in gt["categories"]}      # our class index -> category id
    images = [p for p in _files(_split_dir(d, "test", False)) if Path(p).name in ids]
    if a.limit_test: images = images[:a.limit_test]
    keep_ids = {ids[Path(p).name] for p in images}
    gt_sub = dict(gt, images=[i for i in gt["images"] if i["id"] in keep_ids],
                  annotations=[x for x in gt["annotations"] if x["image_id"] in keep_ids])
    sub_file = os.path.join(a.out, f"_{a.material}_gt_subset.json"); os.makedirs(a.out, exist_ok=True)
    with open(sub_file, "w") as f: json.dump(gt_sub, f)
    print(f"{a.material}: evaluating on {len(images)} test images · "
          f"{len(gt_sub['annotations'])} annotated flakes · {gt_file}")

    gmm = None
    if a.gmm_repo:                                        # fail early, not after 10 min of inference
        try:
            gmm = GmmEngine(a.gmm_repo, a.material)
        except ImportError as e:
            sys.exit(f"2DMatGMM needs a missing package ({e.name}). Install its packages, then rerun:\n"
                     "  py -m pip install scikit-image scikit-learn joblib numba")
        except Exception as e:
            sys.exit(f"Could not load 2DMatGMM from {a.gmm_repo}: {e}")

    methods = {}                                          # name -> list of (image_id, instances)
    names_key = [Path(p).name for p in images]
    def cached(block, key, compute):
        """Keep each method's predictions on disk, so a rerun only repeats what is missing."""
        f = os.path.join(a.out, f"_{a.material}_{block}_preds.pkl")
        key = json.dumps([key, MIN_AREA, names_key])
        if os.path.exists(f) and not a.fresh:
            with open(f, "rb") as h: k0, got = pickle.load(h)
            if k0 == key:
                print(f"  {block}: using saved predictions ({f})"); methods.update(got); return
        before = set(methods); compute()
        with open(f, "wb") as h: pickle.dump((key, {m: methods[m] for m in methods if m not in before}), h)
    def add(name, img_id, inst):
        methods.setdefault(name, []).append((img_id, inst))

    # --- deep learning: single models, mean ensemble, affirmative ensemble ---
    ckpts = a.models or default_models(a)
    if not ckpts and not a.skip_dl:
        print("  (no trained models in runs/ yet — evaluating the baselines only)")
    def run_dl():
        torch, smp = _torch(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded = load_models(torch, smp, ckpts, dev)
        loaded.sort(key=lambda mc: -mc[1].get("val_miou", 0))          # best first (affirmative order)
        tags = [f"U-Net {ck['encoder']}" + (" +median" if ck.get("median") else "")
                + (f" run {ck['seed'] + 1}" if ck.get("seed") else "") for _, ck in loaded]
        t0 = time.time()
        for n, p in enumerate(images):
            img = cv2.imread(p); iid = ids[Path(p).name]; hw = img.shape[:2]; singles = []
            tens, total = {}, None                         # contrast image once per median setting
            for (m, ck), tag in zip(loaded, tags):
                md = bool(ck.get("median", False))
                if md not in tens: tens[md] = to_tensor(torch, img, dev, md)
                pr = softmax_t(torch, m, *tens[md], dev)
                total = pr if total is None else total + pr
                inst = [(k, c, sc, _rle(c, hw)) for k, c, sc in
                        instances_from_classmap(*class_map(torch, pr), MIN_AREA)]
                add(tag, iid, inst); singles.append(inst)
            if len(loaded) > 1:
                add("Ensemble (mean)", iid, [(k, c, sc, _rle(c, hw)) for k, c, sc in
                    instances_from_classmap(*class_map(torch, total / len(loaded)), MIN_AREA)])
                fused = []
                for inst in singles:                       # imec "affirmative" fusion
                    if not inst: continue
                    if fused:
                        from pycocotools import mask as mu
                        iou = mu.iou([r for *_, r in inst], [r for *_, r in fused], [0] * len(fused))
                        inst = [it for it, row in zip(inst, iou) if row.max() < 0.5]
                    fused += inst
                add("Ensemble (affirmative)", iid, fused)
            if n % 50 == 0: print(f"  DL {n+1}/{len(images)}  [{time.time()-t0:.0f}s]", flush=True)
    if ckpts and not a.skip_dl:
        cached("deep-learning", [[os.path.basename(c), os.path.getsize(c), int(os.path.getmtime(c))] for c in ckpts],
               run_dl)

    # --- baselines ---
    def run_gmm():
        t0 = time.time()
        for n, p in enumerate(images):
            img = cv2.imread(p)
            add("2DMatGMM (GMM)", ids[Path(p).name],
                [(k, c, sc, _rle(c, img.shape[:2])) for k, c, sc in gmm.detect(img)])
            if n % 200 == 0: print(f"  2DMatGMM {n+1}/{len(images)}  [{time.time()-t0:.0f}s]", flush=True)
    if gmm is not None: cached("2DMatGMM", [a.material, "GMM"], run_gmm)

    def run_contrast():
        pl = FlakeHunterPipeline(DetectionConfig(min_flake_area=MIN_AREA), os.path.join(a.out, "_fh_tmp"))
        t0 = time.time()
        for n, p in enumerate(images):
            if n % 200 == 0: print(f"  Flake Hunter ΔE {n+1}/{len(images)}  [{time.time()-t0:.0f}s]", flush=True)
            img = cv2.imread(p)
            mask, de = pl.segmenter.segment(img)            # same detector, without drawing overlays
            pl.analyzer.reset_counter(); fl = pl.analyzer.analyse(img, mask, de)
            add("Flake Hunter ΔE", ids[Path(p).name],
                [(1, f.contour, 1.0, _rle(f.contour, img.shape[:2])) for f in fl])
    cached("colour-contrast", ["ΔE", os.path.getsize(os.path.join(HERE, "flake_hunter.py"))], run_contrast)

    # --- score ---
    results = {}
    for name, rows in methods.items():
        preds = [{"image_id": iid, "category_id": cat_of.get(k, k), "segmentation": r, "score": float(sc)}
                 for iid, inst in rows for k, _, sc, r in inst]
        per_class = None if name == "Flake Hunter ΔE" else coco_scores(sub_file, preds)
        results[name] = {"per_class": per_class, "any_flake": coco_scores(sub_file, preds, True)["flake"],
                         "n_pred": len(preds)}
    write_report(a, results, len(images), len(gt_sub["annotations"]))


def repeat(a):
    """Train one network from several random starts and report how much its test scores move."""
    seeds = list(range(a.runs)); d = material_dir(a.data, a.material); gt_file = test_annotations(d)
    for s in seeds:
        a.seed = s; print(f"\n--- run {s + 1} of {len(seeds)} (random start {s}) ---"); train(a)
    with open(gt_file) as f: gt = json.load(f)
    ids = {Path(im["file_name"]).name: im["id"] for im in gt["images"]}; cat_of = {layer_of(c): c["id"] for c in gt["categories"]}
    images = [p for p in _files(_split_dir(d, "test", False)) if Path(p).name in ids][:a.limit_test or None]; keep = {ids[Path(p).name] for p in images}
    sub = os.path.join(a.out, f"_{a.material}_gt_repeat.json")
    with open(sub, "w") as f: json.dump(dict(gt, images=[i for i in gt["images"] if i["id"] in keep], annotations=[x for x in gt["annotations"] if x["image_id"] in keep]), f)
    torch, smp = _torch(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rows = []; layers = sorted(cat_of)
    for s in seeds:
        a.seed = s; ck = os.path.join(a.out, run_name(a) + ".pt"); memo = os.path.join(a.out, f"_{run_name(a)}_scores.json")
        key = [os.path.getsize(ck), int(os.path.getmtime(ck)), len(images), MIN_AREA]
        if os.path.exists(memo):
            with open(memo) as f: old = json.load(f)
            if old["key"] == key: rows.append(old["scores"]); print(f"  run {s + 1}: scores already known"); continue
        (model, c), = load_models(torch, smp, [ck], dev); preds = []; t0 = time.time()
        for n, p in enumerate(images):
            img = cv2.imread(p); t, H, W = to_tensor(torch, img, dev, c.get("median", False))
            for k, cnt, sc in instances_from_classmap(*class_map(torch, softmax_t(torch, model, t, H, W, dev)), MIN_AREA):
                preds.append({"image_id": ids[Path(p).name], "category_id": cat_of.get(k, k), "segmentation": _rle(cnt, img.shape[:2]), "score": float(sc)})
            if n % 200 == 0: print(f"  run {s + 1}: scoring {n + 1}/{len(images)}  [{time.time() - t0:.0f}s]", flush=True)
        by = {layer_of({"name": k, "id": 0}): v for k, v in coco_scores(sub, preds).items()}
        sc = {m: [by[l][m] if by.get(l) else None for l in layers] for m in ("AP50", "AR50")}; rows.append(sc)
        with open(memo, "w") as f: json.dump({"key": key, "scores": sc}, f)
    mean = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else float("nan")
    out = [f"# {a.material}, {a.encoder}: {len(seeds)} training runs from different random starts", "",
           f"Scored on {len(images)} test images. The spread shows how much is luck.", "",
           "| Run | " + " | ".join(f"{l}L {m}" for m in ("AP50", "AR50") for l in layers) + " | mean AP50 | mean AR50 |", "|---" * (2 * len(layers) + 3) + "|"]
    fmt = lambda v: "–" if v is None or v != v else f"{v:.1f}"
    for s, r in zip(seeds, rows): out.append(f"| {s + 1} | " + " | ".join(fmt(v) for m in ("AP50", "AR50") for v in r[m]) + f" | {fmt(mean(r['AP50']))} | {fmt(mean(r['AR50']))} |")
    for name, f in (("Average", np.mean), ("Spread (standard deviation)", lambda v: np.std(v, ddof=1) if len(v) > 1 else float("nan"))):
        col = lambda m, j: [r[m][j] for r in rows if r[m][j] is not None]; g = lambda v: float(f(v)) if len(v) else None
        out.append(f"| **{name}** | " + " | ".join(fmt(g(col(m, j))) for m in ("AP50", "AR50") for j in range(len(layers))) + f" | {fmt(g([mean(r['AP50']) for r in rows]))} | {fmt(g([mean(r['AR50']) for r in rows]))} |")
    dst = os.path.join(a.out, f"{a.material}_{a.encoder}_repeat.md")
    with open(dst, "w", encoding="utf-8") as h: h.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out) + f"\n\nSaved: {dst}")


def write_report(a, results, n_img, n_gt):
    names = sorted({c for r in results.values() if r["per_class"] for c in r["per_class"]},
                   key=lambda s: layer_of({"name": s, "id": 99}))
    L = [f"# {a.material} — flake detection on the 2DMatGMM test split",
         f"{n_img} test images, {n_gt} annotated flakes (> 300 px). COCO segm metrics at IoU 0.5, in %.", "",
         "| Method | " + " | ".join(f"{c} AP50 | {c} AR50" for c in names) + " | any-flake AP50 | any-flake AR50 | predictions |",
         "|---" * (2 * len(names) + 4) + "|"]
    for name, r in results.items():
        pc = r["per_class"] or {}
        f = lambda v: "–" if v is None else f"{v:.1f}"
        cells = [f"{f(pc[c]['AP50'])} | {f(pc[c]['AR50'])}" if c in pc else "– | –" for c in names]
        L.append(f"| {name} | " + " | ".join(cells) +
                 f" | {f(r['any_flake']['AP50'])} | {f(r['any_flake']['AR50'])} | {r['n_pred']} |")
    if a.material in PAPER:
        P = PAPER[a.material]
        L += ["", "2DMatGMM paper, Table 1 (their evaluator): " +
              ", ".join(f"{i+1}L AP50 {ap} / AR50 {ar}" for i, (ap, ar) in enumerate(zip(P["AP50"], P["AR50"]))),
              "If our 2DMatGMM row is close to these, this evaluator matches theirs."]
    L += ["", "Flake Hunter ΔE has no layer classes, so only its any-flake scores are meaningful."]
    # headline: best deep-learning row vs 2DMatGMM, per class
    dl_rows = {n: r for n, r in results.items() if r["per_class"] and n != "2DMatGMM (GMM)"}
    gmm_row = results.get("2DMatGMM (GMM)")
    if dl_rows and gmm_row:
        def mean_ap(r): v = [x["AP50"] for x in r["per_class"].values() if x["AP50"] is not None]; return np.mean(v) if v else 0
        best = max(dl_rows, key=lambda n: mean_ap(dl_rows[n])); b, g_ = dl_rows[best]["per_class"], gmm_row["per_class"]
        diff = [f"{c}: AP50 {b[c]['AP50']-g_[c]['AP50']:+.1f}, AR50 {b[c]['AR50']-g_[c]['AR50']:+.1f}"
                for c in names if None not in (b.get(c, {}).get("AP50"), g_.get(c, {}).get("AP50"))]
        L += ["", f"**Best deep-learning row: {best}** — vs 2DMatGMM: " + "; ".join(diff)]
    md = "\n".join(L); print("\n" + md)
    with open(os.path.join(a.out, f"{a.material}_results.md"), "w", encoding="utf-8") as f: f.write(md + "\n")
    with open(os.path.join(a.out, f"{a.material}_results.json"), "w") as f: json.dump(results, f, indent=2)
    print(f"\nSaved {a.out}/{a.material}_results.md")


# ══════════════════════════════════════════════════════════════════════════════
# EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def export(a):
    torch, smp = _torch()
    ckpts = a.models or default_models(a)
    if not ckpts: sys.exit("No checkpoints found — train first.")
    for p in ckpts:
        (m, ck), = load_models(torch, smp, [p], torch.device("cpu"))
        out = os.path.splitext(p)[0] + ".onnx"
        kw = dict(input_names=["x"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"x": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})
        try:    torch.onnx.export(m, torch.zeros(1, 3, 512, 512), out, dynamo=False, **kw)
        except TypeError: torch.onnx.export(m, torch.zeros(1, 3, 512, 512), out, **kw)   # old torch
        try:
            import onnx
            mo = onnx.load(out)
            for k, v in (("class_names", json.dumps(ck["classes"])), ("encoder", ck["encoder"]),
                         ("input_scale", str(ck["input_scale"])), ("material", a.material),
                         ("median", "5" if ck.get("median") else "0")):
                mo.metadata_props.add(key=k, value=v)
            onnx.save(mo, out)
        except ImportError:
            pass
        print(f"{p} → {out}")
    print("In Flake Hunter: Hunt tab → Detector → Deep learning → pick one or more .onnx files.")


def main():
    ap = argparse.ArgumentParser(description="Flake Hunter deep-learning pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "train", "evaluate", "export", "repeat"):
        s = sub.add_parser(name)
        s.add_argument("--material", default="Graphene", choices=["Graphene", "WSe2"])
        s.add_argument("--data", default=os.path.join(HERE, "data"))
        s.add_argument("--out", default=os.path.join(HERE, "runs"))
        if name in ("train", "repeat"):
            s.add_argument("--encoder", default="resnet18" if name == "repeat" else "resnet34", choices=ENCODERS)
            s.add_argument("--epochs", type=int, default=40)
            s.add_argument("--steps", type=int, default=None, help="batches per epoch (default: ~1600 crops)")
            s.add_argument("--batch", type=int, default=None, help="default 8 (4 for resnet50)")
            s.add_argument("--crop", type=int, default=512)
            s.add_argument("--lr", type=float, default=3e-4); s.add_argument("--workers", type=int, default=2)
            s.add_argument("--median", action="store_true", help="5x5 median before the contrast (ablation)")
            s.add_argument("--seed", type=int, default=0, help="random start; each one is saved under its own name")
            s.add_argument("--smoke", action="store_true", help="1 short epoch, to check the set-up")
            s.add_argument("--force", action="store_true", help="retrain even if this model is finished")
        if name == "repeat":
            s.add_argument("--runs", type=int, default=3, help="how many random starts, counting the first")
            s.add_argument("--limit_test", type=int, default=0)
        if name in ("evaluate", "export"):
            s.add_argument("--models", nargs="*", default=None)
            s.add_argument("--median", action="store_true", help="use the models trained with --median")
        if name == "evaluate":
            s.add_argument("--gmm_repo", default=None, help="path to a 2DMatGMM clone (adds their detector)")
            s.add_argument("--limit_test", type=int, default=0)
            s.add_argument("--skip_dl", action="store_true")
            s.add_argument("--fresh", action="store_true", help="ignore saved predictions and recompute")
    a = ap.parse_args()
    {"download": lambda: download(a.material, a.data), "train": lambda: train(a),
     "evaluate": lambda: evaluate(a), "export": lambda: export(a), "repeat": lambda: repeat(a)}[a.cmd]()


if __name__ == "__main__":
    main()
