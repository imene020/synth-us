"""Download and normalise three real B-mode ultrasound datasets.

These are used ONLY for evaluation. No real ultrasound image is ever used to
train a segmentation network in this project -- that is the point of it.

  breast  BUSI (Al-Dhabyani et al. 2020), benign/malignant lesion masks
  nerve   Kaggle Ultrasound Nerve Segmentation, brachial plexus masks
  fetal   Diverse Fetal Head Images, head masks in Cityscapes labelId form

Output: data/real_{domain}.npz with uint8 images (N,H,W) and uint8 masks (N,H,W).
"""
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

SIZE = 128
PER_DOMAIN = int(os.environ.get("PER_DOMAIN", "250"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HF = "https://huggingface.co/api/datasets/{}?full=true"
RAW = "https://huggingface.co/datasets/{}/resolve/main/{}"


def listing(repo):
    with urllib.request.urlopen(HF.format(repo), timeout=90) as r:
        return [s["rfilename"] for s in json.load(r).get("siblings", [])]


def fetch(repo, path, tries=3):
    url = RAW.format(repo, urllib.parse.quote(path))
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                return None
    return None


def to_arrays(img_bytes, mask_bytes):
    """Greyscale image and binary mask, both SIZE x SIZE uint8."""
    img = Image.open(io.BytesIO(img_bytes)).convert("L").resize(
        (SIZE, SIZE), Image.BILINEAR)
    msk = Image.open(io.BytesIO(mask_bytes)).convert("L").resize(
        (SIZE, SIZE), Image.NEAREST)
    m = np.array(msk)
    return np.array(img, dtype=np.uint8), (m > 0).astype(np.uint8)


def pair_up_breast(files):
    """BUSI: '<class>/<name>.png' with '<class>/<name>_mask.png'."""
    masks = {f for f in files if f.endswith("_mask.png")}
    pairs = []
    for f in files:
        if not f.endswith(".png") or "_mask" in f:
            continue
        m = f[:-4] + "_mask.png"
        if m in masks:
            pairs.append((f, m))
    return pairs


def pair_up_nerve(files):
    """Kaggle nerve: 'train/<id>.tif' with 'train/<id>_mask.tif'."""
    masks = {f for f in files if f.endswith("_mask.tif")}
    pairs = []
    for f in files:
        if not f.startswith("train/") or not f.endswith(".tif") or "_mask" in f:
            continue
        m = f[:-4] + "_mask.tif"
        if m in masks:
            pairs.append((f, m))
    return pairs


def pair_up_fetal(files):
    """Fetal head: original '<id>_HC.png' with Cityscapes '<id>_HC_gtFine_labelIds.png'."""
    lab = {}
    for f in files:
        mo = re.search(r"gtFine/default/(.+)_gtFine_labelIds\.png$", f)
        if mo:
            lab[mo.group(1)] = f
    pairs = []
    for f in files:
        mo = re.search(r"-orginal-image/([^/]+)\.png$", f)
        if mo and mo.group(1) in lab:
            pairs.append((f, lab[mo.group(1)]))
    return pairs


DOMAINS = {
    "breast": ("theshoaibme/panorgan-busi-breast-ultrasound", pair_up_breast),
    "nerve": ("theshoaibme/panorgan-ultrasound-nerve-segmentation", pair_up_nerve),
    "fetal": ("filipjovanovski1/Fetal_Head_Ultrasound", pair_up_fetal),
}


def build(domain):
    repo, pair_fn = DOMAINS[domain]
    path = os.path.join(OUT, f"real_{domain}.npz")
    if os.path.exists(path):
        print(f"{domain}: already built", flush=True)
        return
    print(f"{domain}: listing {repo} ...", flush=True)
    pairs = pair_fn(listing(repo))
    print(f"{domain}: {len(pairs)} image/mask pairs found", flush=True)

    # Deterministic spread over the whole set rather than the first N files,
    # which in these repos are ordered by class and would bias the sample.
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(pairs))[: PER_DOMAIN * 10]

    imgs, msks, kept = [], [], 0
    for j in idx:
        if kept >= PER_DOMAIN:
            break
        fi, fm = pairs[j]
        bi, bm = fetch(repo, fi), fetch(repo, fm)
        if bi is None or bm is None:
            continue
        try:
            a, b = to_arrays(bi, bm)
        except Exception:
            continue
        if b.sum() < 20:          # skip frames with no (or a sliver of) structure
            continue
        imgs.append(a)
        msks.append(b)
        kept += 1
        if kept % 50 == 0:
            print(f"   {domain}: {kept}/{PER_DOMAIN}", flush=True)

    if not imgs:
        raise SystemExit(f"{domain}: nothing downloaded")
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, images=np.stack(imgs), masks=np.stack(msks))
    print(f"{domain}: saved {len(imgs)} pairs -> {path}", flush=True)


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(DOMAINS)
    for d in wanted:
        build(d)
