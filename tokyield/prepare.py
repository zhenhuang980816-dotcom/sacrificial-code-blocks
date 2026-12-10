# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Image sets of Section V-A: every image is center-cropped to 384 x 384 pixels (the ADM crop of LlamaGen) and
tokenized by the LlamaGen VQ-16 tokenizer into 24 x 24 tokens. Writes <work>/prep/<set>.npz with imgs (n, 384, 384, 3)
uint8, tokens (n, 576) int32, labels (n,) int32 and ids (n,).

  first   the first file (sorted) of every ImageNetV2 class, 1000 images (calibration of the depth, training of the
          cost estimator)
  second  the second file of the classes floor(1000 i / 400), i = 0, ..., 399 (main evaluation), listed in
          paper_results/images/imagenetv2_second.txt
  third   the third file of the same classes (test images of the cost estimator), imagenetv2_third.txt
  coco    the first 1000 COCO val2017 files (sorted); the paper uses the first 400

The data directory holds imagenetv2/<class index>/<file> (ImageNetV2 matched-frequency, Hugging Face dataset
vaishaal/ImageNetV2) and coco/<file> (COCO val2017).

python -m tokyield.prepare --data data --weights weights --sets first second third coco --out work
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import models as Mo
from .context import log

IMAGE_SIZE = 384
EXT = (".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG")
LISTS = {"second": "imagenetv2_second.txt", "third": "imagenetv2_third.txt"}


def set_numerics():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)


def center_crop_arr(pil_image, image_size=IMAGE_SIZE):
    """ADM center crop (the preprocessing of LlamaGen's ImageNet pipeline)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    y, x = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[y:y + image_size, x:x + image_size]


def load_image(path):
    return center_crop_arr(Image.open(path).convert("RGB"))


def _to_input(imgs_u8, device):
    x = torch.as_tensor(np.asarray(imgs_u8), device=device).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


@torch.no_grad()
def encode(vq, imgs_u8):
    """uint8 images (B, S, S, 3) -> token indices (B, (S/16)^2), raster order (row-major over the token grid)."""
    dev = next(vq.parameters()).device
    _, _, (_, _, idx) = vq.encode(_to_input(imgs_u8, dev))
    return idx.view(len(imgs_u8), -1)


def imagenetv2_first(root, n=1000):
    """The first file (sorted) of each class folder, whose name is the ImageNet class index."""
    root = Path(root)
    items = []
    for c in range(1000):
        files = sorted(p for p in (root / str(c)).iterdir() if p.suffix in EXT)
        items.append({"path": str(files[0]), "label": c, "id": f"inv2_{c:03d}_{files[0].stem}"})
    return items[:n]


def imagenetv2_listed(root, list_file):
    rel = [x.strip() for x in open(list_file) if x.strip()]
    return [{"path": os.path.join(root, r), "label": int(r.split("/")[0]),
             "id": f"inv2_{int(r.split('/')[0]):03d}_{Path(r).stem}"} for r in rel]


def coco(root, n=1000):
    files = sorted(p for p in Path(root).iterdir() if p.suffix in EXT)[:n]
    return [{"path": str(p), "label": -1, "id": f"coco_{p.stem}"} for p in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--lists", default="paper_results/images", help="folder of the image lists of the second and "
                                                                    "third ImageNetV2 images")
    ap.add_argument("--sets", nargs="*", default=["first", "second", "third", "coco"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_numerics()
    vq = Mo.load_vq(a.weights)
    out = Path(a.out) / "prep"
    out.mkdir(parents=True, exist_ok=True)
    names = {"first": "imagenetv2_first", "second": "imagenetv2_second", "third": "imagenetv2_third", "coco": "coco"}
    for name in a.sets:
        if name == "first":
            items = imagenetv2_first(Path(a.data) / "imagenetv2")
        elif name in LISTS:
            items = imagenetv2_listed(Path(a.data) / "imagenetv2", Path(a.lists) / LISTS[name])
        else:
            items = coco(Path(a.data) / "coco")
        imgs = np.stack([load_image(it["path"]) for it in items])
        tokens = torch.cat([encode(vq, imgs[i:i + 16]).cpu() for i in range(0, len(imgs), 16)]).numpy()
        f = out / f"{names[name]}.npz"
        tmp = Path(str(f) + ".tmp.npz")
        np.savez(tmp, imgs=imgs, tokens=tokens.astype(np.int32), labels=np.array([it["label"] for it in items], np.int32),
                 ids=np.array([it["id"] for it in items]))
        os.replace(tmp, f)
        log(f"{name}: {len(items)} images, {len(np.unique(tokens))} distinct codes")


if __name__ == "__main__":
    main()
