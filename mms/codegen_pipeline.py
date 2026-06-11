"""Generates the full standalone training pipeline exported next to model.py.

Every file below is a *static* template (plain strings, no f-string holes except
a tiny, clearly marked config section) so the exported code is readable and has
zero dependencies on this application. All runtime behaviour is driven by
``config.json``.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from .graph import Graph
from .registry import parse_int_tuple

# --------------------------------------------------------------------------- #
# dataset.py
# --------------------------------------------------------------------------- #

DATASET_PY = '''"""Datasets and medical-image IO for the exported pipeline.

Supports 2D (PNG/JPG/TIFF/BMP), NumPy (.npy), DICOM (.dcm, needs pydicom) and
NIfTI (.nii/.nii.gz, needs nibabel) inputs for segmentation, classification and
detection tasks. Everything is configured through config.json.
"""

import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ----------------------------------------------------------------- raw loading
def load_array(path):
    """Load an image/volume file as a float32 numpy array (no channel axis yet)."""
    low = path.lower()
    if low.endswith(".npy"):
        return np.load(path).astype(np.float32)
    if low.endswith(".nii") or low.endswith(".nii.gz"):
        import nibabel as nib
        return np.asanyarray(nib.load(path).dataobj).astype(np.float32)
    if low.endswith(".dcm"):
        import pydicom
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        return arr * slope + inter
    ext = os.path.splitext(low)[1]
    if ext in IMG_EXTS:
        from PIL import Image
        img = Image.open(path)
        return np.asarray(img).astype(np.float32)
    raise ValueError("Unsupported file type: %s" % path)


def file_stem(name):
    base = os.path.basename(name)
    if base.lower().endswith(".nii.gz"):
        return base[:-7]
    return os.path.splitext(base)[0]


def num_slices(path):
    """Cheap slice count for 3D files used in 'all_slices' 2D mode."""
    low = path.lower()
    if low.endswith(".nii") or low.endswith(".nii.gz"):
        import nibabel as nib
        shape = nib.load(path).header.get_data_shape()
        return int(shape[2]) if len(shape) >= 3 else 1
    if low.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
        return int(arr.shape[-1]) if arr.ndim >= 3 else 1
    return 1


def to_tensor(arr, dims, in_channels, is_mask=False):
    """numpy array -> torch tensor shaped (C, H, W) or (C, D, H, W)."""
    arr = np.ascontiguousarray(arr)
    t = torch.from_numpy(arr)
    if is_mask:
        t = t.round().long()
        while t.dim() > dims:                       # drop trailing channel etc.
            t = t[..., 0] if t.shape[-1] <= 4 else t[..., 0]
        return t                                     # (H, W) / (D, H, W)
    if dims == 2:
        if t.dim() == 2:
            t = t.unsqueeze(0)                      # (1, H, W)
        elif t.dim() == 3:
            # Heuristic: channels-last (H, W, C) for small C
            if t.shape[-1] in (1, 3, 4) and t.shape[0] not in (1, 3, 4):
                t = t.permute(2, 0, 1)
        else:
            raise ValueError("Expected 2D image, got shape %s" % (tuple(t.shape),))
    else:
        if t.dim() == 3:
            t = t.unsqueeze(0)                      # (1, D, H, W)
        elif t.dim() != 4:
            raise ValueError("Expected 3D volume, got shape %s" % (tuple(t.shape),))
    t = t.float()
    c = t.shape[0]
    if c == in_channels:
        return t
    if c == 1 and in_channels > 1:
        return t.repeat((in_channels,) + (1,) * (t.dim() - 1))
    if c > in_channels:
        return t[:in_channels]
    raise ValueError("File has %d channels, model expects %d" % (c, in_channels))


def normalize(t, cfg):
    mode = cfg.get("normalization", "zscore")
    lo_p, hi_p = cfg.get("clip_percentiles", [0.5, 99.5])
    flat = t.flatten()
    if flat.numel() > 8:
        lo = torch.quantile(flat, lo_p / 100.0)
        hi = torch.quantile(flat, hi_p / 100.0)
        if hi > lo:
            t = t.clamp(lo, hi)
    if mode == "zscore":
        std = t.std()
        return (t - t.mean()) / (std + 1e-6)
    if mode == "minmax":
        mn, mx = t.min(), t.max()
        return (t - mn) / (mx - mn + 1e-6)
    if mode == "fixed":
        mean = float(cfg.get("fixed_mean", 0.0))
        std = float(cfg.get("fixed_std", 1.0))
        return (t - mean) / (std + 1e-6)
    return t


def resize(t, size, dims, is_mask=False):
    """Resize (C,H,W)/(C,D,H,W) image or (H,W)/(D,H,W) mask to `size`."""
    if list(t.shape[-dims:]) == list(size):
        return t
    if is_mask:
        x = t.unsqueeze(0).unsqueeze(0).float()
        mode = "nearest"
        x = F.interpolate(x, size=size, mode=mode)
        return x.squeeze(0).squeeze(0).round().long()
    x = t.unsqueeze(0)
    mode = "bilinear" if dims == 2 else "trilinear"
    x = F.interpolate(x, size=size, mode=mode, align_corners=False)
    return x.squeeze(0)


# ----------------------------------------------------------------- augmentation
def augment_pair(img, mask, dims, cfg, boxes=None):
    """Random flips / 90deg rotations / intensity jitter. Mask & boxes follow."""
    acfg = cfg.get("augmentation", {})
    if not acfg.get("enabled", True):
        return img, mask, boxes
    H = img.shape[-2]
    W = img.shape[-1]
    if acfg.get("flip", True) and random.random() < 0.5:
        img = torch.flip(img, dims=[-1])
        if mask is not None:
            mask = torch.flip(mask, dims=[-1])
        if boxes is not None and len(boxes):
            boxes = boxes.clone()
            x1 = boxes[:, 0].clone()
            boxes[:, 0] = W - boxes[:, 2]
            boxes[:, 2] = W - x1
    if acfg.get("flip", True) and random.random() < 0.5:
        img = torch.flip(img, dims=[-2])
        if mask is not None:
            mask = torch.flip(mask, dims=[-2])
        if boxes is not None and len(boxes):
            boxes = boxes.clone()
            y1 = boxes[:, 1].clone()
            boxes[:, 1] = H - boxes[:, 3]
            boxes[:, 3] = H - y1
    if dims == 2 and boxes is None and acfg.get("rot90", True) and random.random() < 0.5:
        k = random.randint(1, 3)
        img = torch.rot90(img, k, dims=[-2, -1])
        if mask is not None:
            mask = torch.rot90(mask, k, dims=[-2, -1])
    if acfg.get("intensity", True) and random.random() < 0.5:
        img = img * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
    if acfg.get("noise", False) and random.random() < 0.3:
        img = img + torch.randn_like(img) * 0.03
    return img, mask, boxes


# ----------------------------------------------------------------- index building
def list_inputs(folder):
    out = []
    for name in sorted(os.listdir(folder)):
        low = name.lower()
        ext_ok = (os.path.splitext(low)[1] in IMG_EXTS or
                  low.endswith(".npy") or low.endswith(".dcm") or
                  low.endswith(".nii") or low.endswith(".nii.gz"))
        if ext_ok:
            out.append(os.path.join(folder, name))
    return out


def expand_slices(paths, cfg):
    """In 2D mode, optionally expand 3D files into (path, slice_idx) samples."""
    dims = len(cfg["input_shape"]) - 1
    mode = cfg.get("volume_to_2d", "middle")
    items = []
    for p in paths:
        is_vol = p.lower().endswith((".nii", ".nii.gz")) or (
            p.lower().endswith(".npy") and np.load(p, mmap_mode="r").ndim >= 3)
        if dims == 2 and is_vol and mode == "all_slices":
            for s in range(num_slices(p)):
                items.append((p, s))
        else:
            items.append((p, None))
    return items


def take_slice(arr, idx, dims):
    if dims == 2 and arr.ndim >= 3 and idx is not None:
        return arr[..., idx] if arr.shape[-1] > 4 else arr
    if dims == 2 and arr.ndim == 3 and arr.shape[-1] > 4:
        return arr[..., arr.shape[-1] // 2]          # middle slice fallback
    return arr


# ----------------------------------------------------------------- datasets
class SegmentationDataset(Dataset):
    """Pairs image files with mask files that share the same stem."""

    def __init__(self, cfg, train=True):
        self.cfg = cfg
        self.train = train
        self.dims = len(cfg["input_shape"]) - 1
        self.in_channels = int(cfg["input_shape"][0])
        self.size = list(cfg["input_shape"][1:])
        masks = {file_stem(p): os.path.join(cfg["masks_dir"], p)
                 for p in os.listdir(cfg["masks_dir"])}
        pairs = []
        for p in list_inputs(cfg["images_dir"]):
            m = masks.get(file_stem(p))
            if m:
                pairs.append((p, m))
        if not pairs:
            raise RuntimeError("No image/mask pairs found - file stems must match.")
        self.items = []
        for ip, mp in pairs:
            for _, s in expand_slices([ip], cfg):
                self.items.append((ip, mp, s))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp, s = self.items[i]
        img = take_slice(load_array(ip), s, self.dims)
        msk = take_slice(load_array(mp), s, self.dims)
        img = to_tensor(img, self.dims, self.in_channels)
        msk = to_tensor(msk, self.dims, 1, is_mask=True)
        img = resize(normalize(img, self.cfg), self.size, self.dims)
        msk = resize(msk, self.size, self.dims, is_mask=True)
        if self.train:
            img, msk, _ = augment_pair(img, msk, self.dims, self.cfg)
        return img, msk


class ClassificationDataset(Dataset):
    """Either class-named sub-folders, or a CSV with `filename,label` rows."""

    def __init__(self, cfg, train=True):
        self.cfg = cfg
        self.train = train
        self.dims = len(cfg["input_shape"]) - 1
        self.in_channels = int(cfg["input_shape"][0])
        self.size = list(cfg["input_shape"][1:])
        root = cfg["images_dir"]
        self.samples = []
        if cfg.get("labels_csv"):
            classes = set()
            rows = []
            with open(cfg["labels_csv"], newline="") as f:
                for row in csv.reader(f):
                    if len(row) < 2 or row[0].strip().lower() in ("filename", "file"):
                        continue
                    rows.append((row[0].strip(), row[1].strip()))
                    classes.add(row[1].strip())
            self.classes = sorted(classes)
            idx = {c: i for i, c in enumerate(self.classes)}
            for fname, lab in rows:
                p = fname if os.path.isabs(fname) else os.path.join(root, fname)
                if os.path.exists(p):
                    self.samples.append((p, idx[lab]))
        else:
            self.classes = sorted(d for d in os.listdir(root)
                                  if os.path.isdir(os.path.join(root, d)))
            for ci, c in enumerate(self.classes):
                for p in list_inputs(os.path.join(root, c)):
                    self.samples.append((p, ci))
        if not self.samples:
            raise RuntimeError("No labelled images found.")
        with open(os.path.join(cfg["run_dir"], "classes.json"), "w") as f:
            json.dump(self.classes, f, indent=2)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        img = take_slice(load_array(p), None, self.dims)
        img = to_tensor(img, self.dims, self.in_channels)
        img = resize(normalize(img, self.cfg), self.size, self.dims)
        if self.train:
            img, _, _ = augment_pair(img, None, self.dims, self.cfg)
        return img, torch.tensor(y, dtype=torch.long)


class DetectionDataset(Dataset):
    """Boxes from per-image JSON files or one CSV (filename,x1,y1,x2,y2,label)."""

    def __init__(self, cfg, train=True):
        self.cfg = cfg
        self.train = train
        self.dims = 2
        self.in_channels = int(cfg["input_shape"][0])
        self.size = list(cfg["input_shape"][1:])
        self.samples = []
        ann = cfg.get("annotations")
        if ann and ann.lower().endswith(".csv"):
            per_file = {}
            with open(ann, newline="") as f:
                for row in csv.reader(f):
                    if len(row) < 6 or row[0].strip().lower() in ("filename", "file"):
                        continue
                    fname = row[0].strip()
                    box = [float(v) for v in row[1:5]]
                    lab = int(float(row[5]))
                    per_file.setdefault(fname, ([], []))
                    per_file[fname][0].append(box)
                    per_file[fname][1].append(lab)
            for p in list_inputs(cfg["images_dir"]):
                b, l = per_file.get(os.path.basename(p), ([], []))
                self.samples.append((p, b, l))
        else:
            for p in list_inputs(cfg["images_dir"]):
                jp = os.path.join(ann, file_stem(p) + ".json") if ann else None
                boxes, labels = [], []
                if jp and os.path.exists(jp):
                    with open(jp) as f:
                        d = json.load(f)
                    boxes = d.get("boxes", [])
                    labels = d.get("labels", [0] * len(boxes))
                self.samples.append((p, boxes, labels))
        if not self.samples:
            raise RuntimeError("No images found for detection.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, boxes, labels = self.samples[i]
        img = take_slice(load_array(p), None, 2)
        img = to_tensor(img, 2, self.in_channels)
        h0, w0 = img.shape[-2], img.shape[-1]
        img = resize(normalize(img, self.cfg), self.size, 2)
        sy = self.size[0] / h0
        sx = self.size[1] / w0
        b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if len(b):
            b[:, [0, 2]] *= sx
            b[:, [1, 3]] *= sy
        l = torch.tensor(labels, dtype=torch.long).reshape(-1)
        if self.train:
            img, _, b = augment_pair(img, None, 2, self.cfg, boxes=b)
        return img, {"boxes": b, "labels": l}


def detection_collate(batch):
    imgs = torch.stack([b[0] for b in batch], 0)
    targets = [b[1] for b in batch]
    return imgs, targets


def build_dataset(cfg, train=True):
    task = cfg["task"]
    if task == "segmentation":
        return SegmentationDataset(cfg, train)
    if task == "classification":
        return ClassificationDataset(cfg, train)
    if task == "detection":
        return DetectionDataset(cfg, train)
    raise ValueError("Unknown task: %s" % task)
'''

# --------------------------------------------------------------------------- #
# losses.py
# --------------------------------------------------------------------------- #

LOSSES_PY = '''"""Loss functions and detection utilities for the exported pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- segmentation
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        n_cls = logits.shape[1]
        if n_cls == 1:
            prob = torch.sigmoid(logits).squeeze(1)
            tgt = target.float()
            dims = tuple(range(1, prob.dim()))
            inter = (prob * tgt).sum(dims)
            denom = prob.sum(dims) + tgt.sum(dims)
            dice = (2 * inter + self.smooth) / (denom + self.smooth)
            return 1 - dice.mean()
        prob = torch.softmax(logits, dim=1)
        tgt = F.one_hot(target.clamp(0, n_cls - 1), n_cls)
        tgt = tgt.movedim(-1, 1).float()
        dims = (0,) + tuple(range(2, prob.dim()))
        inter = (prob * tgt).sum(dims)
        denom = prob.sum(dims) + tgt.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()


class DiceCELoss(nn.Module):
    def __init__(self, dice_weight=0.5):
        super().__init__()
        self.dice = DiceLoss()
        self.w = dice_weight

    def forward(self, logits, target):
        if logits.shape[1] == 1:
            ce = F.binary_cross_entropy_with_logits(
                logits.squeeze(1), target.float())
        else:
            ce = F.cross_entropy(logits, target)
        return self.w * self.dice(logits, target) + (1 - self.w) * ce


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, target):
        if logits.shape[1] == 1:
            bce = F.binary_cross_entropy_with_logits(
                logits.squeeze(1), target.float(), reduction="none")
            p = torch.exp(-bce)
            return (self.alpha * (1 - p) ** self.gamma * bce).mean()
        ce = F.cross_entropy(logits, target, reduction="none")
        p = torch.exp(-ce)
        return ((1 - p) ** self.gamma * ce).mean()


def dice_score(logits, target):
    """Mean foreground Dice for monitoring (binary or multi-class)."""
    with torch.no_grad():
        n_cls = logits.shape[1]
        if n_cls == 1:
            pred = (torch.sigmoid(logits).squeeze(1) > 0.5).long()
            classes = [1]
            get = lambda t, c: (t == 1)
        else:
            pred = logits.argmax(1)
            classes = list(range(1, n_cls)) or [0]
            get = lambda t, c: (t == c)
        scores = []
        for c in classes:
            p = get(pred, c).float()
            g = get(target, c).float()
            inter = (p * g).sum()
            denom = p.sum() + g.sum()
            if denom > 0:
                scores.append((2 * inter / denom).item())
        return sum(scores) / len(scores) if scores else 1.0


def make_seg_loss(cfg):
    name = cfg.get("loss", "dice_ce")
    n = int(cfg.get("num_classes", 2))
    if name == "dice":
        return DiceLoss()
    if name == "ce":
        return (nn.BCEWithLogitsLoss() if n == 1 else nn.CrossEntropyLoss())
    if name == "focal":
        return FocalLoss()
    return DiceCELoss()


# ----------------------------------------------------------------- detection
def box_iou(a, b):
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    area_a = (a[:, 2] - a[:, 0]).clamp(0) * (a[:, 3] - a[:, 1]).clamp(0)
    area_b = (b[:, 2] - b[:, 0]).clamp(0) * (b[:, 3] - b[:, 1]).clamp(0)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def nms(boxes, scores, iou_thr=0.5):
    """Pure-torch NMS, returns kept indices."""
    keep = []
    idx = scores.argsort(descending=True)
    while idx.numel() > 0:
        i = idx[0]
        keep.append(i.item())
        if idx.numel() == 1:
            break
        ious = box_iou(boxes[i].unsqueeze(0), boxes[idx[1:]]).squeeze(0)
        idx = idx[1:][ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long)


class DetectionLoss(nn.Module):
    """Single-scale anchor loss for the studio's DetectionHead2d.

    Prediction layout: (N, A*(5+C), Hf, Wf) where each anchor encodes
    (tx, ty, tw, th, objectness, class logits...). For every ground-truth box
    the anchor with the closest size at the box-centre cell is positive.
    """

    def __init__(self, anchors, num_classes, stride):
        super().__init__()
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32))
        self.num_classes = num_classes
        self.stride = stride

    def decode(self, pred):
        N, _, Hf, Wf = pred.shape
        A = self.anchors.shape[0]
        C = self.num_classes
        p = pred.view(N, A, 5 + C, Hf, Wf).permute(0, 1, 3, 4, 2)
        gy, gx = torch.meshgrid(
            torch.arange(Hf, device=pred.device),
            torch.arange(Wf, device=pred.device), indexing="ij")
        cx = (torch.sigmoid(p[..., 0]) + gx) * self.stride
        cy = (torch.sigmoid(p[..., 1]) + gy) * self.stride
        pw = self.anchors.view(1, A, 1, 1) * torch.exp(p[..., 2].clamp(-6, 6))
        ph = self.anchors.view(1, A, 1, 1) * torch.exp(p[..., 3].clamp(-6, 6))
        boxes = torch.stack(
            [cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2], dim=-1)
        return boxes, p[..., 4], p[..., 5:]

    def forward(self, pred, targets):
        N, _, Hf, Wf = pred.shape
        A = self.anchors.shape[0]
        C = self.num_classes
        p = pred.view(N, A, 5 + C, Hf, Wf).permute(0, 1, 3, 4, 2)
        obj_t = torch.zeros((N, A, Hf, Wf), device=pred.device)
        box_l = pred.new_zeros(())
        cls_l = pred.new_zeros(())
        n_pos = 0
        for n, tgt in enumerate(targets):
            boxes = tgt["boxes"].to(pred.device)
            labels = tgt["labels"].to(pred.device)
            for b, lab in zip(boxes, labels):
                cx = ((b[0] + b[2]) / 2).clamp(0)
                cy = ((b[1] + b[3]) / 2).clamp(0)
                w = (b[2] - b[0]).clamp(min=1e-3)
                h = (b[3] - b[1]).clamp(min=1e-3)
                gx = int((cx / self.stride).clamp(0, Wf - 1))
                gy = int((cy / self.stride).clamp(0, Hf - 1))
                size = torch.sqrt(w * h)
                a = int(torch.argmin((self.anchors - size).abs()))
                obj_t[n, a, gy, gx] = 1.0
                tx = (cx / self.stride - gx).clamp(1e-4, 1 - 1e-4)
                ty = (cy / self.stride - gy).clamp(1e-4, 1 - 1e-4)
                tw = torch.log(w / self.anchors[a]).clamp(-6, 6)
                th = torch.log(h / self.anchors[a]).clamp(-6, 6)
                pr = p[n, a, gy, gx]
                box_l = box_l + F.mse_loss(
                    torch.stack([torch.sigmoid(pr[0]), torch.sigmoid(pr[1]),
                                 pr[2], pr[3]]),
                    torch.stack([tx, ty, tw, th]))
                if C > 1:
                    cls_l = cls_l + F.cross_entropy(
                        pr[5:].unsqueeze(0), lab.clamp(0, C - 1).unsqueeze(0))
                n_pos += 1
        obj_l = F.binary_cross_entropy_with_logits(p[..., 4], obj_t)
        if n_pos:
            box_l = box_l / n_pos
            cls_l = cls_l / n_pos
        return 5.0 * box_l + obj_l + cls_l
'''

# --------------------------------------------------------------------------- #
# train.py
# --------------------------------------------------------------------------- #

TRAIN_PY = '''"""Training entry point.

Usage:
    python train.py --config config.json [--resume]
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from model import build_model
from dataset import build_dataset, detection_collate
import losses as L

try:
    from tqdm import tqdm
except ImportError:                                  # tqdm is optional
    def tqdm(x, **kw):
        return x


def pick_device(cfg):
    want = cfg.get("device", "auto")
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(cfg, model):
    lr = float(cfg.get("learning_rate", 1e-3))
    wd = float(cfg.get("weight_decay", 1e-4))
    name = cfg.get("optimizer", "adamw").lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                               weight_decay=wd, nesterov=True)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def make_scheduler(cfg, opt):
    name = cfg.get("scheduler", "cosine").lower()
    epochs = int(cfg.get("epochs", 50))
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3),
                                               gamma=0.1)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                          factor=0.5, patience=5)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    cfg.setdefault("run_dir", os.path.dirname(os.path.abspath(args.config)))
    os.makedirs(cfg["run_dir"], exist_ok=True)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = pick_device(cfg)
    print("Device:", device)

    task = cfg["task"]
    full = build_dataset(cfg, train=True)
    val_frac = float(cfg.get("val_split", 0.2))
    n_val = max(1, int(len(full) * val_frac)) if len(full) > 1 else 0
    n_train = len(full) - n_val
    gen = torch.Generator().manual_seed(seed)
    if n_val:
        train_ds, val_ds = random_split(full, [n_train, n_val], generator=gen)
        val_ds.dataset = build_dataset(cfg, train=False)  # no augmentation
    else:
        train_ds, val_ds = full, None
    print("Samples: %d train / %d val" % (n_train, n_val))

    collate = detection_collate if task == "detection" else None
    workers = int(cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=int(cfg.get("batch_size", 4)),
                              shuffle=True, num_workers=workers,
                              collate_fn=collate, drop_last=False)
    val_loader = (DataLoader(val_ds, batch_size=int(cfg.get("batch_size", 4)),
                             shuffle=False, num_workers=workers,
                             collate_fn=collate) if val_ds else None)

    model = build_model().to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model parameters: {:,}".format(n_par))

    if task == "segmentation":
        criterion = L.make_seg_loss(cfg)
    elif task == "classification":
        criterion = torch.nn.CrossEntropyLoss()
    else:
        det = cfg["detection"]
        criterion = L.DetectionLoss(det["anchor_sizes"], int(cfg["num_classes"]),
                                    det["stride"]).to(device)

    opt = make_optimizer(cfg, model)
    sched = make_scheduler(cfg, opt)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    writer = None
    if cfg.get("tensorboard", False):
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(os.path.join(cfg["run_dir"], "tb"))
        except ImportError:
            print("TensorBoard not installed - skipping (pip install tensorboard)")

    start_epoch = 0
    best_metric = None
    last_path = os.path.join(cfg["run_dir"], "last.pt")
    best_path = os.path.join(cfg["run_dir"], "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        best_metric = ck.get("best_metric")
        print("Resumed from epoch %d" % start_epoch)

    log_path = os.path.join(cfg["run_dir"], "training_log.csv")
    if start_epoch == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss",
                                    "val_metric", "lr", "seconds"])

    epochs = int(cfg.get("epochs", 50))
    metric_name = {"segmentation": "dice", "classification": "accuracy",
                   "detection": "val_loss"}[task]
    higher_better = task != "detection"

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        tr_loss, nb = 0.0, 0
        for batch in tqdm(train_loader, desc="epoch %d/%d" % (epoch + 1, epochs),
                          leave=False):
            imgs, target = batch
            imgs = imgs.to(device, non_blocking=True)
            if task != "detection":
                target = target.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(imgs)
                loss = criterion(out, target)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item()
            nb += 1
        tr_loss /= max(1, nb)

        val_loss, val_metric = float("nan"), float("nan")
        if val_loader:
            model.eval()
            vl, vm, vn, correct, total = 0.0, 0.0, 0, 0, 0
            with torch.no_grad():
                for imgs, target in val_loader:
                    imgs = imgs.to(device)
                    if task != "detection":
                        target = target.to(device)
                    out = model(imgs)
                    vl += criterion(out, target).item()
                    vn += 1
                    if task == "segmentation":
                        vm += L.dice_score(out, target)
                    elif task == "classification":
                        correct += (out.argmax(1) == target).sum().item()
                        total += target.numel()
            val_loss = vl / max(1, vn)
            if task == "segmentation":
                val_metric = vm / max(1, vn)
            elif task == "classification":
                val_metric = correct / max(1, total)
            else:
                val_metric = val_loss

        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(val_loss if val_loader else tr_loss)
        elif sched:
            sched.step()

        lr_now = opt.param_groups[0]["lr"]
        dt = time.time() - t0
        print("epoch %3d | train %.4f | val %.4f | %s %.4f | lr %.2e | %.1fs"
              % (epoch + 1, tr_loss, val_loss, metric_name, val_metric,
                 lr_now, dt))
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, tr_loss, val_loss, val_metric,
                                    lr_now, round(dt, 1)])
        if writer:
            writer.add_scalar("loss/train", tr_loss, epoch)
            if val_loader:
                writer.add_scalar("loss/val", val_loss, epoch)
                writer.add_scalar("metric/" + metric_name, val_metric, epoch)

        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(),
              "epoch": epoch, "config": cfg, "best_metric": best_metric}
        torch.save(ck, last_path)
        score = val_metric if val_loader else -tr_loss
        improved = (best_metric is None or
                    (score > best_metric if higher_better else score < best_metric))
        if improved and score == score:              # NaN-safe
            best_metric = score
            ck["best_metric"] = best_metric
            torch.save(ck, best_path)
            print("  saved new best (%s = %.4f)" % (metric_name, best_metric))

    print()
    print("Training complete.")
    print("  best checkpoint:", best_path)
    print("  last checkpoint:", last_path)
    print("  log:", log_path)
    print("Run inference with: python predict.py --config %s --input <folder>"
          % args.config)


if __name__ == "__main__":
    main()
'''

# --------------------------------------------------------------------------- #
# predict.py
# --------------------------------------------------------------------------- #

PREDICT_PY = '''"""Inference on a folder of images using a trained checkpoint.

Usage:
    python predict.py --config config.json --input <folder> [--output preds]
                      [--checkpoint best.pt] [--threshold 0.35]
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from model import build_model
from dataset import (load_array, take_slice, to_tensor, normalize, resize,
                     list_inputs, file_stem)
import losses as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--input", required=True, help="folder of images/volumes")
    ap.add_argument("--output", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="detection score threshold")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    run_dir = cfg.get("run_dir", os.path.dirname(os.path.abspath(args.config)))
    out_dir = args.output or os.path.join(run_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device).eval()
    ckpt = args.checkpoint or os.path.join(run_dir, "best.pt")
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    print("Loaded", ckpt)

    task = cfg["task"]
    dims = len(cfg["input_shape"]) - 1
    in_ch = int(cfg["input_shape"][0])
    size = list(cfg["input_shape"][1:])
    files = list_inputs(args.input)
    print("%d input files" % len(files))

    cls_rows = []
    classes = None
    cpath = os.path.join(run_dir, "classes.json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            classes = json.load(f)

    with torch.no_grad():
        for p in files:
            arr = take_slice(load_array(p), None, dims)
            img = to_tensor(arr, dims, in_ch)
            orig = list(img.shape[1:])
            x = resize(normalize(img, cfg), size, dims).unsqueeze(0).to(device)
            out = model(x)

            if task == "segmentation":
                if out.shape[1] == 1:
                    mask = (torch.sigmoid(out)[0, 0] > 0.5).long()
                else:
                    mask = out.argmax(1)[0]
                mask = resize(mask.cpu(), orig, dims, is_mask=True).numpy()
                stem = file_stem(p)
                if p.lower().endswith((".nii", ".nii.gz")):
                    import nibabel as nib
                    ref = nib.load(p)
                    nib.save(nib.Nifti1Image(mask.astype(np.uint8),
                                             ref.affine, ref.header),
                             os.path.join(out_dir, stem + "_mask.nii.gz"))
                elif dims == 3 or mask.ndim == 3:
                    np.save(os.path.join(out_dir, stem + "_mask.npy"), mask)
                else:
                    from PIL import Image
                    arr8 = (mask.astype(np.float32) /
                            max(1, mask.max()) * 255).astype(np.uint8)
                    Image.fromarray(arr8).save(
                        os.path.join(out_dir, stem + "_mask.png"))
            elif task == "classification":
                prob = torch.softmax(out, 1)[0].cpu()
                idx = int(prob.argmax())
                name = classes[idx] if classes and idx < len(classes) else str(idx)
                cls_rows.append([os.path.basename(p), name,
                                 round(float(prob[idx]), 4)])
            else:
                det = cfg["detection"]
                head = L.DetectionLoss(det["anchor_sizes"],
                                       int(cfg["num_classes"]),
                                       det["stride"]).to(device)
                boxes, obj, cls_logits = head.decode(out)
                obj = torch.sigmoid(obj)[0].flatten()
                boxes = boxes[0].reshape(-1, 4)
                if cls_logits.shape[-1] > 1:
                    cls_prob, cls_idx = torch.softmax(
                        cls_logits[0], -1).reshape(-1, cls_logits.shape[-1]).max(-1)
                else:
                    cls_prob = torch.ones_like(obj)
                    cls_idx = torch.zeros_like(obj, dtype=torch.long)
                score = obj * cls_prob
                keep = score > args.threshold
                boxes, score, cls_idx = boxes[keep], score[keep], cls_idx[keep]
                if len(boxes):
                    kept = L.nms(boxes.cpu(), score.cpu(), 0.5)
                    boxes, score, cls_idx = (boxes.cpu()[kept], score.cpu()[kept],
                                             cls_idx.cpu()[kept])
                sy = orig[0] / size[0]
                sx = orig[1] / size[1]
                if len(boxes):
                    boxes[:, [0, 2]] *= sx
                    boxes[:, [1, 3]] *= sy
                result = {"boxes": [[round(float(v), 1) for v in b] for b in boxes],
                          "scores": [round(float(s), 4) for s in score],
                          "labels": [int(c) for c in cls_idx]}
                with open(os.path.join(out_dir, file_stem(p) + ".json"), "w") as f:
                    json.dump(result, f, indent=2)
            print("  done:", os.path.basename(p))

    if task == "classification":
        cpath = os.path.join(out_dir, "predictions.csv")
        with open(cpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "predicted_class", "confidence"])
            w.writerows(cls_rows)
        print("Wrote", cpath)
    print("Predictions saved to", out_dir)


if __name__ == "__main__":
    main()
'''

# --------------------------------------------------------------------------- #
# make_dummy_data.py
# --------------------------------------------------------------------------- #

DUMMY_PY = '''"""Generate a tiny synthetic dataset matching config.json, for smoke tests.

Usage:
    python make_dummy_data.py [--n 12]

It fills the data folders referenced by config.json (creating ./dummy_data/*
and rewriting the config paths if they are empty), so you can immediately run
    python train.py --config config.json
to verify the full pipeline end-to-end before using real data.
"""

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    here = os.path.dirname(os.path.abspath(args.config))
    task = cfg["task"]
    shape = cfg["input_shape"]               # [C, H, W] or [C, D, H, W]
    dims = len(shape) - 1
    spatial = shape[1:]
    n_cls = int(cfg.get("num_classes", 2))
    rng = np.random.default_rng(0)

    def ensure(key, default_rel):
        if not cfg.get(key):
            cfg[key] = os.path.join(here, default_rel)
        os.makedirs(cfg[key], exist_ok=True)
        return cfg[key]

    if task == "segmentation":
        img_dir = ensure("images_dir", os.path.join("dummy_data", "images"))
        msk_dir = ensure("masks_dir", os.path.join("dummy_data", "masks"))
        for i in range(args.n):
            img = rng.normal(0, 1, spatial).astype(np.float32)
            msk = np.zeros(spatial, dtype=np.uint8)
            # random bright blob with matching mask label
            center = [rng.integers(s // 4, 3 * s // 4) for s in spatial]
            rad = max(3, min(spatial) // 6)
            grids = np.ogrid[tuple(slice(0, s) for s in spatial)]
            dist = sum((g - c) ** 2 for g, c in zip(grids, center))
            blob = dist <= rad ** 2
            img[blob] += 3.0
            msk[blob] = rng.integers(1, max(2, n_cls))
            np.save(os.path.join(img_dir, "case_%03d.npy" % i), img)
            np.save(os.path.join(msk_dir, "case_%03d.npy" % i), msk)
        print("Wrote %d image/mask pairs to %s" % (args.n, img_dir))
    elif task == "classification":
        img_dir = ensure("images_dir", os.path.join("dummy_data", "images"))
        cfg["labels_csv"] = ""
        for c in range(n_cls):
            cdir = os.path.join(img_dir, "class_%d" % c)
            os.makedirs(cdir, exist_ok=True)
            for i in range(max(2, args.n // n_cls)):
                img = rng.normal(c * 0.8, 1, spatial).astype(np.float32)
                np.save(os.path.join(cdir, "img_%03d.npy" % i), img)
        print("Wrote class folders under %s" % img_dir)
    else:
        img_dir = ensure("images_dir", os.path.join("dummy_data", "images"))
        ann_dir = ensure("annotations", os.path.join("dummy_data", "annotations"))
        H, W = spatial
        for i in range(args.n):
            img = rng.normal(0, 1, (H, W)).astype(np.float32)
            boxes, labels = [], []
            for _ in range(rng.integers(1, 3)):
                w = int(rng.integers(W // 8, W // 3))
                h = int(rng.integers(H // 8, H // 3))
                x1 = int(rng.integers(0, W - w))
                y1 = int(rng.integers(0, H - h))
                img[y1:y1 + h, x1:x1 + w] += 2.5
                boxes.append([x1, y1, x1 + w, y1 + h])
                labels.append(int(rng.integers(0, n_cls)))
            np.save(os.path.join(img_dir, "img_%03d.npy" % i), img)
            with open(os.path.join(ann_dir, "img_%03d.json" % i), "w") as f:
                json.dump({"boxes": boxes, "labels": labels}, f)
        print("Wrote %d images + annotations to %s" % (args.n, img_dir))

    with open(args.config, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Updated", args.config)
    print("Now run: python train.py --config", os.path.basename(args.config))


if __name__ == "__main__":
    main()
'''

PIPELINE_REQUIREMENTS = """torch>=2.0
numpy
pillow
nibabel
pydicom
tqdm
"""

PIPELINE_README = '''# {name}

Training pipeline exported by **Medical Model Studio** on {date}.

Task: **{task}** | Input tensor: `(N, {inshape})` | Parameters: {params}

## Quick start

```bash
cd "{outdir}"
pip install -r requirements.txt

# optional: generate a tiny synthetic dataset to smoke-test everything
python make_dummy_data.py

# train
python train.py --config config.json

# inference with the best checkpoint
python predict.py --config config.json --input <folder-of-images>
```

## Files

| File | Purpose |
|---|---|
| `model.py` | The network you designed (also runnable: `python model.py` prints shapes) |
| `config.json` | All paths & hyper-parameters - edit freely |
| `dataset.py` | Data loading (PNG/JPG/TIFF, `.npy`, DICOM `.dcm`, NIfTI `.nii/.nii.gz`) |
| `losses.py` | Dice / Dice+CE / Focal, detection loss, NMS |
| `train.py` | Training loop (AMP, schedulers, CSV log, best/last checkpoints, `--resume`) |
| `predict.py` | Batch inference (masks / CSV / JSON boxes) |
| `make_dummy_data.py` | Synthetic data generator for smoke tests |
| `graph.json` | The visual graph - reopen it in Medical Model Studio anytime |

## Expected data layout

{data_layout}

## Tips

- Edit `config.json` to change epochs, batch size, learning rate, optimizer,
  scheduler, loss, augmentation, normalization and data paths.
- `training_log.csv` tracks loss/metric per epoch; enable TensorBoard by
  setting `"tensorboard": true` in the config.
- `--resume` continues from `last.pt`.
'''

DATA_LAYOUT = {
    "segmentation": '''```
images_dir/             masks_dir/
  case_001.nii.gz         case_001.nii.gz     <- same stem = paired
  case_002.png            case_002.png
```
Masks contain integer class labels (0 = background). For binary tasks any
non-zero value counts as foreground. 3D volumes can be trained slice-wise in
2D models via `"volume_to_2d": "all_slices"` in the config.''',
    "classification": '''Folder-per-class (default):
```
images_dir/
  benign/    img1.png ...
  malignant/ img9.dcm ...
```
or one CSV (`"labels_csv"` in config) with `filename,label` rows. The class
list is written to `classes.json` at training time.''',
    "detection": '''Per-image JSON files in the annotations folder:
```
images_dir/img_001.png
annotations/img_001.json   ->  {"boxes": [[x1,y1,x2,y2], ...], "labels": [0, ...]}
```
or a single CSV (`"annotations"` pointing to a .csv) with
`filename,x1,y1,x2,y2,label` rows. Coordinates are pixels in the original image.''',
}


# --------------------------------------------------------------------------- #
# config builder
# --------------------------------------------------------------------------- #

def detect_detection_meta(graph: Graph) -> Dict[str, Any]:
    """Pull anchors/stride/num_classes from the DetectionHead2d node, if any."""
    for node in graph.nodes.values():
        if node.key == "DetectionHead2d" and node.out_shape and node.in_shapes:
            anchors = list(parse_int_tuple(
                node.params.get("anchor_sizes", "16, 32, 64"), name="anchors"))
            feat_h = node.out_shape[2]
            return {"anchor_sizes": anchors, "feat_h": feat_h,
                    "num_classes": int(node.params.get("num_classes", 1))}
    return {}


def build_config(graph: Graph, ui: Dict[str, Any]) -> Dict[str, Any]:
    """ui: values gathered from the export dialog."""
    inputs = graph.inputs()
    in_shape = list(inputs[0].out_shape[1:]) if inputs and inputs[0].out_shape else []
    cfg: Dict[str, Any] = {
        "task": ui["task"],
        "input_shape": in_shape,
        "num_classes": int(ui.get("num_classes", 2)),
        "images_dir": ui.get("images_dir", ""),
        "epochs": int(ui.get("epochs", 50)),
        "batch_size": int(ui.get("batch_size", 4)),
        "learning_rate": float(ui.get("learning_rate", 1e-3)),
        "weight_decay": float(ui.get("weight_decay", 1e-4)),
        "optimizer": ui.get("optimizer", "adamw"),
        "scheduler": ui.get("scheduler", "cosine"),
        "val_split": float(ui.get("val_split", 0.2)),
        "num_workers": int(ui.get("num_workers", 0)),
        "amp": bool(ui.get("amp", True)),
        "device": "auto",
        "seed": int(ui.get("seed", 42)),
        "normalization": ui.get("normalization", "zscore"),
        "clip_percentiles": [0.5, 99.5],
        "volume_to_2d": ui.get("volume_to_2d", "middle"),
        "augmentation": {"enabled": bool(ui.get("augment", True)),
                         "flip": True, "rot90": True,
                         "intensity": True, "noise": False},
        "tensorboard": False,
    }
    task = ui["task"]
    if task == "segmentation":
        cfg["masks_dir"] = ui.get("masks_dir", "")
        cfg["loss"] = ui.get("loss", "dice_ce")
    elif task == "classification":
        cfg["labels_csv"] = ui.get("labels_csv", "")
    else:
        cfg["annotations"] = ui.get("annotations", "")
        meta = detect_detection_meta(graph)
        in_h = in_shape[-2] if len(in_shape) >= 3 else 1
        feat_h = meta.get("feat_h", max(1, in_h // 32))
        cfg["detection"] = {
            "anchor_sizes": meta.get("anchor_sizes", [16, 32, 64]),
            "stride": max(1, int(round(in_h / max(1, feat_h)))),
        }
        if meta.get("num_classes"):
            cfg["num_classes"] = meta["num_classes"]
    return cfg


def render_readme(name: str, cfg: Dict[str, Any], outdir: str,
                  total_params: int) -> str:
    import datetime
    return PIPELINE_README.format(
        name=name,
        date=datetime.date.today().isoformat(),
        task=cfg["task"],
        inshape=", ".join(str(v) for v in cfg["input_shape"]),
        params="{:,}".format(total_params),
        outdir=outdir,
        data_layout=DATA_LAYOUT[cfg["task"]],
    )


PIPELINE_FILES = {
    "dataset.py": DATASET_PY,
    "losses.py": LOSSES_PY,
    "train.py": TRAIN_PY,
    "predict.py": PREDICT_PY,
    "make_dummy_data.py": DUMMY_PY,
    "requirements.txt": PIPELINE_REQUIREMENTS,
}
