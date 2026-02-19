import os
import json
import time
import random
import argparse
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

import matplotlib.pyplot as plt
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

import segmentation_models_pytorch as smp


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def rle_decode(rle: str, shape: Tuple[int, int] = (256, 1600)) -> np.ndarray:
    h, w = shape
    if rle is None or (isinstance(rle, float) and np.isnan(rle)) or (isinstance(rle, str) and rle.strip() == ""):
        return np.zeros((h, w), dtype=np.uint8)

    s = rle.strip().split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths

    img = np.zeros(h * w, dtype=np.uint8)
    for st, en in zip(starts, ends):
        img[st:en] = 1

    return img.reshape((w, h)).T


def rle_length(rle: str) -> int:
    if rle is None or (isinstance(rle, float) and np.isnan(rle)) or (isinstance(rle, str) and rle.strip() == ""):
        return 0
    s = rle.strip().split()
    lengths = np.asarray(s[1::2], dtype=int)
    return int(lengths.sum())


def build_table(train_csv: str) -> pd.DataFrame:
    df = pd.read_csv(train_csv)

    if "ImageId_ClassId" in df.columns:
        tmp = df["ImageId_ClassId"].str.split("_", expand=True)
        df["ImageId"] = tmp[0]
        df["ClassId"] = tmp[1].astype(int)
    elif {"ImageId", "ClassId", "EncodedPixels"}.issubset(df.columns):
        df["ClassId"] = df["ClassId"].astype(int)
    else:
        raise ValueError("Unexpected train.csv format. Need ImageId_ClassId or (ImageId, ClassId).")

    pivot = df.pivot_table(index="ImageId", columns="ClassId", values="EncodedPixels", aggfunc="first")
    pivot = pivot.rename(columns={1: "rle_1", 2: "rle_2", 3: "rle_3", 4: "rle_4"}).reset_index()

    for c in ["rle_1", "rle_2", "rle_3", "rle_4"]:
        if c not in pivot.columns:
            pivot[c] = np.nan

    cnt = []
    for _, row in pivot.iterrows():
        p = [
            int(rle_length(row["rle_1"]) > 0),
            int(rle_length(row["rle_2"]) > 0),
            int(rle_length(row["rle_3"]) > 0),
            int(rle_length(row["rle_4"]) > 0),
        ]
        cnt.append(sum(p))
    pivot["defect_count"] = cnt
    pivot["strat_key"] = pivot["defect_count"].astype(int)

    return pivot


def get_transforms(img_h: int, img_w: int, train: bool) -> A.Compose:
    if train:
        return A.Compose([
            A.Resize(height=img_h, width=img_w, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.90, 1.10),
                rotate=(-10, 10),
                translate_percent={"x": (-0.02, 0.02), "y": (-0.02, 0.02)},
                cval=0,
                p=0.7
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.20, p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(transpose_mask=True),
        ])
    else:
        return A.Compose([
            A.Resize(height=img_h, width=img_w, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(transpose_mask=True),
        ])


class SeverstalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: str, img_shape: Tuple[int, int] = (256, 1600),
                 transforms: A.Compose = None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.img_shape = img_shape
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        image_id = row["ImageId"]
        path = os.path.join(self.images_dir, image_id)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")

        img3 = np.stack([img, img, img], axis=-1)

        h, w = self.img_shape
        m1 = rle_decode(row["rle_1"], (h, w))
        m2 = rle_decode(row["rle_2"], (h, w))
        m3 = rle_decode(row["rle_3"], (h, w))
        m4 = rle_decode(row["rle_4"], (h, w))
        mask = np.stack([m1, m2, m3, m4], axis=-1).astype(np.float32)  # (H,W,4)

        if self.transforms is not None:
            out = self.transforms(image=img3, mask=mask)
            x = out["image"]
            y = out["mask"]

            if not isinstance(y, torch.Tensor):
                y = torch.as_tensor(y)

            if y.ndim != 3:
                raise RuntimeError(f"Unexpected mask ndim after transforms: {y.ndim}, shape={tuple(y.shape)}")

            if y.shape[0] == 4:
                pass
            elif y.shape[-1] == 4:
                y = y.permute(2, 0, 1)
            elif y.shape[1] == 4:
                y = y.permute(1, 2, 0)
            else:
                raise RuntimeError(f"Unexpected mask shape after transforms: {tuple(y.shape)}")

            H, W = x.shape[-2], x.shape[-1]
            if y.shape[1:] == (H, W):
                pass
            elif y.shape[1:] == (W, H):
                y = y.permute(0, 2, 1)
            else:
                raise RuntimeError(f"Mask spatial mismatch: mask={tuple(y.shape)} vs image={(H, W)}")

            return {"image": x, "mask": y.float(), "image_id": image_id}

        x = torch.from_numpy(img3).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(mask).permute(2, 0, 1).float()
        return {"image": x, "mask": y, "image_id": image_id}


def calc_pos_weight(train_df: pd.DataFrame, img_shape: Tuple[int, int]) -> torch.Tensor:
    h, w = img_shape
    total_pixels = len(train_df) * h * w

    pos = np.zeros(4, dtype=np.float64)
    for i, col in enumerate(["rle_1", "rle_2", "rle_3", "rle_4"]):
        pos[i] = train_df[col].apply(rle_length).sum()

    neg = total_pixels - pos
    pos = np.clip(pos, 1.0, None)
    pw = neg / pos
    pw = np.clip(pw, 1.0, 50.0)

    return torch.tensor(pw, dtype=torch.float32)


@torch.no_grad()
def dice_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, thr: float = 0.5, eps: float = 1e-7):
    probs = torch.sigmoid(logits)
    preds = (probs > thr).float()

    dims = (0, 2, 3)
    inter = (preds * targets).sum(dims)
    sums = preds.sum(dims) + targets.sum(dims)
    dice = (2.0 * inter + eps) / (sums + eps)

    union = preds.sum(dims) + targets.sum(dims) - inter
    iou = (inter + eps) / (union + eps)

    return dice.detach().cpu().numpy(), iou.detach().cpu().numpy()


def ensure_bchw4(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y)

    if y.ndim != 4:
        raise RuntimeError(f"Mask must be 4D, got {tuple(y.shape)}")

    B = x.shape[0]
    H, W = x.shape[-2], x.shape[-1]

    if y.shape == (B, 4, H, W):
        return y.float().contiguous()

    if y.shape == (B, H, W, 4):
        return y.permute(0, 3, 1, 2).float().contiguous()

    if y.shape == (B, 4, W, H):
        return y.permute(0, 1, 3, 2).float().contiguous()

    for cdim in (1, 2, 3):
        if y.shape[cdim] != 4:
            continue
        perm = [0, cdim] + [i for i in (1, 2, 3) if i != cdim]
        yy = y.permute(*perm)
        if yy.shape[0] != B or yy.shape[1] != 4:
            continue
        if yy.shape[2:] == (H, W):
            return yy.float().contiguous()
        if yy.shape[2:] == (W, H):
            return yy.permute(0, 1, 3, 2).float().contiguous()

    raise RuntimeError(f"Can't convert mask shape {tuple(y.shape)} to [B,4,H,W]={(B,4,H,W)}")


def train_one_epoch(model, loader, optimizer, scaler, device, loss_fn, grad_clip: float = 1.0) -> float:
    model.train()
    running = 0.0
    n = 0

    for batch in tqdm(loader, desc="train", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(x)
            y = ensure_bchw4(y, x)
            if logits.shape != y.shape:
                raise RuntimeError(f"Shape mismatch: logits={tuple(logits.shape)} targets={tuple(y.shape)}")
            loss = loss_fn(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        running += float(loss.item()) * x.size(0)
        n += x.size(0)

    return running / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, loss_fn, thr: float = 0.5):
    model.eval()
    running = 0.0
    n = 0

    dices_all = []
    ious_all = []

    for batch in tqdm(loader, desc="val", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(x)
            y = ensure_bchw4(y, x)
            if logits.shape != y.shape:
                raise RuntimeError(f"Shape mismatch: logits={tuple(logits.shape)} targets={tuple(y.shape)}")
            loss = loss_fn(logits, y)

        running += float(loss.item()) * x.size(0)
        n += x.size(0)

        d, i = dice_iou_from_logits(logits, y, thr=thr)
        dices_all.append(d)
        ious_all.append(i)

    val_loss = running / max(n, 1)
    dices_all = np.stack(dices_all, axis=0)
    ious_all = np.stack(ious_all, axis=0)

    dice_pc = dices_all.mean(axis=0)
    iou_pc = ious_all.mean(axis=0)

    return val_loss, float(dice_pc.mean()), float(iou_pc.mean()), dice_pc, iou_pc


@torch.no_grad()
def evaluate_full(model, loader, device, thr: float = 0.5) -> Dict[str, object]:
    model.eval()
    dices_all = []
    ious_all = []

    for batch in tqdm(loader, desc="test", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        logits = model(x)
        y = ensure_bchw4(y, x)
        if logits.shape != y.shape:
            raise RuntimeError(f"Shape mismatch: logits={tuple(logits.shape)} targets={tuple(y.shape)}")

        d, i = dice_iou_from_logits(logits, y, thr=thr)
        dices_all.append(d)
        ious_all.append(i)

    dices_all = np.stack(dices_all, axis=0)
    ious_all = np.stack(ious_all, axis=0)

    dice_pc = dices_all.mean(axis=0).tolist()
    iou_pc = ious_all.mean(axis=0).tolist()

    return {
        "dice_per_class": dice_pc,
        "dice_mean": float(np.mean(dice_pc)),
        "iou_per_class": iou_pc,
        "iou_mean": float(np.mean(iou_pc)),
    }



@torch.no_grad()
def pixel_confusion_matrix(model, loader, device, thr: float = 0.5) -> Dict[str, object]:
    model.eval()
    tp = np.zeros(4, dtype=np.int64)
    fp = np.zeros(4, dtype=np.int64)
    fn = np.zeros(4, dtype=np.int64)
    tn = np.zeros(4, dtype=np.int64)

    for batch in tqdm(loader, desc="cm_pixels", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        y = ensure_bchw4(y, x)

        logits = model(x)
        probs = torch.sigmoid(logits)
        pred = (probs > thr).to(torch.uint8)
        true = (y > 0.5).to(torch.uint8)

        tp += (pred & true).sum(dim=(0, 2, 3)).cpu().numpy()
        fp += (pred & (1 - true)).sum(dim=(0, 2, 3)).cpu().numpy()
        fn += ((1 - pred) & true).sum(dim=(0, 2, 3)).cpu().numpy()
        tn += ((1 - pred) & (1 - true)).sum(dim=(0, 2, 3)).cpu().numpy()

    per_class = []
    for k in range(4):
        per_class.append({
            "class_id": k + 1,
            "tn": int(tn[k]), "fp": int(fp[k]),
            "fn": int(fn[k]), "tp": int(tp[k]),
        })

    micro = {"tn": int(tn.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "tp": int(tp.sum())}
    return {"per_class": per_class, "micro": micro}


@torch.no_grad()
def sample_pixel_scores(model, loader, device, max_points: int = 1_000_000, k_per_batch: int = 50_000):
    model.eval()
    ys_true = []
    ys_score = []
    total = 0

    for batch in tqdm(loader, desc="sample_pixels", leave=False):
        if total >= max_points:
            break

        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        y = ensure_bchw4(y, x)

        logits = model(x)
        probs = torch.sigmoid(logits)  # [B,4,H,W]

        probs_f = probs.permute(0, 2, 3, 1).reshape(-1, 4)
        true_f = (y > 0.5).to(torch.uint8).permute(0, 2, 3, 1).reshape(-1, 4)

        P = probs_f.shape[0]
        remaining = max_points - total
        k = min(int(k_per_batch), int(remaining), int(P))
        if k <= 0:
            continue

        idx = torch.randint(0, P, (k,), device=probs_f.device)
        ys_score.append(probs_f[idx].detach().cpu().numpy().astype(np.float32))
        ys_true.append(true_f[idx].detach().cpu().numpy().astype(np.uint8))
        total += k

    if total == 0:
        return None, None

    return np.concatenate(ys_true, axis=0), np.concatenate(ys_score, axis=0)


def plot_confusion_2x2(tn: int, fp: int, fn: int, tp: int, title: str, out_path: str):
    m = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    fig = plt.figure()
    plt.imshow(m)
    plt.title(title)
    plt.xticks([0, 1], ["pred 0", "pred 1"])
    plt.yticks([0, 1], ["true 0", "true 1"])
    for (i, j), v in np.ndenumerate(m):
        plt.text(j, i, f"{v}", ha="center", va="center")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_roc_pr_curves(y_true: np.ndarray, y_score: np.ndarray, out_roc: str, out_pr: str):
    fig1 = plt.figure()
    aucs = {}
    for k in range(4):
        yt = y_true[:, k]
        ys = y_score[:, k]
        if len(np.unique(yt)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        roc_auc = auc(fpr, tpr)
        aucs[f"class_{k+1}"] = float(roc_auc)
        plt.plot(fpr, tpr, label=f"class {k+1} (AUC={roc_auc:.4f})")

    yt_micro = y_true.reshape(-1)
    ys_micro = y_score.reshape(-1)
    if len(np.unique(yt_micro)) >= 2:
        fpr, tpr, _ = roc_curve(yt_micro, ys_micro)
        roc_auc = auc(fpr, tpr)
        aucs["micro"] = float(roc_auc)
        plt.plot(fpr, tpr, label=f"micro (AUC={roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Pixel-level ROC curves (sampled)")
    plt.legend()
    plt.tight_layout()
    fig1.savefig(out_roc, dpi=160)
    plt.close(fig1)

    # PR
    fig2 = plt.figure()
    aps = {}
    for k in range(4):
        yt = y_true[:, k]
        ys = y_score[:, k]
        if len(np.unique(yt)) < 2:
            continue
        prec, rec, _ = precision_recall_curve(yt, ys)
        ap = average_precision_score(yt, ys)
        aps[f"class_{k+1}"] = float(ap)
        plt.plot(rec, prec, label=f"class {k+1} (AP={ap:.4f})")

    if len(np.unique(yt_micro)) >= 2:
        prec, rec, _ = precision_recall_curve(yt_micro, ys_micro)
        ap = average_precision_score(yt_micro, ys_micro)
        aps["micro"] = float(ap)
        plt.plot(rec, prec, label=f"micro (AP={ap:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Pixel-level Precision–Recall curves (sampled)")
    plt.legend()
    plt.tight_layout()
    fig2.savefig(out_pr, dpi=160)
    plt.close(fig2)

    return aucs, aps


def plot_curves(log_df: pd.DataFrame, out_path: str):
    fig = plt.figure()
    if "train_loss" in log_df.columns:
        plt.plot(log_df["epoch"], log_df["train_loss"], label="train_loss")
    if "val_loss" in log_df.columns:
        plt.plot(log_df["epoch"], log_df["val_loss"], label="val_loss")
    if "val_dice_mean" in log_df.columns:
        plt.plot(log_df["epoch"], log_df["val_dice_mean"], label="val_dice_mean")
    if "val_iou_mean" in log_df.columns:
        plt.plot(log_df["epoch"], log_df["val_iou_mean"], label="val_iou_mean")
    plt.legend()
    plt.title("Training curves")
    plt.xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Folder with train.csv and train_images/")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--img_h", type=int, default=256)
    ap.add_argument("--img_w", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--encoder", type=str, default="efficientnet-b0")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seg_diag", action="store_true", help="Compute pixel confusion + ROC/PR on test split")

    args = ap.parse_args()

    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    print("device arg:", args.device)

    set_seed(args.seed)

    train_csv = os.path.join(args.data_dir, "train.csv")
    images_dir = os.path.join(args.data_dir, "train_images")
    if not os.path.isfile(train_csv):
        raise FileNotFoundError(f"train.csv not found: {train_csv}")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"train_images/ not found: {images_dir}")

    out_root = os.path.join(args.data_dir, "outputs_severstal")
    ckpt_dir = os.path.join(out_root, "checkpoints")
    log_dir = os.path.join(out_root, "logs")
    fig_dir = os.path.join(out_root, "figures")
    ensure_dir(out_root); ensure_dir(ckpt_dir); ensure_dir(log_dir); ensure_dir(fig_dir)

    df = build_table(train_csv)

    train_df, tmp_df = train_test_split(
        df, test_size=0.2, random_state=args.seed, stratify=df["strat_key"]
    )
    val_df, test_df = train_test_split(
        tmp_df, test_size=0.5, random_state=args.seed, stratify=tmp_df["strat_key"]
    )

    orig_shape = (256, 1600)
    t_train = get_transforms(args.img_h, args.img_w, train=True)
    t_eval = get_transforms(args.img_h, args.img_w, train=False)

    ds_train = SeverstalDataset(train_df, images_dir, img_shape=orig_shape, transforms=t_train)
    ds_val   = SeverstalDataset(val_df, images_dir, img_shape=orig_shape, transforms=t_eval)
    ds_test  = SeverstalDataset(test_df, images_dir, img_shape=orig_shape, transforms=t_eval)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    pin = (device.type == "cuda")

    dl_train = DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
        persistent_workers=(args.num_workers > 0)
    )
    dl_val = DataLoader(
        ds_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
        persistent_workers=(args.num_workers > 0)
    )
    dl_test = DataLoader(
        ds_test, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
        persistent_workers=(args.num_workers > 0)
    )

    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=4,
        activation=None
    ).to(device)

    pos_weight = calc_pos_weight(train_df, orig_shape).to(device).view(1, 4, 1, 1)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dice = smp.losses.DiceLoss(mode="multilabel", from_logits=True)

    def loss_fn(logits, targets):
        return 0.5 * bce(logits, targets) + 0.5 * dice(logits, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    best_dice = -1.0
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")

    logs: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, dl_train, optimizer, scaler, device, loss_fn, grad_clip=args.grad_clip
        )

        val_loss, val_dice_mean, val_iou_mean, dice_pc, iou_pc = validate(
            model, dl_val, device, loss_fn, thr=args.thr
        )

        scheduler.step()
        lr_now = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice_mean": val_dice_mean,
            "val_iou_mean": val_iou_mean,
            "val_dice_c1": float(dice_pc[0]),
            "val_dice_c2": float(dice_pc[1]),
            "val_dice_c3": float(dice_pc[2]),
            "val_dice_c4": float(dice_pc[3]),
            "val_iou_c1": float(iou_pc[0]),
            "val_iou_c2": float(iou_pc[1]),
            "val_iou_c3": float(iou_pc[2]),
            "val_iou_c4": float(iou_pc[3]),
            "sec": float(time.time() - t0),
        }
        logs.append(row)

        pd.DataFrame(logs).to_csv(os.path.join(log_dir, "metrics.csv"), index=False)

        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": vars(args)},
            last_path
        )

        if row["val_dice_mean"] > best_dice:
            best_dice = row["val_dice_mean"]
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": vars(args)},
                best_path
            )

        print(f"[{epoch:03d}/{args.epochs}] "
              f"lr={lr_now:.2e} "
              f"train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} "
              f"val_dice={val_dice_mean:.4f} "
              f"val_iou={val_iou_mean:.4f}")

    plot_curves(pd.DataFrame(logs), os.path.join(fig_dir, "curves.png"))

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    test_results = evaluate_full(model, dl_test, device, thr=args.thr)

    if args.seg_diag:
        cm = pixel_confusion_matrix(model, dl_test, device, thr=args.thr)

        # Save confusion matrix plots
        for c in cm["per_class"]:
            cid = c["class_id"]
            out_cm = os.path.join(fig_dir, f"test_confusion_class{cid}.png")
            plot_confusion_2x2(c["tn"], c["fp"], c["fn"], c["tp"],
                              title=f"Pixel confusion (class {cid})",
                              out_path=out_cm)

        out_cm_micro = os.path.join(fig_dir, "test_confusion_micro.png")
        plot_confusion_2x2(cm["micro"]["tn"], cm["micro"]["fp"], cm["micro"]["fn"], cm["micro"]["tp"],
                          title="Pixel confusion (micro, all classes)",
                          out_path=out_cm_micro)

        print("\\nPixel confusion matrices (format [[TN,FP],[FN,TP]]):")
        for c in cm["per_class"]:
            cid = c["class_id"]
            print(f"  class {cid}: [[{c['tn']},{c['fp']}],[{c['fn']},{c['tp']}]]")
        m = cm["micro"]
        print(f"  micro  : [[{m['tn']},{m['fp']}],[{m['fn']},{m['tp']}]]")

        # ROC/PR curves on sampled pixels
        y_true_s, y_score_s = sample_pixel_scores(model, dl_test, device,
                                                  max_points=1_000_000,
                                                  k_per_batch=50_000)
        aucs, aps = {}, {}
        if y_true_s is not None:
            out_roc = os.path.join(fig_dir, "test_pixel_roc.png")
            out_pr = os.path.join(fig_dir, "test_pixel_pr.png")
            aucs, aps = plot_roc_pr_curves(y_true_s, y_score_s, out_roc=out_roc, out_pr=out_pr)
            print("Saved ROC/PR to:", out_roc, "and", out_pr)
        else:
            print("ROC/PR skipped: no sampled pixels (unexpected)")

        # Store in JSON
        test_results["pixel_confusion"] = cm
        test_results["pixel_roc_auc"] = aucs
        test_results["pixel_average_precision"] = aps

    with open(os.path.join(log_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "best_epoch": int(ckpt["epoch"]),
            "best_val_dice_mean": float(best_dice),
            "test_segmentation": test_results,
            "notes": {
                "best_checkpoint": best_path,
                "last_checkpoint": last_path,
                "threshold": args.thr
            }
        }, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"Outputs: {out_root}")
    print(f"Best epoch (by val_dice_mean): {ckpt['epoch']}, best_val_dice_mean={best_dice:.4f}")
    print("Test segmentation:", test_results)


if __name__ == "__main__":
    main()
