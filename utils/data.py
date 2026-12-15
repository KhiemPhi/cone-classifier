"""Datasets: APER class-folder splits (ImageNet-A, ImageNet-R, CUB-200, VTAB, OmniBenchmark) and torchvision CIFAR-100.

Images go through timm's data config of the backbone: RandAugment training transform
(rand-m9-mstd0.5, random erasing 0.25, scale 0.7-1, hflip) and the timm eval transform.
"""
import os

import numpy as np
from torch.utils.data import Dataset

import timm
from timm.data import create_transform, resolve_model_data_config


def build_transforms(model_name):
    cfg = resolve_model_data_config(timm.create_model(model_name, pretrained=False, num_classes=0))
    tf_eval = create_transform(**cfg, is_training=False)
    tf_train = create_transform(**cfg, is_training=True, auto_augment="rand-m9-mstd0.5",
                                re_prob=0.25, scale=(0.7, 1.0), hflip=0.5)
    return tf_train, tf_eval


class TVWrap(Dataset):
    def __init__(self, ds, labels, tf):
        self.ds, self.labels, self.tf = ds, np.asarray(labels), tf

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img = self.ds[i][0]
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.tf(img), int(self.labels[i])


class FolderWrap(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), np.asarray(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        return self.tf(img), int(self.labels[i])


def aper_folders(root, tf_train, tf_eval):
    """APER (RevisitingCIL) train/ and test/ class folders. Labels follow lexicographic folder
    names (torchvision ImageFolder), so PyCIL's seeded class order refers to the same classes.
    Files are sorted, so row order is deterministic."""
    classes = sorted(d for d in os.listdir(os.path.join(root, "train")) if not d.startswith("."))
    out = []
    for part in ("train", "test"):
        paths, labels = [], []
        for c, name in enumerate(classes):
            folder = os.path.join(root, part, name)
            files = sorted(f for f in os.listdir(folder) if not f.startswith("."))
            paths += [os.path.join(folder, f) for f in files]; labels += [c] * len(files)
        out.append((paths, np.array(labels)))
    (ptr, ytr), (pte, yte) = out
    return (FolderWrap(ptr, ytr, tf_train), FolderWrap(ptr, ytr, tf_eval), ytr,
            FolderWrap(pte, yte, tf_eval), yte, len(classes))


APER = ("imageneta", "imagenetr", "cub200", "vtab", "omnibench")


def get_data(dataset, data_path, model_name):
    """(train_aug, train_eval, y_train, test_eval, y_test, n_classes)."""
    tf_train, tf_eval = build_transforms(model_name)
    if dataset == "cifar100":
        from torchvision import datasets as tvd
        tr = tvd.CIFAR100(data_path, train=True, download=False)
        te = tvd.CIFAR100(data_path, train=False, download=False)
        ytr, yte = np.array(tr.targets), np.array(te.targets)
        return (TVWrap(tr, ytr, tf_train), TVWrap(tr, ytr, tf_eval), ytr,
                TVWrap(te, yte, tf_eval), yte, 100)
    if dataset in APER:
        return aper_folders(data_path, tf_train, tf_eval)
    raise ValueError(dataset)
