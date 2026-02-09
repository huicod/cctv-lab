from __future__ import annotations

from typing import Any, Dict

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_superimage_train_transform(cfg: Dict[str, Any]) -> A.Compose:
    size = int(cfg.get("input_size", 512))
    return A.Compose(
        [
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=12, p=0.4, border_mode=0),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                ],
                p=0.25,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                    A.RandomGamma(gamma_limit=(80, 130), p=1.0),
                ],
                p=0.35,
            ),
            A.CoarseDropout(
                max_holes=8,
                max_height=size // 8,
                max_width=size // 8,
                min_holes=1,
                min_height=size // 32,
                min_width=size // 32,
                p=0.25,
            ),
            A.ImageCompression(quality_lower=50, quality_upper=100, p=0.25),
            A.Normalize(mean=cfg.get("mean", [0.485, 0.456, 0.406]), std=cfg.get("std", [0.229, 0.224, 0.225])),
            ToTensorV2(),
        ]
    )


def build_superimage_eval_transform(cfg: Dict[str, Any]) -> A.Compose:
    size = int(cfg.get("input_size", 512))
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=cfg.get("mean", [0.485, 0.456, 0.406]), std=cfg.get("std", [0.229, 0.224, 0.225])),
            ToTensorV2(),
        ]
    )


def build_image_train_transform(cfg: Dict[str, Any]) -> A.Compose:
    size = int(cfg.get("input_size", 384))
    return A.Compose(
        [
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.04, scale_limit=0.12, rotate_limit=12, p=0.5, border_mode=0),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                ],
                p=0.2,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                    A.RandomGamma(gamma_limit=(80, 130), p=1.0),
                ],
                p=0.25,
            ),
            A.CoarseDropout(
                max_holes=8,
                max_height=size // 10,
                max_width=size // 10,
                min_holes=1,
                min_height=size // 32,
                min_width=size // 32,
                p=0.2,
            ),
            A.ImageCompression(quality_lower=55, quality_upper=100, p=0.2),
            A.Normalize(mean=cfg.get("mean", [0.485, 0.456, 0.406]), std=cfg.get("std", [0.229, 0.224, 0.225])),
            ToTensorV2(),
        ]
    )


def build_image_eval_transform(cfg: Dict[str, Any]) -> A.Compose:
    size = int(cfg.get("input_size", 384))
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=cfg.get("mean", [0.485, 0.456, 0.406]), std=cfg.get("std", [0.229, 0.224, 0.225])),
            ToTensorV2(),
        ]
    )
