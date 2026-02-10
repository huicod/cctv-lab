from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.data.collate import collate_clip, collate_superimage
from src.data.dataset_clip import VideoClipDataset
from src.data.dataset_image import ImageMultiLabelDataset
from src.data.dataset_superimage import SuperImageDataset
from src.data.manifest import attach_abs_paths, load_class_map, load_manifest, split_manifest
from src.data.transforms import (
    build_image_eval_transform,
    build_image_train_transform,
    build_superimage_eval_transform,
    build_superimage_train_transform,
)
from src.engine.ema import ModelEMA
from src.engine.metrics import multilabel_map
from src.engine.scheduler import build_scheduler
from src.losses.factory import build_loss
from src.models.superimage_model import SuperImageMILClassifier
from src.models.videoswin_model import VideoSwinClassifier
from src.models.image_model import ImageClassifier
from src.utils.checkpoint import save_checkpoint
from src.utils.io import ensure_dir
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def run_training(cfg: Dict[str, Any]) -> Dict[str, Any]:
    exp_cfg = cfg.get("experiment", {})
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})

    output_dir = ensure_dir(exp_cfg.get("output_dir", "outputs/default_exp"))
    logger = setup_logger(str(output_dir / "train.log"))
    logger.info("Starting training.")

    set_seed(int(exp_cfg.get("seed", 3407)), deterministic=bool(exp_cfg.get("deterministic", False)))
    with (output_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    manifest_rows = load_manifest(data_cfg["manifest_path"])
    class_map = load_class_map(data_cfg["class_map_path"])
    class_names = class_map["class_names"]
    num_classes = int(class_map["num_classes"])
    manifest_rows = attach_abs_paths(manifest_rows, data_cfg["data_root"])

    train_split = str(data_cfg.get("train_split", "train"))
    val_split = str(data_cfg.get("val_split", "val"))
    train_rows = split_manifest(manifest_rows, train_split)
    val_rows = split_manifest(manifest_rows, val_split)
    if len(train_rows) == 0:
        raise ValueError(f"No rows found for train_split='{train_split}'")
    if len(val_rows) == 0:
        raise ValueError(f"No rows found for val_split='{val_split}'")
    logger.info("Train rows: %d, Val rows: %d", len(train_rows), len(val_rows))

    task_name = str(model_cfg.get("name", "superimage_mil")).lower()
    if task_name == "superimage_mil":
        tr = build_superimage_train_transform(data_cfg.get("superimage", {}))
        va = build_superimage_eval_transform(data_cfg.get("superimage", {}))
        train_dataset = SuperImageDataset(
            rows=train_rows,
            num_classes=num_classes,
            split="train",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("superimage", {}),
            transform=tr,
        )
        val_dataset = SuperImageDataset(
            rows=val_rows,
            num_classes=num_classes,
            split="val",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("superimage", {}),
            transform=va,
        )
        collate_fn = collate_superimage
        model = SuperImageMILClassifier(num_classes=num_classes, cfg=model_cfg.get("superimage", {}))
    elif task_name == "image_cls":
        tr = build_image_train_transform(data_cfg.get("image", {}))
        va = build_image_eval_transform(data_cfg.get("image", {}))
        train_dataset = ImageMultiLabelDataset(
            rows=train_rows,
            num_classes=num_classes,
            split="train",
            cfg=data_cfg.get("image", {}),
            transform=tr,
        )
        val_dataset = ImageMultiLabelDataset(
            rows=val_rows,
            num_classes=num_classes,
            split="val",
            cfg=data_cfg.get("image", {}),
            transform=va,
        )
        collate_fn = None
        model = ImageClassifier(num_classes=num_classes, cfg=model_cfg.get("image", {}))
    elif task_name == "videoswin":
        train_dataset = VideoClipDataset(
            rows=train_rows,
            num_classes=num_classes,
            split="train",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("clip", {}),
        )
        val_dataset = VideoClipDataset(
            rows=val_rows,
            num_classes=num_classes,
            split="val",
            data_root=data_cfg["data_root"],
            cfg=data_cfg.get("clip", {}),
        )
        collate_fn = collate_clip
        model = VideoSwinClassifier(num_classes=num_classes, cfg=model_cfg.get("videoswin", {}))
    else:
        raise ValueError(f"Unsupported model.name: {task_name}")

    loader_cfg = data_cfg.get("loader", {})
    nw = int(loader_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(loader_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=nw,
        pin_memory=bool(loader_cfg.get("pin_memory", True)),
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(loader_cfg.get("val_batch_size", loader_cfg.get("batch_size", 4))),
        shuffle=False,
        num_workers=nw,
        pin_memory=bool(loader_cfg.get("pin_memory", True)),
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=nw > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    _load_init_weights_if_needed(model=model, cfg=cfg, logger=logger)
    criterion = build_loss(cfg.get("loss", {})).to(device)

    opt_cfg = cfg.get("optimizer", {})
    opt_name = str(opt_cfg.get("name", "adamw")).lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(opt_cfg.get("lr", 3e-4)),
            betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
            weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
        )
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(opt_cfg.get("lr", 1e-2)),
            momentum=float(opt_cfg.get("momentum", 0.9)),
            weight_decay=float(opt_cfg.get("weight_decay", 5e-4)),
            nesterov=bool(opt_cfg.get("nesterov", True)),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    scheduler = build_scheduler(optimizer, cfg.get("scheduler", {}), steps_per_epoch=max(1, len(train_loader)))
    epochs = int(train_cfg.get("epochs", cfg.get("scheduler", {}).get("epochs", 40)))
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 5.0))
    instance_aux_weight = float(train_cfg.get("instance_aux_weight", 0.0))

    ema_obj = None
    ema_cfg = train_cfg.get("ema", {})
    if bool(ema_cfg.get("enabled", True)):
        ema_obj = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.9998)))

    best_map = -1.0
    history = []
    global_step = 0
    start_epoch = 1

    resume_cfg = cfg.get("resume", {})
    resume_path = resume_cfg.get("path")
    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and "scheduler" in ckpt and ckpt["scheduler"] is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_map = float(ckpt.get("best_metric", best_map))
        logger.info(
            "Resume from %s | start_epoch=%d best_mAP=%.5f missing=%d unexpected=%d",
            resume_path,
            start_epoch,
            best_map,
            len(missing),
            len(unexpected),
        )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_losses = []
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{epochs} [train]")
        for step, batch in pbar:
            with autocast("cuda", enabled=amp_enabled):
                logits, labels, aux_loss = _forward_batch(task_name, model, batch, device, criterion, instance_aux_weight)
                loss = (criterion(logits, labels) + aux_loss) / grad_accum

            scaler.scale(loss).backward()

            do_step = ((step + 1) % grad_accum == 0) or ((step + 1) == len(train_loader))
            if do_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                if ema_obj is not None:
                    ema_obj.update()
                global_step += 1

            train_losses.append(loss.item() * grad_accum)
            pbar.set_postfix({"loss": float(np.mean(train_losses[-20:]))})

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0

        if ema_obj is not None:
            ema_obj.apply_shadow()
        val_loss, val_metrics = evaluate(task_name, model, val_loader, criterion, device, class_names, amp_enabled=amp_enabled)

        # Capture EMA state_dict for checkpointing while shadow is applied.
        ema_state = model.state_dict() if ema_obj is not None else None

        if ema_obj is not None:
            ema_obj.restore()

        map_val = float(val_metrics["mAP"])
        epoch_log = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mAP": map_val,
        }
        history.append(epoch_log)
        logger.info("Epoch %d | train_loss=%.5f val_loss=%.5f val_mAP=%.5f", epoch, train_loss, val_loss, map_val)

        # last.ckpt saves raw (non-EMA) weights so training can resume correctly.
        save_checkpoint(
            path=output_dir / "last.ckpt",
            model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict() if scheduler is not None else None,
            epoch=epoch,
            best_metric=best_map,
            extra={"history": history},
        )

        with (output_dir / "val_metrics_last.json").open("w", encoding="utf-8") as f:
            json.dump(val_metrics, f, ensure_ascii=False, indent=2)
        with (output_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        if map_val > best_map:
            best_map = map_val
            # best.ckpt saves EMA weights (if enabled) since val mAP was measured
            # with EMA weights — this ensures inference matches reported metrics.
            best_state = ema_state if ema_state is not None else model.state_dict()
            save_checkpoint(
                path=output_dir / "best.ckpt",
                model_state=best_state,
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict() if scheduler is not None else None,
                epoch=epoch,
                best_metric=best_map,
                extra={"history": history},
            )
            with (output_dir / "val_metrics_best.json").open("w", encoding="utf-8") as f:
                json.dump(val_metrics, f, ensure_ascii=False, indent=2)
            logger.info("New best mAP: %.5f (epoch %d)", best_map, epoch)

    logger.info("Training complete. Best mAP = %.5f", best_map)
    return {"best_mAP": best_map, "output_dir": str(output_dir)}


@torch.no_grad()
def evaluate(task_name: str, model: torch.nn.Module, loader: DataLoader, criterion, device, class_names, amp_enabled: bool = False):
    model.eval()
    losses = []
    all_probs = []
    all_targets = []
    for batch in tqdm(loader, total=len(loader), desc="Validation"):
        with autocast("cuda", enabled=amp_enabled):
            logits, labels, _ = _forward_batch(task_name, model, batch, device, criterion, instance_aux_weight=0.0)
            loss = criterion(logits, labels)
        probs = torch.sigmoid(logits.float())
        losses.append(loss.item())
        all_probs.append(probs.detach().cpu().numpy())
        all_targets.append(labels.detach().cpu().numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = multilabel_map(y_true=y_true, y_score=y_prob, class_names=class_names)
    return float(np.mean(losses)) if losses else 0.0, metrics


def _forward_batch(
    task_name: str,
    model: torch.nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    criterion,
    instance_aux_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = batch["labels"].to(device, non_blocking=True)
    aux_loss = torch.tensor(0.0, device=device)

    if task_name == "superimage_mil":
        images = batch["images"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        out = model(images=images, mask=mask)
        logits = out["logits"]
        if instance_aux_weight > 0 and "instance_logits" in out:
            inst_logits = out["instance_logits"]  # [B, M, C]
            target_inst = labels.unsqueeze(1).expand_as(inst_logits)
            valid = mask.unsqueeze(-1).expand_as(inst_logits)
            if valid.any():
                inst_loss = criterion(inst_logits[valid], target_inst[valid])
                aux_loss = inst_loss * instance_aux_weight
    elif task_name == "videoswin":
        clip = batch["clip"].to(device, non_blocking=True)
        out = model(clip=clip)
        logits = out["logits"]
    elif task_name == "image_cls":
        image = batch["image"].to(device, non_blocking=True)
        out = model(image=image)
        logits = out["logits"]
    else:
        raise ValueError(f"Unsupported task_name: {task_name}")

    return logits, labels, aux_loss


def _load_init_weights_if_needed(model: torch.nn.Module, cfg: Dict[str, Any], logger) -> None:
    init_cfg = cfg.get("init_weights", {})
    init_path = init_cfg.get("path")
    if not init_path:
        return

    mode = str(init_cfg.get("mode", "partial")).lower()
    ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
    src_state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if not isinstance(src_state, dict):
        raise ValueError(f"Unsupported checkpoint format in {init_path}")

    # Remove common wrappers.
    cleaned = {}
    for k, v in src_state.items():
        kk = k
        if kk.startswith("module."):
            kk = kk[len("module.") :]
        cleaned[kk] = v
    src_state = cleaned

    dst_state = model.state_dict()
    load_state = {}

    if mode == "backbone_only":
        for k, v in src_state.items():
            if not k.startswith("backbone."):
                continue
            if k in dst_state and tuple(dst_state[k].shape) == tuple(v.shape):
                load_state[k] = v
    elif mode in {"partial", "full"}:
        for k, v in src_state.items():
            if k in dst_state and tuple(dst_state[k].shape) == tuple(v.shape):
                load_state[k] = v
    else:
        raise ValueError(f"Unsupported init_weights.mode: {mode}")

    missing, unexpected = model.load_state_dict(load_state, strict=False)
    logger.info(
        "Loaded init weights from %s | mode=%s loaded=%d missing=%d unexpected=%d",
        init_path,
        mode,
        len(load_state),
        len(missing),
        len(unexpected),
    )
