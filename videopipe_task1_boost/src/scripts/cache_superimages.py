from __future__ import annotations

import logging
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
from tqdm import tqdm

from src.data.manifest import attach_abs_paths, load_manifest
from src.data.sampling import sample_multi_window_indices, sample_uniform_indices
from src.data.superimage import build_super_image
from src.data.video_reader import VideoReader
from src.utils.config import parse_cli_with_config
from src.utils.io import ensure_dir, write_json

log = logging.getLogger(__name__)


def _process_one_video(
    video_id: str,
    video_path: str,
    split: str,
    out_dir: str,
    n_inst: int,
    ext: str,
    overwrite: bool,
    frames_per_super: int,
    grid_rows: int,
    grid_cols: int,
    tile_size: int,
    input_size: int,
    window_size: int | None,
    num_frames_hint: int | None,
    backend: str,
) -> Tuple[str, str]:
    """Process a single video. Returns (video_id, status) where status is
    'generated', 'skipped', or an error message string."""
    split_dir = Path(out_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    targets = [split_dir / f"{video_id}__{i:02d}{ext}" for i in range(n_inst)]

    if (not overwrite) and all(t.exists() for t in targets):
        return video_id, "skipped"

    vpath = Path(video_path)
    if not vpath.exists():
        return video_id, f"error:file_not_found:{video_path}"

    try:
        reader = VideoReader(backend=backend)
        n_frames = num_frames_hint
        if not n_frames or n_frames <= 0:
            n_frames = reader.probe(video_path).num_frames
        n_frames = int(n_frames)

        if n_inst <= 1:
            indices_list = [sample_uniform_indices(n_frames, frames_per_super)]
        else:
            indices_list = sample_multi_window_indices(
                num_frames=n_frames,
                k=frames_per_super,
                num_instances=n_inst,
                window_size=window_size,
            )

        for i, idxs in enumerate(indices_list):
            frames = reader.read_frames(video_path, idxs.tolist())
            sup = build_super_image(
                frames=frames,
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                tile_size=tile_size,
                output_size=input_size,
            )
            bgr = cv2.cvtColor(sup, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(targets[i]), bgr)
        return video_id, "generated"
    except Exception as exc:
        tb = traceback.format_exc()
        return video_id, f"error:{type(exc).__name__}:{exc}\n{tb}"


def main() -> None:
    cfg = parse_cli_with_config()
    rows = load_manifest(cfg["manifest_path"])
    rows = attach_abs_paths(rows, cfg["data_root"])

    selected_splits = set([str(x).lower() for x in cfg.get("splits", ["train", "val", "test"])])
    rows = [r for r in rows if str(r.get("split", "")).lower() in selected_splits]
    if not rows:
        raise ValueError("No rows selected for cache generation.")

    out_dir = str(ensure_dir(cfg["output_dir"]))
    overwrite = bool(cfg.get("overwrite", False))

    sample_cfg = cfg.get("sampling", {})
    frames_per_super = int(sample_cfg.get("frames_per_super", 25))
    grid_rows = int(sample_cfg.get("grid_rows", 5))
    grid_cols = int(sample_cfg.get("grid_cols", 5))
    tile_size = int(sample_cfg.get("tile_size", 192))
    input_size = int(sample_cfg.get("input_size", 512))
    window_size = sample_cfg.get("window_size")
    num_instances = {
        "train": int(sample_cfg.get("num_instances_train", 5)),
        "val": int(sample_cfg.get("num_instances_eval", 5)),
        "test": int(sample_cfg.get("num_instances_eval", 5)),
    }

    backend = cfg.get("decode_backend", "decord")
    ext = cfg.get("cache_ext", ".jpg")
    if not ext.startswith("."):
        ext = "." + ext

    max_workers = int(cfg.get("num_workers", 4))
    generated = 0
    skipped = 0
    failed: List[Dict[str, str]] = []

    if max_workers <= 1:
        # Single-process mode (original behavior with improved logging).
        pbar = tqdm(rows, total=len(rows), desc="Caching super-images")
        for row in pbar:
            video_id = str(row["video_id"])
            split = str(row.get("split", "train")).lower()
            n_inst = num_instances.get(split, num_instances["test"])
            n_frames_hint = row.get("num_frames")
            if n_frames_hint:
                n_frames_hint = int(n_frames_hint)

            vid, status = _process_one_video(
                video_id=video_id,
                video_path=row["video_path"],
                split=split,
                out_dir=out_dir,
                n_inst=n_inst,
                ext=ext,
                overwrite=overwrite,
                frames_per_super=frames_per_super,
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                tile_size=tile_size,
                input_size=input_size,
                window_size=window_size,
                num_frames_hint=n_frames_hint,
                backend=backend,
            )
            if status == "generated":
                generated += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed.append({"video_id": vid, "error": status})
                log.warning("Failed to cache video %s: %s", vid, status.split("\n")[0])
            pbar.set_postfix({"ok": generated, "skip": skipped, "fail": len(failed)})
    else:
        # Multi-process mode for faster caching.
        futures = {}
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for row in rows:
                video_id = str(row["video_id"])
                split = str(row.get("split", "train")).lower()
                n_inst = num_instances.get(split, num_instances["test"])
                n_frames_hint = row.get("num_frames")
                if n_frames_hint:
                    n_frames_hint = int(n_frames_hint)

                fut = executor.submit(
                    _process_one_video,
                    video_id=video_id,
                    video_path=row["video_path"],
                    split=split,
                    out_dir=out_dir,
                    n_inst=n_inst,
                    ext=ext,
                    overwrite=overwrite,
                    frames_per_super=frames_per_super,
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                    tile_size=tile_size,
                    input_size=input_size,
                    window_size=window_size,
                    num_frames_hint=n_frames_hint,
                    backend=backend,
                )
                futures[fut] = video_id

            pbar = tqdm(as_completed(futures), total=len(futures), desc="Caching super-images")
            for fut in pbar:
                vid, status = fut.result()
                if status == "generated":
                    generated += 1
                elif status == "skipped":
                    skipped += 1
                else:
                    failed.append({"video_id": vid, "error": status})
                    log.warning("Failed to cache video %s: %s", vid, status.split("\n")[0])
                pbar.set_postfix({"ok": generated, "skip": skipped, "fail": len(failed)})

    write_json(
        {
            "generated_videos": generated,
            "skipped_videos": skipped,
            "failed_videos": [f["video_id"] for f in failed],
            "failed_details": failed,
            "num_failed": len(failed),
        },
        Path(out_dir) / "cache_summary.json",
    )
    print("Super-image cache finished.")
    print(f"- generated: {generated}")
    print(f"- skipped: {skipped}")
    print(f"- failed: {len(failed)}")
    if failed:
        print("Failed video details saved to cache_summary.json")
        for f in failed[:5]:
            print(f"  {f['video_id']}: {f['error'].split(chr(10))[0]}")
        if len(failed) > 5:
            print(f"  ... and {len(failed) - 5} more")


if __name__ == "__main__":
    main()
