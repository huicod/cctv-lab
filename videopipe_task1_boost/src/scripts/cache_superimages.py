from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
from tqdm import tqdm

from src.data.manifest import attach_abs_paths, load_manifest
from src.data.sampling import sample_multi_window_indices, sample_uniform_indices
from src.data.superimage import build_super_image
from src.data.video_reader import VideoReader
from src.utils.config import parse_cli_with_config
from src.utils.io import ensure_dir, write_json


def main() -> None:
    cfg = parse_cli_with_config()
    rows = load_manifest(cfg["manifest_path"])
    rows = attach_abs_paths(rows, cfg["data_root"])

    selected_splits = set([str(x).lower() for x in cfg.get("splits", ["train", "val", "test"])])
    rows = [r for r in rows if str(r.get("split", "")).lower() in selected_splits]
    if not rows:
        raise ValueError("No rows selected for cache generation.")

    out_dir = ensure_dir(cfg["output_dir"])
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

    reader = VideoReader(backend=backend)
    generated = 0
    skipped = 0
    failed: List[str] = []

    pbar = tqdm(rows, total=len(rows), desc="Caching super-images")
    for row in pbar:
        video_id = str(row["video_id"])
        split = str(row.get("split", "train")).lower()
        video_path = Path(row["video_path"])
        if not video_path.exists():
            failed.append(video_id)
            continue

        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        n_inst = num_instances.get(split, num_instances["test"])

        targets = [split_dir / f"{video_id}__{i:02d}{ext}" for i in range(n_inst)]
        if (not overwrite) and all(t.exists() for t in targets):
            skipped += 1
            continue

        try:
            n_frames = row.get("num_frames")
            if not n_frames or int(n_frames) <= 0:
                n_frames = reader.probe(str(video_path)).num_frames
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
                frames = reader.read_frames(str(video_path), idxs.tolist())
                sup = build_super_image(
                    frames=frames,
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                    tile_size=tile_size,
                    output_size=input_size,
                )
                bgr = cv2.cvtColor(sup, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(targets[i]), bgr)
            generated += 1
        except Exception:
            failed.append(video_id)

    write_json(
        {
            "generated_videos": generated,
            "skipped_videos": skipped,
            "failed_videos": failed,
            "num_failed": len(failed),
        },
        out_dir / "cache_summary.json",
    )
    print("Super-image cache finished.")
    print(f"- generated: {generated}")
    print(f"- skipped: {skipped}")
    print(f"- failed: {len(failed)}")


if __name__ == "__main__":
    main()

