from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

try:
    import decord
    from decord import VideoReader as DecordReader

    decord.bridge.set_bridge("native")
    HAS_DECORD = True
except Exception:
    HAS_DECORD = False


@dataclass
class VideoMeta:
    num_frames: int
    fps: float
    duration: float


class VideoReader:
    def __init__(self, backend: str = "decord") -> None:
        self.backend = backend.lower()
        if self.backend == "decord" and not HAS_DECORD:
            self.backend = "cv2"

    def probe(self, video_path: str) -> VideoMeta:
        p = str(Path(video_path))
        if self.backend == "decord":
            vr = DecordReader(p)
            n = len(vr)
            fps = float(vr.get_avg_fps())
            dur = float(n / max(fps, 1e-6))
            return VideoMeta(num_frames=n, fps=fps, duration=dur)
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        fps = fps if fps > 1e-6 else 25.0
        dur = float(n / fps) if n > 0 else 0.0
        return VideoMeta(num_frames=max(1, n), fps=fps, duration=dur)

    def read_frames(self, video_path: str, indices: Sequence[int]) -> np.ndarray:
        idx = np.array(indices, dtype=np.int64)
        if idx.size == 0:
            raise ValueError("indices is empty")
        if self.backend == "decord":
            return self._read_with_decord(video_path, idx)
        return self._read_with_cv2(video_path, idx)

    def _read_with_decord(self, video_path: str, indices: np.ndarray) -> np.ndarray:
        vr = DecordReader(str(Path(video_path)))
        max_idx = len(vr) - 1
        clipped = np.clip(indices, 0, max_idx)
        arr = vr.get_batch(clipped.tolist()).asnumpy()
        return arr

    def _read_with_cv2(self, video_path: str, indices: np.ndarray) -> np.ndarray:
        cap = cv2.VideoCapture(str(Path(video_path)))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        frames: List[np.ndarray] = []
        max_read = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        for i in indices:
            ii = int(np.clip(i, 0, max_read if max_read >= 0 else 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, ii)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Cannot decode frame from video: {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        return np.stack(frames, axis=0)

