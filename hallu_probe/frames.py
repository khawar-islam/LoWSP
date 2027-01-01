"""Frame sampling identical to scripts/eval_halluc.py (32 uniform via decord, with subprocess timeout + PyAV fallback)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FRAME_CACHE = ROOT / "outputs" / "halluc" / "frame_cache"
N_FRAMES_DEFAULT = 32


def sample_frame_indices(n_total: int, n_want: int) -> list[int]:
    if n_total <= 0:
        return []
    k = min(n_want, n_total)
    if k == 1:
        return [0]
    return np.linspace(0, n_total - 1, k, dtype=int).tolist()


def _extract_frames_decord(video_path: str | Path, n_frames: int) -> tuple[list[Image.Image], int]:
    from decord import VideoReader, cpu

    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    n_total = len(vr)
    idxs = sample_frame_indices(n_total, n_frames)
    batch = vr.get_batch(idxs).asnumpy()
    frames = [Image.fromarray(batch[i]).convert("RGB") for i in range(len(idxs))]
    return frames, len(frames)


def _extract_frames_pyav(video_path: str | Path, n_frames: int) -> tuple[list[Image.Image], int]:
    import av

    with av.open(str(video_path)) as container:
        decoded = [f.to_image().convert("RGB") for f in container.decode(video=0)]
    if not decoded:
        raise RuntimeError(f"PyAV decoded 0 frames from {video_path}")
    idxs = sample_frame_indices(len(decoded), n_frames)
    frames = [decoded[i] for i in idxs]
    return frames, len(frames)


def extract_frames(video_path: str | Path, n_frames: int) -> tuple[list[Image.Image], int]:
    try:
        return _extract_frames_decord(video_path, n_frames)
    except Exception:
        return _extract_frames_pyav(video_path, n_frames)


def _save_frames(frames: list[Image.Image], out_dir: Path) -> tuple[list[str], int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, im in enumerate(frames):
        p = out_dir / f"frame_{i:03d}.jpg"
        im.save(p, quality=95)
        paths.append(str(p))
    n_used = len(paths)
    (out_dir / "_ok").write_text(str(n_used))
    return paths, n_used


def cache_frame_paths(video_path: str | Path, n_frames: int = N_FRAMES_DEFAULT, decord_timeout_s: int = 20) -> tuple[list[str], int]:
    video_path = Path(video_path)
    key = f"{video_path.stem}__{n_frames}f"
    parent = video_path.parent.name
    out_dir = FRAME_CACHE / parent / key
    marker = out_dir / "_ok"
    if marker.exists():
        paths = sorted(out_dir.glob("frame_*.jpg"))
        if paths:
            return [str(p) for p in paths], len(paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Run decord in an isolated subprocess so broken H.264/MP4 indices cannot hang C++ forever
    child = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from pathlib import Path; "
        "from hallu_probe.frames import _extract_frames_decord, _save_frames; "
        "frames, _ = _extract_frames_decord(sys.argv[1], int(sys.argv[2])); "
        "_save_frames(frames, Path(sys.argv[3]))"
    )
    ok_decord = False
    try:
        res = subprocess.run(
            [sys.executable, "-c", child, str(video_path), str(int(n_frames)), str(out_dir)],
            timeout=decord_timeout_s,
            capture_output=True,
        )
        ok_decord = res.returncode == 0 and marker.exists()
    except subprocess.TimeoutExpired:
        ok_decord = False
    if ok_decord:
        paths = sorted(out_dir.glob("frame_*.jpg"))
        if paths:
            return [str(p) for p in paths], len(paths)
    frames, _ = _extract_frames_pyav(video_path, n_frames)
    return _save_frames(frames, out_dir)


def build_message(frame_paths: list[str], prompt: str) -> list[dict]:
    msg = [{"type": "image", "value": p} for p in frame_paths]
    msg.append({"type": "text", "value": prompt})
    return msg
