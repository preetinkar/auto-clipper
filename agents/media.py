"""FFmpeg/FFprobe helpers: probing, fingerprinting, encoder selection."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path


def run(cmd: list[str], cwd: str | Path | None = None, timeout: int = 1800) -> str:
    """Run a command; raise with the tail of stderr so failures are readable."""
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr.strip()[-800:]}")
    return p.stdout


def probe(path: str | Path) -> dict:
    """duration, width, height (rotation applied), has_audio. Raises on broken files."""
    out = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=60)
    data = json.loads(out)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise RuntimeError(f"No video stream: {path}")
    w, h = int(video["width"]), int(video["height"])
    rotation = 0
    for side in video.get("side_data_list") or []:
        rotation = int(side.get("rotation") or rotation)
    if abs(rotation) % 180 == 90:  # phone footage: ffmpeg auto-rotates on decode
        w, h = h, w
    return {
        "duration": float(data.get("format", {}).get("duration") or video.get("duration") or 0),
        "width": w,
        "height": h,
        "has_audio": any(s.get("codec_type") == "audio" for s in data["streams"]),
    }


def _mp4_truncated(path: Path) -> bool:
    """MP4/MOV boxes declare their size; a cut-off file is shorter than its mdat/moov claims."""
    total, offset, seen = path.stat().st_size, 0, set()
    with path.open("rb") as f:
        while offset + 8 <= total:
            f.seek(offset)
            head = f.read(16)
            size, kind = int.from_bytes(head[:4], "big"), head[4:8]
            if size == 1:
                size = int.from_bytes(head[8:16], "big")
            elif size == 0:
                size = total - offset
            seen.add(kind)
            if kind in (b"mdat", b"moov") and offset + size > total:
                return True
            if size < 8:
                break
            offset += size
    return not {b"mdat", b"moov"} <= seen


def is_complete(path: str | Path) -> bool:
    """False for cut-off or broken video files."""
    path = Path(path)
    if path.suffix.lower() in (".mp4", ".mov", ".m4v") and _mp4_truncated(path):
        return False
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-sseof", "-3", "-i", str(path), "-map", "0:v:0",
                            "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300)
    except subprocess.TimeoutExpired:
        return False
    return p.returncode == 0 and "partial file" not in p.stderr


def fingerprint(path: str | Path) -> str:
    """Cheap content hash (size + first/last MB) used as a cache key."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(1 << 20))
        if size > (2 << 20):
            f.seek(-(1 << 20), os.SEEK_END)
            h.update(f.read())
    return h.hexdigest()[:16]


def digest(*parts) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def render_workers() -> int:
    env = os.getenv("RENDER_WORKERS")
    if env:
        return max(1, int(env))
    return 2 if (os.cpu_count() or 4) >= 8 else 1


def x264_args() -> list[str]:
    threads = max(2, (os.cpu_count() or 4) // render_workers())
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", str(threads)]


_HW_ARGS = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
    "h264_qsv": ["-c:v", "h264_qsv", "-global_quality", "23"],
    "h264_amf": ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22"],
}


@lru_cache(maxsize=1)
def encoder_args() -> tuple[str, ...]:
    """Use a hardware encoder only if a real test encode succeeds (listing it is not enough)."""
    forced = (os.getenv("VIDEO_ENCODER") or "").strip()
    if forced == "libx264":
        return tuple(x264_args())
    for name, args in _HW_ARGS.items():
        if forced and name != forced:
            continue
        try:
            run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=1080x1920:r=30:d=0.5",
                 *args, "-pix_fmt", "yuv420p", "-f", "null", "-"], timeout=30)
            print(f"[Media] Hardware encoder: {name}", flush=True)
            return tuple(args)
        except Exception:
            continue
    print("[Media] No working hardware encoder, using libx264.", flush=True)
    return tuple(x264_args())
