"""Run manifest: the single source of truth for what was rendered, checked, posted, submitted."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

LOCK = threading.RLock()


def atomic_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default):
    if not path.exists():
        return default
    # A corrupt ledger must stop the run: silently resetting it would re-upload everything.
    return json.loads(path.read_text(encoding="utf-8"))


class Manifest:
    def __init__(self, out_dir: Path):
        self.path = out_dir / "manifest.json"
        self.data = read_json(self.path, None)
        if self.data is None:
            legacy = read_json(out_dir / "published_clips.json", [])
            self.data = {"clips": {}, "legacy_published": legacy}

    def save(self) -> None:
        with LOCK:
            atomic_write(self.path, self.data)

    def update(self, clip_id: str, **fields) -> None:
        """Thread-safe change + save (renders run in parallel)."""
        with LOCK:
            self.data["clips"][clip_id].update(fields)
            self.save()

    @property
    def clips(self) -> dict:
        return self.data["clips"]

    def is_posted(self, clip: dict) -> bool:
        return any(p["status"] in ("uploading", "unknown", "published") for p in clip.get("publish", {}).values())

    def overlaps_posted(self, source_fp: str, segments: list[dict], clip_id: str) -> bool:
        """Block near-duplicate uploads when a re-plan shifts timestamps slightly."""
        def span(a, b):
            return sum(max(0.0, min(x["end"], y["end"]) - max(x["start"], y["start"])) for x in a for y in b)
        total = sum(s["end"] - s["start"] for s in segments) or 1
        return any(cid != clip_id and c["source_fp"] == source_fp and self.is_posted(c)
                   and span(segments, c["segments"]) / total > 0.5
                   for cid, c in self.clips.items())

    def published_records(self) -> list[dict]:
        out = []  # legacy (old pipeline) URLs are never re-submitted automatically
        for c in self.clips.values():
            urls = {k: p["url"] for k, p in c.get("publish", {}).items() if p["status"] == "published" and p.get("url")}
            if urls:
                out.append({"file": c["file"], "title": c.get("title", ""), "urls": urls})
        return out


class UploadLog:
    """Rolling 24h upload counter shared by all campaigns."""

    def __init__(self, path: Path):
        self.path = path

    def allowed(self, platform: str) -> bool:
        limit = int(os.getenv(f"MAX_{platform.upper()}_PER_24H", "6"))
        recent = [e for e in read_json(self.path, []) if e["platform"] == platform and e["at"] > time.time() - 86400]
        return len(recent) < limit

    def add(self, platform: str) -> None:
        with LOCK:
            entries = [e for e in read_json(self.path, []) if e["at"] > time.time() - 86400]
            atomic_write(self.path, entries + [{"platform": platform, "at": time.time()}])
