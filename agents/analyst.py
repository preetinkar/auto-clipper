"""Agent 2 - Analyst: Groq Whisper transcript -> validated, compliant clip plan."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from google.genai import types
from groq import Groq
from pydantic import BaseModel, Field

from agents import media
from agents.compliance import ComplianceSpec, contains_term, missing_spoken
from agents.llm_router import generate
from agents.state import atomic_write, read_json

CHUNK_SEC = 1200
WINDOW_CHARS = 40_000


class Segment(BaseModel):
    start: float
    end: float


class PlannedClip(BaseModel):
    title: str
    hook: str = ""
    reason: str = ""
    segments: list[Segment] = Field(description="1-3 spans in PLAYBACK order (a hook may come from anywhere)")


class ClipPlan(BaseModel):
    clips: list[PlannedClip]


def _get(item, key):
    return item[key] if isinstance(item, dict) else getattr(item, key)


def _groq_transcribe(path: Path, offset: float, hint: str) -> tuple[list, list]:
    kwargs = {"file": (path.name, path.read_bytes()), "model": "whisper-large-v3-turbo",
              "response_format": "verbose_json", "timestamp_granularities": ["word", "segment"]}
    if hint:
        kwargs["prompt"] = hint  # biases spelling of brand names
    res = Groq(max_retries=5, timeout=180).audio.transcriptions.create(**kwargs)
    words = [{"word": _get(w, "word").strip(), "start": float(_get(w, "start")) + offset,
              "end": float(_get(w, "end")) + offset} for w in (res.words or [])]
    segments = [{"text": _get(s, "text").strip(), "start": float(_get(s, "start")) + offset,
                 "end": float(_get(s, "end")) + offset} for s in (res.segments or [])]
    return words, segments


def transcribe(video: str | Path, info: dict, cache_dir: Path, spec: ComplianceSpec) -> tuple[list, list]:
    hint = ", ".join(t.term for t in spec.spoken_terms)
    cache = cache_dir / f"transcript_{media.digest(media.fingerprint(video), hint)}.json"
    if cache.exists():
        data = read_json(cache, {})
        return data["words"], data["segments"]
    words, segments = [], []
    if info["has_audio"]:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for old in cache_dir.glob("chunk_*.mp3"):
            old.unlink()
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                   "-b:a", "48k", "-f", "segment", "-segment_time", str(CHUNK_SEC),
                   str(cache_dir / "chunk_%03d.mp3")])
        chunks = sorted(cache_dir.glob("chunk_*.mp3"))
        offsets, total = [], 0.0
        for chunk in chunks:
            offsets.append(total)
            total += float(media.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                      "-of", "csv=p=0", str(chunk)]).strip())
        with ThreadPoolExecutor(max_workers=3) as pool:
            for w, s in pool.map(lambda c: _groq_transcribe(c[0], c[1], hint), zip(chunks, offsets)):
                words += w
                segments += s
        for chunk in chunks:
            chunk.unlink()
    atomic_write(cache, {"words": words, "segments": segments})
    return words, segments


def words_in(words: list[dict], segments: list[dict]) -> list[dict]:
    return [w for s in segments for w in words if s["start"] <= (w["start"] + w["end"]) / 2 < s["end"]]


def _snap(seg: dict, words: list[dict], duration: float) -> dict:
    """Never cut mid-word."""
    inside = [i for i, w in enumerate(words) if w["end"] > seg["start"] and w["start"] < seg["end"]]
    if not inside:
        return {"start": max(0.0, seg["start"]), "end": min(duration, seg["end"])}
    i, j = inside[0], inside[-1]
    before = words[i - 1]["end"] if i else 0.0
    after = words[j + 1]["start"] if j + 1 < len(words) else duration
    return {"start": max(before, words[i]["start"] - 0.1, 0.0),
            "end": min(after, words[j]["end"] + 0.25, duration)}


def _length(segments: list[dict]) -> float:
    return sum(s["end"] - s["start"] for s in segments)


def _add_anchor(segs: list[dict], words: list, sentences: list, spec, lo: float, hi: float, duration: float):
    """If a required word is missing, stitch in the sentence that says it (no LLM needed)."""
    for term in spec.spoken_terms:
        if contains_term(words_in(words, segs), term):
            continue
        for k, sentence in enumerate(sentences):
            end = sentence["end"]
            # A very short sentence gets the next one too, but never a long run-on.
            if (end - sentence["start"] < 4 and k + 1 < len(sentences)
                    and sentences[k + 1]["end"] - sentence["start"] <= 14):
                end = sentences[k + 1]["end"]
            anchor = _snap({"start": sentence["start"], "end": end}, words, duration)
            clear = all(anchor["end"] <= s["start"] or anchor["start"] >= s["end"] for s in segs)
            if clear and contains_term(words_in(words, [anchor]), term) and _length([anchor, *segs]) <= hi:
                segs = [anchor, *segs]
                break
        else:
            return None
    return segs


def validate(clips: list[PlannedClip], words: list, sentences: list, spec: ComplianceSpec,
             duration: float) -> tuple[list[dict], list[str]]:
    lo = spec.min_duration_sec or min(15.0, duration * 0.8)
    hi = min(spec.max_duration_sec or max(59.0, lo + 30), 179.0)  # Shorts allow up to 3 minutes
    good, why = [], []
    for clip in clips:
        segs = [_snap(s.model_dump(), words, duration) for s in clip.segments
                if 0 <= s.start < s.end and s.start < duration]
        if not segs:
            why.append(f"{clip.title}: invalid timestamps")
            continue
        ordered = sorted(segs, key=lambda s: s["start"])
        if any(a["end"] > b["start"] for a, b in zip(ordered, ordered[1:])):
            why.append(f"{clip.title}: overlapping segments")
            continue
        segs = _add_anchor(segs, words, sentences, spec, lo, hi, duration)
        if segs is None:
            why.append(f"{clip.title}: missing required words {missing_spoken(spec, [])}")
            continue
        total = _length(segs)
        if not lo - 0.5 <= total <= hi + 0.5:
            why.append(f"{clip.title}: length {total:.0f}s outside {lo:.0f}-{hi:.0f}s")
            continue
        if any(sum(max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
                   for a in segs for b in g["segments"]) > total * 0.5 for g in good):
            why.append(f"{clip.title}: duplicate of another clip")
            continue
        good.append({"title": clip.title, "hook": clip.hook, "reason": clip.reason, "segments": segs})
    return good, why


def _max_clips(duration: float) -> int:
    return 1 if duration <= 55 else 2 if duration <= 115 else 4 if duration <= 240 else 6


def _windows(sentences: list[dict]) -> list[str]:
    """Long podcasts are planned in overlapping windows instead of being silently truncated."""
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in sentences]
    out, buf, size, fresh = [], [], 0, 0
    for line in lines:
        buf.append(line)
        size += len(line) + 1
        fresh += 1
        if size >= WINDOW_CHARS:
            out.append("\n".join(buf))
            buf = buf[-15:]
            size = sum(len(x) + 1 for x in buf)
            fresh = 0
    if fresh:
        out.append("\n".join(buf))
    return out


def _keyframes(video, duration: float) -> list:
    cap = cv2.VideoCapture(str(video))
    parts: list = []
    count = min(60, max(12, int(duration // 5)))
    for i in range(count):
        ts = (i + 0.5) * duration / count
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, frame = cap.read()
        if ok:
            frame = cv2.resize(frame, (480, max(2, int(frame.shape[0] * 480 / frame.shape[1]))))
            parts += [f"[Timestamp {ts:.1f}s]",
                      types.Part.from_bytes(data=cv2.imencode(".jpg", frame)[1].tobytes(), mime_type="image/jpeg")]
    cap.release()
    return parts


def plan_clips(video, info: dict, words: list, sentences: list, brief: dict, spec: ComplianceSpec,
               directives: dict, cache_dir: Path) -> list[dict]:
    """Cached, so a rerun reproduces the same clips (and never re-uploads near-copies)."""
    duration = info["duration"]
    key = media.digest(media.fingerprint(video), spec.model_dump(), brief.get("content_rules"),
                       brief.get("forbidden_rules"), words[:5], len(words))
    cache = cache_dir / f"plan_{key}.json"
    if cache.exists():
        return read_json(cache, [])

    limit = _max_clips(duration)
    speech = len(words) >= (12 if duration >= 45 else 5)
    if spec.spoken_terms and (not speech or any(not contains_term(words, t) for t in spec.spoken_terms)):
        print(f"[Analyst] Source never says {[t.term for t in spec.spoken_terms]}; no compliant clips.", flush=True)
        atomic_write(cache, [])
        return []

    base = f"""You are a senior short-form video editor working on a paid clipping campaign.
Source duration: {duration:.1f}s.
Content rules (mandatory): {brief.get('content_rules') or []}
Forbidden: {brief.get('forbidden_rules') or []}
Every clip must SAY these: {[t.term for t in spec.spoken_terms] or 'nothing specific'}
Keep on screen: {directives.get('must_keep_elements') or []}

Pick 0 to {limit} clips. Quality over quantity: returning fewer (or none) is correct.
Each clip is {spec.min_duration_sec or 15}-{spec.max_duration_sec or 59}s in total, starts with a hook, ends on a
completed thought. Use one span when possible. If the required mention happens elsewhere, put that short
sentence first as a separate span, then the main span. Spans in one clip must not overlap."""

    clips: list[dict] = []
    if speech:
        for window in _windows(sentences):
            prompt = f"{base}\n\nTranscript:\n{window}"
            plan, engine = generate(prompt, ClipPlan, temperature=0.3)
            found, why = validate(plan.clips, words, sentences, spec, duration)
            if not found and why:
                plan, engine = generate(f"{prompt}\n\nYour previous answer was rejected: {why}. Fix it.",
                                        ClipPlan, temperature=0.3)
                found, why = validate(plan.clips, words, sentences, spec, duration)
            for reason in why:
                print(f"[Analyst] Rejected {reason}", flush=True)
            clips += found
    else:
        plan, engine = generate([base + "\nThere is no speech: judge the frames.", *_keyframes(video, duration)],
                                ClipPlan, temperature=0.3, groq_fallback=False)
        clips, _ = validate(plan.clips, words, sentences, spec, duration)

    # Re-check across windows, then cap.
    clips, _ = validate([PlannedClip(**c) for c in clips], words, sentences, spec, duration)
    clips = clips[:limit]
    print(f"[Analyst] {len(clips)} compliant clip(s) planned.", flush=True)
    atomic_write(cache, clips)
    return clips
