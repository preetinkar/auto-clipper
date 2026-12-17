"""Single-pass renderer: trim + stitch + per-shot layout + captions in ONE ffmpeg encode."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from agents import media
from agents.framing import FaceDetector, analyze_shots, layout_for_shot

FPS = 30
RENDER_VERSION = 2  # bump to invalidate every cached render


def _ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def build_ass(words: list[dict], path: Path) -> bool:
    """words: {word,start,end,center,group} on the output timeline. 3-word chunks, active word yellow."""
    chunks: list[list[dict]] = []
    for w in words:
        last = chunks[-1][-1] if chunks else None
        if (last is None or len(chunks[-1]) == 3 or w["group"] != last["group"]
                or w["start"] - last["end"] > 0.6 or last["word"].rstrip().endswith((".", "?", "!"))):
            chunks.append([])
        chunks[-1].append(w)

    style = "Arial,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2"
    lines = ["[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n"
             "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
             "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
             "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
             f"Style: Bottom,{style},2,60,60,340,1\nStyle: Center,{style},5,60,60,0,1\n\n"
             "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"]
    flat = [w for c in chunks for w in c]
    index = 0
    for chunk in chunks:
        for i, word in enumerate(chunk):
            following = flat[index + 1]["start"] if index + 1 < len(flat) else word["end"] + 1
            end = following if i + 1 < len(chunk) else min(word["end"] + 0.15, following)
            index += 1
            if end - word["start"] < 0.02:
                continue
            text = " ".join(
                ("{\\c&H0000FFFF&}%s{\\c&H00FFFFFF&}" if j == i else "%s")
                % w["word"].strip().upper().replace("\\", "").replace("{", "(").replace("}", ")")
                for j, w in enumerate(chunk))
            lines.append(f"Dialogue: 0,{_ass_time(word['start'])},{_ass_time(end)},"
                         f"{'Center' if word['center'] else 'Bottom'},,0,0,0,,{text}\n")
    if len(lines) == 1:
        return False
    path.write_text("".join(lines), encoding="utf-8")
    return True


def _fill(src: str, out: str, w: int, h: int, crop: str = "") -> str:
    """Show the whole crop inside w x h; blurred copy of itself fills any gap (nothing gets cut)."""
    head = f"[{src}]{crop + ',' if crop else ''}split=2[{out}a][{out}b]"
    return (f"{head};[{out}a]scale={w // 4}:{h // 4}:force_original_aspect_ratio=increase,"
            f"crop={w // 4}:{h // 4},boxblur=5:2,scale={w}:{h}[{out}bg];"
            f"[{out}b]scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2[{out}fg];"
            f"[{out}bg][{out}fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]")


def _layout_filter(layout: dict, src: str, out: str) -> str:
    def crop(rect):
        return "crop=%d:%d:%d:%d" % rect

    if layout["kind"] == "single":
        return f"[{src}]{crop(layout['rect'])},scale=1080:1920:flags=lanczos,setsar=1[{out}]"
    if layout["kind"] == "split":
        parts = [f"[{src}]split=2[{out}s0][{out}s1]"]
        for i, rect in enumerate(layout["rects"]):
            parts.append(_fill(f"{out}s{i}", f"{out}p{i}", 1080, 960, crop(rect)))
        parts.append(f"[{out}p0][{out}p1]vstack=inputs=2[{out}]")
        return ";".join(parts)
    return _fill(src, out, 1080, 1920)


def render_clip(source: str | Path, segments: list[dict], words: list[dict], directives: dict,
                out_path: Path, work_dir: Path) -> dict:
    """Render stitched segments. Returns facts about the render that QA relies on."""
    source, out_path, work_dir = Path(source).resolve(), Path(out_path).resolve(), Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = media.probe(source)
    W, H = info["width"], info["height"]
    existing = directives.get("existing_captions_position", "none")
    d = dict(directives)
    if existing in ("center", "top"):
        d["layout_mode"] = "full_frame_blur_bg"  # cropping would garble text we cannot remove
    d["bottom_cut"] = max(float(d.get("bottom_overlay_pct", 0.0)), 0.24 if existing == "bottom" else 0.0)

    detector = FaceDetector()
    inputs, graph, vlabels, alabels, captions, layouts = [], [], [], [], [], []
    offset = 0.0
    for i, seg in enumerate(segments):
        start = float(seg["start"])
        frames = max(FPS, round((min(float(seg["end"]), info["duration"]) - start) * FPS))
        length = frames / FPS
        inputs += ["-ss", f"{start:.3f}", "-t", f"{length + 0.2:.3f}", "-i", str(source)]

        shots = analyze_shots(str(source), start, start + length, detector) or \
            [{"start": 0.0, "end": length, "faces": []}]
        # Snap shot edges to the frame grid so audio and video stay the same length.
        edges = sorted({0, frames, *(min(frames, round(s["start"] * FPS)) for s in shots)})
        ranges = list(zip(edges, edges[1:]))
        graph.append(f"[{i}:v]fps={FPS},format=yuv420p,tpad=stop_mode=clone:stop_duration=1,"
                     f"split={len(ranges)}" + "".join(f"[s{i}_{k}]" for k in range(len(ranges))))
        for k, (a, b) in enumerate(ranges):
            mid = (a + b) / 2 / FPS
            shot = next((s for s in shots if s["start"] <= mid < s["end"]), shots[-1])
            layout = layout_for_shot(shot["faces"], W, H, d)
            layouts.append(layout["kind"])
            graph.append(f"[s{i}_{k}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[t{i}_{k}]")
            graph.append(_layout_filter(layout, f"t{i}_{k}", f"v{i}_{k}"))
            vlabels.append(f"[v{i}_{k}]")

            # "fit" keeps the whole frame, so burned-in captions stay visible there: add none of ours.
            source_text_visible = existing != "none" and layout["kind"] == "fit"
            if not source_text_visible:
                for w in words:
                    middle = (w["start"] + w["end"]) / 2 - start
                    if a / FPS <= middle < b / FPS:
                        captions.append({"word": w["word"], "group": i, "center": layout["kind"] == "split",
                                         "start": offset + max(0.0, w["start"] - start),
                                         "end": offset + min(length, w["end"] - start)})
        if info["has_audio"]:
            graph.append(f"[{i}:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                         f"apad,atrim=0:{length:.4f},asetpts=PTS-STARTPTS,"
                         f"afade=t=in:d=0.03,afade=t=out:st={length - 0.03:.4f}:d=0.03[a{i}]")
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{length:.4f}[a{i}]")
        alabels.append(f"[a{i}]")
        offset += length

    graph.append("".join(vlabels) + f"concat=n={len(vlabels)}:v=1:a=0[vcat]")
    graph.append("".join(alabels) + f"concat=n={len(alabels)}:v=0:a=1[aout]")
    ass = work_dir / f"{out_path.stem}.ass"
    add = bool(directives.get("add_captions", True)) and build_ass(
        sorted(captions, key=lambda w: w["start"]), ass)
    # Relative ass filename + cwd avoids Windows drive-letter escaping inside filtergraphs.
    graph.append(f"[vcat]ass={ass.name}[vout]" if add else "[vcat]null[vout]")

    tmp = out_path.with_suffix(".tmp.mp4")
    head = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(graph),
            "-map", "[vout]", "-map", "[aout]"]
    tail = ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    try:
        try:
            media.run([*head, *media.encoder_args(), *tail], cwd=work_dir)
        except RuntimeError as e:
            if "libx264" in media.encoder_args():
                raise
            print(f"[Editor] Hardware encode failed, retrying on CPU: {str(e)[-200:]}", flush=True)
            media.run([*head, *media.x264_args(), *tail], cwd=work_dir)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"duration": offset, "captions_added": add, "layouts": layouts, "has_audio": info["has_audio"]}


if not shutil.which("ffmpeg"):
    print("[Editor] WARNING: ffmpeg not found on PATH.", flush=True)
