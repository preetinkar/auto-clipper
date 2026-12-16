"""Agent 3 - Editor (Frame-Accurate Trim + 9:16 Face-Track Crop + Word Captions).

Standalone re-render test:
    python -m agents.editor --workspace work/my-campaign --slug my_campaign
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2


def _format_ass_time(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def generate_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    watermark_text: str | None = None,
    caption_position: str = "bottom",
) -> bool:
    """3-word chunks mein active word yellow highlight ke saath .ass file banata hai."""
    clip_dur = max(0.5, clip_end - clip_start)
    alignment = 5 if caption_position == "center" else 2
    margin_v = 0 if caption_position == "center" else 340
    clip_words = [
        {
            "word": w["word"],
            "start": max(0.0, float(w["start"]) - clip_start),
            "end": min(clip_dur, float(w["end"]) - clip_start),
        }
        for w in words
        if float(w["end"]) > clip_start
        and float(w["start"]) < clip_end
        and str(w.get("word", "")).strip()
    ]

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,{alignment},60,60,{margin_v},1
Style: Watermark,Arial,36,&H55FFFFFF,&H55FFFFFF,&H66000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,8,40,40,120,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    if watermark_text and watermark_text.strip():
        wm_clean = _escape_ass(watermark_text.strip())
        lines.append(
            f"Dialogue: 1,0:00:00.00,{_format_ass_time(clip_dur)},Watermark,,0,0,0,,{wm_clean}\n"
        )

    chunk_size = 3
    for i in range(0, len(clip_words), chunk_size):
        chunk = clip_words[i : i + chunk_size]
        for active_idx, active_word in enumerate(chunk):
            start_str = _format_ass_time(active_word["start"])
            end_str = _format_ass_time(max(active_word["end"], active_word["start"] + 0.08))

            parts = []
            for j, w in enumerate(chunk):
                txt = _escape_ass(w["word"].upper())
                if j == active_idx:
                    # Yellow active highlight (&H0000FFFF in ASS BGR)
                    parts.append(f"{{\\c&H0000FFFF&}}{txt}{{\\c&H00FFFFFF&}}")
                else:
                    parts.append(txt)

            lines.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{' '.join(parts)}\n")

    has_events = len(lines) > 1
    if has_events:
        ass_path.write_text("".join(lines), encoding="utf-8")
    return has_events


def _compute_9x16_box(width: int, height: int) -> tuple[int, int, int]:
    """Horizontal aur already-vertical dono videos ke liye exact 9:16 crop dimensions."""
    target_ratio = 9.0 / 16.0
    if (width / height) >= target_ratio:
        crop_h = height - (height % 2)
        crop_w = int(crop_h * target_ratio)
        crop_w -= crop_w % 2
        y1 = 0
    else:
        crop_w = width - (width % 2)
        crop_h = int(crop_w / target_ratio)
        crop_h -= crop_h % 2
        y1 = max(0, (height - crop_h) // 2)

    crop_w = max(2, min(crop_w, width - (width % 2)))
    crop_h = max(2, min(crop_h, height - (height % 2)))
    return crop_w, crop_h, y1


def _build_split_panel(
    in_label: str,
    out_label: str,
    x_pct: float,
    y_pct: float,
    cw: float,
    min_h_pct: float = 0.68,
) -> str:
    """1080x960 panel banata hai. Narrow 3-box cams par soft same-box blur fill use karta hai taaki face na kate."""
    x_pct = max(0.10, min(0.90, x_pct))
    y_pct = max(0.25, min(0.65, y_pct))
    cw = max(0.26, min(0.60, cw))

    # 16:9 frame mein 1080x960 (1.125 aspect) ka natural vertical fraction ≈ cw * 1.58
    natural_h_pct = cw * 1.5802
    if natural_h_pct >= min_h_pct:
        ch = min(0.92, natural_h_pct)
        crop_expr = (
            f"crop=w='iw*{cw:.3f}':h='ih*{ch:.3f}':"
            f"x='max(0,min(iw-ow,iw*{x_pct:.3f}-ow/2))':"
            f"y='max(0,min(ih-oh,ih*{y_pct:.3f}-oh/2))'"
        )
        return (
            f"[{in_label}]{crop_expr},"
            f"scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,setsar=1[{out_label}]"
        )

    # Narrow 3-box cam (e.g. cw=0.32): full head+chin height preserve karo, side gaps soft blur se fill karo
    ch = min(0.80, max(min_h_pct, natural_h_pct))
    crop_expr = (
        f"crop=w='iw*{cw:.3f}':h='ih*{ch:.3f}':"
        f"x='max(0,min(iw-ow,iw*{x_pct:.3f}-ow/2))':"
        f"y='max(0,min(ih-oh,ih*{y_pct:.3f}-oh/2))'"
    )
    bg, fg = f"{out_label}_bg", f"{out_label}_fg"
    bg2, fg2 = f"{out_label}_bg2", f"{out_label}_fg2"
    return (
        f"[{in_label}]{crop_expr},split=2[{bg}][{fg}];"
        f"[{bg}]scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,boxblur=18:4,setsar=1[{bg2}];"
        f"[{fg}]scale=1080:960:force_original_aspect_ratio=decrease,setsar=1[{fg2}];"
        f"[{bg2}][{fg2}]overlay=(W-w)/2:(H-h)/2[{out_label}]"
    )


def _build_video_filter(
    directives: dict | None = None,
    ass_filter: str = "",
) -> tuple[str, bool]:
    """Returns (filter_string, use_filter_complex) based on EditDirectives."""
    d = directives or {}
    layout_mode = str(d.get("layout_mode", "single_center"))
    is_vertical = bool(d.get("is_already_vertical", False))
    sub_suffix = f",{ass_filter}" if ass_filter else ""

    if is_vertical:
        return (
            f"scale=1080:1920:force_original_aspect_ratio=decrease,"
            f"pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1{sub_suffix}",
            False,
        )

    if layout_mode == "split_screen_2person":
        top_x = float(d.get("top_x_pct", 0.50))
        bot_x = float(d.get("bottom_x_pct", 0.17))
        top_y = float(d.get("top_y_pct", 0.41))
        bot_y = float(d.get("bottom_y_pct", 0.41))
        cw = float(d.get("crop_width_pct", 0.34))
        min_h = float(d.get("min_h_pct", 0.68))

        top_chain = _build_split_panel("l", "top", top_x, top_y, cw, min_h_pct=min_h)
        bot_chain = _build_split_panel("r", "bot", bot_x, bot_y, cw, min_h_pct=min_h)
        fc = f"[0:v]split=2[l][r];{top_chain};{bot_chain};[top][bot]vstack=inputs=2{sub_suffix}[vout]"
        return fc, True

    if layout_mode == "full_frame_blur_bg":
        fc = (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:5,setsar=1[bgb];"
            "[fg]scale=1080:-2,setsar=1[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2{sub_suffix}[vout]"
        )
        return fc, True

    return f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1{sub_suffix}", False


def _render_vertical_clip(
    raw_clip_name: str,
    ass_name: str | None,
    out_name: str,
    ws: Path,
    add_captions: bool = True,
    layout_mode: str = "single_center",
    is_vertical: bool = False,
    left_on_top: bool = True,
    top_x_pct: float = 0.50,
    bottom_x_pct: float = 0.20,
    top_y_pct: float = 0.45,
    bottom_y_pct: float = 0.45,
    crop_width_pct: float = 0.45,
    min_h_pct: float = 0.68,
) -> None:
    """OpenCV face-tracking 9:16 crop + FFmpeg audio/subtitle muxing."""
    # Directive-aware direct render for vertical / split-screen / blur-bg layouts
    if is_vertical or layout_mode in ("split_screen_2person", "full_frame_blur_bg"):
        ass_filter = f"ass={ass_name}" if (add_captions and ass_name) else ""
        directives = {
            "layout_mode": layout_mode,
            "is_already_vertical": is_vertical,
            "top_x_pct": top_x_pct,
            "bottom_x_pct": bottom_x_pct,
            "top_y_pct": top_y_pct,
            "bottom_y_pct": bottom_y_pct,
            "crop_width_pct": crop_width_pct,
            "min_h_pct": min_h_pct,
        }
        vf_str, use_fc = _build_video_filter(directives, ass_filter)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_clip_name]
        if use_fc:
            cmd += ["-filter_complex", vf_str, "-map", "[vout]", "-map", "0:a?"]
        else:
            cmd += ["-vf", vf_str]
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", "-shortest", out_name,
        ]
        subprocess.run(cmd, check=True, cwd=str(ws))
        return

    raw_full_path = ws / raw_clip_name
    cap = cv2.VideoCapture(str(raw_full_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video open nahi ho paaya: {raw_full_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_w, crop_h, y1 = _compute_9x16_box(width, height)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    has_face_detector = not face_cascade.empty() and crop_w < width

    if add_captions and ass_name:
        vf_chain = f"scale=1080:1920:flags=lanczos,ass={ass_name}"
    else:
        vf_chain = "scale=1080:1920:flags=lanczos"

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{crop_w}x{crop_h}",
        "-pix_fmt", "bgr24",
        "-r", f"{fps:.3f}",
        "-i", "-",
        "-i", raw_clip_name,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-vf", vf_chain,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest",
        out_name,
    ]

    # cwd=ws rakhne se Windows pe ass= path escaping bug nahi aata
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, cwd=str(ws))

    current_center_x = width / 2.0
    target_center_x = width / 2.0
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if has_face_detector and frame_idx % 10 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
                )
                if len(faces) > 0:
                    x, _, fw, _ = max(faces, key=lambda b: b[2] * b[3])
                    target_center_x = x + fw / 2.0

            delta = target_center_x - current_center_x
            if abs(delta) > crop_w * 0.35:
                current_center_x = target_center_x  # Camera cut pe instant snap
            else:
                current_center_x += delta * 0.15  # Smooth pan

            x1 = int(max(0, min(width - crop_w, current_center_x - crop_w / 2.0)))
            cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
            if proc.stdin:
                proc.stdin.write(cropped.tobytes())
            frame_idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        ret_code = proc.wait()
        if ret_code != 0:
            raise RuntimeError(f"FFmpeg render failed (exit code {ret_code}) for {out_name}")


def _probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        stderr=subprocess.DEVNULL,
    ).decode().strip()
    return float(out or 0.0)


def _trim_and_stitch_segments(
    video_path: Path,
    segments: list[dict],
    out_raw_path: Path,
    ws: Path,
    prefix: str,
    fade_d: float = 0.25,
) -> list[tuple[float, float, float]]:
    """Trims 1 or more segments and stitches them with smooth xfade + acrossfade. Returns timeline_map."""
    if len(segments) == 1:
        s, e = float(segments[0]["start"]), float(segments[0]["end"])
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{s:.3f}", "-i", str(video_path), "-t", f"{max(0.5, e - s):.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                str(out_raw_path),
            ],
            check=True,
        )
        return [(s, e, 0.0)]

    seg_files: list[Path] = []
    seg_durs: list[float] = []
    for i, seg in enumerate(segments):
        s, e = float(seg["start"]), float(seg["end"])
        seg_p = ws / f"{prefix}_seg{i}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{s:.3f}", "-i", str(video_path), "-t", f"{max(0.5, e - s):.3f}",
                "-vf", "fps=30,format=yuv420p",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "128k",
                str(seg_p),
            ],
            check=True,
        )
        seg_files.append(seg_p)
        seg_durs.append(_probe_duration(seg_p))

    effective_fade = min(fade_d, min(seg_durs) / 3.0) if seg_durs else fade_d
    effective_fade = max(0.05, effective_fade)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for sf in seg_files:
        cmd += ["-i", str(sf)]

    fc_parts: list[str] = []
    for i in range(len(seg_files)):
        fc_parts.append(f"[{i}:v]settb=AVTB,fps=30,format=yuv420p[v{i}n]")

    v_cur, a_cur = "v0n", "0:a"
    cum_dur = seg_durs[0]
    timeline_map: list[tuple[float, float, float]] = [(float(segments[0]["start"]), float(segments[0]["end"]), 0.0)]

    for i in range(1, len(seg_files)):
        offset = max(0.05, cum_dur - effective_fade)
        v_next = "vout" if i == len(seg_files) - 1 else f"vx{i}"
        a_next = "aout" if i == len(seg_files) - 1 else f"ax{i}"
        fc_parts.append(f"[{v_cur}][v{i}n]xfade=transition=fade:duration={effective_fade:.3f}:offset={offset:.3f}[{v_next}]")
        fc_parts.append(f"[{a_cur}][{i}:a]acrossfade=d={effective_fade:.3f}[{a_next}]")
        timeline_map.append((float(segments[i]["start"]), float(segments[i]["end"]), offset))
        cum_dur = offset + seg_durs[i]
        v_cur, a_cur = v_next, a_next

    cmd += [
        "-filter_complex", ";".join(fc_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        str(out_raw_path),
    ]
    subprocess.run(cmd, check=True)
    for sf in seg_files:
        sf.unlink(missing_ok=True)
    return timeline_map


def _remap_words_for_timeline(words: list[dict], timeline_map: list[tuple[float, float, float]]) -> list[dict]:
    remapped: list[dict] = []
    for orig_s, orig_e, tl_offset in timeline_map:
        seg_len = orig_e - orig_s
        for w in words:
            ws_t, we_t = float(w["start"]), float(w["end"])
            if we_t <= orig_s or ws_t >= orig_e:
                continue
            new_s = max(0.0, ws_t - orig_s) + tl_offset
            new_e = min(seg_len, we_t - orig_s) + tl_offset
            if new_e > new_s:
                remapped.append({**w, "start": round(new_s, 3), "end": round(new_e, 3)})
    return remapped


def run_editor(
    analyst_output: dict,
    workspace: str | Path = "work",
    watermark_text: str | None = None,
    edit_directives: dict | None = None,
) -> list[dict]:
    """Analyst ke plan se saare 9:16 Shorts render karke unki details return karta hai."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg system PATH mein nahi mila.")

    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    vid = analyst_output["video_id"]
    video_path = Path(analyst_output["video_path"]).resolve()
    words = json.loads(Path(analyst_output["words_path"]).read_text(encoding="utf-8"))
    plan = json.loads(Path(analyst_output["plan_path"]).read_text(encoding="utf-8"))

    overlay_note = str(analyst_output.get("required_overlay") or "None").strip()
    if overlay_note.lower() not in {"", "none", "n/a"} and not watermark_text:
        print(f"[Editor] Reminder — Campaign overlay/watermark rule: {overlay_note}")

    directives = edit_directives or {}
    add_captions = bool(directives.get("add_captions", True))
    layout_mode = str(directives.get("layout_mode", "single_center"))
    is_vertical = bool(directives.get("is_already_vertical", False))
    left_on_top = bool(directives.get("split_left_on_top", True))
    top_x_pct = float(directives.get("top_x_pct", 0.50))
    bottom_x_pct = float(directives.get("bottom_x_pct", 0.20))
    top_y_pct = float(directives.get("top_y_pct", 0.45))
    bottom_y_pct = float(directives.get("bottom_y_pct", 0.45))
    crop_width_pct = float(directives.get("crop_width_pct", 0.45))
    min_h_pct = float(directives.get("min_h_pct", 0.68))
    caption_position = str(directives.get("caption_position", "bottom"))
    raw_cap_pos = str(directives.get("existing_captions_position", "bottom"))
    avoid_list = " ".join(directives.get("avoid_on_screen") or []).lower()
    captions_forbidden = any(k in avoid_list for k in ("no caption", "no subtitle", "no text"))

    # Split-screen crop bottom ~30% kaat deta hai -> raw bottom captions gayab ho jate hain, toh fresh center captions lagao
    if layout_mode == "split_screen_2person" and not captions_forbidden:
        add_captions = True
        caption_position = "center"

    final_outputs: list[dict] = []

    for idx, clip in enumerate(plan.get("clips", []), start=1):
        segments = clip.get("segments") or [{"start": clip.get("start", 0.0), "end": clip.get("end", 0.0), "role": "single"}]
        start = float(segments[0]["start"])
        end = float(segments[-1]["end"])
        duration = end - start
        if duration < 5.0:
            continue

        raw_clip_name = f"{vid}_clip{idx}_raw.mp4"
        ass_name = f"{vid}_clip{idx}.ass"
        final_name = f"{vid}_short{idx}.mp4"

        raw_clip_path = ws / raw_clip_name
        ass_path = ws / ass_name
        final_path = ws / final_name

        print(f"\n[Editor] Clip {idx}: '{clip['title']}' ({start:.1f}s -> {end:.1f}s)")

        # Step 1: Trim + stitch segments (xfade + acrossfade)
        timeline_map = _trim_and_stitch_segments(video_path, segments, raw_clip_path, ws, f"{vid}_clip{idx}")
        total_dur = _probe_duration(raw_clip_path)
        remapped_words = _remap_words_for_timeline(words if add_captions else [], timeline_map)

        # Step 2: Word-level animated .ass captions (agar speech ya watermark ho)
        has_ass = generate_ass_subtitles(remapped_words, 0.0, total_dur, ass_path, watermark_text=watermark_text, caption_position=caption_position)

        # Step 3: 9:16 face-tracking crop + optional subtitle burn
        burn_ass = has_ass and (add_captions or bool(watermark_text))
        label = "with captions" if burn_ass else "(visual-only, no captions)"
        print(f"[Editor] Rendering 9:16 vertical Short {label}...")
        _render_vertical_clip(
            raw_clip_name,
            ass_name if burn_ass else None,
            final_name,
            ws,
            add_captions=add_captions,
            layout_mode=layout_mode,
            is_vertical=is_vertical,
            left_on_top=left_on_top,
            top_x_pct=top_x_pct,
            bottom_x_pct=bottom_x_pct,
            top_y_pct=top_y_pct,
            bottom_y_pct=bottom_y_pct,
            crop_width_pct=crop_width_pct,
            min_h_pct=min_h_pct,
        )

        final_outputs.append(
            {
                "file": str(final_path),
                "title": clip.get("title", f"Short {idx}"),
                "description": clip.get("description", ""),
                "hook": clip.get("hook", ""),
                "start": start,
                "end": end,
            }
        )
        print(f"[Editor] Ready -> {final_path}")

    return final_outputs


def render_single_clip(
    clip: dict,
    clip_idx: int,
    video_path: str | Path,
    words: list[dict],
    directives: dict | None = None,
    ws: str | Path = "work",
    out_dir: str | Path = "output",
    slug: str = "clip",
    watermark_text: str | None = None,
) -> Path:
    """Renders one clip (with optional stitched segments) and returns final mp4 path."""
    ws = Path(ws)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(video_path)
    directives = directives or {}

    add_captions = bool(directives.get("add_captions", True))
    layout_mode = str(directives.get("layout_mode", "single_center"))
    is_vertical = bool(directives.get("is_already_vertical", False))
    left_on_top = bool(directives.get("split_left_on_top", True))
    top_x_pct = float(directives.get("top_x_pct", 0.50))
    bottom_x_pct = float(directives.get("bottom_x_pct", 0.20))
    top_y_pct = float(directives.get("top_y_pct", 0.45))
    bottom_y_pct = float(directives.get("bottom_y_pct", 0.45))
    crop_width_pct = float(directives.get("crop_width_pct", 0.45))
    min_h_pct = float(directives.get("min_h_pct", 0.68))
    caption_position = str(directives.get("caption_position", "bottom"))

    segments = clip.get("segments") or [{"start": clip.get("start", 0.0), "end": clip.get("end", 0.0), "role": "single"}]
    raw_name = f"{slug}_clip{clip_idx}_raw.mp4"
    ass_name = f"{slug}_clip{clip_idx}.ass"
    final_name = f"{slug}_short{clip_idx}.mp4"
    raw_path = ws / raw_name
    ass_path = ws / ass_name
    final_path = out_dir / final_name

    timeline_map = _trim_and_stitch_segments(video_path, segments, raw_path, ws, f"{slug}_clip{clip_idx}")
    total_dur = _probe_duration(raw_path)
    remapped = _remap_words_for_timeline(words if add_captions else [], timeline_map)

    has_ass = generate_ass_subtitles(remapped, 0.0, total_dur, ass_path, watermark_text=watermark_text, caption_position=caption_position)
    burn_ass = has_ass and (add_captions or bool(watermark_text))
    _render_vertical_clip(
        raw_name,
        ass_name if burn_ass else None,
        final_name,
        ws,
        add_captions=add_captions,
        layout_mode=layout_mode,
        is_vertical=is_vertical,
        left_on_top=left_on_top,
        top_x_pct=top_x_pct,
        bottom_x_pct=bottom_x_pct,
        top_y_pct=top_y_pct,
        bottom_y_pct=bottom_y_pct,
        crop_width_pct=crop_width_pct,
        min_h_pct=min_h_pct,
    )
    src_final = ws / final_name
    if src_final.resolve() != final_path.resolve():
        if final_path.exists():
            final_path.unlink()
        if src_final.exists():
            shutil.move(str(src_final), str(final_path))
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent 3 (Editor) standalone on an analyzed folder.")
    parser.add_argument("--workspace", required=True, help="Campaign work folder (e.g. work/my-campaign)")
    parser.add_argument("--slug", required=True, help="File prefix / video_id (e.g. manual_test)")
    parser.add_argument("--watermark", default=None, help="Optional text watermark (e.g. @handle)")
    args = parser.parse_args()

    ws = Path(args.workspace)
    analyst_output = {
        "video_id": args.slug,
        "video_path": str(ws / f"{args.slug}_source.mp4"),
        "words_path": str(ws / f"{args.slug}_words.json"),
        "plan_path": str(ws / f"{args.slug}_plan.json"),
    }
    shorts = run_editor(analyst_output, workspace=ws, watermark_text=args.watermark)
    print(json.dumps(shorts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()