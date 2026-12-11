"""Transcript exporters for Markdown, plain text, SRT subtitles, and JSON."""

from __future__ import annotations

import json
from pathlib import Path

from local_transcriber.models import SessionInfo, TranscriptSegment


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS (or MM:SS if under 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp_hms(seconds: float) -> str:
    """Always format seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    clamped_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(clamped_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def sort_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Return segments sorted chronologically by (start_sec, end_sec)."""
    return sorted(segments, key=lambda s: (s.start_sec, s.end_sec, s.id))


def render_markdown(session_info: SessionInfo, segments: list[TranscriptSegment]) -> str:
    ordered = sort_segments(segments)
    lines = [
        f"# {session_info.title}",
        "",
        f"- **Date:** {session_info.started_at}",
        f"- **Duration:** {format_timestamp_hms(session_info.duration_sec)}",
        f"- **Model:** `{session_info.model_name}` ({session_info.device} / {session_info.compute_type})",
        f"- **Microphone:** {session_info.device_mic or 'Disabled'}",
        f"- **Remote Audio:** {session_info.device_remote or 'Disabled'}",
        "",
        "---",
        "",
    ]
    if not ordered:
        lines.append("_No speech transcribed._")
    else:
        for seg in ordered:
            ts = format_timestamp_hms(seg.start_sec)
            lines.append(f"**[{ts}] {seg.speaker}:** {seg.text}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_txt(session_info: SessionInfo, segments: list[TranscriptSegment]) -> str:
    ordered = sort_segments(segments)
    header = [
        f"{session_info.title}",
        f"Date: {session_info.started_at} | Duration: {format_timestamp_hms(session_info.duration_sec)} | Model: {session_info.model_name}",
        "=" * 72,
        "",
    ]
    body = [f"[{format_timestamp_hms(seg.start_sec)}] {seg.speaker}: {seg.text}" for seg in ordered]
    return "\n".join(header + body).rstrip() + "\n"


def render_srt(segments: list[TranscriptSegment]) -> str:
    ordered = sort_segments(segments)
    blocks: list[str] = []
    for idx, seg in enumerate(ordered, start=1):
        start = format_srt_timestamp(seg.start_sec)
        end_val = seg.end_sec if seg.end_sec > seg.start_sec else seg.start_sec + 0.5
        end = format_srt_timestamp(end_val)
        blocks.append(f"{idx}\n{start} --> {end}\n{seg.speaker}: {seg.text}")
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def render_json(session_info: SessionInfo, segments: list[TranscriptSegment]) -> str:
    ordered = sort_segments(segments)
    payload = {
        "session": session_info.to_dict(),
        "segments": [s.to_dict() for s in ordered],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def export_session(
    session_dir: Path,
    session_info: SessionInfo,
    segments: list[TranscriptSegment],
    suffix: str = "",
) -> dict[str, Path]:
    """Export transcript in Markdown, TXT, SRT, and JSON formats into session_dir."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    ordered = sort_segments(segments)

    md_path = session_dir / f"transcript{suffix}.md"
    txt_path = session_dir / f"transcript{suffix}.txt"
    srt_path = session_dir / f"transcript{suffix}.srt"
    json_path = session_dir / f"transcript{suffix}.json"

    md_path.write_text(render_markdown(session_info, ordered), encoding="utf-8")
    txt_path.write_text(render_txt(session_info, ordered), encoding="utf-8")
    srt_path.write_text(render_srt(ordered), encoding="utf-8")
    json_path.write_text(render_json(session_info, ordered), encoding="utf-8")

    return {
        "md": md_path,
        "txt": txt_path,
        "srt": srt_path,
        "json": json_path,
    }


def load_jsonl_segments(jsonl_path: Path) -> list[TranscriptSegment]:
    """Recover segments from an incremental transcript.jsonl file."""
    if not jsonl_path.is_file():
        return []
    out: list[TranscriptSegment] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(TranscriptSegment.from_dict(json.loads(line)))
        except Exception:
            continue
    return sort_segments(out)
