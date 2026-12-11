"""Tests for incremental JSONL persistence, chronological sorting, and multi-format export."""

from __future__ import annotations

import json
from pathlib import Path

from local_transcriber.models import SessionInfo, TranscriptSegment
from local_transcriber.storage.exporter import (
    export_session,
    format_srt_timestamp,
    format_timestamp_hms,
    load_jsonl_segments,
)
from local_transcriber.storage.recorder import SessionRecorder


def test_timestamps_and_chronological_export(tmp_path: Path) -> None:
    assert format_timestamp_hms(3661.4) == "01:01:01"
    assert format_srt_timestamp(65.25) == "00:01:05,250"

    rec = SessionRecorder(
        output_root=tmp_path,
        title="Weekly Zoom Sync!",
        model_name="large-v3-turbo",
        compute_type="float16",
        device="cuda",
        language="auto",
        device_mic="USB Mic",
        device_remote="Headphones",
        save_audio=False,
    )

    # Append segments out of chronological order (e.g., shorter mic utterance finished after remote started)
    s2 = TranscriptSegment(id="b", channel="mic", speaker="You", start_sec=12.4, end_sec=15.0, text="Sounds good to me.")
    s1 = TranscriptSegment(id="a", channel="remote", speaker="Remote", start_sec=3.2, end_sec=11.8, text="Let's ship the release today.")
    rec.append_segment(s2)
    rec.append_segment(s1)
    info = rec.close(duration_sec=20.0)

    # Verify JSONL crash recovery preserves both and sorts chronologically
    recovered = load_jsonl_segments(rec.session_dir / "transcript.jsonl")
    assert [s.id for s in recovered] == ["a", "b"]

    paths = export_session(rec.session_dir, info, recovered)
    md_text = paths["md"].read_text(encoding="utf-8")
    txt_text = paths["txt"].read_text(encoding="utf-8")
    srt_text = paths["srt"].read_text(encoding="utf-8")
    json_data = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert "# Weekly Zoom Sync!" in md_text
    assert md_text.index("Remote:") < md_text.index("You:")
    assert "[00:00:03] Remote: Let's ship the release today." in txt_text
    assert "00:00:03,200 --> 00:00:11,800\nRemote: Let's ship the release today." in srt_text
    assert "00:00:12,400 --> 00:00:15,000\nYou: Sounds good to me." in srt_text
    assert len(json_data["segments"]) == 2
    assert json_data["session"]["model_name"] == "large-v3-turbo"
