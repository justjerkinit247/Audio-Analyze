"""Synthetic-only CPU compositor tests; no project media."""
import subprocess

import pytest
from audio_analyze.gtrg_rhythmic_editor import build_editorial_plan
from audio_analyze.gtrg_rhythmic_compositor import build_command, render_editorial_plan, _ffmpeg


def plan(base="base.mkv", overlay="overlay.mkv", audio="master.wav"):
    return build_editorial_plan(
        {"path": str(base), "frames": 48},
        [{"path": str(overlay), "frames": 24}],
        {"audio_path": str(audio), "tap_accent_candidates": [{"time": 0.5, "tap_score": 1}]},
        2, fps=24, overlay_seconds=0.5, fade_seconds=0.125, black_flashes=True)


def test_command_graph():
    args = build_command(plan(), "edited.mp4", "ffmpeg")
    graph = args[args.index("-filter_complex")+1]
    assert "setpts=PTS+12" in graph
    assert "alpha=1" in graph
    assert "drawbox=" in graph
    assert "[1:a]atrim=" in graph
    assert args[args.index("-frames:v")+1] == "48"
    assert "-n" in args


def test_reject_invalid_timeline():
    edited = plan()
    edited["tracks"]["V2"][0]["end"] = 49
    with pytest.raises(ValueError, match="interval"):
        build_command(edited, "edited.mp4", "ffmpeg")


def test_reject_existing_file(tmp_path):
    target = tmp_path / "existing.mp4"
    target.write_bytes(b"original")
    with pytest.raises(ValueError, match="new MP4"):
        render_editorial_plan(plan(), target)
    assert target.read_bytes() == b"original"


def test_synthetic_cpu_encode(tmp_path):
    ffmpeg = _ffmpeg()
    base = tmp_path / "base.mkv"
    overlay = tmp_path / "overlay.mkv"
    audio = tmp_path / "master.wav"
    for path, color, duration in [(base, "red", 2), (overlay, "blue", 1)]:
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                        f"color={color}:s=32x32:r=24:d={duration}", "-c:v", "ffv1",
                        str(path)], check=True)
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                    "anullsrc=r=48000:cl=stereo", "-t", "2", str(audio)], check=True)
    target = tmp_path / "edited.mp4"
    result = render_editorial_plan(plan(base, overlay, audio), target, ffmpeg=ffmpeg)
    assert result["frames"] == 48
    assert target.is_file() and target.stat().st_size > 0


    # Inspect only synthetic solid-color test frames, never project footage.
    raw = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(target),
                                   "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    size = 32*32*3
    assert len(raw) == 48*size
    def pixel(frame):
        offset = frame*size + (16*32+16)*3
        return tuple(raw[offset:offset+3])
    assert pixel(11)[0] > 180
    assert max(pixel(12)) < 20  # exact black frame on cue
    assert pixel(13)[2] > 180  # blue performance overlay
    assert pixel(24)[0] > 180  # original base visible after overlay
    pcm = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(target),
                                   "-map", "0:a", "-f", "s16le", "-ac", "2", "-ar", "48000", "-"])
    assert abs(len(pcm)//4 - 96000) <= 2000
