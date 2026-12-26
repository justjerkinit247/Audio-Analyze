from audio_analyze.gtrg_rhythmic_editor import build_editorial_plan


BASE = {"path": "base.mkv", "frames": 240}

OVERLAYS = [{
    "path": "performance.mkv",
    "frames": 96,
    "usable_start": 4,
    "usable_end": 48,
}]

MARKERS = {
    "audio_path": "master.wav",
    "tap_accent_candidates": [
        {"time": 1.0, "tap_score": 0.8},
        {"time": 1.5, "tap_score": 0.9},
        {"time": 3.0, "tap_score": 1.0},
        {"time": 5.0, "tap_score": 0.01},
    ],
}


def test_master_timeline():
    plan = build_editorial_plan(BASE, OVERLAYS, MARKERS, 10)
    assert plan["total_frames"] == 240
    assert plan["tracks"]["V1"][0]["end"] == 240
    assert plan["tracks"]["A1"][0]["end"] == 240


def test_beat_aligned_overlays():
    plan = build_editorial_plan(BASE, OVERLAYS, MARKERS, 10)
    rows = plan["tracks"]["V2"]
    assert [r["start"] for r in rows] == [24, 72]
    assert all(r["fade_in_frames"] == 0 for r in rows)
    assert all(r["fade_out_frames"] == 6 for r in rows)


def test_usable_source_boundaries():
    plan = build_editorial_plan(
        BASE, OVERLAYS, MARKERS, 10, overlay_seconds=3
    )
    assert all(
        r["source_end"] <= 48
        for r in plan["tracks"]["V2"]
    )


def test_black_flashes():
    plan = build_editorial_plan(
        BASE, OVERLAYS, MARKERS, 10, black_flashes=True
    )
    assert [r["start"] for r in plan["tracks"]["V3"]] == [
        24, 36, 72
    ]
    assert all(
        r["end"] - r["start"] == 1
        for r in plan["tracks"]["V3"]
    )


def test_bypass():
    plan = build_editorial_plan(
        BASE, OVERLAYS, MARKERS, 10, enabled=False
    )
    assert plan["status"] == "bypassed"
    assert not plan["tracks"]["V2"]
    assert not plan["tracks"]["V3"]


def test_audio_offset():
    plan = build_editorial_plan(
        BASE, OVERLAYS, MARKERS, 8, audio_start=1.0
    )
    assert plan["tracks"]["V2"][0]["start"] == 0
    assert plan["audio_start_seconds"] == 1.0


def test_dynamic_duration():
    for duration in (2, 4, 6, 8, 10):
        plan = build_editorial_plan(
            BASE, OVERLAYS, MARKERS, duration
        )
        assert plan["total_frames"] == duration * 24
        for track in plan["tracks"].values():
            assert all(
                row["end"] <= plan["total_frames"]
                for row in track
            )
