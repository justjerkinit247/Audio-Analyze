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

def test_performance_accents_and_prebeat_gap():
    clips = OVERLAYS + [{"path":"other.mkv","frames":96}]
    plan = build_editorial_plan(BASE, clips, MARKERS, 10, performance_accents=True,
                                black_flashes=True, accent_seconds=0.5)
    rows = plan["tracks"]["V3"]
    assert rows[0]["effect"] == "black_flash"
    assert (rows[0]["start"],rows[0]["end"]) == (23,24)
    assert rows[1]["effect"] == "performance_accent"
    assert rows[1]["start"] == 24
    assert rows[1]["source"] == "other.mkv"
    assert all(a["end"] <= b["start"] for a,b in zip(rows,rows[1:]))


def test_beat_grid_can_add_independent_accents():
    markers = {**MARKERS, "beat_grid":[{"time":2.0,"percussive_strength":2.0}]}
    plan = build_editorial_plan(BASE, OVERLAYS, markers, 10,
                                performance_accents=True, include_beat_grid=True)
    assert 48 in [r["start"] for r in plan["tracks"]["V3"]]
