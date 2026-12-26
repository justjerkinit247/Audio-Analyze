"""Regression coverage for idempotent frame handoff installation and padding."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comfy"))
from phase4.install import FINISH_CURRENT, FINISH_LEGACY, FINISH_OFFSET, normalize_finish_scene
from phase4.timeline import FAST, request_clock, trim


class Batch:
    def __init__(self, count, ndim=4):
        self.ndim = ndim
        self.shape = (count, 2, 2, 3)
        self.frames = list(range(count))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, selection):
        return self.frames[selection]


def fixture(blocks):
    return (
        "class FinishScene:\n"
        "    def execute(self, images, render_context):\n"
        + blocks + FINISH_OFFSET + "\n        return images\n"
    )


class FrameRepairTests(unittest.TestCase):
    def test_known_installer_states_are_idempotent(self):
        for original in ("", FINISH_LEGACY, FINISH_CURRENT,
                         FINISH_CURRENT + FINISH_LEGACY,
                         FINISH_LEGACY + FINISH_CURRENT):
            with self.subTest(original=original):
                fixed = normalize_finish_scene(fixture(original))
                self.assertEqual(fixed, fixture(FINISH_CURRENT))
                self.assertEqual(normalize_finish_scene(fixed), fixed)
                compile(fixed, "nodes.py", "exec")

    def test_unknown_trim_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "additional FinishScene trim"):
            normalize_finish_scene(fixture("        images = trim(images, w)\n"))

    def test_padding_tolerance_keeps_two_exact_four_second_clips(self):
        first, second = request_clock(FAST, 8, 2, 24, 48000)
        self.assertEqual((first["generated"], second["generated"]), (97, 97))
        self.assertEqual(trim(Batch(96), first), list(range(96)))
        self.assertEqual(trim(Batch(97), first), list(range(96)))
        self.assertEqual(trim(Batch(98), first), list(range(96)))
        self.assertEqual(trim(Batch(97), second), list(range(1, 97)))
        self.assertEqual(trim(Batch(98), second), list(range(1, 97)))
        self.assertEqual(first["audio_end"], second["audio_start"])
        self.assertEqual(second["audio_end"], 384000)

    def test_genuinely_missing_output_or_excess_padding_is_rejected(self):
        first, second = request_clock(FAST, 8, 2, 24, 48000)
        for batch, window in ((Batch(95), first), (Batch(99), first),
                              (Batch(96), second), (Batch(97, 5), first)):
            with self.subTest(shape=batch.shape, window=window["index"]):
                with self.assertRaisesRegex(ValueError, "shape=.*expected=97"):
                    trim(batch, window)


if __name__ == "__main__":
    unittest.main()
