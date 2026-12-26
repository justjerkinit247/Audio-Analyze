"""CPU-only contracts for the optional ASMO post-generation processing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comfy"))
from phase4.production_modes import mode_flags, native_handoff
from phase4.storage import checkpoint_quality
from phase4.timeline import FAST, request_clock


class Batch:
    ndim = 4
    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),2,2,3)
    def __len__(self):
        return len(self.values)
    def __getitem__(self, selection):
        return Batch(self.values[selection])


class ProcessingModeTests(unittest.TestCase):
    def test_all_supported_feature_combinations(self):
        for name,expected in {
            "native":(False,False,False,False),
            "review_only":(True,False,False,False),
            "review_and_learn":(True,True,False,False),
            "review_and_retime":(True,False,True,False),
            "review_learn_retime":(True,True,True,False),
            "full_asmo":(True,True,True,True),
        }.items():
            p=mode_flags(name)
            self.assertEqual((p.review,p.learn,p.retime,p.retry),expected)
        with self.assertRaises(ValueError):
            mode_flags("unknown")

    def test_native_keeps_real_scene_frames_and_draft_provenance(self):
        for window in request_clock(FAST,8,2,24,48000):
            context=dict(plan=dict(phase4=dict(window=window)),
                         asmo=dict(positive="Gemma motion prompt",negative="No flicker"))
            receipt=dict(positive_sent_to_ltx="Gemma motion prompt")
            frames,ctx,_=native_handoff(Batch(range(window["generated"])),context,receipt)["result"]
            self.assertEqual(frames.values,list(range(window["leading"],window["leading"]+96)))
            self.assertNotIn("asmo_review",context)
            self.assertEqual(checkpoint_quality(ctx["asmo_review"]),"draft")
            self.assertFalse(ctx["asmo_review"]["motion_sync_verified"])
            self.assertFalse(ctx["asmo_review"]["timing_edit"]["applied"])
            self.assertEqual(ctx["asmo_review"]["positive_sent_to_ltx"],receipt["positive_sent_to_ltx"])
            with self.assertRaises(ValueError):
                native_handoff(Batch(range(7)),context,receipt)
            with self.assertRaises(ValueError):
                native_handoff(Batch(range(97)),context,{"positive_sent_to_ltx":"Wrong"})
            with self.assertRaises(ValueError):
                checkpoint_quality(dict(ctx["asmo_review"],motion_sync_verified=True))

if __name__=="__main__":
    unittest.main()
