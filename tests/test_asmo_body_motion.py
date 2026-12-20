import json
import math
from pathlib import Path
import sys
import tempfile
from fractions import Fraction
from types import SimpleNamespace
from contextlib import nullcontext
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audio_analyze import asmo_body_motion as motion


def pose(flexion=0.0, pelvis_delta=0.0):
    points = {}
    for side, x in (("left", .44), ("right", .56)):
        rad = math.radians(flexion)
        joints = dict(shoulder=(x,.30+pelvis_delta), hip=(x,.50+pelvis_delta),
                      knee=(x,.68+pelvis_delta), ankle=(x+.16*math.sin(rad),.68+pelvis_delta+.16*math.cos(rad)))
        for name, (px,py) in joints.items():
            points[f"{side}_{name}"] = dict(x=px, y=py, visibility=.95, presence=.95)
    # Keep feet fixed for the independent pelvis experiment if requested.
    if pelvis_delta:
        for side in ("left","right"):
            points[f"{side}_ankle"]["y"] -= pelvis_delta
    return points


def clip(function, seconds=3, fps=24):
    return [dict(time_seconds=i/fps, pose_count=1, landmarks=function(i/fps))
            for i in range(seconds*fps+1)]


class BodyMotionTests(unittest.TestCase):
    def test_knee_angle_and_aspect_correction(self):
        p = pose(40)
        result = motion.frame_features(p, 1080, 1080)
        self.assertAlmostEqual(result["left_knee_flexion_deg"],40)
        for point in p.values():
            point["x"] /= 2
        self.assertAlmostEqual(motion.frame_features(p,2160,1080)["left_knee_flexion_deg"],40)

    def test_body_relative_metrics_invariant_to_translation_zoom(self):
        reference = motion.frame_features(pose(30),100,100)
        for scale, dx, dy in ((1,.04,-.05),(.8,.10,.07)):
            changed = pose(30)
            for p in changed.values():
                p["x"],p["y"] = p["x"]*scale+dx, p["y"]*scale+dy
            observed = motion.frame_features(changed,100,100)
            for key in motion.METRICS:
                self.assertAlmostEqual(observed[key], reference[key], places=8)

    def test_camera_translation_does_not_manufacture_events(self):
        def moved(t):
            p = pose()
            for v in p.values():
                v["x"] += .03*math.sin(2*math.pi*t)
                v["y"] += .03*math.sin(2*math.pi*t)
            return p
        r = motion.analyze_trace(clip(moved),100,100,{"left_knee_flexion_deg":[.5,1.5,2.5]})
        for metric in r["metrics"].values():
            self.assertEqual(metric["events"],[])
        self.assertEqual(r["metrics"]["left_knee_flexion_deg"]["timing_screen"]["recall"],0)
        self.assertFalse(r["camera_and_identity_verified"])

    def test_timed_knee_and_pelvis_peaks(self):
        frames = clip(lambda t: pose(30*(1-math.cos(2*math.pi*t))))
        r = motion.analyze_trace(frames,100,100,{"left_knee_flexion_deg":[.5,1.5,2.5]})
        k = r["metrics"]["left_knee_flexion_deg"]
        self.assertEqual(len(k["events"]),3)
        self.assertEqual(k["timing_screen"]["matches"],3)
        self.assertEqual(k["timing_screen"]["recall"],1)
        pelvis = clip(lambda t:pose(0,.04*(1-math.cos(2*math.pi*t))))
        p = motion.analyze_trace(pelvis,100,100)["metrics"]["pelvis_drop_torso"]
        self.assertEqual(len(p["events"]),3)
        self.assertFalse(r["promotion_allowed"])

    def test_wrong_time_is_not_passed(self):
        r = motion.analyze_trace(clip(lambda t: pose(30*(1-math.cos(2*math.pi*t)))),
                                 100,100,{"left_knee_flexion_deg":[.75,1.75,2.75]})
        # 2.75 is outside safe observation margin; abstain, not a false score.
        self.assertIsNone(r["metrics"]["left_knee_flexion_deg"]["timing_screen"])
        r = motion.analyze_trace(clip(lambda t: pose(30*(1-math.cos(2*math.pi*t)))),
                                 100,100,{"left_knee_flexion_deg":[.75,1.75]})
        self.assertEqual(r["metrics"]["left_knee_flexion_deg"]["timing_screen"]["matches"],0)

    def test_low_confidence_and_multiple_people_abstain(self):
        frames = clip(lambda t: pose(30))
        for frame in frames:
            frame["landmarks"]["left_knee"]["presence"] = .1
        k = motion.analyze_trace(frames,100,100,{"left_knee_flexion_deg":[1,2]})["metrics"]["left_knee_flexion_deg"]
        self.assertEqual(k["status"],"inconclusive")
        self.assertIsNone(k["events"])
        self.assertIsNone(k["timing_screen"])
        for frame in frames:
            frame["pose_count"]=2
        r = motion.analyze_trace(frames,100,100)
        self.assertTrue(all(m["valid_frames"]==0 for m in r["metrics"].values()))

    def test_missing_observation_around_cue_abstains_even_with_high_coverage(self):
        frames = clip(lambda t: pose(30*(1-math.cos(2*math.pi*t))))
        frames[36]["landmarks"]["left_knee"]["visibility"]=.1
        r = motion.analyze_trace(frames,100,100,{"left_knee_flexion_deg":[.5,1.5,2.5]})
        k=r["metrics"]["left_knee_flexion_deg"]
        self.assertGreater(k["coverage"],.85)
        self.assertIsNone(k["timing_screen"])
        self.assertIn("cue_near_boundary_or_unobserved",k["reasons"])

    def test_timestamps_and_cue_validation(self):
        frames = clip(lambda t:pose(),fps=10)
        r=motion.analyze_trace(frames,100,100)
        self.assertEqual(r["metrics"]["left_knee_flexion_deg"]["status"],"inconclusive")
        with self.assertRaises(ValueError):
            motion.analyze_trace(frames,100,100,{"invented":[1]})
        frames[1]["time_seconds"]=0
        with self.assertRaises(ValueError):
            motion.analyze_trace(frames,100,100)

    def test_one_event_cannot_credit_multiple_beats(self):
        r=motion._pair([.45,.55],[.5])
        self.assertEqual(r["matches"],1)
        self.assertEqual(r["recall"],.5)

    def test_adapter_uses_presentation_clock_and_abstains_with_two_poses(self):
        calls=[]
        points=[SimpleNamespace(x=.5,y=.5,visibility=.9,presence=.9)]*33
        class Detector:
            def detect_for_video(self,image,ms):
                calls.append(ms)
                return SimpleNamespace(pose_landmarks=[points] if len(calls)==1 else [points,points])
        class BaseOptions:
            Delegate=SimpleNamespace(CPU="cpu")
            def __init__(self, **kwargs):
                self.delegate=kwargs["delegate"]
                assert self.delegate=="cpu"
        class Frame:
            time_base=Fraction(1,1000)
            width=100
            height=200
            is_corrupt=False
            def __init__(self,pts): self.pts=pts
            def to_ndarray(self,format): return object()
        container=SimpleNamespace(streams=SimpleNamespace(video=[object()]),
                                  decode=lambda **kwargs: iter([Frame(100),Frame(143)]))
        mp=SimpleNamespace(tasks=SimpleNamespace(BaseOptions=BaseOptions,
            vision=SimpleNamespace(PoseLandmarkerOptions=lambda **kwargs:kwargs,
                RunningMode=SimpleNamespace(VIDEO="video"),
                PoseLandmarker=SimpleNamespace(create_from_options=lambda opts:nullcontext(Detector())))),
            Image=lambda **kwargs: object(), ImageFormat=SimpleNamespace(SRGB="rgb"), __version__="mock")
        av=SimpleNamespace(open=lambda path:nullcontext(container),__version__="mock")
        with patch.dict(sys.modules,{"av":av,"mediapipe":mp}):
            frames,size,info=motion.extract_video("clip","model")
        self.assertEqual(calls,[0,43])
        self.assertEqual(size,(100,200))
        self.assertAlmostEqual(info["first_video_pts_seconds"],.1)
        self.assertEqual(frames[1]["pose_count"],2)
        self.assertEqual(frames[1]["landmarks"],{})

    def test_cli_report_hashes_and_no_overwrite_with_mocked_detector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            video,model,out=root/"sample.mp4",root/"pose.task",root/"report.json"
            video.write_bytes(b"synthetic fixture only")
            model.write_bytes(b"mock model")
            args=["--video",str(video),"--pose-model",str(model),"--out",str(out)]
            with patch.object(motion,"extract_video",return_value=(clip(lambda t:pose()),(100,100),{})):
                motion.main(args)
                r=json.loads(out.read_text())
                self.assertEqual(r["provenance"]["video_sha256"],motion._digest(video))
                self.assertFalse(r["promotion_allowed"])
                with self.assertRaises(FileExistsError):
                    motion.main(args)


if __name__=="__main__":
    unittest.main()
