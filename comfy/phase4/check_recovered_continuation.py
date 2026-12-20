"""Exercise the exact installed recovery adapter, without submitting or rendering."""
from pathlib import Path
import argparse
import json
import tempfile
import sys
import wave
from unittest.mock import patch


def contracts(bridge, media):
    # The caller verifies source hashes before invoking this script.
    sys.path.insert(0, str(bridge))
    from phase4 import continuation as c, storage as s, timeline as t
    rate, fps = 48000, 24
    windows = t.request_clock(t.LTX, 12, 3, fps, rate)
    assert [w['count'] for w in windows] == [96, 96, 96]
    assert [w['leading'] for w in windows] == [0, 1, 1]
    assert windows[-1]['end'] == 288 and windows[-1]['audio_end'] == 576000
    machine = dict(decision="accept", verdict=dict(decision="accept", quality_gate_version=2,
                    quality_passed=True, review_policy="local_gemma_every_candidate",
                    beat_screen_version=1, beat_screen_passed=True))
    draft = dict(decision="draft", continuation_source="unattended_editorial",
                 verdict=dict(decision="retry"))
    assert s.checkpoint_quality(machine) == "machine_accepted"
    assert s.checkpoint_quality(draft) == "draft"
    assert s.checkpoint_quality({"decision":"accept"}) == "draft"
    with tempfile.TemporaryDirectory(prefix="gtrg-recovered-check-") as tmp:
        root = Path(tmp)
        audio, seed = root/"source.wav", root/"seed.png"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(b"\0" * rate * 12 * 2)
        seed.write_bytes(b"identity-fixture")
        config = dict(model=t.LTX, fps=fps, rate=rate, attempts=1, windows=windows,
                      strategy="last_frame_auto", motion_profile=c.BASELINE,
                      inputs=dict(audio=str(audio), seeds=[str(seed)]),
                      input_hashes={str(p):s.digest(p) for p in (seed,audio)})
        s.atomic_json(root/"manifest.json",dict(key="fixture",config=config))
        for index,w in enumerate(windows,1):
            with patch.object(c,"run_root",return_value=root):
                _,_,_,_,inputs,rows = c.Plan.resolve(str(root),index)
            assert len(rows) == index-1
            expected = seed if index==1 else root/f"scene_{index-1:03}"/"anchor.png"
            assert inputs["seeds"] == [str(expected)]
            if index>1:
                assert inputs["continuation_identity"] == str(seed)
            graph = c.graph(config,root,index)
            assert graph["plan"]["inputs"]["index"] == index
            assert graph["save"]["inputs"]["index"] == index
            assert graph["gate"]["inputs"]["max_attempts"] == 1
            directory = root/f"scene_{index:03}"
            review = machine if index!=2 else draft
            if media:
                import torch
                import numpy as np
                from PIL import Image
                # Actual CPU-only synthetic video, distinguish the retained anchor.
                batch = (torch.arange(w["generated"],dtype=torch.float32)[:,None,None,None]
                         .expand(-1,32,32,3)/255)
                frames = t.trim(batch,w)
                s.save_scene(directory,frames,fps,"fixture",w,review,{})
                assert np.asarray(Image.open(directory/"anchor.png"))[0,0,0] == w["leading"]+w["count"]-1
            else:
                directory.mkdir()
                for name in ("scene.mkv","anchor.png"):
                    (directory/name).write_bytes((name+str(index)).encode())
                s.atomic_json(directory/"accepted.json",dict(key="fixture",window=w,review=review,
                    hashes={name:s.digest(directory/name) for name in ("scene.mkv","anchor.png")}))
            assert len(s.accepted(root,"fixture",windows)) == index
        rows = s.accepted(root,"fixture",windows)
        assert [r["quality_status"] for r in rows] == ["machine_accepted","draft","machine_accepted"]
        if media:
            result = s.assemble(root,rows,config)
            assert result["frames"] == 288 and result["samples"] == 576000
            assert result["quality_status"] == "draft" and result["draft_scenes"] == [2]
            assert Path(result["path"]).name == "continuous-draft.mp4"
        (root/"scene_002/anchor.png").write_bytes(b"altered")
        try:
            s.accepted(root,"fixture",windows)
        except ValueError as err:
            assert "Corrupt" in str(err)
        else:
            raise AssertionError("Corrupt anchor accepted")
    print("Recovered adapter: three-scene clock, anchor handoff, identity, draft classification and corruption rejection passed.")
    if media:
        print("Recovered adapter: real CPU synthetic FFV1 checkpoints and 288-frame MP4 export passed.")
    else:
        print("Contract-only mode: no media encoding tested.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge",type=Path)
    parser.add_argument("--contracts-only",action="store_true")
    args = parser.parse_args()
    contracts(args.bridge.resolve(),not args.contracts_only)
