"""Experimental local beat-accent guide; planned tracks are not measured motion."""
import json
import math

BASELINE = "prompt_only"
GUIDED = "beat_accent_ic_lora"
WIDTH, HEIGHT = 320, 576
LORA = "ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors"


def cue_times(scene):
    cues = (scene.get("tap_sync") or {}).get("primary_sync_targets_relative_seconds")
    if cues is None:
        cues = (scene.get("sync_targets") or {}).get("clip_local_seconds", [])
    duration = float(scene["scene"]["duration"])
    if not isinstance(cues, list) or any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or
        not math.isfinite(t) or not 0 <= t <= duration for t in cues
    ):
        raise ValueError("Invalid scene-relative cue times")
    return sorted(set(cues))


def make_tracks(subjects, cues, window, fps, width=WIDTH, height=HEIGHT):
    """Use validated Gemma boxes and output-local cues, with one leading-anchor shift."""
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("Motion conditioning requires localized subjects")
    n, leading, count = (window[k] for k in ("generated", "leading", "count"))
    if n < 9 or (n-1)%8 or leading < 0 or count < 1 or leading+count > n:
        raise ValueError("Invalid motion-guide timeline")
    if fps != 24 or width < 2 or height < 2:
        raise ValueError("Unsupported guide canvas or frame rate")
    peaks = set()
    excluded = []
    for cue in cues:
        if isinstance(cue, bool) or not isinstance(cue,(int,float)) or not math.isfinite(cue) or not 0 <= cue <= count/fps:
            raise ValueError("Invalid output-local beat cue")
        frame = leading + math.floor(cue*fps+0.5)
        # Keep first/last rendered frames and padded slots anchored.
        if frame-2 < max(1,leading) or frame+2 >= leading+count-1:
            excluded.append(cue)
        else:
            peaks.add(frame)
    if not peaks:
        raise ValueError("No interior beat cues available for motion conditioning")
    tracks, labels = [], []
    for subject in subjects:
        box = subject.get("box")
        conf = subject.get("confidence")
        label = subject.get("label")
        if (not isinstance(box,list) or len(box)!=4 or
            any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box)):
            raise ValueError("Invalid Gemma box")
        x1,y1,x2,y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and (x2-x1)*(y2-y1)>=0.005):
            raise ValueError("Invalid or too-small Gemma box")
        if (isinstance(conf,bool) or not isinstance(conf,(int,float)) or not 0.7 <= conf <= 1 or
            not isinstance(label,str) or not label.strip() or label in labels):
            raise ValueError("Uncertain or duplicate Gemma subject")
        labels.append(label)
        x = round((x1+x2)/2*(width-1))
        y = round((y1+y2)/2*(height-1))
        amplitude = max(1,round((y2-y1)*(height-1)*0.05))
        track = []
        for frame in range(n):
            # A modest downward accent returning to the original subject center.
            weight = max((max(0,1-abs(frame-p)/2) for p in peaks),default=0)
            track.append({"x":x,"y":min(height-1,y+round(amplitude*weight))})
        tracks.append(track)
    return tracks, dict(profile=GUIDED, labels=labels, guide_frames=n,
                        output_cues=list(cues), guide_peak_frames=sorted(peaks),
                        excluded_boundary_cues=excluded, canvas=[width,height],
                        motion_measured=False)


def measured_guide_evidence(planned, review, window, fps):
    """Separate actual optical-flow screen results from requested track motion."""
    beat = review.get("beat_review") or {}
    measurements = beat.get("measurements") or {}
    timing = review.get("timing_edit") or {}
    clock_matches = (measurements.get("frames") == window["count"] and
                     measurements.get("fps") == fps)
    cues = beat.get("planned_cues")
    planned_cues = planned["output_cues"]
    cue_match = (isinstance(cues,list) and len(cues)==len(planned_cues) and
                 all(isinstance(t,(int,float)) and not isinstance(t,bool) and
                     math.isfinite(t) and abs(t-p)<=0.001
                     for t,p in zip(cues,planned_cues)))
    measured = beat.get("status")=="measured" and clock_matches and cue_match
    screen_passed = measured and beat.get("screen_passed") is True
    # Retiming can change measured synchronization; never credit it to the model alone.
    return dict(measurement_status="measured" if measured else "unverified",
                clock_matches=clock_matches,cue_match=cue_match,
                optical_flow_screen_passed=screen_passed,
                timing_edit_applied=timing.get("applied"),
                semantic_gesture_verified=False,
                conditioning_causality_verified=False)


class BeatTracks:
    CATEGORY = "Audio Analyze/ASMO"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING","STRING")
    RETURN_NAMES = ("tracks","planned_guide_receipt")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"render_context":("AAO_RENDER_CONTEXT",),"frames":("INT",),
                            "width":("INT",),"height":("INT",)}}

    def execute(self, render_context, frames, width, height):
        phase = render_context["plan"]["phase4"]
        if frames != phase["window"]["generated"] or (width,height)!=(WIDTH,HEIGHT):
            raise ValueError("Motion guide and native latent dimensions disagree")
        tracks, receipt = make_tracks(render_context["asmo"]["subjects"],phase["motion_cues"],
                                       phase["window"],phase["fps"],width,height)
        return json.dumps(tracks),json.dumps(receipt)


def add_motion_route(recipe):
    """Modify only the explicitly selected experimental child graph."""
    def node(typ, **inputs):
        return dict(class_type=typ,inputs=inputs)
    recipe["7"]["inputs"].update(width=WIDTH,height=HEIGHT)
    recipe["motion_seed"] = node("ImageScale",image=["18",0],upscale_method="bicubic",
                                 width=WIDTH,height=HEIGHT,crop="disabled")
    recipe["6"]["inputs"]["image"] = ["motion_seed",0]
    recipe["motion_tracks"] = node("AAOBeatTracks",render_context=["18",7],frames=["18",3],
                                    width=WIDTH,height=HEIGHT)
    recipe["motion_draw"] = node("LTXVDrawTracks",tracks=["motion_tracks",0],width=WIDTH,height=HEIGHT)
    recipe["motion_lora"] = node("LTXICLoRALoaderModelOnly",model=["22",0],lora_name=LORA,strength_model=1.0)
    recipe["motion_guide"] = node("LTXAddVideoICLoRAGuide",positive=["5",0],negative=["5",1],
                                  vae=["4",2],latent=["23",0],image=["motion_draw",0],
                                  latent_downscale_factor=["motion_lora",1],frame_idx=0,
                                  strength=0.85,crop="disabled",use_tiled_encode=False,
                                  tile_size=256,tile_overlap=64,use_streaming=False,tile_frames=97)
    recipe["9"]["inputs"].update(model=["motion_lora",0],positive=["motion_guide",0],negative=["motion_guide",1])
    recipe["25"]["inputs"]["video_latent"] = ["motion_guide",2]
    recipe["motion_crop"] = node("LTXVCropGuides",positive=["motion_guide",0],
                                 negative=["motion_guide",1],latent=["26",0])
    recipe["3"]["inputs"]["samples"] = ["motion_crop",2]
    recipe["motion_output"] = node("ImageScale",image=["3",0],upscale_method="bicubic",
                                   width=288,height=512,crop="disabled")
    recipe["gate"]["inputs"]["images"] = ["motion_output",0]
    recipe["save"]["inputs"]["motion_receipt"] = ["motion_tracks",1]
    return recipe
