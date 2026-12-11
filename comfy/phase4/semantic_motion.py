"""Experimental Gemma-authored subject-center choreography, executed locally only."""
import base64
import io
import json
import math
import urllib.request

from .motion import WIDTH, HEIGHT, SEMANTIC, make_tracks

MODEL = "gemma3:4b"
URL = "http://127.0.0.1:11434/api/chat"
MAX_CUES = 8
MAX_SECONDS = 4
MAX_SUBJECTS = 4
MAX_NORMALIZED_STEP = 0.06


def specification(subjects,cues,window,fps):
    initial,receipt = make_tracks(subjects,cues,window,fps)
    if window["count"] > MAX_SECONDS*fps or len(receipt["guide_peak_frames"]) > MAX_CUES or len(subjects)>MAX_SUBJECTS:
        raise ValueError("Semantic pilot supports up to four seconds, eight interior cues and four subjects per scene")
    leading = window["leading"]
    peaks = [p-leading for p in receipt["guide_peak_frames"] if p-leading>2]
    if not peaks:
        raise ValueError("No interior semantic cues with room for the implicit frame-zero anchor")
    excluded = [cue for cue in cues if math.floor(cue*fps+0.5) not in peaks]
    receipt["excluded_boundary_cues"] = excluded
    frames = sorted({window["count"]-1,*(p+d for p in peaks for d in (-2,0,2))})
    rows = {}
    properties = {}
    for i,subject in enumerate(subjects):
        key = f"subject_{i+1:02d}"
        anchor = initial[i][0]
        rows[key] = dict(label=subject["label"],box=subject["box"],
                         start_x=anchor["x"]/(WIDTH-1),start_y=anchor["y"]/(HEIGHT-1),
                         beat_role=subject.get("beat_role"),accent=subject.get("accent"))
        properties[key] = dict(type="array",minItems=len(frames),maxItems=len(frames),
            items=dict(type="object",additionalProperties=False,required=["frame","x","y"],
                properties=dict(frame=dict(type="integer",enum=frames),
                                x=dict(type="number",minimum=0,maximum=1),
                                y=dict(type="number",minimum=0,maximum=1))))
    schema = dict(type="object",required=["tracks"],additionalProperties=False,
        properties=dict(tracks=dict(type="object",required=list(rows),additionalProperties=False,
                                    properties=properties)))
    return rows,frames,peaks,receipt,schema


def compile_keyframes(data,subjects,cues,window,fps):
    rows,required,peaks,receipt,_ = specification(subjects,cues,window,fps)
    if not isinstance(data,dict) or set(data)!={"tracks"} or not isinstance(data["tracks"],dict) or set(data["tracks"])!=set(rows):
        raise ValueError("Gemma must return exactly one keyed track per localized subject")
    leading,count,total = (window[k] for k in ("leading","count","generated"))
    tracks = []
    for key,row in rows.items():
        values = data["tracks"][key]
        if (not isinstance(values,list) or any(not isinstance(v,dict) or set(v)!={"frame","x","y"}
            or isinstance(v["frame"],bool) or not isinstance(v["frame"],int) for v in values)
            or [v["frame"] for v in values]!=required):
            raise ValueError(f"{key}: expected exactly the requested ordered keyframes")
        points = [(0,row["start_x"],row["start_y"])]
        for v in values:
            x,y = v["x"],v["y"]
            if any(isinstance(a,bool) or not isinstance(a,(int,float)) or not math.isfinite(a) or not 0<=a<=1 for a in (x,y)):
                raise ValueError(f"{key}: coordinates must be finite normalized positions")
            points.append((v["frame"],x,y))
        output = []
        for a,b in zip(points,points[1:]):
            span = b[0]-a[0]
            if math.hypot(b[1]-a[1],b[2]-a[2])/span > MAX_NORMALIZED_STEP:
                raise ValueError(f"{key}: requested movement jumps too far between frames")
            for frame in range(a[0],b[0]):
                t=(frame-a[0])/span
                output.append(dict(x=round((a[1]+(b[1]-a[1])*t)*(WIDTH-1)),
                                   y=round((a[2]+(b[2]-a[2])*t)*(HEIGHT-1))))
        output.append(dict(x=round(points[-1][1]*(WIDTH-1)),y=round(points[-1][2]*(HEIGHT-1))))
        if len(output)!=count:
            raise ValueError("Semantic trajectory does not match master timeline")
        tracks.append([dict(output[0]) for _ in range(leading)]+output+
                      [dict(output[-1]) for _ in range(total-leading-count)])
    for peak in peaks:
        i = leading+peak
        if not any(max(math.hypot(t[i]["x"]-t[j]["x"],t[i]["y"]-t[j]["y"])
                       for j in (i-2,i+2))>=2 for t in tracks):
            raise ValueError(f"No visible track displacement planned around output cue frame {peak}")
    receipt.update(profile=SEMANTIC,planner_model=MODEL,semantic_keyframes=data["tracks"],
                   output_keyframe_indices=required,guide_target_frames=[leading+p for p in peaks])
    # These are specified target positions, not necessarily velocity or displacement peaks.
    receipt.pop("guide_peak_frames",None)
    return tracks,receipt


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("Local choreography endpoint must not redirect")


def request_plan(subjects,cues,window,fps,positive,image):
    rows,frames,peaks,_,schema = specification(subjects,cues,window,fps)
    if not isinstance(positive,str) or not positive.strip():
        raise ValueError("Semantic motion requires Gemma's prepared action prompt")
    if image is None or image.ndim!=4 or image.shape[0]!=1 or image.shape[-1]<3:
        raise ValueError("Semantic motion requires the current single seed image")
    import numpy as np
    from PIL import Image
    rgb=(image[0,:,:,:3].detach().cpu().float().clamp(0,1).numpy()*255).round().astype(np.uint8)
    picture=Image.fromarray(rgb)
    picture.thumbnail((1024,1024))
    buffer=io.BytesIO()
    picture.save(buffer,format="PNG")
    encoded=base64.b64encode(buffer.getvalue()).decode("ascii")
    instruction=("Plan visible, subject-specific body-center movement in the supplied seed image. "
        "Follow the prepared action and preserve subject roles; never invent a new person or camera move. "
        "The given starting anchors are fixed, and frame zero is implicit. "
        "For every keyed subject return exactly the listed output-local frame numbers in ascending order. "
        "Coordinates are normalized x rightward, y downward in the same image. Keep the same anatomical anchor. "
        "Use the beat frames for meaningful modest accents consistent with the action; a supporting subject may stay still. "
        "At least one subject must move visibly near each beat; avoid large jumps or identical generic motion for unrelated actions. "
        "Use only the required frames, no timestamps copied from the prompt and no prose. "
        +json.dumps(dict(subjects=rows,required_frames=frames,beat_frames=peaks,
                         fps=fps,prepared_action=positive),ensure_ascii=False))
    payload=dict(model=MODEL,stream=False,format=schema,keep_alive=0,
                 options=dict(temperature=0,num_predict=4096),
                 messages=[dict(role="user",content=instruction,images=[encoded])])
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    try:
        with opener.open(req,timeout=600) as response:
            result=json.load(response)
        if result.get("done_reason")=="length":
            raise ValueError("Gemma choreography output was truncated")
        data=json.loads(result["message"]["content"])
    except (OSError,KeyError,TypeError,ValueError) as exc:
        raise ValueError("Local Gemma choreography request failed; no motion fallback or retry") from exc
    return compile_keyframes(data,subjects,cues,window,fps)
