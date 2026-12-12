"""Local CPU beat screening. This is a motion-accent proxy, not semantic certification.

No model/network calls. The same deterministic measurement is used retrospectively
and in the live ASMO gate. Missing evidence stops the loop rather than passing it.
"""
from functools import lru_cache
import math

SCREEN_VERSION = 1
LIMITATION = 'Camera-compensated motion-speed peaks are a screening proxy, not semantic gesture timing or reliable quality-improvement certification.'

def match(cues,events,tolerance):
    import numpy as np
    cues=tuple(sorted(cues));events=tuple(sorted(events))
    @lru_cache(None)
    def solve(i,j):
        if i==len(cues) or j==len(events): return (0,0,())
        choices=[solve(i+1,j),solve(i,j+1)]
        delta=events[j]-cues[i]
        if abs(delta)<=tolerance+1e-9:
            count,error,pairs=solve(i+1,j+1)
            choices.append((count+1,error+abs(delta),((cues[i],events[j],delta),)+pairs))
        return max(choices,key=lambda x:(x[0],-x[1]))
    count,error,pairs=solve(0,0)
    precision=count/len(events) if events else 0
    recall=count/len(cues) if cues else 0
    return dict(matches=count,precision=precision,recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                median_absolute_offset_seconds=float(np.median([abs(p[2]) for p in pairs])) if pairs else None,
                pairs=[dict(cue=c,event=e,offset=d) for c,e,d in pairs],
                missed_cues=[c for c in cues if c not in {p[0] for p in pairs}],
                unmatched_events=[e for e in events if e not in {p[1] for p in pairs}])


def peaks(times,values):
    import numpy as np
    from scipy.signal import find_peaks
    values=np.asarray(values,dtype=float)
    if len(values)<5 or not np.all(np.isfinite(values)) or np.max(values)<0.05:
        return []
    smoothed=np.convolve(values,[0.25,0.5,0.25],mode='same')
    median=float(np.median(smoothed));mad=float(np.median(np.abs(smoothed-median)))
    indices,_=find_peaks(smoothed,height=max(0.05,float(np.percentile(smoothed,70))),
                         prominence=max(0.025,mad),distance=3)
    return [float(times[i]) for i in indices]


def foreground_curves(frames, fps, subjects):
    import cv2
    import numpy as np
    frames=[cv2.resize(np.asarray(f,dtype=np.uint8),(160,round(f.shape[0]*160/f.shape[1]))) for f in frames]
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in frames]
    height,width=gray[0].shape
    background=np.full((height,width),255,np.uint8);regions=[]
    for subject in subjects:
        x1,y1,x2,y2=subject['box']
        left,top,right,bottom=int(x1*width),int(y1*height),int(x2*width),int(y2*height)
        if right-left < 4 or bottom-top < 4:
            raise ValueError('Subject is too small for the timing analysis resolution')
        background[top:bottom,left:right]=0
        dx=max(1,(right-left)//12);dy=max(1,(bottom-top)//12)
        regions.append((left+dx,top+dy,right-dx,bottom-dy))
    curves={subject['label']:[] for subject in subjects};times=[];camera=[];bg=[];valid=0
    for index,(previous,current) in enumerate(zip(gray,gray[1:]),1):
        times.append((index-0.5)/fps)
        points=cv2.goodFeaturesToTrack(previous,200,0.01,3,mask=background)
        transform=None
        if points is not None and len(points)>=8:
            moved,status,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None)
            if moved is not None and status is not None:
                good=status.reshape(-1).astype(bool)
                if good.sum()>=8:
                    candidate,inliers=cv2.estimateAffinePartial2D(points[good],moved[good],method=cv2.RANSAC,ransacReprojThreshold=1.5)
                    if candidate is not None and inliers is not None and inliers.sum()>=6: transform=candidate
        if transform is None:
            for curve in curves.values(): curve.append(None)
            continue
        aligned=cv2.warpAffine(current,transform,(width,height),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
        flow=cv2.calcOpticalFlowFarneback(previous,aligned,None,0.5,3,15,3,5,1.2,0)
        magnitude=np.linalg.norm(flow,axis=-1)
        for subject,(left,top,right,bottom) in zip(subjects,regions):
            curves[subject['label']].append(float(np.percentile(magnitude[top:bottom,left:right],90)))
        camera.append(float(np.linalg.norm(transform[:,2]))/width)
        bg.append(float(np.percentile(magnitude[background>0],90)))
        valid+=1
    # Missing alignments are not filled with invented zero motion.
    usable=[i for i in range(len(times)) if all(curve[i] is not None for curve in curves.values())]
    return dict(fps=fps,frames=len(frames),duration=len(frames)/fps,times=[times[i] for i in usable],
                curves={label:[curve[i] for i in usable] for label,curve in curves.items()},
                aligned_fraction=valid/max(1,len(frames)-1),
                median_camera_translation_fraction=float(np.median(camera)) if camera else None,
                median_background_residual_pixels=float(np.median(bg)) if bg else None)



def assess_curves(curves, cues):
    import numpy as np
    duration=curves['duration']
    if not isinstance(cues, list) or not cues or any(isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or not 0 <= t <= duration for t in cues):
        return dict(status='inconclusive',reason='Missing or invalid scene-relative beat targets',screen_version=SCREEN_VERSION)
    cues=sorted(set(map(float,cues)))
    eligible=[t for t in cues if 0.12 <= t <= duration-0.12]
    base=dict(screen_version=SCREEN_VERSION,planned_cues=cues,evaluable_cues=eligible,
              excluded_boundary_cues=[t for t in cues if t not in eligible],limitation=LIMITATION,
              criteria=dict(tolerance_seconds=0.08,minimum_precision=0.8,minimum_precision_at_full_recall=0.75,minimum_recall=0.8,maximum_shift_fraction=0.05))
    # A missing alignment must not silently join nonconsecutive frames or create peaks.
    if curves['fps'] < 20 or curves['aligned_fraction'] != 1 or len(eligible) < 3 or not curves['curves']:
        return dict(base,status='inconclusive',reason='Need >=20 fps, continuous camera alignment and >=3 interior cues')
    scores={}
    for label,values in curves['curves'].items():
        if len(values) != len(curves['times']) or not np.all(np.isfinite(values)):
            return dict(base,status='inconclusive',reason='Invalid motion curve')
        events=peaks(curves['times'],values)
        observed=match(eligible,events,0.08)
        shifts=np.arange(1,200)*duration/200
        fraction=(1+sum(match(eligible,[(e+float(shift))%duration for e in events],0.08)['f1'] >= observed['f1']-1e-9 for shift in shifts))/200
        criteria=base['criteria']
        precision_floor=(criteria['minimum_precision_at_full_recall'] if observed['recall'] == 1
                         else criteria['minimum_precision'])
        aligned=(observed['precision'] >= precision_floor and observed['recall'] >= criteria['minimum_recall'] and
                 observed['median_absolute_offset_seconds'] is not None and observed['median_absolute_offset_seconds'] <= 0.08)
        phase_distinct = fraction <= 0.05
        scores[label]=dict(events=events,**observed,phase_shift_fraction_as_good_or_better=fraction,
                           alignment_passed=aligned,phase_discrimination_passed=phase_distinct,screening_passed=aligned and phase_distinct)
    return dict(base,status='measured',alignment_passed=all(s['alignment_passed'] for s in scores.values()),
                phase_discrimination_passed=all(s['phase_discrimination_passed'] for s in scores.values()),
                screen_passed=all(s['screening_passed'] for s in scores.values()),subjects=scores)


def apply_beat_roles(report, subjects):
    """Keep all measurements and let requested performers determine beat acceptance."""
    if report.get('status') != 'measured' or not any('beat_role' in s for s in subjects):
        return report
    scores = report['subjects']
    roles = {s['label']: s.get('beat_role', 'required') for s in subjects}
    if set(scores) != set(roles) or any(r not in ('required', 'supporting') for r in roles.values()):
        raise ValueError('Beat roles must cover the measured subjects.')
    required = [scores[label] for label, role in roles.items() if role == 'required']
    if not required:
        raise ValueError('At least one required performer must be measured.')
    return dict(report, subjects={k: dict(v, beat_role=roles[k]) for k, v in scores.items()},
                alignment_passed=all(s['alignment_passed'] for s in required),
                phase_discrimination_passed=all(s['phase_discrimination_passed'] for s in required),
                screen_passed=all(s['screening_passed'] for s in required))


def measure(frames, fps, subjects, cues):
    # The graph gate validates Gemma localization before calling this function.
    if not subjects or len({s['label'] for s in subjects}) != len(subjects):
        raise ValueError('Distinct localized subjects are required.')
    if isinstance(fps,bool) or not isinstance(fps,(int,float)) or not math.isfinite(fps) or fps < 20 or len(frames) < 10:
        return dict(status='inconclusive',reason='Insufficient video sampling',screen_version=SCREEN_VERSION)
    try:
        curves=foreground_curves(frames,fps,subjects)
    except ValueError as error:
        return dict(status='inconclusive',reason=str(error),screen_version=SCREEN_VERSION)
    return dict(apply_beat_roles(assess_curves(curves,cues), subjects), measurements=curves)


def verify_audio_export(video, reference):
    """Verify mux timing against exact assembled PCM, not musical choreography."""
    import av
    import numpy as np
    from scipy.signal import correlate, correlation_lags
    def mono(path):
        resampler=av.AudioResampler(format='fltp',layout='mono',rate=8000)
        arrays=[]
        with av.open(str(path)) as container:
            for frame in container.decode(audio=0):
                arrays.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            arrays.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        return np.concatenate(arrays).astype(np.float64) if arrays else np.empty(0)
    x,y=mono(video),mono(reference)
    if min(len(x),len(y)) < 800 or abs(len(x)-len(y)) > 400:
        return dict(passed=False,reason='Missing or mismatched export audio duration')
    x-=np.mean(x);y-=np.mean(y)
    if np.linalg.norm(x) < 1e-8 or np.linalg.norm(y) < 1e-8:
        return dict(passed=False,reason='Silent audio cannot establish alignment')
    correlations=correlate(x,y,mode='full',method='fft')
    lags=correlation_lags(len(x),len(y),mode='full');allowed=np.abs(lags)<=800
    lag=int(lags[allowed][np.argmax(correlations[allowed])])
    a,b=(x[lag:],y) if lag>=0 else (x,y[-lag:])
    size=min(len(a),len(b));a,b=a[:size],b[:size]
    coefficient=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    return dict(passed=bool(abs(lag/8000)<=0.04 and coefficient>=0.95),lag_seconds=lag/8000,
                waveform_correlation=coefficient,reference='exact assembled source PCM windows',
                limitation='Export alignment only; original beat-grid correctness and visual beat sync are separate.')
