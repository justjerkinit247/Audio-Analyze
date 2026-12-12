import math
import pytest
from audio_analyze import asmo_beat_feedback as beat


def curve(events, duration=4):
    times=[(i-0.5)/25 for i in range(1,int(duration*25))]
    values=[1.0 if any(abs(t-e)<0.001 for e in events) else 0.0 for t in times]
    return dict(fps=25,duration=duration,aligned_fraction=1.0,times=times,curves={'performer':values})


def test_one_event_cannot_cover_two_cues_and_shift_is_not_sync():
    assert beat.match([0.2,0.25],[0.22],0.08)['matches']==1
    assert beat.match([0.2,0.6],[0.35,0.75],0.08)['matches']==0


def test_irregular_aligned_accents_pass_and_shifted_or_frozen_fail():
    pytest.importorskip('scipy')
    cues=[0.26,0.82,1.58,2.42,3.22]
    assert beat.assess_curves(curve(cues),cues)['screen_passed'] is True
    assert beat.assess_curves(curve([c+0.16 for c in cues]),cues)['screen_passed'] is False
    assert beat.assess_curves(curve([]),cues)['screen_passed'] is False


def test_every_subject_must_pass_not_just_one():
    pytest.importorskip('scipy')
    cues=[0.26,0.82,1.58,2.42,3.22];c=curve(cues)
    c['curves']['other']=[0]*len(c['times'])
    assert beat.assess_curves(c,cues)['screen_passed'] is False


@pytest.mark.parametrize('cues',[[],[0,0.05,3.95],[float('nan'),0.4,0.8],[True,0.4,0.8],[-1,0.4,0.8]])
def test_no_evidence_or_invalid_targets_is_inconclusive(cues):
    assert beat.assess_curves(curve([]),cues)['status']=='inconclusive'


def test_missing_alignment_never_joins_discontinuous_samples():
    c=curve([]);c['aligned_fraction']=0.99
    assert beat.assess_curves(c,[0.3,0.7,1.2])['status']=='inconclusive'


def test_nan_motion_is_not_a_pass():
    c=curve([]);c['curves']['performer'][0]=float('nan')
    assert beat.assess_curves(c,[0.3,0.7,1.2])['status']=='inconclusive'
