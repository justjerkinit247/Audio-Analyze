from pathlib import Path
import json

import pytest

from audio_analyze.asmo_generation_feedback import (
    decide, decide_generation, measure_subject_motion, record_observation, retry_decision, validate_preparation,
)


BEAT_PASS=dict(status='measured',screen_version=1,screen_passed=True)

SUBJECTS=[dict(label='performer',box=[0.3,0.2,0.7,0.85],confidence=0.95)]


def metrics(moving):
    return dict(status='measured',subjects=[dict(label='performer',moving=moving)],median_camera_translation_fraction=0)


def critic(moving,confidence=0.9,camera_only=False):
    return dict(subjects=[dict(label='performer',body_motion=moving,present_in_all_frames=True,identity_preserved=True,anatomy_stable=True)],
                confidence=confidence,camera_only=camera_only,background_stable=True,camera_consistent=True,prompt_matches_requested_action=True,action_direction_consistent=True)


def test_static_actor_rejected_even_if_gemma_says_moving():
    assert decide(metrics(False),critic(True))['decision']=='retry'


def test_background_pixels_cannot_overrule_gemma_static_body_review():
    assert decide(metrics(True),critic(False))['decision']=='retry'
    assert decide(metrics(True),critic(True,camera_only=True))['decision']=='retry'


def test_uncertainty_and_missing_subject_review_do_not_pass():
    assert decide(metrics(True),critic(True,confidence=0.5))['decision']=='inconclusive'
    assert decide(metrics(True),dict(subjects=[],confidence=0.9,camera_only=False))['decision']=='inconclusive'
    assert decide(dict(status='inconclusive'),critic(True))['decision']=='inconclusive'


def test_both_measurement_and_gemma_required_for_acceptance():
    assert decide(metrics(True),critic(True))['decision']=='accept'


def test_initial_attempt_counts_toward_hard_retry_limit():
    v=dict(decision='retry')
    assert retry_decision(v,1,2)=='retry'
    assert retry_decision(v,2,2)=='failed_attempt_limit'
    assert retry_decision(dict(decision='inconclusive'),1,2)=='review_required'
    with pytest.raises(ValueError): retry_decision(v,1,100)


def test_bad_gemma_localization_never_uses_center_fallback():
    with pytest.raises(ValueError): validate_preparation(dict(positive='A person steps forward and raises both arms from the first frames.',subjects=[]))
    with pytest.raises(ValueError): validate_preparation(dict(positive='A person steps forward and raises both arms from the first frames.',subjects=[dict(SUBJECTS[0],confidence=0.3)]))


def test_measured_failures_enter_existing_asmo_memory_once(tmp_path):
    kwargs=dict(event_id='run-1-attempt-1',run_id='run1',clip_index=1,
        verdict=dict(decision='retry',reasons=['frozen_subjects']),metrics=metrics(False),recipe=dict(strategy='motion_first',cfg=1))
    assert record_observation(tmp_path,**kwargs)['status']=='recorded'
    assert record_observation(tmp_path,**kwargs)['status']=='already_recorded'
    negative=json.loads((tmp_path/'memory/asmo_negative_prompt_memory.json').read_text())
    assert negative['issue_counts']['frozen_subjects']==1
    assert 'frozen foreground subjects' in negative['term_counts']
    # Real failures reach the original memory-bank files, not a synthetic scorecard.
    bank=tmp_path/'asmo_memory_bank/failure_patterns.jsonl'
    if not bank.exists():
        from audio_analyze.asmo_memory_bank import memory_root
        bank=memory_root(tmp_path)/'failure_patterns.jsonl'
    rows=[json.loads(line) for line in bank.read_text().splitlines()]
    assert len(rows)==1 and rows[0]['provenance']=='measured_subject_motion_with_gemma_review'
    assert not (tmp_path/'active/review/human_scorecard.json').exists()


def test_inconclusive_measurement_does_not_teach_a_failure(tmp_path):
    record_observation(tmp_path,event_id='unknown',run_id='r',clip_index=1,
                       verdict=dict(decision='inconclusive'),metrics={},recipe={})
    assert not (tmp_path/'memory/asmo_negative_prompt_memory.json').exists()
    saved=json.loads((tmp_path/'memory/generation_motion_learning.json').read_text())
    assert saved['recipes']=={}


def test_actual_subject_motion_records_success_separately(tmp_path):
    record_observation(tmp_path,event_id='moving',run_id='r',clip_index=1,
                       verdict=decide_generation(metrics(True),critic(True),BEAT_PASS),metrics=metrics(True),recipe=dict(cfg=1))
    saved=json.loads((tmp_path/'memory/generation_motion_learning.json').read_text())
    assert next(iter(saved['recipes'].values()))['accepted']==1
    assert not (tmp_path/'memory/asmo_negative_prompt_memory.json').exists()


def test_foreground_flow_rejects_camera_only_and_sees_body_motion():
    cv2=pytest.importorskip('cv2')
    np=pytest.importorskip('numpy')
    rng=np.random.default_rng(42)
    base=rng.integers(0,220,(160,160,3),dtype=np.uint8)
    cv2.rectangle(base,(49,35),(110,135),(40,150,210),-1)
    cv2.line(base,(60,60),(98,110),(255,255,255),5)
    camera=[]
    for shift in range(0,9,2):
        camera.append(cv2.warpAffine(base,np.float32([[1,0,shift],[0,1,0]]),(160,160),borderMode=cv2.BORDER_REFLECT))
    measured=measure_subject_motion(camera,SUBJECTS)
    assert measured['status']=='measured'
    assert not measured['subjects'][0]['moving']
    moving=[]
    for shift in range(0,13,3):
        frame=base.copy()
        cv2.rectangle(frame,(49,35),(110,135),(40,150,210),-1)
        cv2.line(frame,(60,60+shift),(98,110-shift),(255,255,255),5)
        moving.append(frame)
    measured=measure_subject_motion(moving,SUBJECTS)
    assert measured['status']=='measured' and measured['subjects'][0]['moving']


@pytest.mark.parametrize('field,reason', [('present_in_all_frames','subject_not_preserved'),
    ('identity_preserved','subject_not_preserved'),('anatomy_stable','anatomy_unstable')])
def test_moving_subject_with_bad_continuity_is_rejected(field,reason):
    review=critic(True)
    review['subjects'][0][field]=False
    verdict=decide(metrics(True),review)
    assert verdict['decision']=='retry' and reason in verdict['reasons']


def test_camera_drift_cannot_be_overruled_by_gemma():
    assert decide(dict(metrics(True),median_camera_translation_fraction=0.06),critic(True))['decision']=='retry'


def test_background_warping_rejects_otherwise_moving_clip():
    assert decide(metrics(True),dict(critic(True),background_stable=False))['reasons']==['background_unstable']


def test_missing_quality_fields_and_camera_measurement_fail_closed():
    review=critic(True)
    del review['subjects'][0]['anatomy_stable']
    assert decide(metrics(True),review)['decision']=='inconclusive'
    m=metrics(True);del m['median_camera_translation_fraction']
    assert decide(m,critic(True))['decision']=='inconclusive'


def test_motion_only_winner_cannot_enter_memory(tmp_path):
    with pytest.raises(ValueError,match='quality gate'):
        record_observation(tmp_path,event_id='legacy',run_id='r',clip_index=1,
                           verdict=dict(decision='accept'),metrics=metrics(True),recipe={})


def test_only_current_quality_winners_for_exact_seed_are_reused():
    from audio_analyze.asmo_generation_feedback import eligible_winners
    good=dict(decision='accept',verdict=decide_generation(metrics(True),critic(True),BEAT_PASS),recipe=dict(seed_image_sha256='seed'))
    memory=dict(events=dict(good=good,legacy=dict(good,verdict={}),quarantined=dict(good,quarantined=True),other=dict(good,recipe=dict(seed_image_sha256='other'))))
    assert eligible_winners(memory,'seed')==[good]


def test_quality_failure_teaches_distortion_not_frozen_subjects(tmp_path):
    verdict=decide(metrics(True),dict(critic(True),background_stable=False))
    record_observation(tmp_path,event_id='warped',run_id='r',clip_index=1,verdict=verdict,metrics=metrics(True),recipe={})
    memory=json.loads((tmp_path/'memory/asmo_negative_prompt_memory.json').read_text())
    assert memory['issue_counts']['background_unstable']==1
    assert not memory['issue_counts'].get('frozen_subjects')


def test_quality_reassessment_does_not_reuse_legacy_event_id(tmp_path):
    root=tmp_path/'memory';root.mkdir()
    (root/'generation_motion_learning.json').write_text(json.dumps(dict(version=1,events={'same-media':dict(decision='accept')},recipes={})))
    result=record_observation(tmp_path,event_id='same-media',run_id='r',clip_index=1,
                              verdict=dict(decision='retry',reasons=['background_unstable']),metrics=metrics(True),recipe={})
    assert result['status']=='recorded'
    saved=json.loads((root/'generation_motion_learning.json').read_text())
    assert saved['events']['same-media']['decision']=='accept'
    assert saved['events']['quality-v2:beat-v1:same-media']['decision']=='retry'


def test_timing_is_a_separate_veto_and_unknown_is_not_a_failure():
    assert decide_generation(metrics(True),critic(True),dict(status='inconclusive'))['decision']=='inconclusive'
    beat=dict(status='measured',screen_version=1,screen_passed=False,subjects={'performer':{'recall':0}})
    verdict=decide_generation(metrics(True),critic(True),beat)
    assert verdict['decision']=='retry' and verdict['reasons']==['beat_sync_mismatch']
    assert verdict['beat_feedback']['subjects']['performer']['recall']==0
    assert decide_generation(metrics(True),None,beat)['decision']=='inconclusive'
    assert decide_generation(metrics(True),None,BEAT_PASS)['decision']=='inconclusive'
    assert decide_generation(metrics(True),dict(critic(True),background_stable=False),BEAT_PASS)['decision']=='retry'


def test_legacy_quality_winner_without_timing_cannot_be_learned(tmp_path):
    with pytest.raises(ValueError):
        record_observation(tmp_path,event_id='old',run_id='r',clip_index=1,
                           verdict=decide(metrics(True),critic(True)),metrics=metrics(True),recipe={})


def test_beat_failure_teaches_timing_without_inventing_frozen_subjects(tmp_path):
    beat=dict(status='measured',screen_version=1,screen_passed=False)
    v=decide_generation(metrics(True),critic(True),beat)
    record_observation(tmp_path,event_id='offbeat',run_id='r',clip_index=1,verdict=v,metrics=metrics(True),recipe={})
    m=json.loads((tmp_path/'memory/asmo_negative_prompt_memory.json').read_text())
    assert m['issue_counts']['beat_sync_mismatch']==1
    assert not m['issue_counts'].get('frozen_subjects')


def test_all_review_findings_survive_a_timing_failure(tmp_path):
    review=dict(critic(True),background_stable=False,reason='The background bends',suggested_correction='Keep the background fixed')
    beat=dict(status='measured',screen_version=1,screen_passed=False)
    v=decide_generation(metrics(True),review,beat)
    assert v['decision']=='retry' and set(v['reasons'])=={'background_unstable','beat_sync_mismatch'}
    record_observation(tmp_path,event_id='both',run_id='r',clip_index=1,verdict=v,metrics=metrics(True),recipe={})
    memory=json.loads((tmp_path/'memory/generation_motion_learning.json').read_text())
    assert next(iter(memory['events'].values()))['verdict']['local_ai_review']['suggested_correction']=='Keep the background fixed'
    assert decide_generation(metrics(True),review,dict(status='inconclusive'))['decision']=='inconclusive'


def test_prompt_change_distinguishes_real_wording_from_cosmetic_edits():
    from audio_analyze.asmo_generation_feedback import prompt_change
    assert not prompt_change('Raise both hands.', '  RAISE both hands!')['wording_changed']
    audit=prompt_change('Raise both hands.', 'Lower both hands.')
    assert audit['wording_changed'] and audit['positive_sha256']!=audit['previous_sha256']
    assert '-Raise both hands.' in audit['diff'] and '+Lower both hands.' in audit['diff']


def test_render_receipt_requires_exact_saved_gemma_response(tmp_path):
    from audio_analyze.asmo_generation_feedback import prompt_change,verify_prompt_audit
    path=tmp_path/'audit.json';positive='Both people lift their hands on each planned accent.'
    audit=dict(prompt_change('Old action.',positive),audit_path=str(path))
    path.write_text(json.dumps(dict(parsed=dict(positive=positive),prompt_audit=audit)),encoding='utf-8')
    prepared=dict(positive=positive,prompt_audit=audit)
    assert verify_prompt_audit(prepared)['prompt_sha256']==audit['positive_sha256']
    with pytest.raises(ValueError): verify_prompt_audit(dict(prepared,positive=positive+' Extra movement.'))
    with pytest.raises(ValueError): verify_prompt_audit(dict(positive=positive))


def test_reversing_the_requested_action_cannot_pass_as_improvement():
    v=decide_generation(metrics(True),dict(critic(True),prompt_matches_requested_action=False,action_direction_consistent=False),BEAT_PASS)
    assert v['decision']=='retry' and 'motion_intent_mismatch' in v['reasons']
    c=critic(True);del c['action_direction_consistent']
    assert decide_generation(metrics(True),c,BEAT_PASS)['decision']=='inconclusive'
