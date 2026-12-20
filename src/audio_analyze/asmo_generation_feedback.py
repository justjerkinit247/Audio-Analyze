"""Measured subject-motion feedback for ASMO's bounded local generation loop.

This learns prompt/recipe outcomes, not model weights. Machine observations are
kept separate from human scorecards and cannot certify beat accuracy or anatomy.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import os
import time

FROZEN_TERMS = ['frozen foreground subjects', 'static lead subjects', 'background-only motion',
                'camera movement without subject movement', 'unchanging body pose']
QUALITY_GATE_VERSION = 2
MAX_CAMERA_TRANSLATION_FRACTION = 0.02
BEAT_CRITERIA = dict(tolerance_seconds=0.08, minimum_precision=0.8, minimum_recall=0.8, maximum_shift_fraction=0.05)
QUALITY_TERMS = {
    'motion_intent_mismatch': ['wrong action direction', 'reversed subject roles', 'action contradicting the requested prompt'],
    'beat_sync_mismatch': ['off-beat body accents', 'motion accents missing planned taps'],
    'camera_motion_excessive': ['camera drift', 'unrequested camera movement', 'warped background'],
    'subject_not_preserved': ['disappearing subjects', 'merged people', 'changed subject identity'],
    'anatomy_unstable': ['deformed limbs', 'morphing bodies', 'melting clothing'],
    'background_unstable': ['warped background', 'melting scenery', 'broken spatial continuity'],
}


def validate_subjects(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 8:
        raise ValueError('Gemma must locate 1–8 foreground subjects; no center-box fallback.')
    result = []
    for subject in value:
        box = subject.get('box')
        confidence = subject.get('confidence')
        if not isinstance(box, list) or len(box) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box):
            raise ValueError('Subject boxes must contain four finite normalized coordinates.')
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1) or (x2-x1)*(y2-y1) < 0.005:
            raise ValueError('Subject box is invalid or too small.')
        if isinstance(confidence, bool) or not isinstance(confidence, (float, int)) or not 0.7 <= confidence <= 1:
            raise ValueError('Subject localization is uncertain; inspect the seed instead of assuming a region.')
        label = str(subject.get('label', '')).strip()
        if not label:
            raise ValueError('Every subject needs a label.')
        result.append(dict(label=label, box=[x1, y1, x2, y2], confidence=float(confidence)))
        if 'beat_role' in subject:
            role = subject['beat_role']
            if role not in ('required', 'supporting'):
                raise ValueError('Unknown beat role.')
            result[-1]['beat_role'] = role
            if role == 'supporting':
                accent = subject.get('accent')
                if not isinstance(accent, str) or not 1 <= len(accent.strip()) <= 150:
                    raise ValueError('Supporting subjects need a saved gesture.')
                result[-1]['accent'] = accent.strip()
    if all(s.get('beat_role') == 'supporting' for s in result):
        raise ValueError('Identify at least one performer carrying the requested action.')
    if len({s['label'] for s in result}) != len(result):
        raise ValueError('Gemma must assign a distinct label to every subject.')
    return result


def validate_preparation(data):
    positive = str(data.get('positive', '')).strip()
    if not 40 <= len(positive) <= 1200 or any(m in positive for m in ('[NEGATIVE_PROMPT]', '[SEED_IMAGE_DESCRIPTION]')):
        raise ValueError('Gemma must return a concise, motion-first positive prompt of 40–1200 characters.')
    return dict(positive=positive, subjects=validate_subjects(data.get('subjects')),
                provider='ollama', model='gemma3:4b')


def scene_cues(scene):
    cues = (scene.get('tap_sync') or {}).get('primary_sync_targets_relative_seconds')
    if cues is None:
        cues = (scene.get('sync_targets') or {}).get('clip_local_seconds', [])
    duration = float(scene['scene']['duration'])
    if not isinstance(cues, list) or any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
        or not 0 <= t <= duration for t in cues
    ):
        raise ValueError('Invalid scene-relative ASMO cue times.')
    return sorted(set(cues))


def planned_motion(scene):
    import re
    sections = re.split(r'\[([A-Z][A-Z0-9_]*)\]', scene.get('prompt_text', ''))
    return dict(zip(sections[1::2], sections[2::2])).get('MOTION_PROMPT', '').strip()


def timed_positive(data, labels, cues, action, source_motion=None):
    """Bind Gemma's own gesture for each subject to the validated scene clock."""
    body = source_motion or data['positive'].strip()
    if not cues:
        return body
    if action == 'asmo_prepare':
        if [s['label'].strip() for s in data['subjects']] != labels:
            raise ValueError('Gemma subject order changed during preparation.')
        accents = [s.get('accent') for s in data['subjects']]
    else:
        accents = data.get('accents')
    if not isinstance(accents, list) or len(accents) != len(labels) or any(
        not isinstance(a, str) or not a.strip() or len(a) > 150 for a in accents
    ):
        raise ValueError('Gemma must supply one short beat gesture per localized subject.')
    times = ', '.join(str(t) for t in cues)
    gestures = '. '.join(f"{label.replace('_', ' ')}: {accent.strip().rstrip('.')}"
                         for label, accent in zip(labels, accents))
    return f'{body} At {times} seconds, each subject accents the movement: {gestures}.'


# Production prompt contract: the language model authors movement, not the clock
# or the locked-camera instruction. Legacy receipts remain readable.
_CAMERA_LOCK = 'The camera remains locked off. Background geometry remains stable.'


def motion_body_for_feedback(positive):
    """Extract the old action for feedback without recycling compiled beat text."""
    import re
    body = re.split(r'\s+At\s+\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*\s+seconds,\s*each subject accents the movement\s*:',
                    str(positive), maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if body.endswith(_CAMERA_LOCK):
        body = body[:-len(_CAMERA_LOCK)].rstrip()
    return re.sub(r'^motion[- ]first render prompt\s*:\s*', '', body, flags=re.IGNORECASE).strip()


def _locked_action_body(value):
    import re
    if not isinstance(value, str):
        raise ValueError('Motion body must be text.')
    if re.search(r'\b(?:each subject accents the movement|seconds,\s*each subject)\b', value, re.I):
        raise ValueError('Return the action body only; ASMO compiles beat cues exactly once.')
    body = re.sub(r'^motion[- ]first render prompt\s*:\s*', '', value.strip(), flags=re.I)
    # Remove only a complete, explicitly locked-camera sentence. Never silently
    # discard a conflicting or mixed action/camera instruction.
    if body.endswith(_CAMERA_LOCK):
        body = body[:-len(_CAMERA_LOCK)].rstrip()
    clauses = re.split(r'(?<=[.!?])\s+|\n+', body)
    kept = []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if re.fullmatch(r'(?:the\s+)?camera\s+(?:remains|stays|is)\s+(?:completely\s+)?(?:locked(?:[ -]off)?|fixed|still|stationary|static|steady|motionless)(?:\s+throughout(?:\s+the\s+(?:clip|shot|scene))?)?[.!]?', clause, re.I):
            continue
        if re.fullmatch(r'(?:a\s+)?(?:locked[ -]off|fixed|stationary|static)\s+camera[.!]?', clause, re.I):
            continue
        scan = re.sub(r'\b(?:look(?:s|ing)?|gaz(?:e|es|ing)|star(?:e|es|ing)|fac(?:e|es|ing)|turn(?:s|ing)?)\s+(?:(?:directly|straight)\s+)?(?:(?:at|towards?|through|past|into|away from)\s+)?(?:the\s+)?camera\b', '', clause, flags=re.I)
        if re.search(r'\bcameras?\b|\b(?:zoom (?:in|out)|pan (?:left|right|up|down)|dolly (?:in|out)|tracking shot|handheld shot|push-in|pull-back|orbit shot)\b', scan, re.I):
            raise ValueError('Locked-camera contract: return subject action only, without camera motion or ambiguous camera directions.')
        kept.append(clause)
    body = ' '.join(kept).strip()
    if not body or not re.search(r'\w', body) or any(marker in body for marker in ('[NEGATIVE_PROMPT]', '[SEED_IMAGE_DESCRIPTION]')):
        raise ValueError('Missing valid subject action body.')
    return body.rstrip('.') + '.'


def compile_motion_positive(data, labels, cues, action, source_motion=None):
    """Compile one locked-camera action and exactly one deterministic cue block.

    Structural validation is not a proof of semantic correctness; the existing
    visual review remains mandatory. The authoritative initial scene/shot action
    is never silently rewritten. Continuations use current-seed motion wording.
    """
    import re
    if action not in ('asmo_prepare', 'asmo_retry') or not labels or len(set(labels)) != len(labels):
        raise ValueError('Invalid motion compiler action or subject identities.')
    body = _locked_action_body(data.get('positive'))
    if not cues:
        return body + ' ' + _CAMERA_LOCK
    if any(isinstance(t, bool) or not isinstance(t, (float, int)) or not math.isfinite(t) or t < 0 for t in cues) or list(cues) != sorted(set(cues)):
        raise ValueError('Invalid motion compiler cue clock.')
    if action == 'asmo_prepare':
        if [s['label'].strip() for s in data['subjects']] != labels:
            raise ValueError('Gemma subject order changed during preparation.')
        accents = [s.get('accent') for s in data['subjects']]
    else:
        accents = data.get('accents')
    normalized = lambda value: re.sub(r'[\W_]+', '', value.casefold())
    identities = {normalized(label) for label in labels}
    if not isinstance(accents, list) or len(accents) != len(labels) or any(
        not isinstance(a, str) or not a.strip() or len(a) > 150 or
        not normalized(a) or normalized(a) in identities or
        re.search(r'\bcameras?\b|\b(?:zoom (?:in|out)|pan (?:left|right|up|down)|dolly (?:in|out)|tracking shot|each subject accents the movement)\b', a, re.I)
        for a in accents
    ):
        raise ValueError('Supply one actual visible subject gesture per identity, not a label, camera instruction or repeated cue block.')
    times = ', '.join(f'{t:.6f}'.rstrip('0').rstrip('.') or '0' for t in cues)
    gestures = '. '.join(f"{label.replace('_', ' ')}: {accent.strip().rstrip('.')}" for label, accent in zip(labels, accents))
    return f'{body} {_CAMERA_LOCK} At {times} seconds, each subject accents the movement: {gestures}.'


def _legacy_v3_response(data, source_motion):
    """Reconstruct the action body solely for pre-freeze receipt verification."""
    import re
    body = _locked_action_body(data.get('positive'))
    if source_motion:
        # This field is the generated plan, never the operator's shot direction.
        # Drop standalone camera movement. Mixed camera/action clauses still
        # go through the strict validator so subject requirements survive.
        clauses = re.split(r'(?<=[.!?])\s+|\n+', source_motion.strip())
        retained = []
        for clause in clauses:
            # Split at independent actions before classifying the camera clause.
            # Keep the accompanying movement (including environmental movement).
            parts = re.split(r'\s*;\s*|,?\s+while\s+|,?\s+as\s+(?=(?:she|he|they|the)\b)|,?\s+and\s+(?=(?:she|he|they|the)\b)', clause, flags=re.I)
            if len(parts) > 1:
                clauses_to_keep = [part for part in parts if not re.match(
                    r'^\s*(?:the\s+)?camera\b', part, re.I)]
                if len(clauses_to_keep) != len(parts):
                    clause = '. '.join(clauses_to_keep)
            elif re.match(r'^\s*(?:the\s+)?camera\b', clause, re.I):
                continue
            if clause and clause.casefold().rstrip('.') not in body.casefold():
                retained.append(clause)
        if retained:
            body = _locked_action_body(' '.join([*retained, body]))
    return dict(data, positive=body)


def coordinate_retry_schema(labels):
    """Independent spatial retry contains no creative string generation fields."""
    if not labels or len(set(labels)) != len(labels) or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError('Coordinate retry needs unique subject identities.')
    return dict(type='object', required=['subjects'], additionalProperties=False,
        properties={'subjects':dict(type='array', minItems=len(labels), maxItems=len(labels),
            items=dict(type='object', required=['label','box'], additionalProperties=False,
                properties={'label':{'type':'string','enum':list(labels)},
                            'box':{'type':'array','minItems':4,'maxItems':4,
                                   'items':{'type':'number','minimum':0,'maximum':1000}}}))})


def reconciled_prompt_payload(diagnostic):
    """Reconstruct the box-only repair from its original and retry receipts."""
    raw = diagnostic.get('parsed', {})
    merged = diagnostic.get('coordinate_retry_merged')
    if merged is None:
        return raw
    previous = diagnostic.get('previous_diagnostics') or []
    if not previous:
        raise ValueError('Coordinate reconciliation is missing its original receipt.')
    original = json.loads(Path(previous[-1]).read_text(encoding='utf-8-sig'))['parsed']
    if original.get('subjects') is None or set(raw) != {'subjects'}:
        raise ValueError('Coordinate retry contains unexpected fields or lacks its original subjects.')
    labels = [s['label'] for s in original['subjects']]
    rows = raw['subjects']
    if any(set(s) != {'label','box'} for s in rows):
        raise ValueError('Coordinate retry changed non-spatial fields.')
    boxes = {s['label']:s['box'] for s in rows}
    if len(boxes) != len(rows) or len(set(labels)) != len(labels) or set(boxes) != set(labels):
        raise ValueError('Coordinate retry subject labels do not match.')
    expected = dict(original, subjects=[dict(s, box=boxes[s['label']]) for s in original['subjects']])
    if expected != merged:
        raise ValueError('Reconciled prompt changed non-spatial evidence.')
    return expected


def camera_motion_within_limit(metrics):
    value = metrics.get('median_camera_translation_fraction')
    return (metrics.get('status') == 'measured' and not isinstance(value, bool)
            and isinstance(value, (float, int)) and math.isfinite(value)
            and 0 <= value <= MAX_CAMERA_TRANSLATION_FRACTION)


def classify_beat_evidence(beat, labels):
    """Distinguish measured misalignment from insufficient phase discrimination.

    Keep the existing acceptance rule unchanged. A phase-only veto is uncertain,
    never an automatic acceptance or a negative training example by itself.
    Works on archived v1 receipts as well as newly emitted measurements.
    """
    if beat.get('status') != 'measured' or beat.get('screen_version') != 1:
        return 'unavailable'
    if beat.get('screen_passed') is True:
        return 'passed'
    scores = beat.get('subjects')
    criteria = beat.get('criteria')
    current_criteria = dict(BEAT_CRITERIA, minimum_precision_at_full_recall=0.75)
    if criteria not in (BEAT_CRITERIA, current_criteria) or not labels or not isinstance(scores, dict) or set(scores) != set(labels):
        return 'mismatch'
    # This branch can never grant acceptance: it only changes a quality-passing
    # candidate from automatic regeneration to explicit review.
    def number(value, low, high):
        return (not isinstance(value, bool) and isinstance(value, (float,int)) and math.isfinite(value) and low <= value <= high)
    relevant = [score for score in scores.values() if score.get('beat_role', 'required') == 'required']
    if not relevant:
        return 'mismatch'
    for score in relevant:
        precision_floor = criteria.get('minimum_precision_at_full_recall', 0.8) if score.get('recall') == 1 else 0.8
        if not (number(score.get('precision'), precision_floor, 1) and number(score.get('recall'), 0.8, 1)
                and number(score.get('median_absolute_offset_seconds'), 0, 0.08)
                and number(score.get('phase_shift_fraction_as_good_or_better'), 0, 1)):
            return 'mismatch'
    if any(s['phase_shift_fraction_as_good_or_better'] > 0.05 for s in relevant):
        return 'phase_ambiguous'
    return 'mismatch'


def measure_subject_motion(frames, subjects):
    """Residual optical flow inside subject boxes after robust camera alignment."""
    import cv2
    import numpy as np
    subjects = validate_subjects(subjects)
    if len(frames) < 3:
        raise ValueError('At least three ordered video samples are required.')
    gray = [cv2.cvtColor(np.asarray(f, dtype=np.uint8), cv2.COLOR_RGB2GRAY) for f in frames]
    height, width = gray[0].shape
    if any(g.shape != (height, width) for g in gray):
        raise ValueError('Motion sample dimensions changed.')
    background = np.full((height, width), 255, np.uint8)
    bounds = []
    for subject in subjects:
        x1, y1, x2, y2 = subject['box']
        left, top, right, bottom = int(x1*width), int(y1*height), int(x2*width), int(y2*height)
        background[top:bottom, left:right] = 0
        # Inset the analysis region to reduce background at bounding-box edges.
        dx, dy = max(1, (right-left)//12), max(1, (bottom-top)//12)
        bounds.append((left+dx, top+dy, max(left+dx+1, right-dx), max(top+dy+1, bottom-dy)))
    rows = [[] for _ in subjects]
    aligned_windows = 0
    camera_pixels = []
    for previous, current in zip(gray, gray[1:]):
        points = cv2.goodFeaturesToTrack(previous, maxCorners=300, qualityLevel=0.01,
                                        minDistance=4, mask=background)
        if points is None or len(points) < 8:
            continue
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
        good = status.reshape(-1).astype(bool)
        if good.sum() < 8:
            continue
        transform, inliers = cv2.estimateAffinePartial2D(points[good], moved[good],
                    method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if transform is None or inliers is None or int(inliers.sum()) < 6:
            continue
        aligned = cv2.warpAffine(current, transform, (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        flow = cv2.calcOpticalFlowFarneback(previous, aligned, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude = np.linalg.norm(flow, axis=-1)
        camera_pixels.append(float(np.linalg.norm(transform[:, 2])))
        for i, (left, top, right, bottom) in enumerate(bounds):
            crop = magnitude[top:bottom, left:right]
            rows[i].append(dict(p90_pixels=float(np.percentile(crop, 90)),
                                moving_fraction=float(np.mean(crop > 0.75))))
        aligned_windows += 1
    if aligned_windows < max(2, (len(frames)-1)//2):
        return dict(status='inconclusive', reason='insufficient_background_camera_tracks', subjects=[], aligned_windows=aligned_windows)
    results = []
    for subject, samples in zip(subjects, rows):
        p90 = float(np.median([s['p90_pixels'] for s in samples]))
        fraction = float(np.median([s['moving_fraction'] for s in samples]))
        results.append(dict(label=subject['label'], p90_residual_pixels=p90,
                            moving_fraction=fraction, moving=p90 >= 0.75 and fraction >= 0.03))
    return dict(status='measured', subjects=results, aligned_windows=aligned_windows,
                median_camera_translation_pixels=float(np.median(camera_pixels)),
                median_camera_translation_fraction=float(np.median(camera_pixels))/width,
                method='background_affine_compensated_foreground_optical_flow')


def decide(metrics, critic):
    if metrics.get('status') != 'measured':
        return dict(decision='inconclusive', reasons=[metrics.get('reason', 'measurement_failed')])
    confidence = critic.get('confidence')
    verdicts = critic.get('subjects')
    expected = [s['label'] for s in metrics['subjects']]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.7 <= confidence <= 1:
        return dict(decision='inconclusive', reasons=['Gemma motion review is uncertain'])
    if not isinstance(verdicts, list) or [s.get('label') for s in verdicts] != expected:
        return dict(decision='inconclusive', reasons=['Gemma did not review every localized subject in order'])
    if any(type(s.get('body_motion')) is not bool for s in verdicts) or type(critic.get('camera_only')) is not bool:
        return dict(decision='inconclusive', reasons=['Invalid Gemma motion-review fields'])
    frozen = [m['label'] for m, v in zip(metrics['subjects'], verdicts) if not m['moving'] or not v['body_motion']]
    if frozen or critic['camera_only']:
        return dict(decision='retry', reasons=['frozen_subjects'], frozen_subjects=frozen or expected)
    # This renderer explicitly requests a locked camera. Large camera drift must
    # not turn a moving/warping scene into a successful training example.
    drift = metrics.get('median_camera_translation_fraction')
    if isinstance(drift, bool) or not isinstance(drift, (int, float)) or not math.isfinite(drift) or drift < 0:
        return dict(decision='inconclusive', reasons=['Missing locked-camera measurement'])
    if drift > MAX_CAMERA_TRANSLATION_FRACTION:
        return dict(decision='retry', reasons=['camera_motion_excessive'], quality_gate_version=QUALITY_GATE_VERSION)
    fields = ('present_in_all_frames', 'identity_preserved', 'anatomy_stable')
    if any(type(v.get(field)) is not bool for v in verdicts for field in fields) or any(
            type(critic.get(field)) is not bool for field in ('background_stable', 'camera_consistent')):
        return dict(decision='inconclusive', reasons=['Missing seed-continuity quality review'])
    issues = []
    if any(not v['present_in_all_frames'] or not v['identity_preserved'] for v in verdicts):
        issues.append('subject_not_preserved')
    if any(not v['anatomy_stable'] for v in verdicts):
        issues.append('anatomy_unstable')
    if not critic['background_stable']:
        issues.append('background_unstable')
    if not critic['camera_consistent']:
        issues.append('camera_motion_excessive')
    if issues:
        return dict(decision='retry', reasons=issues, quality_gate_version=QUALITY_GATE_VERSION,
                    quality_reason=str(critic.get('reason', ''))[:2000])
    return dict(decision='accept', reasons=['foreground_motion_and_seed_continuity_observed'],
                quality_gate_version=QUALITY_GATE_VERSION, quality_passed=True,
                limitation='Sampled motion and continuity checks only; beat timing and perfect anatomy are not certified.')


def eligible_winners(memory, seed_hash):
    """Never teach a motion-only or explicitly quarantined acceptance as quality."""
    return [e for e in memory.get('events', {}).values()
            if e.get('decision') == 'accept' and not e.get('quarantined')
            and e.get('verdict', {}).get('quality_gate_version') == QUALITY_GATE_VERSION
            and e.get('verdict', {}).get('quality_passed') is True
            and (
                (e.get('verdict', {}).get('beat_screen_version') == 1
                 and e.get('verdict', {}).get('beat_screen_passed') is True
                 and e.get('verdict', {}).get('review_policy') == 'local_gemma_every_candidate'
                 and isinstance(e.get('verdict', {}).get('local_ai_review'), dict)
                 and e['verdict']['local_ai_review'].get('prompt_matches_requested_action') is True
                 and e['verdict']['local_ai_review'].get('action_direction_consistent') is True)
                or (e.get('verdict', {}).get('narrative_timing_version') == 1
                    and e.get('verdict', {}).get('narrative_timing_passed') is True
                    and e.get('verdict', {}).get('review_policy') == 'narrative_frame_evidence_v1'
                    and e.get('verdict', {}).get('narrative_review', {}).get('candidate_sha256')))
            and e.get('recipe', {}).get('seed_image_sha256') == seed_hash]


def decide_generation(metrics, critic, beat):
    """Quality and measured timing are independent vetoes; neither certifies improvement."""
    if critic is None:
        verdict = dict(decision='inconclusive', reasons=['local_gemma_review_unavailable'])
    else:
        verdict = decide(metrics, critic)
        intent_fields=('prompt_matches_requested_action','action_direction_consistent')
        if any(type(critic.get(field)) is not bool for field in intent_fields):
            verdict['decision']='inconclusive'
            verdict['reasons'].append('local_gemma_action_intent_review_missing')
        elif not all(critic[field] for field in intent_fields):
            if verdict['decision']=='accept': verdict.update(decision='retry',reasons=[])
            verdict['reasons'].append('motion_intent_mismatch')
    verdict['review_policy'] = 'local_gemma_every_candidate'
    verdict['local_ai_review'] = critic
    verdict['beat_screen_version'] = 1
    verdict['beat_screen_passed'] = beat.get('status') == 'measured' and beat.get('screen_passed') is True and beat.get('screen_version') == 1
    verdict['beat_feedback'] = {k: v for k, v in beat.items() if k != 'measurements'}
    verdict['motion_sync_verified'] = False
    verdict['beat_evidence_classification'] = classify_beat_evidence(beat, [s['label'] for s in metrics.get('subjects', [])])
    if beat.get('status') != 'measured' or beat.get('screen_version') != 1:
        verdict['decision'] = 'inconclusive'
        verdict['reasons'].append('beat_measurement_unavailable')
    elif not verdict['beat_screen_passed']:
        ambiguous = verdict['beat_evidence_classification'] == 'phase_ambiguous'
        if verdict['decision'] == 'accept':
            verdict['decision'] = 'inconclusive' if ambiguous else 'retry'
            verdict['reasons'] = []
        verdict['reasons'].append('beat_phase_ambiguous' if ambiguous else 'beat_sync_mismatch')
    return verdict


def prompt_change(previous, positive):
    """Exact text evidence plus a word comparison that ignores cosmetic changes."""
    import difflib
    import re
    words = lambda text: re.findall(r'\w+', text.casefold())
    return dict(previous_positive=previous, positive=positive,
                previous_sha256=hashlib.sha256(previous.encode('utf-8')).hexdigest(),
                positive_sha256=hashlib.sha256(positive.encode('utf-8')).hexdigest(),
                text_changed=previous != positive, wording_changed=words(previous) != words(positive),
                diff=''.join(difflib.unified_diff([s+'\n' for s in previous.splitlines()], [s+'\n' for s in positive.splitlines()],
                                               fromfile='previous-prompt', tofile='gemma-prompt')))


def verify_prompt_audit(prepared, scene=None):
    audit = prepared.get('prompt_audit') or {}
    positive = prepared['positive']
    path = Path(audit.get('audit_path', ''))
    if not path.is_file():
        raise ValueError('Missing Gemma prompt audit; rerun preparation before rendering.')
    diagnostic = json.loads(path.read_text(encoding='utf-8-sig'))
    digest = hashlib.sha256(positive.encode('utf-8')).hexdigest()
    parsed = reconciled_prompt_payload(diagnostic)
    expected = parsed.get('positive')
    if audit.get('composition') in ('subject_cues_v1', 'planned_motion_v2', 'production_motion_v3', 'production_motion_v4'):
        cues = audit['cue_seconds']
        labels = [subject['label'] for subject in prepared['subjects']]
        if scene is not None and cues != scene_cues(scene):
            raise ValueError('Render cue times differ from the validated scene.')
        if labels != audit.get('subject_labels') or parsed.get('positive') != prepared.get('motion_positive'):
            raise ValueError('Render subjects or motion text differ from the saved Gemma response.')
        source_motion = None
        if audit['composition'] == 'planned_motion_v2' or (audit['composition'] in ('production_motion_v3', 'production_motion_v4') and audit.get('source_motion') is not None):
            source_motion = audit['source_motion']
            if not source_motion or (scene is not None and source_motion != planned_motion(scene)):
                raise ValueError('Render action differs from the validated scene.')
        if audit['composition'] in ('production_motion_v3', 'production_motion_v4'):
            if validate_subjects(diagnostic.get('validated_subjects')) != prepared['subjects']:
                raise ValueError('Render geometry differs from the validated preparation.')
            if audit['action'] == 'asmo_prepare':
                evidence = parsed['subjects']
                if not diagnostic.get('source_shot_direction'):
                    evidence = [dict(row, box=[row['box'][1]/1000, row['box'][0]/1000, row['box'][3]/1000, row['box'][2]/1000]) for row in evidence]
                if validate_subjects(evidence) != prepared['subjects']:
                    raise ValueError('Render geometry differs from the reconciled spatial evidence.')
            response = _legacy_v3_response(parsed, source_motion) if audit['composition'] == 'production_motion_v3' else parsed
            expected = compile_motion_positive(response, labels, cues, audit['action'])
        else:
            expected = timed_positive(parsed, labels, cues, audit['action'], source_motion)
    if (audit.get('positive_sha256') != digest or audit.get('positive') != positive
            or diagnostic.get('prompt_audit') != audit or expected != positive):
        raise ValueError('Render prompt differs from the saved Gemma response.')
    return dict(prompt_sha256=digest, positive_sent_to_ltx=positive, gemma_audit_path=str(path),
                gemma_audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                previous_prompt_sha256=audit.get('previous_sha256'),wording_changed=audit.get('wording_changed'),
                cue_seconds=audit.get('cue_seconds'), subject_labels=audit.get('subject_labels'))


@contextmanager
def memory_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.generation_feedback.lock'
    deadline = time.monotonic()+10
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError('ASMO generation memory is busy; refusing an unlocked update.')
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def negative_candidate_issues(verdict):
    """Stable v1 mapping from recorded reject reasons to proposed prompt issues."""
    reasons = verdict.get('reasons')
    if not isinstance(reasons, list):
        return []
    issues = [issue for issue in reasons
              if isinstance(issue, str) and (issue in QUALITY_TERMS or issue == 'frozen_subjects')]
    if 'frozen_subjects' in issues:
        issues.append('motion_intent_mismatch')
    return issues


def record_observation(state_root, *, event_id, run_id, clip_index, verdict, metrics, recipe):
    """Idempotently feed actual generation outcomes into existing ASMO memory."""
    from . import asmo_memory_bank as bank
    from . import asmo_negative_prompt_memory as negatives
    state_root = Path(state_root)
    # Re-reviewing identical media under a stricter gate must not return an old
    # motion-only acceptance from the pre-quality ledger.
    narrative = verdict.get('review_policy') == 'narrative_frame_evidence_v1'
    gate_id = 'narrative-v1' if narrative else 'beat-v1'
    event_id = f'quality-v{QUALITY_GATE_VERSION}:{gate_id}:{event_id}'
    root = state_root/'memory'
    with memory_lock(root):
        path = root/'generation_motion_learning.json'
        memory = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else dict(version=1, events={}, recipes={})
        if event_id in memory['events']:
            return dict(status='already_recorded', memory_path=str(path))
        decision = verdict['decision']
        timing_valid = (verdict.get('narrative_timing_version') == 1
                        and verdict.get('narrative_timing_passed') is True
                        and verdict.get('narrative_review', {}).get('decision') == 'pass') if narrative else (
                            verdict.get('beat_screen_version') == 1
                            and verdict.get('beat_screen_passed') is True)
        if decision == 'accept' and (verdict.get('quality_gate_version') != QUALITY_GATE_VERSION
                                    or verdict.get('quality_passed') is not True
                                    or not timing_valid):
            raise ValueError('Cannot record a winning example without the current quality gate.')
        record = dict(event_id=event_id, run_id=run_id, clip_index=clip_index,
                      created_at_utc=datetime.now(timezone.utc).isoformat(), decision=decision,
                      provenance='measured_subject_motion_with_gemma_review', metrics=metrics,
                      verdict=verdict, recipe=recipe)
        bank.init_memory_bank(state_root)
        if decision == 'retry':
            existing = negatives.load_negative_prompt_memory(state_root)
            existing.setdefault('issue_terms', {}).setdefault('frozen_subjects', FROZEN_TERMS)
            for issue, terms in QUALITY_TERMS.items():
                existing['issue_terms'].setdefault(issue, terms)
            negatives.write_json(negatives.memory_path(state_root), existing)
            issues = negative_candidate_issues(verdict)
            packet = dict(session_id=run_id, scene_feedback=[dict(scene_id=clip_index,
                          detected_issues=issues, scores={})])
            result = negatives.update_negative_prompt_memory_from_feedback(
                state_root, packet, source_event_id=event_id)
            candidate = result['generation_candidate']
            if candidate is not None:
                record['negative_prompt_candidate'] = candidate
            bank.append_jsonl(bank.memory_root(state_root)/'failure_patterns.jsonl', record)
        elif decision == 'accept':
            bank.append_jsonl(bank.memory_root(state_root)/'winning_patterns.jsonl', record)
        if decision in ('accept', 'retry'):
            key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
            stats = memory['recipes'].setdefault(key, dict(recipe=recipe, accepted=0, rejected=0))
            stats['accepted' if decision == 'accept' else 'rejected'] += 1
        memory['events'][event_id] = record
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(memory, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temporary, path)
    return dict(status='recorded', decision=decision, memory_path=str(path))


def retry_decision(verdict, attempt, max_attempts):
    if not 1 <= attempt <= max_attempts <= 4:
        raise ValueError('ASMO allows 1–4 total attempts; initial render counts as attempt one.')
    if verdict['decision'] == 'accept':
        return 'accept'
    if verdict['decision'] == 'inconclusive':
        return 'review_required'
    return 'retry' if attempt < max_attempts else 'failed_attempt_limit'


def verify_positive_route(nodes, scene_source):
    guiders=[(ident,node) for ident,node in nodes.items() if node['class_type']=='CFGGuider']
    if len(guiders)!=1:
        raise ValueError('Prompt audit requires exactly one CFGGuider.')
    link=guiders[0][1]['inputs'].get('positive')
    route=[guiders[0][0]]
    while isinstance(link,list) and len(link)==2 and link[0] in nodes:
        ident,slot=link
        if ident in route: break
        route.append(ident);node=nodes[ident]
        if node['class_type']=='CLIPTextEncode':
            if slot!=0 or node['inputs'].get('text') != [scene_source,1]: break
            return dict(status='verified',positive_encoder=ident,route=route,source_node=scene_source,source_slot=1)
        if slot!=0 or node['class_type'] not in {'LTXVConditioning','LTXVImgToVideo','LTXVImgToVideoInplace','LTXAddVideoICLoRAGuide', 'LTXVAddGuide'}: break
        link=node['inputs'].get('positive')
    raise ValueError('Positive conditioning is not wired to Gemma scene output 1; refusing unverifiable render.')
