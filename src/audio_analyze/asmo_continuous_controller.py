"""Bounded local ComfyUI controller; reuses the existing ASMO graph and memory.

No model or provider calls are made here. Rendering requires an explicit --start
or pressing G in the console. Stop/pause let the active pass finish and never
interrupt another ComfyUI client's work.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.parse
import urllib.request
import uuid

LOCAL_NODES = {
    'AAOInputs', 'AAOBuildPlan', 'AAOValidatePlan', 'AAOSceneRenderInputs',
    'AAOSceneBatch', 'AAOBeatTimeline', 'AAOASMOMotionLoop', 'AAORecordClip',
    'AAOAssembleReel', 'AAOCalibrateSync', 'AAOFeedback', 'AAONextPlan',
    'AAOFinishScene', 'CLIPTextEncode', 'CheckpointLoaderSimple', 'CLIPLoader',
    'LTXVConditioning', 'LTXVPreprocess', 'LTXVImgToVideo', 'CFGGuider',
    'RandomNoise', 'SamplerCustomAdvanced', 'KSamplerSelect', 'ManualSigmas',
    'VAEDecode', 'VAEDecodeTiled', 'CreateVideo', 'SaveVideo',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def is_link(value):
    return (isinstance(value, list) and len(value) == 2
            and isinstance(value[0], str) and type(value[1]) is int)


def ancestors(graph, target):
    found, visiting = set(), set()
    def visit(ident):
        if ident in visiting:
            raise ValueError('Dependency cycle in source graph.')
        if ident in found:
            return
        if ident not in graph:
            raise ValueError(f'Missing source node {ident}.')
        visiting.add(ident)
        for value in graph[ident]['inputs'].values():
            if is_link(value):
                visit(value[0])
        visiting.remove(ident)
        found.add(ident)
    visit(target)
    return found


def prepare_recipe(graph, terminal=None, attempts=2):
    if type(attempts) is not int or not 1 <= attempts <= 4:
        raise ValueError('ASMO allows 1–4 attempts per pass.')
    terminals = [i for i, n in graph.items() if n['class_type'] == 'AAONextPlan']
    if terminal is None:
        terminals = [i for i in terminals if not any(
            graph[a]['class_type'] == 'AAONextPlan' for a in ancestors(graph, i) - {i})]
        if len(terminals) != 1:
            raise ValueError('Select one starting Next Plan node with --next-plan-node.')
        terminal = terminals[0]
    if terminal not in terminals or graph[terminal]['class_type'] != 'AAONextPlan':
        raise ValueError('The terminal must be a Next Plan node.')
    recipe = {i: copy.deepcopy(graph[i]) for i in ancestors(graph, terminal)}
    for node in recipe.values():
        if node['class_type'] not in LOCAL_NODES:
            raise ValueError(f'Unsupported local node: {node["class_type"]}.')
        if node['class_type'] == 'AAOBuildPlan' and node['inputs'].get('provider') != 'ollama':
            raise ValueError('The continuous controller requires the local Ollama provider.')
    entries = [i for i, n in recipe.items() if n['class_type'] == 'AAOValidatePlan']
    gates = [i for i, n in recipe.items() if n['class_type'] == 'AAOASMOMotionLoop']
    renderers = [i for i, n in recipe.items() if n['class_type'] == 'AAOSceneRenderInputs']
    reels = [i for i, n in recipe.items() if n['class_type'] == 'AAOAssembleReel']
    if not (len(entries) == len(gates) == len(renderers) == len(reels) == 1):
        raise ValueError('A recipe must contain one validated render path, ASMO gate, and reel.')
    gate = gates[0]
    if recipe[renderers[0]]['inputs'].get('prompt_mode') != 'asmo_motion':
        raise ValueError('The scene must use asmo_motion prompt mode.')
    from .asmo_generation_feedback import verify_positive_route
    verify_positive_route(recipe,renderers[0])
    recipe[gate]['inputs']['max_attempts'] = attempts
    for node in recipe.values():
        if node['class_type'] == 'AAORecordClip':
            if (node['inputs'].get('images') != [gate, 0]
                    or node['inputs'].get('render_context') != [gate, 1]):
                raise ValueError('Registered clips must pass through the ASMO gate.')
    return recipe, dict(terminal=terminal, entry=entries[0], gate=gate, reel=reels[0])


def validate_bundle(bundle):
    path = Path(bundle['plan_path'])
    if digest(path) != bundle['plan_sha256'] or read_json(path) != bundle['plan']:
        raise ValueError('Next plan is stale or changed on disk.')
    plan = bundle['plan']
    if plan.get('run_id') != bundle['run_id'] or plan.get('plan_reuse_allowed') is not False:
        raise ValueError('Next plan is missing fresh-run identity.')
    if not plan.get('results'):
        raise ValueError('Next plan has no scenes.')
    for scene in plan['results']:
        if not all(marker in scene.get('prompt_text', '') for marker in
                   ('[AUDIO_TIMING]', '[MOTION_PROMPT]', '[NEGATIVE_PROMPT]')):
            raise ValueError('Next plan is missing required prompt sections.')
    return bundle


def text_objects(history, node_id):
    for text in history.get('outputs', {}).get(node_id, {}).get('text', []):
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            yield value


def verify_completion(history, ids):
    status = history.get('status', {})
    if status.get('status_str') != 'success' or status.get('completed') is not True:
        errors = [m[1].get('exception_message', '') for m in status.get('messages', [])
                  if m[0] == 'execution_error']
        raise ValueError('ComfyUI stopped: ' + (errors[-1] if errors else str(status))[:3000])
    reports = list(text_objects(history, ids['terminal']))
    if not reports or not reports[-1].get('bundle_path'):
        raise ValueError('Next Plan did not publish a bundle; update the RenderBridge worker.')
    bundle = validate_bundle(read_json(reports[-1]['bundle_path']))
    reel_text = history.get('outputs', {}).get(ids['reel'], {}).get('text', [])
    if len(reel_text) != 1:
        raise ValueError('Expected exactly one complete reel.')
    reel = Path(reel_text[0])
    completed = read_json(reel.parent.parent / 'completed_run.json')
    if (completed.get('status') != 'complete' or Path(completed['output_mp4']) != reel
            or digest(reel) != completed.get('reel_sha256')):
        raise ValueError('Reel is incomplete or changed after assembly.')
    clips = completed.get('clips', [])
    if completed.get('audio_alignment', {}).get('passed') is not True:
        raise ValueError('Reel lacks verified source-audio export alignment.')
    expected = sorted(s['clip_index'] for s in completed['plan']['plan']['results'])
    if not clips or sorted(c['clip_index'] for c in clips) != expected:
        raise ValueError('Reel has incomplete or duplicate scenes.')
    for clip in clips:
        review = clip.get('asmo_review', {})
        verdict = review.get('verdict', {})
        narrative_timing = (verdict.get('review_policy') == 'narrative_frame_evidence_v1'
                            and verdict.get('narrative_timing_version') == 1
                            and verdict.get('narrative_timing_passed') is True
                            and verdict.get('narrative_review', {}).get('decision') == 'pass'
                            and review.get('narrative_timing_mode') == 'christmas_sequence_v1'
                            and verdict.get('narrative_review', {}).get('candidate_sha256') ==
                                review.get('render_prompt_receipt', {}).get('candidate_sha256'))
        beat_timing = (verdict.get('review_policy') == 'local_gemma_every_candidate'
                       and verdict.get('beat_screen_version') == 1
                       and verdict.get('beat_screen_passed') is True)
        if (review.get('decision') != 'accept' or verdict.get('quality_gate_version') != 2
                or verdict.get('quality_passed') is not True
                or not (beat_timing or narrative_timing)):
            raise ValueError('A clip lacks current ASMO quality acceptance; stopping the loop.')
        if digest(clip['path']) != clip.get('sha256'):
            raise ValueError('A registered clip changed after review.')
    if bundle.get('parent_run_id') != completed['plan']['run_id']:
        raise ValueError('Next plan does not belong to the completed pass.')
    return bundle, str(reel)


class LocalAPI:
    def __init__(self, url):
        parsed = urllib.parse.urlparse(url)
        if (parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1')
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('Only a local ComfyUI HTTP server is supported.')
        self.url = url.rstrip('/')

    def get(self, route):
        with urllib.request.urlopen(self.url + '/' + route, timeout=8) as response:
            return json.load(response)

    def submit(self, graph, client_id):
        request = urllib.request.Request(self.url + '/prompt',
            data=json.dumps(dict(prompt=graph, client_id=client_id)).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)


class SessionLease:
    """OS lock released even if the controller crashes; blocks duplicate runners."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a+b')
        if self.path.stat().st_size == 0:
            self.stream.write(b'0'); self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError('Another ASMO controller is already running.') from None
        return self

    def __exit__(self, *args):
        self.stream.close()


class Controller:
    def __init__(self, graph, output, api, max_passes=5, max_minutes=30, attempts=2,
                 terminal=None, clock=time.monotonic, randomize_noise=True):
        if type(max_passes) is not int or not 1 <= max_passes <= 1000:
            raise ValueError('Pass limit must be 1–1000.')
        if not isinstance(max_minutes, (int, float)) or not 0 < max_minutes <= 240:
            raise ValueError('Time budget must be greater than 0 and at most 240 minutes.')
        self.recipe, self.ids = prepare_recipe(graph, terminal, attempts)
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.api, self.clock = api, clock
        self.randomize_noise = randomize_noise
        self.max_passes, self.max_seconds = max_passes, max_minutes * 60
        self.started = None
        self.paused, self.stopping, self.done = True, False, False
        self.active = None; self.next_bundle = None; self.failures = 0
        self.state = dict(phase='ready', submitted=0, completed=0, max_passes=max_passes,
                          max_minutes=max_minutes, attempts_per_pass=attempts,
                          client_id='asmo-loop-' + uuid.uuid4().hex, recipe_nodes=len(self.recipe),
                          next_plan_node=self.ids['terminal'], active_prompt_id=None,
                          note='G: start/resume | P: pause after current pass | Q: stop after current pass. Time limit prevents new submissions; active work may finish later.')
        write_json(self.output/'recipe.json', self.recipe)
        self.update('ready')

    def update(self, phase, **values):
        changed = phase != self.state.get('phase')
        self.state.update(phase=phase, updated_at=time.time(), **values)
        write_json(self.output/'status.json', self.state)
        if changed:
            print(f'[{phase}] {self.state["completed"]}/{self.max_passes} passes complete'
                  + (': ' + str(values['reason']) if values.get('reason') else ''), flush=True)

    def command(self, command):
        command = command.lower()
        if command == 'g' and not self.stopping and not self.done:
            if self.started is None: self.started = self.clock()
            self.paused = False
        elif command == 'p':
            self.paused = True
        elif command == 'q':
            self.stopping = True

    def tick(self):
        if self.done:
            return
        expired = self.started is not None and self.clock() - self.started >= self.max_seconds
        if expired:
            self.stopping = True
        if self.active:
            try:
                history = self.api.get('history/' + self.active)
                self.failures = 0
            except Exception as error:
                self.failures += 1
                self.update('waiting_for_server', reason=str(error), active_prompt_id=self.active)
                if self.failures >= 10:
                    self.done = True
                    self.update('blocked', reason='Lost server connection; active prompt preserved. No further work submitted.')
                return
            if self.active not in history:
                phase = 'stopping_after_current_pass' if self.stopping else ('pausing_after_current_pass' if self.paused else 'rendering')
                self.update(phase)
                return
            entry = history[self.active]
            folder = self.output/f'pass-{self.state["submitted"]:03d}'
            write_json(folder/'history.json', entry)
            try:
                self.next_bundle, reel = verify_completion(entry, self.ids)
            except Exception as error:
                self.done = True
                self.update('blocked', reason=str(error), evidence=str(folder/'history.json'))
                return
            write_json(folder/'next-plan-bundle.json', self.next_bundle)
            self.active = None
            self.state['completed'] += 1
            self.update('accepted', active_prompt_id=None, last_reel=reel,
                        next_plan_path=self.next_bundle['plan_path'], evidence=str(folder/'history.json'))
        if self.stopping or self.state['submitted'] >= self.max_passes:
            self.done = True
            self.update('finished', reason='time budget reached' if expired else ('stop requested' if self.stopping else 'pass limit reached'))
            return
        if self.paused or self.started is None:
            self.update('paused' if self.started is not None else 'ready')
            return
        try:
            queue = self.api.get('queue')
            if queue.get('queue_running') or queue.get('queue_pending'):
                self.update('waiting_for_queue', reason='Other ComfyUI work is active; no pass submitted.')
                return
            graph = copy.deepcopy(self.recipe)
            if self.next_bundle:
                validate_bundle(self.next_bundle)
                graph[self.ids['entry']]['inputs']['plan'] = copy.deepcopy(self.next_bundle)
                graph = {i: graph[i] for i in ancestors(graph, self.ids['terminal'])}
            for node in graph.values():
                if node['class_type'] == 'RandomNoise' and self.randomize_noise:
                    node['inputs']['noise_seed'] = uuid.uuid4().int % (2**53)
                elif node['class_type'] == 'AAOBuildPlan':
                    node['inputs']['run_revision'] = uuid.uuid4().int % (2**31)
                elif node['class_type'] == 'AAOSceneBatch':
                    node['inputs']['batch_revision'] = uuid.uuid4().int % (2**31)
        except Exception as error:
            self.done = True; self.update('blocked', reason=str(error)); return
        folder = self.output/f'pass-{self.state["submitted"]+1:03d}'
        write_json(folder/'prompt.json', graph)
        self.update('submitting', pending_pass=self.state['submitted']+1)
        try:
            result = self.api.submit(graph, self.state['client_id'])
            if result.get('node_errors') or not result.get('prompt_id'):
                raise ValueError(str(result))
        except Exception as error:
            # A lost POST response can hide a successful submission. Never retry it.
            self.done = True
            self.update('submission_unknown', reason=str(error) + '; inspect queue before restarting. No resubmission attempted.')
            return
        self.active = result['prompt_id']
        self.state['submitted'] += 1
        write_json(folder/'submission.json', result)
        self.update('rendering', active_prompt_id=self.active)


def console_key():
    if not sys.stdin.isatty(): return None
    if os.name == 'nt':
        import msvcrt
        return msvcrt.getwch().lower() if msvcrt.kbhit() else None
    import select
    return sys.stdin.readline().strip().lower() if select.select([sys.stdin], [], [], 0)[0] else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', required=True)
    parser.add_argument('--server', default='http://127.0.0.1:8188')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--max-passes', type=int, default=5)
    parser.add_argument('--max-minutes', type=float, default=30)
    parser.add_argument('--attempts-per-pass', type=int, default=2)
    parser.add_argument('--next-plan-node')
    parser.add_argument('--keep-noise-seed', action='store_true',help='Preserve graph noise seeds for a controlled comparison; normal loops randomize them.')
    parser.add_argument('--start', action='store_true', help='Explicitly start local generation.')
    parser.add_argument('--check', action='store_true', help='Validate configuration without server calls or generation.')
    args = parser.parse_args(argv)
    root = Path(args.output_dir)
    if args.check:
        recipe, ids = prepare_recipe(read_json(args.graph), args.next_plan_node, args.attempts_per_pass)
        print(json.dumps(dict(status='ready', nodes=len(recipe), **ids, gpu_inference=False)))
        return 0
    with SessionLease(root/'controller.lock'):
        session = root/'sessions'/uuid.uuid4().hex[:12]
        controller = Controller(read_json(args.graph), session, LocalAPI(args.server),
                                args.max_passes, args.max_minutes, args.attempts_per_pass, args.next_plan_node,randomize_noise=not args.keep_noise_seed)
        write_json(root/'current-session.json', dict(session=str(session), status=str(session/'status.json')))
        print(f'ASMO CONTINUOUS CONTROLLER | {args.max_passes} passes | {args.max_minutes:g} minutes | '
              f'{args.attempts_per_pass} ASMO attempts/pass\nStatus: {session / "status.json"}\n'
              'Uses the local GPU and may slow other work. No paid APIs.\n'
              'G start/resume, P pause after current pass, Q stop after current pass.\n'
              'A running pass is allowed to finish beyond the time limit.', flush=True)
        signal.signal(signal.SIGINT, lambda *_: controller.command('q'))
        if args.start: controller.command('g')
        if not args.start and not sys.stdin.isatty():
            print('Prepared only. Use an interactive console or explicit --start to generate.')
            return 0
        while not controller.done:
            key = console_key()
            if key: controller.command(key)
            controller.tick()
            time.sleep(2)
        return 1 if controller.state['phase'] in ('blocked', 'submission_unknown') else 0


if __name__ == '__main__':
    raise SystemExit(main())
