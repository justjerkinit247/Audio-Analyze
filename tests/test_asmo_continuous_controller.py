import copy
import json
from pathlib import Path

import pytest

from audio_analyze import asmo_continuous_controller as loop


def node(kind, **inputs):
    return dict(class_type=kind, inputs=inputs)


@pytest.fixture
def graph():
    return {
        '1':node('AAOInputs'), '2':node('AAOBuildPlan',inputs=['1',0],provider='ollama',run_revision=0),
        '3':node('AAOValidatePlan',plan=['2',0]),
        '150':node('AAOBeatTimeline',plan=['3',0]),
        '151':node('AAOSceneBatch',plan=['150',2],batch_revision=0),
        '4':node('AAOSceneRenderInputs',plan=['151',0],prompt_mode='asmo_motion'),
        '102':node('RandomNoise',noise_seed=1),
        '6':node('CLIPTextEncode',text=['4',1]),
        '95':node('LTXVImgToVideo',positive=['6',0]),
        '69':node('LTXVConditioning',positive=['95',0]),
        '99':node('CFGGuider',positive=['69',0]),
        '8':node('VAEDecode',samples=['102',0],seed=['4',0],guider=['99',0]),
        '160':node('AAOASMOMotionLoop',images=['8',0],render_context=['4',7],seed_image=['4',0],max_attempts=['151',1]),
        '152':node('AAORecordClip',images=['160',0],render_context=['160',1]),
        '153':node('AAOAssembleReel',clips=['152',0]),
        '154':node('AAOCalibrateSync',run=['153',0]),
        '155':node('AAOFeedback',run=['154',0]),
        '156':node('AAONextPlan',run=['155',0]),
    }


class FakeAPI:
    def __init__(self, root):
        self.root=root;self.sent=[];self.history={};self.busy=False;self.error=None

    def get(self, route):
        if route=='queue': return dict(queue_running=[['foreign']] if self.busy else [],queue_pending=[])
        return self.history

    def submit(self, graph, client_id):
        self.sent.append(copy.deepcopy(graph))
        if self.error: raise self.error
        number=len(self.sent);ident=f'prompt-{number}'
        run_id=f'run-{number}';root=self.root/f'run-{number}';root.mkdir()
        clip=root/'clip.mp4';clip.write_bytes(b'clip')
        reel=root/'assembled/reel.mp4';reel.parent.mkdir();reel.write_bytes(b'reel')
        scenes=[dict(clip_index=1,prompt_text='[AUDIO_TIMING]t\n[MOTION_PROMPT]m\n[NEGATIVE_PROMPT]n')]
        completed=dict(status='complete',audio_alignment=dict(passed=True),output_mp4=str(reel),reel_sha256=loop.digest(reel),
            plan=dict(run_id=run_id,plan=dict(results=scenes)),clips=[dict(clip_index=1,path=str(clip),sha256=loop.digest(clip),
                asmo_review=dict(decision='accept',verdict=dict(review_policy='local_gemma_every_candidate',quality_gate_version=2,quality_passed=True,beat_screen_version=1,beat_screen_passed=True)))])
        loop.write_json(root/'completed_run.json',completed)
        plan=dict(run_id=f'next-{number}',plan_reuse_allowed=False,results=scenes)
        path=root/'next/validated_plan.json';loop.write_json(path,plan)
        bundle=dict(plan=plan,run_id=plan['run_id'],parent_run_id=run_id,plan_path=str(path),plan_sha256=loop.digest(path))
        bundle_path=root/'next/next_plan_bundle.json';loop.write_json(bundle_path,bundle)
        self.history[ident]=dict(status=dict(status_str='success',completed=True),
            outputs={'153':dict(text=[str(reel)]),'156':dict(text=[json.dumps(dict(bundle_path=str(bundle_path)))] )})
        return dict(prompt_id=ident,node_errors={})


def controller(tmp_path,graph,**options):
    api=FakeAPI(tmp_path)
    c=loop.Controller(graph,tmp_path/'session',api,**options)
    return c,api


def test_ready_state_never_submits_until_explicit_start(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.tick();c.tick()
    assert not api.sent and c.state['phase']=='ready'


def test_bounded_passes_feed_verified_next_plan_and_refresh_inputs(tmp_path,graph):
    c,api=controller(tmp_path,graph,max_passes=2)
    c.command('g');c.tick();c.tick();c.tick()
    assert c.done and c.state['completed']==2 and len(api.sent)==2
    assert isinstance(api.sent[0]['3']['inputs']['plan'],list)
    assert api.sent[1]['3']['inputs']['plan']['run_id']=='next-1'
    assert '2' not in api.sent[1]
    assert api.sent[0]['151']['inputs']['batch_revision']!=api.sent[1]['151']['inputs']['batch_revision']
    assert api.sent[0]['102']['inputs']['noise_seed']!=api.sent[1]['102']['inputs']['noise_seed']
    assert all(g['160']['inputs']['max_attempts']==2 for g in api.sent)


def test_pause_and_resume_wait_for_current_pass(tmp_path,graph):
    c,api=controller(tmp_path,graph,max_passes=2)
    c.command('g');c.tick();c.command('p');c.tick()
    assert c.state['phase']=='paused' and len(api.sent)==1
    c.command('g');c.tick();c.tick()
    assert c.done and len(api.sent)==2


def test_stop_finishes_own_active_pass_without_new_submission(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick();c.command('q');c.tick()
    assert c.done and c.state['completed']==1 and len(api.sent)==1


def test_time_budget_blocks_next_pass(tmp_path,graph):
    now=[0]
    c,api=controller(tmp_path,graph,clock=lambda:now[0],max_minutes=1)
    c.command('g');c.tick();now[0]=61;c.tick()
    assert c.done and len(api.sent)==1 and c.state['reason']=='time budget reached'


def test_foreign_queue_is_never_interrupted_or_joined(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    api.busy=True;c.command('g');c.tick()
    assert not api.sent and c.state['phase']=='waiting_for_queue'
    api.busy=False;c.tick();assert len(api.sent)==1


def test_failed_or_uncertain_asmo_stops_outer_loop(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick()
    api.history['prompt-1']['status']=dict(status_str='error',completed=False,
        messages=[['execution_error',dict(exception_message='ASMO review_required')]])
    c.tick()
    assert c.done and c.state['phase']=='blocked' and len(api.sent)==1


def test_motion_only_acceptance_cannot_advance_loop(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick()
    path=tmp_path/'run-1/completed_run.json';completed=loop.read_json(path)
    completed['clips'][0]['asmo_review']['verdict']={}
    loop.write_json(path,completed);c.tick()
    assert c.done and 'quality acceptance' in c.state['reason'] and len(api.sent)==1


def test_corrupted_next_plan_cannot_advance_loop(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick()
    (tmp_path/'run-1/next/validated_plan.json').write_text('{}');c.tick()
    assert c.done and 'stale' in c.state['reason'] and len(api.sent)==1


def test_lost_submission_response_is_never_blindly_retried(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    api.error=TimeoutError('response lost');c.command('g');c.tick();c.tick()
    assert c.done and c.state['phase']=='submission_unknown' and len(api.sent)==1


def test_recipe_prunes_duplicated_next_generation(graph):
    graph['200']=node('AAOFeedback',run=['156',0]);graph['201']=node('AAONextPlan',run=['200',0])
    recipe,ids=loop.prepare_recipe(graph)
    assert ids['terminal']=='156' and '201' not in recipe


def test_cycles_and_quality_bypass_are_rejected(graph):
    broken=copy.deepcopy(graph);broken['152']['inputs']['images']=['8',0]
    with pytest.raises(ValueError,match='ASMO gate'): loop.prepare_recipe(broken)
    broken=copy.deepcopy(graph);broken['3']['inputs']['plan']=['156',0]
    with pytest.raises(ValueError,match='cycle'): loop.prepare_recipe(broken)


def test_cloud_nodes_and_providers_are_rejected(graph):
    graph['2']['inputs']['provider']='openai'
    with pytest.raises(ValueError,match='local Ollama'): loop.prepare_recipe(graph)


def test_duplicate_controller_lease_is_blocked(tmp_path):
    with loop.SessionLease(tmp_path/'lock'):
        with pytest.raises(RuntimeError,match='already running'):
            with loop.SessionLease(tmp_path/'lock'): pass
    with loop.SessionLease(tmp_path/'lock'): pass


@pytest.mark.parametrize('url',['https://example.com','http://example.com:8188','http://user:pass@localhost:8188'])
def test_server_must_be_local(url):
    with pytest.raises(ValueError): loop.LocalAPI(url)


def test_cli_two_passes_through_real_local_http(tmp_path,graph,monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    api=FakeAPI(tmp_path)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def reply(self,data):
            body=json.dumps(data).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self): self.reply(api.get(self.path.lstrip('/')))
        def do_POST(self):
            assert self.path=='/prompt'
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.reply(api.submit(body['prompt'],body['client_id']))
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    path=tmp_path/'graph.json';loop.write_json(path,graph)
    monkeypatch.setattr(loop.time,'sleep',lambda _:None)
    monkeypatch.setattr(loop.signal,'signal',lambda *args:None)
    monkeypatch.setattr(loop,'console_key',lambda:None)
    try:
        result=loop.main(['--graph',str(path),'--server',f'http://127.0.0.1:{server.server_port}',
                          '--output-dir',str(tmp_path/'runtime'),'--max-passes','2','--start'])
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
    assert result==0 and len(api.sent)==2
    current=loop.read_json(tmp_path/'runtime/current-session.json')
    state=loop.read_json(current['status'])
    assert state['phase']=='finished' and state['completed']==2


def test_quality_only_acceptance_cannot_advance_without_timing(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick()
    path=tmp_path/'run-1/completed_run.json';completed=loop.read_json(path)
    del completed['clips'][0]['asmo_review']['verdict']['beat_screen_passed']
    loop.write_json(path,completed);c.tick()
    assert c.done and c.state['phase']=='blocked' and len(api.sent)==1


def test_unverified_audio_stops_controller_before_next_plan(tmp_path,graph):
    c,api=controller(tmp_path,graph)
    c.command('g');c.tick()
    path=tmp_path/'run-1/completed_run.json';completed=loop.read_json(path)
    del completed['audio_alignment'];loop.write_json(path,completed);c.tick()
    assert c.done and 'audio' in c.state['reason'] and len(api.sent)==1


def test_swapped_prompt_wire_is_blocked_before_any_submission(tmp_path,graph):
    graph['6']['inputs']['text']=['4',2]
    with pytest.raises(ValueError,match='Gemma scene output 1'): controller(tmp_path,graph)


def test_controlled_comparison_preserves_noise_seed_but_refreshes_batch(tmp_path,graph):
    c,api=controller(tmp_path,graph,max_passes=1,randomize_noise=False)
    c.command('g');c.tick()
    assert api.sent[0]['102']['inputs']['noise_seed']==graph['102']['inputs']['noise_seed']
    assert api.sent[0]['151']['inputs']['batch_revision']!=graph['151']['inputs']['batch_revision']
