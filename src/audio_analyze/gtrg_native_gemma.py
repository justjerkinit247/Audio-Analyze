"""Reuse the existing ComfyUI Gemma checkpoint. Never downloads or converts weights.
Installation requires a successful local two-image inference; otherwise no source edits.
Uses the original live package already extracted on the workstation.
"""
from pathlib import Path
import argparse, base64, hashlib, importlib.util, io, json, os, shutil, socket, subprocess, sys, tempfile, time, uuid

MODEL = 'gemma3:12b'
CHECKPOINT = 'gemma_3_12B_it_fp4_mixed.safetensors'
BRIDGE = 'ComfyUI_AudioAnalyze_RenderBridge'
ORCH = 'ComfyUI_AudioAnalyze_Orchestration'
DEFAULT_COMFY = Path.home() / 'Downloads/ComfyUI-Setup/ComfyUI_windows_portable/ComfyUI'
DEFAULT_REPO = Path(__file__).resolve().parents[2]


def checkpoint(comfy):
    found = [p for p in (comfy/'models').rglob(CHECKPOINT) if p.is_file()]
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one existing {CHECKPOINT}; found {found}. No download attempted.')
    p=found[0]
    with p.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<100_000_000: raise RuntimeError('Invalid safetensors header')
        raw=f.read(n)
    data=json.loads(raw)
    keys=[k for k in data if k!='__metadata__']
    if not keys or not any('vision_model' in k or 'vision_tower' in k for k in keys):
        raise RuntimeError('Existing checkpoint has no identifiable vision tower. Cannot perform image review with it.')
    end=max(v['data_offsets'][1] for k,v in data.items() if k!='__metadata__')
    if 8+n+end != p.stat().st_size: raise RuntimeError('Incomplete checkpoint: file size differs from tensor offsets.')
    return p, hashlib.sha256(raw).hexdigest()


def bind_native_images(clip, prompt, images):
    """Bridge the legacy single-image tokenizer without editing ComfyUI itself.

    Use native single-image preprocessing for each image, then insert its
    descriptor into the corresponding unbound placeholder of the full prompt.
    """
    kwargs=dict(skip_template=True,min_length=1)
    marker=262144
    tokens=clip.tokenize(prompt,**kwargs)
    def groups(value):
        if isinstance(value,dict):
            for item in value.values():
                yield from groups(item)
        elif isinstance(value,list):
            if value and all(isinstance(t,tuple) and len(t)>=2 for t in value):
                yield value
            else:
                for item in value:
                    yield from groups(item)
    slots=[]
    for group in groups(tokens):
        for index,token in enumerate(group):
            if isinstance(token[0],int) and token[0]==marker:
                slots.append((group,index))
    if len(slots)!=len(images):
        raise RuntimeError(f'Native Gemma placeholder count mismatch: expected {len(images)}, got {len(slots)}; tokenizer={type(clip.tokenizer).__name__}')
    for (group,index),image in zip(slots,images):
        # Both the older and newer Gemma tokenizer accept the singular image input.
        single=clip.tokenize(prompt, image=image, **kwargs)
        descriptors=[t[0] for g in groups(single) for t in g
                     if isinstance(t[0],dict) and t[0].get('type')=='image']
        if len(descriptors)!=1 or descriptors[0].get('data') is None:
            raise RuntimeError('Native single-image preprocessing did not return exactly one image descriptor.')
        group[index]=(descriptors[0],)+group[index][1:]
    count=sum(isinstance(t[0],dict) and t[0].get('type')=='image' for g in groups(tokens) for t in g)
    if count!=len(images):
        raise RuntimeError('Native Gemma image binding count mismatch.')
    print(f'Native Gemma image bindings: {count}/{len(images)}',flush=True)
    return tokens


def guard_quant_capabilities(mm, torch):
    """Process-local compatibility for explicit CPU devices only.

    ComfyUI's capability helpers may query CUDA properties even when the
    selected device is CPU. Do not advertise unsupported native FP4/FP8.
    Preserve the original backend behavior for CUDA and default devices.
    """
    from functools import wraps
    def protect(original):
        @wraps(original)
        def checked(device=None):
            if device is not None and torch.device(device).type == 'cpu':
                return False
            return original(device)
        return checked
    for name in ('supports_nvfp4_compute', 'supports_mxfp8_compute', 'supports_fp8_compute'):
        original = getattr(mm, name, None)
        if callable(original):
            setattr(mm, name, protect(original))


def native_worker(comfy, request, response):
    # Direct native inference, not a nested ComfyUI queue request. No HTTP server.
    payload=json.loads(request.read_text(encoding='utf-8'))
    model,header=checkpoint(comfy)
    os.chdir(comfy)
    sys.path.insert(0,str(comfy))
    sys.argv=[str(comfy/'main.py'),'--novram','--disable-pinned-memory','--disable-dynamic-vram','--disable-async-offload','--reserve-vram','2']
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    import comfy.model_management as mm
    guard_quant_capabilities(mm, torch)
    # Avoid the --lowvram default choosing CPU for the entire text encoder.
    # Keep checkpoint weights initially on CPU; ComfyUI manages GPU offload.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in embedded Python; cannot verify the GTX 1070 inference path.')
    gpu=mm.get_torch_device()
    cpu=torch.device('cpu')
    clip=comfy.sd.load_clip(ckpt_paths=[str(model)], model_options={
        'load_device':gpu, 'offload_device':cpu, 'initial_device':cpu})
    actual=clip.patcher.load_device
    print(f'Native Gemma execution device: {actual}; offload: {clip.patcher.offload_device}',flush=True)
    print(f'Native NVFP4 compute supported: {mm.supports_nvfp4_compute(actual)}',flush=True)
    if torch.device(actual).type != 'cuda':
        raise RuntimeError('ComfyUI selected CPU despite requested CUDA execution; inspect encoder dtype/device compatibility. No source edits.')
    if not callable(getattr(clip,'generate',None)) or not callable(getattr(clip,'decode',None)):
        raise RuntimeError('Installed ComfyUI lacks native text generation support.')
    system=[]; user=[]; images=[]
    for msg in payload.get('messages',[]):
        role=msg.get('role'); content=str(msg.get('content',''))
        if role=='system':system.append(content)
        elif role=='user':user.append(content)
        else:raise ValueError('Native backend supports system and user messages only.')
        for encoded in msg.get('images',[]):
            with Image.open(io.BytesIO(base64.b64decode(encoded,validate=True))) as source:
                pixels=np.asarray(ImageOps.exif_transpose(source).convert('RGB'),dtype=np.float32)/255
            images.append(torch.from_numpy(pixels).unsqueeze(0))
    if not user:raise ValueError('Missing user prompt')
    schema=payload.get('format')
    if schema:
        user.append('Return only one valid JSON object, without Markdown. '+('JSON schema: '+json.dumps(schema,ensure_ascii=False,separators=(',',':')) if isinstance(schema,dict) else ''))
    prompt=('<start_of_turn>system\n'+'\n'.join(system or ['You are a precise visual assistant.'])+'<end_of_turn>\n<start_of_turn>user\n'+'\n'.join(['<image_soft_token>']*len(images))+'\n'+'\n'.join(user)+'<end_of_turn>\n<start_of_turn>model\n')
    tokens=bind_native_images(clip,prompt,images)
    opts=payload.get('options') or {}
    length=int(opts.get('num_predict',700))
    if not 1<=length<=4096:raise ValueError('Invalid output token budget')
    temp=float(opts.get('temperature',0.1))
    start=time.monotonic()
    with torch.inference_mode():
        ids=clip.generate(tokens,do_sample=temp>0,max_length=length,temperature=max(temp,0.01),seed=42)
        content=clip.decode(ids).strip()
    if not content:raise RuntimeError('Native Gemma produced empty text')
    result={'model':MODEL,'backend':'comfyui_native','checkpoint':str(model),'checkpoint_header_sha256':header,'image_count':len(images),'execution_device':str(actual),'offload_device':str(clip.patcher.offload_device),'done':True,'message':{'role':'assistant','content':content},'inference_seconds':round(time.monotonic()-start,3)}
    response.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')


def native_chat(payload, timeout=600, comfy=None):
    """Called by the existing repository client in its existing local workers."""
    comfy=Path(comfy or os.environ.get('GTRG_COMFY_NATIVE_ROOT',str(DEFAULT_COMFY))).resolve()
    if payload.get('model')!=MODEL:raise ValueError('Unexpected model selection')
    python=comfy.parent/'python_embeded/python.exe'
    if not python.is_file():raise FileNotFoundError(python)
    checkpoint(comfy)
    with tempfile.TemporaryDirectory(prefix='gtrg-native-gemma-') as tmp:
        request=Path(tmp)/'request.json';response=Path(tmp)/'response.json'
        request.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
        env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONUTF8='1')
        # Do not inherit the repository's Python module path into embedded Python.
        env.pop('PYTHONPATH',None)
        cmd=[str(python),str(Path(__file__).resolve()),'--native-worker','--comfy',str(comfy),'--request',str(request),'--response',str(response)]
        try:
            p=subprocess.run(cmd,cwd=comfy,env=env,timeout=max(600,int(timeout)),capture_output=True,text=True,encoding='utf-8',errors='replace')
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Native Gemma exceeded its inference timeout; no model downloaded.') from exc
        if p.returncode or not response.is_file():
            raise RuntimeError('Native Gemma failed (no model downloaded):\n'+(p.stdout+'\n'+p.stderr)[-6000:])
        result=json.loads(response.read_text(encoding='utf-8'))
        if result.get('model')!=MODEL or result.get('backend')!='comfyui_native' or result.get('done') is not True:
            raise RuntimeError('Incorrect or incomplete native inference receipt')
        return result


def vision_check(comfy):
    from PIL import Image
    def image(color):
        out=io.BytesIO();Image.new('RGB',(224,224),color).save(out,format='PNG')
        return base64.b64encode(out.getvalue()).decode('ascii')
    # Non-identical images and an answer not present in the question.
    payload={'model':MODEL,'messages':[{'role':'user','content':'Name the dominant color of the first image and of the second image. Return JSON with keys first and second; each value a single English color word.','images':[image((255,0,0)),image((0,0,255))]}],'format':'json','options':{'temperature':0,'num_predict':64}}
    print('Checking the existing local checkpoint with two images. No download.',flush=True)
    result=native_chat(payload,timeout=900,comfy=comfy)
    content=result['message']['content'].strip()
    if content.startswith('```'):content=content.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    answer=json.loads(content)
    if str(answer.get('first','')).lower().strip()!='red' or str(answer.get('second','')).lower().strip()!='blue' or result['image_count']!=2:
        raise RuntimeError('Two-image visual check did not pass: '+repr(answer)+'. No source files changed.')
    print('NATIVE GEMMA VISION VERIFIED:',answer,flush=True)
    return result


def install(repo,comfy,package):
    # Avoid touching active runtime, especially while a prior installer is running.
    try:
        with socket.create_connection(('127.0.0.1',8188),timeout=2):raise RuntimeError('Close ComfyUI first.')
    except (ConnectionRefusedError,TimeoutError):pass
    installer=package/'Install-GTRG-Live.py'
    if not installer.is_file():raise FileNotFoundError('Extract the previously downloaded GTRG-Gemma12B-Live.zip first: '+str(installer))
    spec=importlib.util.spec_from_file_location('_existing_live_installer',installer)
    prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    source=repo/'src/audio_analyze';custom=comfy/'custom_nodes';bridge=custom/BRIDGE;orch=custom/ORCH
    client=source/'local_ai_client.py';adapter=source/'gtrg_native_gemma.py'
    if not client.is_file():raise FileNotFoundError(client)
    # Always prove actual inference first. The old vision_check (which pulls Ollama) is NEVER called.
    receipt=vision_check(comfy)
    current=client.read_text(encoding='utf-8-sig')
    if 'from .gtrg_native_gemma import native_chat' not in current:
        prior.check_repair(comfy)
    paths=[bridge/'pipeline_worker.py',bridge/'nodes.py',bridge/'phase4/continuation.py',orch/'nodes.py',source/'asmo_generation_feedback.py',source/'ltx_filename_hint_expander.py',source/'ltx_seed_image_analyzer.py',client,bridge/'pipeline.py']
    originals={};changes={}
    def edit(p,old,new,s):
        if new in s:return s
        if s.count(old)!=1:raise RuntimeError('Unexpected source version in '+str(p)+': '+old[:100])
        return s.replace(old,new,1)
    for p in paths:
        raw=p.read_bytes();enc='utf-8-sig' if raw.startswith(b'\xef\xbb\xbf') else 'utf-8';old=raw.decode(enc);nl='\r\n' if '\r\n' in old else '\n';s=old.replace('\r\n','\n');t=s.replace('gemma3:4b',MODEL)
        if p==client:
            anchor='    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:\n'
            t=edit(p,anchor,anchor+'        if self.config.model == "gemma3:12b":\n            try:\n                from .gtrg_native_gemma import native_chat\n                return native_chat(payload, self.config.timeout_seconds)\n            except (RuntimeError, ValueError, OSError, TimeoutError) as exc:\n                raise LocalAIError(str(exc)) from exc\n',t)
            for a,b in [('timeout_seconds: int = 240','timeout_seconds: int = 600'),('"LOCAL_AI_TIMEOUT_SECONDS", "240"','"LOCAL_AI_TIMEOUT_SECONDS", "600"'),('or "240"','or "600"'),('timeout_seconds = 240','timeout_seconds = 600')]:t=t.replace(a,b)
            h='    def health_check(self) -> dict[str, Any]:\n'
            t=edit(p,h,h+'        if self.config.model == "gemma3:12b":\n            from .gtrg_native_gemma import checkpoint, DEFAULT_COMFY\n            try:\n                path, header = checkpoint(DEFAULT_COMFY)\n            except (RuntimeError, OSError, ValueError) as exc:\n                return {"ok": False, "provider": "comfyui_native", "model": self.config.model, "error": str(exc)}\n            return {"ok": True, "provider": "comfyui_native", "model": self.config.model, "checkpoint": str(path), "models": [{"name": self.config.model}], "checkpoint_header_sha256": header, "inference_verified": False}\n',t)
        if p==bridge/'pipeline_worker.py':
            t=t.replace('timeout_seconds=180','timeout_seconds=600')
            # Preserve audit checks while reporting the real backend and file.
            marker="diagnostic=dict(action=action,provider='ollama',model='gemma3:12b',endpoint=client.config.base_url,"
            previous="diagnostic=dict(action=action,provider='ollama',model=response['model'],requested_model=client.config.model,endpoint=client.config.base_url,"
            new="diagnostic=dict(action=action,provider=response['backend'],model=response['model'],requested_model=client.config.model,endpoint=response['checkpoint'],checkpoint_header_sha256=response['checkpoint_header_sha256'],"
            if previous in t:t=edit(p,previous,new,t)
            else:t=edit(p,marker,new,t)
            t=edit(p,"provider='ollama',model='gemma3:12b',audit_path=str(diagnostic_path))","provider=response['backend'],model=response['model'],checkpoint=response['checkpoint'],checkpoint_header_sha256=response['checkpoint_header_sha256'],audit_path=str(diagnostic_path))",t)
            t=edit(p,"prepared['prompt_audit']=audit","prepared['prompt_audit']=audit\n            prepared['provider']=response['backend']\n            prepared['model']=response['model']",t)
        if p==bridge/'nodes.py':
            t=edit(p,"subjects=prepared['subjects'], provider='ollama', model='gemma3:12b'","subjects=prepared['subjects'], provider=prepared['provider'], model=prepared['model']",t)
            if "GEMMA MODEL:" not in t:
                t=edit(p,'proof=f"\\n\\nGEMMA PROMPT PROOF\\nPrevious SHA256:', 'proof=f"\\n\\nGEMMA MODEL: {audit.get(\'model\', \'unknown\')}\\nGEMMA PROMPT PROOF\\nPrevious SHA256:',t)
        if p==bridge/'pipeline.py':
            marker='def call_worker(plan, action, **options):\n'
            t=edit(p,marker,marker+'    if action in {"asmo_prepare", "asmo_retry", "asmo_review"}:\n        import comfy.model_management as mm\n        mm.unload_all_models()\n        mm.soft_empty_cache()\n',t)
        if p==bridge/'phase4/continuation.py':
            marker='        plan = core.run_worker(inputs, **options)'
            t=edit(p,marker,'        # Release cached video models before native Gemma uses the same GPU.\n        import comfy.model_management as mm\n        mm.unload_all_models()\n        mm.soft_empty_cache()\n'+marker,t)
        compile(t,str(p),'exec')
        if t!=s:originals[p]=raw;changes[p]=t.replace('\n',nl).encode(enc)
    # The installed adapter uses the same script, not an extra server or custom node.
    adapter_text=Path(__file__).read_text(encoding='utf-8').replace("DEFAULT_COMFY = Path.home() / 'Downloads/ComfyUI-Setup/ComfyUI_windows_portable/ComfyUI'",'DEFAULT_COMFY = Path('+repr(str(comfy))+')',1)
    compile(adapter_text,str(adapter),'exec')
    adapter_data=adapter_text.encode('utf-8')
    if not adapter.exists() or adapter.read_bytes()!=adapter_data:
        if adapter.exists() and 'def native_worker(' not in adapter.read_text(encoding='utf-8-sig'):raise RuntimeError('Existing unrelated adapter preserved')
        originals[adapter]=adapter.read_bytes() if adapter.exists() else None;changes[adapter]=adapter_data
    backup=Path(tempfile.mkdtemp(prefix='GTRG-NativeGemma-Recovery-'));mapping={}
    for i,(p,b) in enumerate(originals.items()):
        name=f'{i:02d}-{p.name}';mapping[name]={'path':str(p),'existed':b is not None}
        if b is not None:(backup/name).write_bytes(b)
    (backup/'sources.json').write_text(json.dumps(mapping,indent=2),encoding='utf-8')
    written=[]
    try:
        for p,b in changes.items():
            expected=originals[p]
            if (p.read_bytes() if p.exists() else None)!=expected:raise RuntimeError('Source changed during installation: '+str(p))
            prior.atom(p,b);written.append(p)
        receipt.update(requested_model=MODEL,returned_model=MODEL,vision_response_received=True,description='Two-image color recognition passed',model_download_bytes=0)
        prior.RUN='gtrg-native-gemma12b-v14'
        prior.stage(repo,comfy,receipt)
    except BaseException:
        for p in reversed(written):
            if originals[p] is None:p.unlink(missing_ok=True)
            else:prior.atom(p,originals[p])
        raise
    print('NATIVE GEMMA INTEGRATED. No additional model weights downloaded.')
    print('Recovery:',backup)
    print('Open the installed LIVE workflow in ComfyUI. The end-to-end reel is not yet verified.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--comfy',type=Path,default=DEFAULT_COMFY);ap.add_argument('--repo',type=Path,default=DEFAULT_REPO)
    ap.add_argument('--package',type=Path,default=Path.home()/'Documents/GTRG-Gemma12B-Live')
    ap.add_argument('--native-worker',action='store_true');ap.add_argument('--request',type=Path);ap.add_argument('--response',type=Path)
    args=ap.parse_args()
    if args.native_worker:native_worker(args.comfy.resolve(),args.request.resolve(),args.response.resolve())
    else:install(args.repo.resolve(),args.comfy.resolve(),args.package.resolve())

if __name__=='__main__':main()
