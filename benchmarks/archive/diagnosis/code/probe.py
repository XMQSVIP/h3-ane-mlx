"""Run just the archived 22-frame VAE in one new process."""
import sys,os,time,hashlib,json,re,subprocess,contextlib
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from h3ane import paths
from h3ane.__main__ import exclusive
folder=Path(__file__).resolve().parent
name,kind=sys.argv[1:3]
assert kind in ('formal','experiment','fresh','native','subset')
dest=folder/(name+'.json')
assert not dest.exists()
dist=paths.HOME/'local/xiandao-h3'
history=Path.home()/'Library/Caches/h3-history'
sample=history/'H3-deploy-20261217/sample1'
exp=history/'H3-ANE-stack-20261217'
sys.path[:0]=[str(dist),str(paths.ENGINE),str(paths.ENGINE/'scripts')]
os.environ.update(H3_VAE_DTYPE='float16-mixed',H3_VAE_BATCH='1')
os.environ.pop('H3_VAE_DECODE_WHOLE',None)
import mlx.core as mx
from PIL import Image
import generate_staged as runner
from minimax_h3_mlx.vae_stream import load_compact_video_vae_streamed
from minimax_h3_mlx.video_vae import set_conv_time_chunk
from minimax_h3_mlx.stage_cache import load_stage_a
from xd_h3 import entry,runtime,decode,native
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def sw():return int(re.search(r'Swapouts:\s+(\d+)',subprocess.check_output(['vm_stat'],text=True))[1])
clock=time.perf_counter
waits=[]
loads=[]
unloads=[]
def traced_split():
    api=native.Split()
    original_load=api.load
    original_unload=api.api.unload
    def load(i):
        wall=time.time()
        duration=original_load(i)
        loads.append(dict(i=i,wall=wall,duration=duration))
        return duration
    def unload(i):
        wall=time.time()
        original_unload(i)
        unloads.append(dict(i=i,wall=wall,duration=time.time()-wall))
    api.load=load
    api.api.unload=unload
    return api
class Timed(ThreadPoolExecutor):
    def submit(self,fn,*a,**kw):
        job=super().submit(fn,*a,**kw)
        if fn.__name__=='load':
            obtain=job.result
            def result(*args,**kwargs):
                ready=job.done()
                t=clock()
                elapsed=obtain(*args,**kwargs)
                waits.append(dict(i=a[0],ready=ready,wait=clock()-t,load=elapsed))
                return elapsed
            job.result=result
        return job
def main():
    paths.check_host();paths.check_idle()
    d=read(sample/'Z.json');old=read(exp/'ahead/Z.json')
    settings=d['settings']
    assert d['status']=='done' and settings['seed']==221436 and entry.guard(settings)==None
    assert Path(native.__file__).parent==dist/'xd_h3'
    meta,arr=load_stage_a(sample/'Z.npz')
    assert d['stage_a_cache']['digests']==meta['digests']==old['stage_a_cache']['digests'] and meta['frames']==22
    files=sorted((sample/'Z-source').glob('*.png'))
    assert len(files)==22
    ref=[sha(Image.open(f).tobytes()) for f in files]
    mx.set_memory_limit(10<<30);mx.set_wired_limit(6<<30);mx.set_cache_limit(512<<20)
    set_conv_time_chunk(settings['vae_encode_chunk'])
    rows=mx.array(arr['video_rows']);mx.eval(rows);runner.release()
    data={}
    captured=[]
    with contextlib.ExitStack() as stack:
        if kind=='experiment':
            os.chdir(exp)
            sys.path.insert(0,str(Path(sys.argv[3]).resolve()/'H3协同分块调优'))
            import split
            os.environ['H3_VAE_BATCH']='8'
            stack.enter_context(patch.object(split,'ThreadPoolExecutor',Timed))
            captured=stack.enter_context(split.cooperative(7,1))
        elif kind!='native':
            if kind in ('fresh','subset'):
                asset_dir=folder/sys.argv[4]
                assert (asset_dir/'compiled/ff35.mlmodelc').is_dir()
                stack.enter_context(patch.object(native,'ASSETS',asset_dir))
            stack.enter_context(patch.object(decode,'Split',traced_split))
            orig=runtime.grouped
            @contextlib.contextmanager
            def collect(batch):
                with orig(batch) as events:
                    yield events
                captured.extend(events)
            stack.enter_context(patch.object(runtime,'grouped',collect))
            stack.enter_context(patch.object(decode,'ThreadPoolExecutor',Timed))
            stack.enter_context(runtime.session(runner,SimpleNamespace(data={'settings':settings}),data))
        else:
            os.environ['H3_VAE_BATCH']='8'
        paths.check_idle()
        start_swap=sw()
        mx.reset_peak_memory()
        t=clock()
        model,stream=load_compact_video_vae_streamed(entry.VAE)
        t1=clock()
        batch=model.decode_batch
        try:
            frames=runner.decode_video(model,rows,meta['frames'],meta['latent_frames'],meta['latent_h'],meta['latent_w'],tuple(meta['patch']))
            mx.synchronize()
            info=stream.summary()
        finally:
            stream.close()
        end=clock()
    assert len(frames)==22 and frames.shape==(22,448,768,3)
    actual=[sha(f.tobytes()) for f in frames]
    valid=sum(a==b for a,b in zip(actual,ref))
    calls=sum(len(e['ane_windows']) for e in captured)
    out=dict(name=name,kind=kind,seconds=end-t,init=t1-t,initial_batch=batch,swapouts=sw()-start_swap,peak=mx.get_peak_memory()/2**30,
         layers=len(captured),calls=calls,matches=valid,sha=sha(frames.tobytes()),stream=info,receipt=data,
         wait=sum(e['wait'] for e in waits),late=sum(not e['ready'] for e in waits),**{k:sum(e[k] for e in captured) for k in ['load','ane','gpu','overlap','after_gpu']},compute=sum(e['seconds'] for e in captured))
    print(out,flush=True)
    with dest.open('x') as f:json.dump(dict(**out,events=captured,waits=waits,loads=loads,unloads=unloads),f,indent=2)
    if kind!='native':
        assert len(waits)==len(captured)==36 and calls==252 and valid==22
        if kind!='experiment':assert data['vae']=='ane_gpu'
with exclusive():main()
