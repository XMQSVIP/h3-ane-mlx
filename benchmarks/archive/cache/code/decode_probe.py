"""Only replay the video VAE from a validated 5-second archive, no new denoise."""
from pathlib import Path
import contextlib, os, sys, json, time, hashlib, subprocess, re, resource
from unittest.mock import patch
from h3ane import paths
from h3ane.__main__ import exclusive
sys.path[:0]=[str(paths.ENGINE),str(paths.ENGINE/'scripts')]
os.environ.update(H3_VAE_BATCH='8',H3_VAE_DTYPE='float16-mixed')
os.environ.pop('H3_VAE_DECODE_WHOLE',None)
import generate_staged as runner
import mlx.core as mx
import numpy as np
from PIL import Image
from minimax_h3_mlx.vae_stream import load_compact_video_vae_streamed
from minimax_h3_mlx.video_vae import set_conv_time_chunk
from minimax_h3_mlx.stage_cache import load_stage_a
from h3ane import decode
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def swap():return int(re.search(r'Swapouts:\s+(\d+)',subprocess.check_output(['vm_stat'],text=True))[1])
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1<<30)
def progress(name,total,stream):
 original=stream.weights
 def get(i):
    nonlocal total
    if total%9==0:print(name,'block',total,'wall',round(time.time(),2),'rss',round(rss(),2),'peak',round(mx.get_peak_memory()/2**30,3),flush=True)
    total+=1
    return original(i)
 stream.weights=get

def source(folder):
 paths.check_host();paths.check_idle()
 assert paths.valid_assets()
 receipt=read(folder/'result.metrics.json')
 assert receipt['status']=='done' and receipt['delivered_frames']==120 and receipt['settings']['seed']==221436
 assert (receipt['settings']['width'],receipt['settings']['height'],receipt['settings']['playback_fps'])==(768,448,24)
 m,arr=load_stage_a(folder/'latent.npz')
 assert m['digests']==receipt['stage_a_cache']['digests'] and m['frames']==124
 ref=[sha(Image.open(p).tobytes()) for p in sorted((folder/'frames').glob('frame_*.png'))]
 assert len(ref)==120 and arr['video_rows'].shape==(12432,96)
 mx.set_memory_limit(10<<30);mx.set_wired_limit(6<<30);mx.set_cache_limit(512<<20)
 set_conv_time_chunk(receipt['settings']['vae_encode_chunk'])
 rows=mx.array(arr['video_rows']);mx.eval(rows);runner.release()
 return m,rows,ref
def run(name,batch,inputs,pool=None):
 m,rows,ref=inputs
 dest=Path(name+'.json')
 assert not dest.exists()
 paths.check_idle()
 sw=swap();mx.reset_peak_memory()
 t=time.time();start=time.perf_counter()
 model,stream=load_compact_video_vae_streamed(paths.VAE)
 progress(name,0,stream)
 try:
    with decode.grouped(batch,models=pool) as events:
        frames=runner.decode_video(model,rows,m['frames'],m['latent_frames'],m['latent_h'],m['latent_w'],tuple(m['patch']))
        mx.synchronize()
    info=stream.summary()
 finally:stream.close()
 sec=time.perf_counter()-start;end=time.time()
 assert frames.shape==(124,448,768,3) and frames.dtype==np.uint8
 shas=[sha(x.tobytes()) for x in frames[:120]]
 calls=sum(len(e['ane_windows']) for e in events)
 out=dict(name=name,batch=batch,seconds=sec,start=t,end=end,peak=mx.get_peak_memory()/2**30,rss=rss(),swapout=swap()-sw,stream=info,matters=[e['segments'] for e in events if e['layer']==0],calls=calls,matched=sum(x==y for x,y in zip(shas,ref)),rgb=sha(frames[:120].tobytes()),full=sha(frames.tobytes()),latent=m['digests']['video_rows'],totals={k:sum(x[k] for x in events) for k in ('seconds','load','ane','gpu','after_gpu','overlap')})
 if pool is not None:
    out.update(cumulative_loads=pool.loads,cumulative_hits=pool.hits,resident=len(pool.loaded))
 print(out,flush=True)
 dest.write_text(json.dumps(dict(**out,events=events),indent=1))
 assert calls==1764 and sum(e['segments'] for e in events)==252
 if shas!=ref:np.save(name+'.npy',frames[:120])
 return out
if __name__=='__main__':
 with exclusive():run(sys.argv[2],int(sys.argv[3]),source(Path(sys.argv[1])))
