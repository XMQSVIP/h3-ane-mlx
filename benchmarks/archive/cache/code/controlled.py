"""Time a decode through the standalone runner's unmodified control/opt-in adapter."""
from types import SimpleNamespace
from decode_probe import *
from h3ane import runtime
from minimax_h3_mlx.memory_plan import machine_memory
folder=Path(sys.argv[1])
tag=sys.argv[2];mode=sys.argv[3]
assert mode in ('auto','reuse_vae')
with exclusive():
 m,rows,ref=source(folder)
 settings=read(folder/'result.metrics.json')['settings']
 assert settings['frames']==124 and settings['vae_decode_dtype']=='float16-mixed'
 data={}
 record=SimpleNamespace(data={'settings':settings})
 dest=Path(tag+'.json')
 assert not dest.exists()
 print('pre',machine_memory(),flush=True)
 sw=swap();mx.reset_peak_memory()
 with runtime.session(runner,record,data,variant=mode):
    t=time.time();start=time.perf_counter()
    model,stream=load_compact_video_vae_streamed(paths.VAE)
    progress(tag,0,stream)
    model.decode_batch=1
    try:
        frames=runner.decode_video(model,rows,m['frames'],m['latent_frames'],m['latent_h'],m['latent_w'],tuple(m['patch']))
        mx.synchronize()
        info=stream.summary()
    finally:stream.close()
    sec=time.perf_counter()-start;end=time.time()
 assert frames.shape==(124,448,768,3) and frames.dtype==np.uint8 and model.decode_batch==1
 shas=[sha(x.tobytes()) for x in frames[:120]]
 out=dict(name=tag,batch=4,seconds=sec,start=t,end=end,peak=mx.get_peak_memory()/2**30,rss=rss(),swapout=swap()-sw,stream=info,matters=data.get('temporal_groups'),calls=data.get('vae_calls'),matched=sum(x==y for x,y in zip(shas,ref)),rgb=sha(frames[:120].tobytes()),full=sha(frames.tobytes()),latent=m['digests']['video_rows'],receipt=data)
 print(out,flush=True)
 dest.write_text(json.dumps(out,indent=1))
 assert data['vae']=='ane_gpu' and data['vae_calls']==1764 and shas==ref
