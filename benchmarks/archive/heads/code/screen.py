import sys,json,time
import numpy as np
import mlx.core as mx
from pathlib import Path
from h3ane import paths
from h3ane.__main__ import exclusive
import heads,tiles
def bench(i):
    data=mx.load(str(Path(sys.argv[1])/f'layer{i}.safetensors'))
    q,k,v=[data[t] for t in ('q','k','v')]
    ref=data['out'].transpose(0,2,1,3)
    mx.eval(q,k,v,ref)
    rows=[]
    for lim in [0,.005,.009,.003,0]:
        mx.synchronize();t=time.perf_counter()
        if lim:
            y,p,r,m=heads.run(q,k,v,lim)
        else:y=tiles.dense(q,k,v)
        mx.eval(y);mx.synchronize()
        dt=time.perf_counter()-t
        d=dict(layer=i,limit=lim,dt=dt)
        if lim:
            assert mx.all(m[:,:,:76]).item() and mx.all(m[:,:19]).item() and mx.array_equal(y[:,:1216],ref[:,:1216]).item()
            x=ref.astype(mx.float32)
            err=mx.sum(mx.square(x-y.astype(mx.float32)),axis=(0,1,3))
            den=mx.sum(mx.square(x),axis=(0,1,3))
            rel=np.asarray(mx.sqrt(err/den))
            flags=np.asarray(p)
            assert np.isfinite(rel).all() and np.all(rel[flags==0]==0)
            d.update(counts=np.bincount(flags,minlength=4).tolist(),relative=mx.sqrt(mx.sum(err)/mx.sum(den)).item(),worst=rel.max().item(),skip=1-mx.mean(m.astype(mx.float32)).item())
            print(d,flush=True)
            d.update(flags=flags.tolist(),rel=rel.tolist(),pred=np.asarray(r).tolist())
        else:
            assert mx.array_equal(y,ref).item()
            print(d,flush=True)
        rows.append(d)
        Path(f'screen{i}.json').write_text(json.dumps(rows,indent=1))
with exclusive():
    paths.check_host();paths.check_idle();mx.set_memory_limit(6<<30);mx.set_cache_limit(512<<20)
    for i in (1,3,0):
        bench(i);mx.clear_cache()
