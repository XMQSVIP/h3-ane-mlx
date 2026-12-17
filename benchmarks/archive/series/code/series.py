import json, sys, os, time, gc
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
from h3ane import paths, worker, entry

def run(recipes,root,arguments,checks):
    os.environ['PATH']=str(paths.BIN)+os.pathsep+os.environ.get('PATH','')
    os.environ['H3_VAE_BATCH']='1'
    os.chdir(paths.ENGINE)
    compact=worker.load_module('h3ane_compact',paths.LAUNCHER)
    options,_=compact.parse(['--engine',str(paths.ENGINE),'--encoder-dir',str(paths.TEXT),'--',str(paths.RUNNER)])
    encoder,_=compact.install(options)
    runner=worker.load_module('generate_staged',paths.RUNNER)
    from pool import pooled
    runner.MiniMaxH3TextEncoder=pooled(encoder,recipes)
    from h3ane import runtime
    from h3ane.vae_cache import model_session
    from saved import Resident,incremental_memory
    import mlx.core as mx
    from minimax_h3_mlx.memory_plan import machine_memory
    entry.bind(runner,variant='auto')
    original=runtime.Worker
    work=release=None
    def borrow(n,m,*,metal_q6=False,packed_q6=False):
        nonlocal work,release
        assert m==1344 and not metal_q6 and not packed_q6
        if work is None:
            work=original(n,m)
            release=work.close
            work.close=lambda:None
        else:
            assert work.split==m
            work.rows=n
            work.count=0
        return work
    @contextmanager
    def lend(*,retain=False):
        yield models
    prior=None
    records=[]
    with model_session() as models, Resident().session(runner) as resident, patch.object(runtime,'Worker',borrow),patch.object(runtime,'model_session',lend):
        try:
            for i,shot in enumerate(recipes):
                t=time.perf_counter()
                print('SERIES',i,shot['id'],machine_memory(),flush=True)
                if i:
                    paths.check_idle()
                    assert paths.valid_assets()
                folder=root/'series'/shot['id']
                sys.argv=[str(paths.RUNNER),*arguments(folder,shot)]
                with incremental_memory(prior) if prior else nullcontext():
                    assert int(runner.main() or 0)==0
                checks(folder,shot)
                prior=json.loads((folder/'shot.metrics.json').read_text())
                mx.synchronize()
                gc.collect()
                mx.clear_cache()
                rec=dict(id=shot['id'],seconds=time.perf_counter()-t,dit=resident.calls[-1],
                         worker_models=len(work.models),vae_loads=models.loads,vae_hits=models.hits,
                         held_gib=mx.get_active_memory()/2**30,memory=machine_memory())
                records.append(rec)
                print('REUSE',rec,flush=True)
                (root/'reuse.json').write_text(json.dumps(records,indent=2))
                assert rec['dit']['reuse']==bool(i) and models.loads==36 and models.hits==36*i
        finally:
            mx.synchronize()
            if release:release()
