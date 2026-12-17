from decode_probe import exclusive,source,run,paths,swap,rss
from h3ane.vae_cache import model_session
from minimax_h3_mlx.memory_plan import machine_memory
import sys,json,time,gc
import mlx.core as mx
from pathlib import Path
with exclusive():
    inputs=source(Path(sys.argv[1]))
    print('memory',machine_memory(),flush=True)
    t=time.perf_counter()
    with model_session() as pool:
        for i in [1,2]:
            paths.check_idle()
            assert paths.valid_assets()
            d=run(sys.argv[2]+str(i),int(sys.argv[3]),inputs,pool)
            assert d['matched']==120 and d['resident']==36
            assert d['cumulative_loads']==36
            print('after',i,machine_memory(),flush=True)
            gc.collect()
            mx.clear_cache()
            if d['swapout']>32768 or machine_memory()['available_gib']<2.0:
                print('stop: memory pressure',flush=True)
                break
        close=time.perf_counter()
    print('close',time.perf_counter()-close,'overall',time.perf_counter()-t,'rss',rss(),flush=True)
