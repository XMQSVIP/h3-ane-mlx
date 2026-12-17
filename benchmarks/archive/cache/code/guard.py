import sys
import contextlib
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
from h3ane import paths
sys.path.insert(0,str(paths.ENGINE))
from minimax_h3_mlx import memory_plan
from h3ane import runtime
class Stop(Exception):pass
for choice,free,expect,fail in [('reuse_vae',6.0,False,False),('reuse_vae',7.5,True,False),('auto',8,False,False),('reuse_vae',8,True,True)]:
 model=NS(decode_batch=1,use_tiling=True)
 rec=NS(data={'settings':dict(frames=124,memory_plan={'machine':{'available_gib':8},'admission':{'need_gib':5}})})
 m=NS(decode_video=Mock(return_value='pixels'),LivePreviewAborted=Stop)
 receipt={}
 @contextlib.contextmanager
 def grouped(n,models):
  assert n==4 and models.retain==expect and model.decode_batch==8
  if fail:raise RuntimeError('mock failure')
  yield [dict(layer=i,segments=g,ane_windows=[0]*(g*7)) for g in (4,3) for i in range(36)]
 with patch.object(memory_plan,'machine_memory',return_value={'available_gib':free}),patch.object(runtime,'grouped',grouped),runtime.session(m,rec,receipt,variant=choice):
    assert m.decode_video(model,'z')=='pixels'
 assert receipt['vae']==('native' if fail else 'ane_gpu') and model.decode_batch==1
 if choice=='reuse_vae':assert receipt['reuse_vae']==('fallback_native' if fail else 'enabled' if expect else 'streaming_low_memory')
 m.decode_video.assert_called_once_with(model,'z')
 print(choice,free,receipt['vae'],receipt.get('reuse_vae'))
