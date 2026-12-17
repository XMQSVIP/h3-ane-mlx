import sys,os,json,time
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(Path.home()/'h3-ane-mlx')]
from h3ane import paths,worker
from h3ane.__main__ import parser,request
recipes=json.loads((root/'shots.json').read_text())
def arguments(folder,shot):
 folder.mkdir(exist_ok=False)
 args=parser().parse_args(['render','--smoke','--prompt',shot['prompt'],'--seed',str(shot['seed']),'-o',str(folder/'shot.mp4')])
 return request(args)[2]+['--dit-resident','first:4','--save-stage-a',str(folder/'latent.npz'),'--frames-dir',str(folder/'frames')]
def checks(folder,shot):
 d=json.loads((folder/'shot.metrics.json').read_text())
 x=d['h3ane'];s=d['settings']
 assert d['status']=='done' and d['delivered_frames']==22 and s['seed']==shot['seed']
 assert (s['width'],s['height'],s['playback_fps'],s['forwards'])==(768,448,24,3)
 assert x['dit']=='ane_gpu' and x['projections']==300 and x['vae']=='ane_gpu' and x['vae_calls']==252
 assert d['dit_stream']['resident_blocks']==[0,1,2,3]
 assert len(list((folder/'frames').glob('*.png')))==22
 print('COMPLETE',shot['id'],d['total_seconds'],d['packed_rows'],flush=True)
paths.check_host();paths.check_idle()
assert paths.valid_assets()
if sys.argv[1]=='separate':
 shot=recipes[int(sys.argv[2])]
 folder=root/'separate'/shot['id']
 status=worker.main('auto',arguments(folder,shot))
 assert status==0
 checks(folder,shot)
else:
 from series import run
 run(recipes,root,arguments,checks)
