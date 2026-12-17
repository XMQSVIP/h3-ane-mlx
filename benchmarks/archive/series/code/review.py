"""Compare all corresponding uncompressed frames, latent arrays, audio and deliverables."""
import csv, json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
from events import query
root=Path(__file__).resolve().parent
ff=Path.home()/'Library/Application Support/Phosphene/runtime/bin'
recipes=json.loads((root/'shots.json').read_text())
def sha(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_text())
def record(folder,shot):
    d=read(folder/'shot.metrics.json')
    assert d['prompt']==shot['prompt'] and d['settings']['seed']==shot['seed']
    assert d['dit_precision']=='q6' and d['status']=='done'
    assert d['h3ane']['projections']==300 and d['h3ane']['vae_calls']==252
    assert d['dit_stream']['resident_blocks']==[0,1,2,3]
    assert d['dit_stream']['blocks_loaded']==138
    args=['-v','error','-show_entries','stream=codec_name,duration,width,height,nb_frames,avg_frame_rate,sample_rate,channels','-of','json']
    tracks=json.loads(subprocess.check_output([ff/'ffprobe',*args,folder/'shot.mp4']))['streams']
    v,a=tracks
    assert (v['width'],v['height'],v['avg_frame_rate'],int(v['nb_frames']))==(768,448,'24/1',22) and a['codec_name']=='aac'
    return dict(shot=shot['id'],seed=shot['seed'],rows=d['packed_rows'],precision=d['dit_precision'],
           text_digest=d['text_embed_sha256'],engine=d['total_seconds'],accelerator=d['h3ane'],
           dit_stream=d['dit_stream'],phases=d['phases'],steps=d['denoise_step_seconds'],tracks=tracks,
           memory_plan=d['settings']['memory_plan']['admission'],peak=max(p['peak_gib'] for p in d['phases']))
def compare(shot):
    a,b=[root/g/shot['id'] for g in ('separate','series')]
    different=mx=total=0
    frames=[]
    for j in range(22):
        file='frame_%05d.png'%j
        left,right=[cv2.imread(str(f/'frames'/file),cv2.IMREAD_UNCHANGED) for f in (a,b)]
        assert left.shape==right.shape==(448,768,3) and left.dtype==right.dtype==np.uint8
        delta=cv2.absdiff(left,right)
        diff=int(np.count_nonzero(delta.max(axis=2)))
        total+=diff
        different+=int(diff!=0)
        mx=max(mx,int(delta.max()))
        frames.append(dict(frame=j,diff_pixels=diff,max_channel_error=int(delta.max()),
                 rgb_sha256=[sha(frame[:,:,::-1].tobytes()) for frame in (left,right)]))
    arrays={}
    with np.load(a/'latent.npz') as x,np.load(b/'latent.npz') as y:
        for k in ['video_rows','audio_rows','embeds','text_tags']:
            arrays[k]=[sha(z[k].tobytes()) for z in (x,y)]
            assert np.isfinite(x[k]).all() and np.isfinite(y[k]).all()
    files={ext:[sha((g/('shot.'+ext)).read_bytes()) for g in (a,b)] for ext in ['mp4','wav']}
    return dict(shot=shot['id'],equal_frames=22-different,diff_pixels=total,max_error=mx,
                arrays=arrays,files=files,frames=frames)
def finish():
    runs={}
    for tag in ['0','1','series','2']:
        t=read(root/(tag+'.time.json'))
        assert t['returncode']==0
        t['system_events']=query(t['start'],t['end'])['counts']
        runs[tag]=t
    summary={}
    for g,tags in [('separate',['0','1','2']),('series',['series'])]:
        times=[runs[t] for t in tags]
        data=[record(root/g/shot['id'],shot) for shot in recipes]
        assert len(set(x['text_digest'] for x in data))==3
        phases={}
        for item in data:
            for p in item['phases']:
                k=p['name']
                phases[k]=round(phases.get(k,0)+p['seconds'],4)
        wall=sum(t['elapsed'] for t in times)
        phases['other']=round(wall-sum(phases.values()),4)
        summary[g]=dict(seconds=wall,phases=phases,swapout_mib=sum(t['swapout'] for t in times)/64,
                        mlx_peak_gib=max(row['peak'] for row in data),measurements=data)
    a,b=[summary[s]['seconds'] for s in ['separate','series']]
    summary['result']=dict(saved=a-b,elapsed_reduction=100*(1-b/a),speedup_pct=100*(a/b-1),ratio=a/b)
    summary['time']=runs
    summary['reuse']=read(root/'reuse.json')
    summary['quality']=[compare(r) for r in recipes]
    assert len(set(x['files']['mp4'][1] for x in summary['quality']))==3
    (root/'results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    for g in ('separate','series'):
        print(g,{k:v for k,v in summary[g].items() if k!='measurements'})
    print(summary['result'])
    for x in summary['quality']:print(x['shot'],x['equal_frames'],x['max_error'],{k:v[0]==v[1] for k,v in {**x['files'],**x['arrays']}.items()})
    print({k:t['system_events'] for k,t in runs.items()})
if __name__=='__main__':finish()
