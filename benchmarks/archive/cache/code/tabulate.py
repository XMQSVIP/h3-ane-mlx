import csv,json,sys
from pathlib import Path
def read(n):return json.loads(Path(n+'.json').read_text())
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
t=[]
for n in ['A1','B1','C1','C2','A2','D1']:
 r=read(n)
 summary=read(n+'.events')['counts']
 assert r['matched']==120 and r['full']==read('A1')['full'] and r['rgb']==read('A1')['rgb']
 assert r['calls']==1764 and r['latent']==read('A1')['latent']
 assert summary['weight']==summary['start']==summary['end']
 assert summary['create']=={'A1':72,'B1':36,'C1':36,'C2':0,'A2':72,'D1':36}[n]
 hits={'C1':36,'C2':72,'D1':36}.get(n,0)
 if n=='D1':
  assert r['receipt']['vae_model_hits']==36 and r['receipt']['vae_model_loads']==36
 t.append([n,'+'.join(map(str,r['matters'])),round(r['seconds'],4),summary['create'],hits,summary['start'],summary['cumulative'],r['calls'],r['matched'],round(r['peak'],4),round(r['rss'],4),r['swapout']])
for a,b in [('A1','C1'),('A1','C2'),('A2','D1'),('A2','C2')]:
 sa,sb=map(lambda n:read(n)['seconds'],(a,b))
 print(a,b,round(sa-sb,4),round((1-sb/sa)*100,4))
print(t)
with (out/'解码记录.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow('编号 分组 解码秒 设备程序创建 进程内命中 网络编译 设备编译累计秒 ANE前馈调用 匹配帧数 MLX峰值GiB 进程最高RSS_GiB 系统换出页'.split())
 w.writerows(t)
info={k:read('A1')[k] for k in ('full','rgb','latent')}
info['measurements']={n:{k:v for k,v in read(n).items() if k not in ('events','full','rgb','latent')} for n in ['A1','B1','C1','C2','A2','D1']}
info['compiled']={n:read(n+'.events') for n in ['history','A1','B1','C1','C2','A2','D1']}
(out/'解码与编译明细.json').write_text(json.dumps(info,indent=2))
