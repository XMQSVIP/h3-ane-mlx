import ast,json,sys,statistics as st,csv
from pathlib import Path
out=Path(sys.argv[1])
def write(name,h,rows):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(h.split());w.writerows(rows)
def read(n):return json.loads(Path(n+'.json').read_text())
seq=[]
for n in ['D1','A1','D2','A2b','GPU']:
 r=read(n)
 v=read(('D1' if n.startswith('D') else 'A1')+'.native') if n!='GPU' else {}
 c=read(n+'.times') if n!='GPU' else []
 seq.append([n,r['seconds'],r['calls'],sum(x[1]=='start' for x in c),sum('output buffer count' in x[1] for x in c),r['loads'],r['peak'],r['swapouts'],v.get('mean_ssim',1),v.get('min_ssim',1),v.get('psnr',''),v.get('mae',0),v.get('temporal_error',0)])
write('解码对照','运行 解码秒 协同前馈次数 编译次数 设备程序创建数 流式读取层次 MLX峰值GiB 换出页 相对原生亮度SSIM 最低SSIM RGB_PSNRdB RGB_MAE 相邻帧差分MAE',seq)
runs=[]
for trial,n in enumerate(['adaptive.log','correct.log']):
 for s in Path(n).read_text().splitlines():
  if s.startswith('{') and "'threshold':" in s:
   runs.append(dict(trial=trial+1,**ast.literal_eval(s)))
assert len(runs)==78
allrows=[]
for r in runs:
 allrows.append([r['trial'],r['layer'],r['heads'],r['threshold'],'relative' in r,r['seconds'],r.get('skip',''),r.get('relative',''),r.get('max_head','')])
write('注意力分组计时','轮次 层 头数 阈值 预热 耗时秒 跳过比例 相对L2 最大头相对L2',allrows)
tab=[]
corr=[]
for i in [0,1,3]:
 for k in [-1,1e-5,1e-4]:
  r=[s for s in runs if s['layer']==i and s['threshold']==k]
  t=st.mean(s['seconds'] for s in r if 'relative' not in s)
  if k==-1:base=t
  print(i,k,round(t,5),round(100*(1-t/base),3),round(100*r[0]['relative'],4))
  assert len(r)==8 and r[0]['relative']==r[4]['relative']
 for name in ['dense','mask','correct']:
  r=[x for x in read('correct_'+str(i)) if x['method']==name]
  assert len(r)==4
  print(i,name,round(st.mean(s['seconds'] for s in r[1:]),5),round(100*r[0]['relative'],5))
  corr.extend([[i,name,'relative' in s,s['seconds'],s.get('relative',''),s.get('max_head','')] for s in r])
write('补偿对照','层 方法 预热 耗时秒 相对L2 最大头相对L2',corr)
