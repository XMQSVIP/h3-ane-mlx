from pathlib import Path
import json,csv,statistics as st,sys
r=Path(__file__).parent
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
def read(f):return json.loads((r/f).read_text())
def events(k):
 log=(r/(k+'.hist')).read_text().splitlines()
 row=[];l=None;w=0;d=0
 for s in log:
  u,e=s.split()
  a,b,c=map(float,u.split(':'));t=a*3600+b*60+c
  if e=='start':assert l is None;l=t
  elif e=='weight':w+=1
  elif e=='end':d=t-l;l=None
  elif e=='model':
   assert l is None and w==int(d>0)
   row.append(round(d,3));d=0;w=0
 return row
def ids(k):return [s.split()[1:] for s in (r/(k+'.ids')).read_text().splitlines()]
a,b=ids('formal'),ids('exp')
assert len(a)==len(b)==36 and set(x[0] for x in a).isdisjoint(x[0] for x in b)
prior={'A':a,'B':b}
per=[];tot=[];loads=[[],[]]
for n in ['formal','exp']:
 ds=events(n)
 assert len(ds)==36
 print(n,sum(ds))
for experiment,names,keys in [('abba',['A1','B1','B2','A2'],ids('abba')),('a3',['A3'],ids('now')[:36]),('last',['A4','B3'],ids('now')[36:])]:
 lines=events(experiment)
 assert len(lines)==len(keys)==36*len(names)
 for i,name in enumerate(names):
  d=read(name+'.json')
  case=name[0]
  group=keys[i*36:i*36+36]
  durations=lines[i*36:i*36+36]
  assert d['matches']==22 and d['calls']==252 and d['swapouts']==0
  count=0
  for j,(id0,id1,sec,block,delay) in enumerate(zip(prior[case],group,durations,d['events'],d['waits'])):
   assert id0[0]==id1[0] and ((id0[1]!=id1[1])==(sec>0))
   assert j==block['layer']==delay['i']
   if sec:count+=1
   loads[int(sec>0)].append(block['load'])
   per.append([name,j,int(sec>0),sec,round(block['load'],6),round(delay['wait'],6),round(block['ane'],6),round(block['gpu'],6),round(block['after_gpu'],6)])
  prior[case]=group
  tot.append([name, '正式' if case=='A' else '实验', round(d['seconds'],3),count,round(sum(durations),3),*[round(d[k],3) for k in ('load','wait','ane','gpu','overlap','after_gpu')],d['calls'],d['matches'],d['swapouts']])
print('median,max,min')
for x in loads:print(len(x),st.median(x),max(x),min(x))
for file,header,rows in [('复测汇总','编号 版本 解码秒 编译次数 编译累计秒 模型加载累计秒 加载显式等待秒 ANE推理累计秒 GPU侧累计秒 ANE与GPU侧重叠秒 GPU后处理累计秒 ANE调用数 匹配帧数 换出页数',tot),('分层记录','编号 层序号 是否触发编译 编译秒 模型加载秒 加载显式等待秒 ANE推理秒 GPU侧秒 GPU后处理秒',per)]:
 with (out/(file+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(rows)
