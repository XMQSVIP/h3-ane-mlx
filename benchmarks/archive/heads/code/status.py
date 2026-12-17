import json,sys
from pathlib import Path
base=Path(__file__).parent/'perhead'
rows=json.loads((base/'heads.json').read_text())
for step in range(1,4):
 a=[j for j in rows if j['step']==step]
 if not a:continue
 n=len(a)
 flags=[v for j in a for v in j['heads']]
 print('step',step,n,'avg skip %',round(100*sum(r['skip'] for r in a)/n,3),'counts',[flags.count(m) for m in range(4)],'heads not skipping',sum(x==0 for r in a for x in r['fractions']),'range',*[round(100*f(r['skip'] for r in a),2) for f in (min,max)])
