"""Count system compilation intervals within replay time windows. No raw system log retained."""
from pathlib import Path
from datetime import datetime
import json,sys,subprocess
def query(t0,t1):
 def fmt(t):return datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M:%S')
 p='(process == "ANECompilerService" AND (eventMessage CONTAINS "compilation of network from file" OR eventMessage CONTAINS "size 100700480,")) OR (process == "aned" AND eventMessage CONTAINS "ANE_ProgramCreate, input buffer count: 1, output buffer count: 1")'
 text=subprocess.check_output(['/usr/bin/log','show','--style','compact','--start',fmt(t0),'--end',fmt(t1+1),'--predicate',p],text=True)
 seq=[]
 for line in text.splitlines():
    if len(line)<26 or not line[0].isdigit(): continue
    t=datetime.fromisoformat(line[:23]).timestamp()
    if not t0<=t<=t1:continue
    if 'ProgramCreate' in line:ev='create'
    elif 'Start of compilation' in line:ev='start'
    elif 'End of compilation' in line:ev='end'
    elif 'size 100700480,' in line:ev='weight'
    else:continue
    seq.append([t-t0,ev])
 summary={k:sum(v==k for t,v in seq) for k in ('start','end','weight','create')}
 starts=[t for t,v in seq if v=='start'];stops=[t for t,v in seq if v=='end']
 summary['cumulative']=round(sum(stops)-sum(starts),4) if len(starts)==len(stops) else None
 return dict(counts=summary,sequence=seq)
if __name__=='__main__':
 for tag in sys.argv[1:]:
    d=json.loads(Path(tag+'.json').read_text())
    info=query(d['start'],d['end'])
    Path(tag+'.events.json').write_text(json.dumps(info,indent=1))
    print(tag,info['counts'])
