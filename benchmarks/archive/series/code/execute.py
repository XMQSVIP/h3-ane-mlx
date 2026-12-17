from pathlib import Path
import subprocess,sys,time,json,re,os
from h3ane import paths
from h3ane.__main__ import exclusive
root=Path(__file__).resolve().parent
def swap():
 return int(re.search(r'Swapouts:\s+(\d+)',subprocess.check_output(['vm_stat'],text=True))[1])
def go(tag):
 mode='series' if tag=='series' else 'separate'
 (root/mode).mkdir(exist_ok=True)
 paths.check_idle()
 log=root/(tag+'.log')
 with log.open('x') as out:
  before=swap()
  t0=time.time()
  start=time.perf_counter()
  proc=subprocess.run([paths.PYTHON,'-I','-B','-u',root/'runner.py',mode,tag],stdout=out,stderr=subprocess.STDOUT,cwd=root)
  dt=time.perf_counter()-start
  end=time.time()
  row=dict(tag=tag,start=t0,end=end,returncode=proc.returncode,elapsed=dt,swapout=swap()-before)
  (root/(tag+'.time.json')).write_text(json.dumps(row))
 print(row,flush=True)
 if proc.returncode:
  print(log.read_text()[-1265:])
  raise SystemExit(proc.returncode)
with exclusive():
 paths.check_host()
 for t in sys.argv[1:]:go(t)
