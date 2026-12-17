from pathlib import Path
import json
print('run, wall, coreml_load_sum, exposed_wait, gpu, ane, overlap, post_gpu, unload, slow_loads, swaps, RGB_equal')
for p in sorted(Path(__file__).parent.glob('*.json'),key=lambda x:x.stat().st_mtime):
 d=json.load(open(p))
 if 'waits' not in d:continue
 print(p.stem,*(round(d[k],3) for k in ['seconds','load','wait','gpu','ane','overlap','after_gpu']), round(sum(e['duration'] for e in d.get('unloads',[])[:36]),3) if 'unloads' in d else '-',sum(e['load']>.4 for e in d['events']),d['swapouts'], d['matches'])
