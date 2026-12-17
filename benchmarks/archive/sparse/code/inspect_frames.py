import numpy as np,sys
from pathlib import Path
from PIL import Image
for n in ['D1','GPU']:
 a=np.load(n+'.npy')
 for i in (0,11,21):
  Image.fromarray(a[i]).save(f'{n}-{i}.png')
