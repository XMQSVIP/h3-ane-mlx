"""Join the three generated shots without re-encoding the H.264 pictures."""
from pathlib import Path
import subprocess as sp, tempfile, hashlib, json, sys
root=Path(__file__).resolve().parent
bin=Path.home()/'Library/Application Support/Phosphene/runtime/bin'
def run(*args):
    return sp.check_output([bin/'ffmpeg','-v','error','-nostdin',*args])
def raw(src):
    return run('-i',src,'-map','0:v','-f','rawvideo','-pix_fmt','yuv420p','-')
def main(output):
    scenes=[root/'series'/s['id'] for s in json.loads((root/'shots.json').read_text())]
    with tempfile.TemporaryDirectory() as tmp:
        here=Path(tmp)
        lines=[]
        sound=[]
        for i,f in enumerate(scenes):
            run('-i',f/'shot.mp4','-map','0:v','-c:v','copy',here/f'{i}.mp4')
            lines.append(f"file '{i}.mp4'\nduration 0.916667\n")
            sound.extend(['-i',f/'shot.wav'])
        index=here/'files.txt'
        index.write_text(''.join(lines))
        run('-f','concat','-safe','0','-i',index,*sound,'-filter_complex',
            '[1:a][2:a][3:a]concat=n=3:v=0:a=1,apad,atrim=end_sample=88000[a]',
            '-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',output)
    joined=raw(output)
    assert len(joined)==768*448*3//2*66
    assert joined==b''.join(raw(f/'shot.mp4') for f in scenes)
    print('Verified video frames',hashlib.sha256(joined).hexdigest())
if __name__=='__main__':main(Path(sys.argv[1]))
