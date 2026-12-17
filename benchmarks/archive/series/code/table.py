from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
results=json.loads((root/'results.json').read_text())
columns=['text_encode_q8','dit_load_q6','joint_denoise','video_vae_decode','audio_vae_decode','encode_mux']
with (root/'timing.csv').open('w',encoding='utf-8-sig',newline='') as f:
    out=csv.writer(f)
    out.writerow(['模式','镜头','种子','总行数','ANE行数','文本编码秒','去噪加载秒','三步去噪秒','视频解码秒','音频解码秒','编码封装秒','引擎总秒','MLX峰值GiB','新加载VAE数','命中VAE数','匹配帧数'])
    for key,name in [('separate','逐条启动'),('series','连续复用')]:
        for i,x in enumerate(results[key]['measurements']):
            p={y['name']:y['seconds'] for y in x['phases']}
            reused=key=='series' and i>0
            out.writerow([name,x['shot'],x['seed'],x['rows'],x['accelerator']['ane_rows'],*[p[k] for k in columns],x['engine'],x['peak'],0 if reused else 36,36 if reused else 0,results['quality'][i]['equal_frames']])
            print(name,x['shot'],x['engine'],*[p[k] for k in columns],x['peak'])
a,b=[results[k] for k in ('separate','series')]
for k in columns+['rest','total']:
    def v(row):
        if k=='total':return row['seconds']
        if k=='rest':return row['seconds']-sum(row['phases'][h] for h in columns)
        return row['phases'][k]
    print(k,'%.3f %.3f %+.3f'%(v(a),v(b),v(a)-v(b)))
print('warm',sum(x['engine'] for x in a['measurements'][1:]),sum(x['engine'] for x in b['measurements'][1:]))
