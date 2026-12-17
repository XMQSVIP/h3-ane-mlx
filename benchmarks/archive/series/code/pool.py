"""Stream each Q4 text layer once for three independent text-only requests."""
def pooled(base, shots):
    import mlx.core as mx
    queue = {}
    class Shared(base):
        def __init__(self,*args,**kw):
            self.ready = bool(queue)
            if not self.ready:
                super().__init__(*args,**kw)

        def encode(self,prompt,images=None):
            assert images is None
            if self.ready:
                return queue.pop(prompt)
            from mlx_vlm.models.base import create_attention_mask
            from mlx_vlm.models.qwen3_vl.language import LanguageModel
            assert self.vision is None and not self.taps
            requests=[]
            model=self.language
            for shot in shots:
                text=shot['prompt']
                ids,tags,vision=self.build_request(text,None)
                assert vision is None
                pos,_=LanguageModel.get_rope_index(self,ids,image_grid_thw=None,video_grid_thw=None,attention_mask=None)
                h=model.embed_tokens(ids)
                mask=create_attention_mask(h,None)
                rot=model.layers[0].self_attn.rotary_emb
                emb=rot(h,pos) if pos is not None and not rot.fused_apply else None
                mx.eval(h,pos)
                if emb is not None: mx.eval(emb)
                requests.append([h,mask,None,pos,emb,text,tags])
            loader=self._stream_loader
            try:
                for layer in model.layers:
                    unit=loader.load(layer._prefix,layer._factory(),layer._sanitize)
                    for req in requests:
                        req[0]=unit(*req[:5])
                        mx.eval(req[0])
                    del unit
                    mx.clear_cache()
                self.stream_stats=dict(loader.stats)
                for req in requests:
                    queue[req[5]]=(req[0],req[6])
                assert len(queue)==len(shots)
                return queue.pop(prompt)
            finally:
                loader.close()
    return Shared
