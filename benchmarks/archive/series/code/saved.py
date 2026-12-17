from contextlib import contextmanager,ExitStack
from pathlib import Path
from unittest.mock import patch
import time
import numpy as np
import mlx.core as mx
from minimax_h3_mlx import adaln, load, lora, vae_stream
class Resident:
    def __init__(self):
        self.dit=self.streamer=self.encoder=self.report=None
        self.calls=[]
    @contextmanager
    def session(self,runner):
        old_dit=load.load_dit
        old_lora=lora.apply_loras
        old_enc=vae_stream.load_compact_video_vae_encoder_only
        def attach(path,*args,**kwargs):
            t=time.perf_counter()
            key=(str(Path(path).resolve()),repr(args),repr(kwargs))
            hit=self.dit is not None
            if not hit:
                self.key=key
                self.dit=old_dit(path,*args,**kwargs)
                s=self.streamer=self.dit.streamer
                self.close_stream=s.close
                # 读槽不能跨视频携带任何未完成的读写。
                s.close=s.drain
                assert s.summary()['resident_blocks']==list(range(4))
            else:
                assert self.key==key
                s=self.streamer
                assert all(slot.block is None and not slot.in_use for slot in s.slots)
                self.dit.streamer=s
                for k in s.stats:s.stats[k]=0
            self.calls.append(dict(stage='dit',reuse=hit,seconds=time.perf_counter()-t))
            return self.dit
        def adapters(net,specs,*args,**kw):
            assert net is self.dit
            key=(repr(specs),repr(args),repr(kw))
            if self.report is None:
                self.spec=key
                self.report=old_lora(net,specs,*args,**kw)
            else:assert self.spec==key
            return self.report
        def encoder(path):
            t=time.perf_counter()
            hit=self.encoder is not None
            if not hit:
                self.path=Path(path).resolve()
                self.encoder=old_enc(path)
            else:assert self.path==Path(path).resolve()
            self.calls.append(dict(stage='encoder',reuse=hit,seconds=time.perf_counter()-t))
            return self.encoder
        with ExitStack() as stack:
            stack.enter_context(patch.object(runner,'load_dit',attach))
            stack.enter_context(patch.object(lora,'apply_loras',adapters))
            stack.enter_context(patch.object(vae_stream,'load_compact_video_vae_encoder_only',encoder))
            # 让二次调用可按本次时间表重新生成调制参数。
            stack.enter_context(patch.object(runner,'drop_adaln_weights',lambda net:0))
            try:yield self
            finally:
                mx.synchronize()
                if self.streamer is not None:self.close_stream()
                self.encoder=self.dit=self.streamer=None

@contextmanager
def incremental_memory(first):
    """第二条只申请新增工作集。总峰值仍受原始预算、可用物理内存和上一条实测峰值约束。"""
    from dataclasses import replace
    from minimax_h3_mlx import memory_plan as mp
    old=mp.admit
    previous_peak=max(p['peak_gib'] for p in first['phases'])
    def estimate(plan,mem,budget_gib=None):
        # 与当前样本绑定，限定复用容量，给已测峰值留出 512 MiB 余量。
        held=min(3.75,mx.get_active_memory()/2**30)
        total=max(plan.peak_gib,previous_peak+0.5)
        system_cap=mem['ram_gib']-mp.os_reserve_gib(mem['ram_gib'])
        hard_cap=min(system_cap,budget_gib or system_cap)
        if total>hard_cap:return old(replace(plan,peak_gib=total),mem,budget_gib)
        added=round(max(0,total-held),3)
        value=old(replace(plan,peak_gib=added),mem,budget_gib)
        print('WARM_MEMORY',dict(total_gib=total,reuse_gib=held,additional_gib=added,
              free_gib=mem['available_gib'],cap_gib=hard_cap,verdict=value.verdict),flush=True)
        return value
    with patch.object(mp,'admit',estimate):yield
