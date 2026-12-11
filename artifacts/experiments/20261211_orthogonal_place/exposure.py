"""Replay the exact stream scheduler and count how often a second code basis is needed."""
import json
from unittest.mock import patch
from saccade import data as D,train as T
from .train_arm import OUT
import numpy as np

def main():
    cfg=T.load_cfg();eps=D.load_split(cfg)['train'];directory=cfg['memory']['sensor']
    locations,positions=D._sensor(directory)
    result={}
    for seed in (73034,94673):
        streams=D.Streams(eps,16,8,seed,sensor=directory);seen={};frames=overflow=distinct=0
        for steps in [64]*96+[256]*16:
            with patch.object(D,'gather',lambda ep,records,*args:records):
                batch=streams.next(steps)
            for lane in batch:
                for e,u,t,*_ in lane[8:]:
                    ep=eps[e];start=locations[ep.shard,ep.slot];xy=tuple(positions[start+t])
                    past=seen.setdefault(u,set())
                    if xy not in past and len(past)>=256:distinct+=1
                    past.add(xy);overflow+=len(past)>256;frames+=1
        result[seed]=dict(frames=frames,after_256=overflow,new_overflow_addresses=distinct,episodes=len(seen),
                          high_load_episodes=sum(len(v)>256 for v in seen.values()),max_addresses=max(map(len,seen.values())))
    (OUT/'exposure.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
