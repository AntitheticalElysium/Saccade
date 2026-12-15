"""Independently regenerate real position and pixels using the engine and the logged commands."""
import json
import jax
import jax.numpy as jnp
import numpy as np
from artifacts.eda import replay as RP
from .crossed import OUT,E
from saccade import data as D,train as T

def main():
    cfg=T.load_cfg();splits=D.load_split(cfg);env,params,reset,step,frame=RP.env_and_render()
    @jax.jit
    def replay(rk,keys,actions):
        _,s=reset(rk)
        def body(s,inp):
            k,a=inp;_,s,_,_,_=step(k,s,a);return s,(s.player_position,frame(s))
        _,(p,img)=jax.lax.scan(body,s,(keys,actions))
        return jnp.concatenate([s.player_position[None],p]),jnp.concatenate([frame(s)[None],img])
    rows=[]
    for name in ('train','monitor','dev'):
        episodes=[ep for ep in splits[name] if ep.T>=128]
        for i in np.random.default_rng(38242).choice(len(episodes),6,replace=False):
            ep=episodes[i];fields=RP.episode_fields(ep.shard,ep.slot);rk,keys=RP._slot_keys(ep.shard,ep.slot)
            pos,pixels=map(np.asarray,replay(rk,keys[:128],jnp.array(fields['actions_taken'][:128].int().numpy())))
            lab=D.position(cfg['memory']['sensor'],ep,np.arange(129));rgb=fields['observations'][:129].numpy()
            rows.append(dict(key=ep.key,split=name,frames=len(pos),position_errors=int((lab!=pos-pos[0]).any(1).sum()),
                             pixel_frame_errors=int((pixels!=rgb).reshape(129,-1).any(1).sum()),
                             max_pixel_delta=int(np.max(np.abs(pixels.astype('i2')-rgb.astype('i2'))))))
    (OUT/'engine.json').write_text(json.dumps(rows,indent=1)+'\n');print(len(rows),'episodes',sum(r['position_errors'] for r in rows),'position errors')
if __name__=='__main__':main()
