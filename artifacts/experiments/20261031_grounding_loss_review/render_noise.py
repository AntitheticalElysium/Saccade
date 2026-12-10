"""Fixed scene and light, independent sensor noise from Craftax's actual renderer."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import json
from pathlib import Path
import numpy as np
import jax
from artifacts.eda import replay as RP

HERE=Path(__file__).resolve().parent
OTHER=HERE.parent/'20261031_fovea_shortcut_review'


def main():
    rows=json.loads((OTHER/'branches.json').read_text())['rows']
    chosen=[rows[i] for i in (0,48,96,144)]
    _,_,_,_,frame=RP.env_and_render()
    rendered=[]
    for r in chosen:
        state=RP.advance_to(r['shard'],r['slot'],r['t'])
        lights=[]
        for light in (1.0,.08):
            images=[np.asarray(frame(state.replace(light_level=light,state_rng=jax.random.PRNGKey(5300+i))))
                    for i in range(16)]
            a=np.stack(images)
            assert np.array_equal(a[:,49:],np.broadcast_to(a[0,49:],a[:,49:].shape))
            if light==1:assert np.array_equal(a,np.broadcast_to(a[0],a.shape))
            lights.append(a)
        rendered.append(lights)
    np.savez_compressed(HERE/'renders.npz',frames=np.asarray(rendered))
    (HERE/'scenes.json').write_text(json.dumps({'rows':chosen,'light':[1,.08],'noise_seeds':list(range(5300,5316)),
          'day_control_pixel_difference':0,'night_hud_pixel_difference':0},indent=2))
    print('verified fixed-world renders',np.asarray(rendered).shape,flush=True)


if __name__=='__main__':main()
