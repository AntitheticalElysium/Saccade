"""Same-input reruns to measure divergence intrinsic to the native and fused training paths."""
import torch
from . import joint as J


def main():
    torch.set_num_threads(2)
    cfg,world=J.init()
    splits=J.D.load_split(cfg)
    origin={k:v.detach().cpu().clone() for k,v in world.state_dict().items()}
    for name in ("native_repeat","fast_repeat"):
        if name=="fast_repeat":
            J.install(["point","attn","eye","rot","emod"])
        if (J.OUT/name/"quality.json").exists():
            continue
        world.load_state_dict(origin)
        J.SCHEDULES[name]=[.4]*4
        J.arm(name,world,cfg,splits)
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
