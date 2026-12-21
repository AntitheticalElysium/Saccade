"""Keep one FP32 record boundary and a single BF16 linear input per token.
The running recurrence and chunk-to-chunk carry never leave FP32."""

from common import *
import inspect
from saccade import gaze_rollout as GR


def install():
    p = inspect.getsource(T.p1_losses)
    assert p.count("rst[:, L - P - 1], rst[:, P:]") == 1
    p = p.replace(
        "rst[:, L - P - 1], rst[:, P:]",
        "rst[:, L - P - 1].clone(), rst[:, P:].to(torch.bfloat16).contiguous()",
    )
    p = p.replace(
        "            new_record, rst =", "            rin=rin.bfloat16()\n            new_record, rst ="
    )
    env = dict(vars(T))
    exec(compile(p, "<compact AP1 linear record inputs>", "exec"), env)
    T.p1_losses = env["p1_losses"]
