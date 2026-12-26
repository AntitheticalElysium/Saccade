"""Do not compute unused fixation scores when the controller chose uniform.
All observed crops and belief steps remain. All labelled observations still
use the full feature pass. The separately measured learned policy is unchanged.
"""

import inspect, copy
from saccade import gaze_rollout as eye, gaze_credit as credit, predictive_eye as pe
from variants import replacement


def changes(use, skip=True, refresh=False):
    step, extra, observe = [], [], None
    if refresh:
        from refresh import eye_edits, observe

        step, extra = eye_edits()

    old = eye.Rollout.step
    src = inspect.getsource(old)
    a = src.index("                    memory=model.belief.memory")
    b = src.index("                    fix=self.centres", a)
    lite = replacement(
        old,
        step
        + [
            (
                src[a:b],
                """                    # Assignment has already been made by the prior. Only belief uses this step.
                    feature=pred
                    prob=torch.full((len(uniform),len(self.centres)),1/len(self.centres),device=uniform.device,dtype=torch.float32)
                    look=torch.searchsorted(prob.double().cumsum(-1),uniform[:,None]).squeeze(-1).clamp_max(len(self.centres)-1)
""",
            )
        ],
    )

    if step:
        use(eye.Rollout, "step", replacement(old, step))

    def eligible(self, audit):
        if not skip:
            return None, None
        if not isinstance(audit, (credit.Credit, pe.Trace)) or float(self.mixture) != 0.0:
            return None, None
        if not hasattr(self, "_qs_uniform"):
            small = copy.copy(self)
            small.graph = None
            self._qs_uniform = small
        return self._qs_uniform, set(getattr(audit, "by_step", {}))

    act = replacement(
        eye.Rollout.__call__,
        [
            (
                "        selected,probability=[],[]",
                "        selected,probability=[],[]\n        small,sites=eligible(self,audit)",
            ),
            (
                "                base=physical_base(",
                "                base=() if small is not None and not any(left<=i<right for i in sites) else physical_base(",
            ),
            (
                "                look,pr,pred,carry,feat=self.step(args,carry,tuple(z[t-left] for z in base))",
                """                if small is not None and t not in sites:
                    look,pr,pred,carry,feat=lite(small,args,carry,())
                else:
                    look,pr,pred,carry,feat=self.step(args,carry,tuple(z[t-left] for z in base))""",
            ),
        ]
        + extra,
        observe=observe,
        lite=lite,
        eligible=eligible,
    )
    use(eye.Rollout, "__call__", act)
