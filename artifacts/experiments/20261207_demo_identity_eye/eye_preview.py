"""Optional demo acquisition policy using the saved eye's own scores."""
import importlib

from .gaze_policy import Deliberate

O=importlib.import_module("artifacts.experiments.20261207_ap1p4_review.look_overlay")


class DeliberateEye(O.Eye):
    def __init__(self,model,state,temperature):
        super().__init__(model,state,temperature,1.)
        self.dwell=Deliberate()

    def choose(self, den, periphery, lighting, action, memory, context, generator, mean, std):
        q=self.distribution(den,periphery,lighting,action,memory,context,generator,mean,std)
        if len(q)!=1:
            raise ValueError("The deliberate preview manages one live fixation at a time")
        pick=self.dwell.choose(q[0].detach().cpu().numpy())
        return self.centres[pick,None][None]
