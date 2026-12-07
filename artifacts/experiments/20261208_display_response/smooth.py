"""Display-only correction of outlier ghost displacements on uninterrupted tracks."""
import numpy as np
from .samples import T


class GhostMotion:
    def __init__(self):
        self.previous=[None]*4

    def update(self,row):
        ghosts=list(row["ghosts"])
        if row["phase"]==0:
            for i,(old,current) in enumerate(zip(self.previous,ghosts,strict=True)):
                if current is None or old is None:
                    continue
                gap=T.TRACK.distance(old,current)
                # The 99th percentile of observed ghost motion is 8 pixels per step.
                if 8<gap<=30:
                    delta=np.subtract(current,old)
                    tunnel=abs(old[1]-140)<=6 and abs(current[1]-140)<=6
                    if tunnel:
                        delta[0]=(delta[0]+128)%256-128
                    xy=np.add(old,delta*(8/gap))
                    if tunnel:
                        xy[0]=(xy[0]-16)%256+16
                    ghosts[i]=tuple(xy)
        self.previous=ghosts if row["phase"] in (0,2) else [None]*4
        return {**row,"ghosts":ghosts}
