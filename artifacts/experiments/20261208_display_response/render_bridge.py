"""Bridge uncertain actor returns along the renderer's maze, downstream of decisions."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .samples import T

distance = T.TRACK.distance
TILE, WIDTH, HEIGHT, PAD = 8, 28, 36, 32
WALKABLE = frozenset(" .o-")


class Corridors:
    """The pinned renderer's open tile centres and its offscreen tunnel."""

    def __init__(self, tiles):
        if len(tiles) != WIDTH * HEIGHT:
            raise ValueError("Unexpected display maze dimensions")
        allowed = {(x,y) for y in range(HEIGHT) for x in range(WIDTH) if tiles[y*WIDTH+x] in WALKABLE}
        tunnels = {y for y in range(HEIGHT) if (0,y) in allowed and (WIDTH-1,y) in allowed}
        for y in tunnels:
            allowed.update((x,y) for x in (-2,-1,WIDTH,WIDTH+1))
        node = {cell:i for i,cell in enumerate(sorted(allowed))}
        self.point = np.array([(TILE*x+PAD+3, TILE*y+4) for x,y in node],dtype=float)
        links = []
        for (x,y),i in node.items():
            for cell in ((x+1,y),(x,y+1)):
                if cell in node:
                    links.append((i,node[cell]))
            if y in tunnels and x==-2:
                links.append((i,node[WIDTH+1,y]))
        a,b = np.asarray(links).T
        graph = csr_matrix((np.ones(len(a)),(a,b)),shape=(len(node),len(node)))
        self.steps,self.parent = shortest_path(graph,directed=False,return_predecessors=True)

    def entrances(self, position):
        dist = distance(position,self.point)
        at = np.flatnonzero(dist<=8)
        return at,dist[at]

    def route(self, start, end):
        begins, first = self.entrances(start)
        ends, last = self.entrances(end)
        if not len(begins) or not len(ends):
            return None
        cost = first[:,None]+TILE*self.steps[begins[:,None],ends[None,:]]+last[None,:]
        i,j = np.unravel_index(cost.argmin(),cost.shape)
        if not np.isfinite(cost[i,j]):
            return None
        a,b=begins[i],ends[j]
        trail=[b]
        while trail[-1]!=a:
            trail.append(self.parent[a,trail[-1]])
        return [np.asarray(start,dtype=float),*self.point[trail[::-1]],np.asarray(end,dtype=float)]

    @staticmethod
    def advance(route, limit):
        for start,end in zip(route[:-1],route[1:],strict=True):
            gap = distance(start,end)
            if gap > limit:
                delta = end-start
                if abs(start[1]-140)<=6 and abs(end[1]-140)<=6:
                    delta[0] = (delta[0]+128)%256-128
                p = start + delta * (limit/gap)
                if abs(p[1]-140)<=6:
                    p[0] = (p[0]-16)%256+16
                return tuple(p)
            limit -= gap
        return tuple(route[-1])


@lru_cache(maxsize=2)
def corridors(tiles):
    return Corridors(tiles)


class Actor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = self.last_source = None
        self.missing = 0
        self.correcting = False
        self.correction_steps = 0

    def take(self, point):
        self.anchor = self.last_source = point
        self.missing = 0
        self.correcting = False
        self.correction_steps = 0
        return point,1.

    def wait(self, hold):
        self.missing+=1
        self.last_source=None
        if self.anchor is not None and self.missing<=hold:
            return self.anchor, (0.78 if self.missing==1 else 0.58)
        return None,1.

    def step(self, point, maze, speed, hold, opponents, limit):
        if point is None:
            return self.wait(hold)
        if self.anchor is None or distance(self.anchor,point)<=speed:
            return self.take(point)
        new_return = bool(self.missing or self.correcting or self.last_source is None)
        if not new_return and distance(self.anchor,point)<=16:
            return self.take(point)
        # A putative return on the player cannot establish a ghost track.
        # Real contact on continuous tracks takes the normal branch above.
        collision = any(distance(point,p)<=11 and distance(self.anchor,p)>18 for p in opponents)
        if collision and distance(self.anchor,point)>16:
            return self.wait(hold)
        route = maze.route(self.anchor,point)
        length = (sum(distance(a,b) for a,b in zip(route[:-1],route[1:],strict=True))
                  if route is not None else np.inf)
        if route is None or length > limit or (self.correcting and self.correction_steps>=3 and np.isfinite(limit)):
            # A long extrapolation is not an observed route. Give the new
            # location a proper reappearance rather than animating a chase.
            if np.isfinite(limit) and self.missing>hold:
                return self.take(point)
            return self.wait(hold)
        advanced=maze.advance(route,speed)
        if any(distance(advanced,p)<=11 and distance(point,p)>11 and distance(self.anchor,p)>11 for p in opponents):
            return self.wait(hold)
        self.anchor=advanced
        self.last_source=point
        self.missing=0
        self.correcting=distance(self.anchor,point)>1
        self.correction_steps+=1
        return self.anchor,0.83 if self.correcting else 1.


class RenderBridge:
    """A viewer-only bridge. The phase and contact decisions already happened."""
    def __init__(self, tiles, hold=1, player=True, limit=np.inf):
        self.maze=corridors(tiles)
        self.hold=hold
        self.player=player
        self.limit=limit
        self.actors=[Actor() for _ in range(5)]
        self.scared=False

    def reset(self):
        for a in self.actors:
            a.reset()
        self.scared=False

    def step(self,row):
        if row["phase"]!=0:
            self.reset()
            return row
        scared=bool(row["frightened"])
        if scared or self.scared:
            for actor in self.actors[1:]:
                actor.reset()
        self.scared=scared
        points=[row["pac"],*row["ghosts"]]
        visible, opacity = [], []
        for i,(a,q) in enumerate(zip(self.actors,points,strict=True)):
            if i==0 and not self.player or i and scared:
                x,alpha=a.take(q)
            else:
                if i==0:
                    others=[] if scared else [p for p in points[1:] if p is not None]
                else:
                    others=visible[:1] if visible[0] is not None else []
                x,alpha=a.step(q,self.maze,10 if i==0 else 8,self.hold,others,self.limit)
            visible.append(x)
            opacity.append(alpha)
        return {**row,"pac":visible[0],"ghosts":visible[1:],
                "heading":row["heading"] if visible[0] is points[0] else None,"bridge_alpha":opacity}
