"""Is an agent that is off really what bowl.py makes? On one lived maze (about two minutes, on the processor):

    CUDA_VISIBLE_DEVICES= ../../../.venv/bin/python test_bowl.py

- memories moved by nothing give the picture they gave;
- moving the old memories one way gives the same picture as moving the agent, its last frames and its recent memories the other way (only what lies between them counts);
- moving everything together changes nothing.
"""
import copy

import numpy as np

import bowl as B


def main():
    import torch
    from maze_cpu import net, DATA, J
    from saccade import space as SP
    model, cfg, _ = net(4)
    torch.set_num_threads(4)
    g, j = np.load(J.PANEL)["mazes"][0]
    with torch.no_grad():
        w, st = J.life(model, cfg, [DATA.Episode("artifacts/maze_v2", int(g), int(j), 1000, f"maze-v2:{g}:{j}")], [0, int(g), int(j)])
        w["record"] = w["record"].float()
        st.rekey(model.denoiser.place.fields, st.t)
        for t, shift, angle in ((657, (.6, -.8), np.radians(15)), (881, (-.2, .1), np.radians(-5))):
            row, eye = t + J.P - B.OLD, st.eye[0, t + J.P]
            exact = B.drawn(model, cfg, w, st, t)
            nothing = B.drawn(model, cfg, w, B.moved(st, row, eye, (0., 0.), 0.), t)
            off = B.drawn(model, cfg, w, B.moved(st, row, eye, shift, angle), t)

            c, s = np.cos(angle), np.sin(angle)
            R, d = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32), torch.tensor([*shift, 0.], dtype=torch.float32)
            back = lambda x: (x - eye - d) @ R + eye                     # the inverse of x -> R (x - eye) + eye + d
            other, z = copy.copy(st), slice(row, None)
            other.point, other.eye = st.point.clone(), st.eye.clone()
            other.point[:, z, :, :3], other.eye[:, z] = back(other.point[:, z, :, :3]), back(other.eye[:, z])
            pos = w["c"]["position"].clone()
            v = SP.view(pos)                                             # [.., 3, 4]: a view of back(x) must see what the old one saw of x: x = R (back - eye) + eye + d
            pos[..., :12] = torch.cat([v[..., :3] @ R, (v[..., :3] @ (eye + d - R @ eye))[..., None] + v[..., 3:]], -1).flatten(-2)
            pts = SP.point(pos).clone()
            pts[..., :3] = back(pts[..., :3])
            n = 12 + 4 * SP.N
            pos[..., 12:n], pos[..., n:n + 3] = pts.flatten(-2), back(SP.eye(pos))
            moved_agent = w | {"c": w["c"] | {"position": pos}}
            same = B.drawn(model, cfg, moved_agent, other, t)
            whole = copy.copy(st)
            whole.point, whole.eye = st.point.clone(), st.eye.clone()
            whole.point[..., :3], whole.eye = back(whole.point[..., :3]), back(whole.eye)
            still = B.drawn(model, cfg, moved_agent, whole, t)
            size = lambda a, b: float((a - b).square().mean())
            print(f"frame {t}: being off changes the picture by {size(off, exact):.5f}. Moved by nothing: {size(nothing, exact):.7f}; the agent moved instead, against the memories moved: {size(same, off):.7f}; everything moved: {size(still, exact):.7f}", flush=True)
            assert max(size(nothing, exact), size(same, off), size(still, exact)) < .02 * size(off, exact)      # (rounding: a point on the edge of a cell may fall on its other side)
    print("all hold")


if __name__ == "__main__":
    main()
