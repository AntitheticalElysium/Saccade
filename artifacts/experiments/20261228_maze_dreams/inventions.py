"""In a dream told its place: how much of what the world recalls is its own invention, and where does it stand? The recall itself, asked for an indicator in the place of the contents; what is filed as seen, and in
doubt. 12 small mazes, 500 steps watched, 20 views of each dream.      bash ../20261226_query_speed/run.sh gpu maze ../20261228_maze_dreams/inventions.py CHECKPOINT"""
import sys

import dream as DR, reading as RE
from dream import D, M, SP, TR, torch
TR.pin_kernels(); torch.set_grad_enabled(False)
ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
m = M.M0(ck["cfg"]).cuda().eval().requires_grad_(False); m.load_state_dict(ck["model"])
eps = [e for e in D.load_split(ck["cfg"])["dev"] if RE.size(e) == 9][:12]
rec = RE.Recorded(eps, torch.device("cuda")); n = len(eps)
z = DR.Life(m, ck["cfg"], n, 1001, 1); place = m.denoiser.place; F = place.fields
for t in range(500):
    z.see(*rec.senses(t))
    if t < 499: z.act(rec.commands[:, t].cuda())
def shares(w, u):
    """At step u of w (a dream), cell by cell [n, 81]: the share of the recalled weight that falls on dreamt rows (all reads and questions); how far what it recalls lies, over how far the true surface is;
    and how wrong the expected picture is there."""
    st, pos = w.memory, rec.places[:, u].cuda()
    with TR.autocast(w.dev, w.cfg):
        st.rekey(F, st.t)
        place.tally = []
        picture, ask, _ = w.expect(pos)
        tally, place.tally = place.tally, None
        mark = torch.zeros_like(st.value[0]); mark[:, w.closed:st.t] = 1.
        got_, whole_, far_ = 0, 0, 0
        for s, y, count, fresh, none, lie, seen in tally:
            with torch.autocast("cuda", enabled=False):
                got, told = M.AS.Recall.apply(y, count, fresh, none, lie, st.key.flatten(0, 2), st.kin.flatten(0, 1), mark.flatten(0, 2), *ask.index, st.quality.flatten(), len(F.things) * F.views, 1)
            got_, whole_, far_ = got_ + got[..., 0].float().sum(-1), whole_ + told[..., SP.PAIR].float().sum(-1), far_ + told[..., 0].float().sum(-1)
        mean, std = place.pair_scale
        share, depth = got_ / whole_.clamp(min=1e-4), ((far_ / whole_.clamp(min=1e-4)) * std[0] + mean[0]).exp()
        true = SP.point(pos)[..., 3]
        off = (picture - rec.frame(u)[..., :3].float() / 255).square().mean(-1).view(n, 9, 7, 9, 7).mean((2, 4)).flatten(1)
        return share.view(n, 81), (depth.view(n, 81) / true), off, true

for name, doubted in (("filed as seen", False), ("filed in doubt", True)):
    w, rows = z.fork(130, 7, (), doubted), []
    for u in range(500, 629):
        w.act(rec.commands[:, u - 1].cuda())
        if u - 499 >= 12 and (u - 499) % 6 == 0:
            keep = w.dice.get_state(); rows.append(torch.stack([q.float() for q in shares(w, u)])); w.dice.set_state(keep)
        w.dream(rec.asked[:, 499].cuda(), camera=(*rec.camera(u), rec.motion(u)))
    share, near, off, true = torch.stack(rows, 1).flatten(1).cpu()
    solid = true < 30                                                    # (not the sky)
    print(name, f"({len(rows)} views of each of {n} mazes, steps 12 to 128)")
    for what, on in (("cells drawn right (error under 0.002)", solid & (off < .002)), ("cells drawn wrong (error over 0.02)", solid & (off > .02))):
        s_, d = share[on], near[on]
        print(f"  {what:40s}{100 * on.float().sum() / solid.float().sum():5.1f}% of them; on its own inventions {100 * s_.mean():4.0f}% of the recalled weight, over half in {100 * (s_ > .5).float().mean():4.0f}% of the cells;"
              f" what it recalls lies at {d.median():.2f} of the true distance (nearer than 0.7 of it in {100 * (d < .7).float().mean():.0f}%)")
        big = on & (share > .5)
        if big.sum() > 20: print(f"      where its inventions weigh most: they lie at {near[big].median():.2f} of the true distance; nearer than 0.7 of it in {100 * (near[big] < .7).float().mean():.0f}%")
