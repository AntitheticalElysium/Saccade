# Both packages get the same changes; where the two worlds differ, it is said so. MAZE: the package of Memory Maze, whose places are points in space.
m, t, y = "model.py", "train.py", "m0.yaml"

# ---- the store: what each organ delivered, one row per moment, and the key made from it ----
sub(m, "from saccade import fused as FU, space as SP\n" if MAZE else "from saccade import fused as FU\n",
    "from saccade import asking as AS, fused as FU" + (", space as SP" if MAZE else "") + "\n")
where = '"point": 0, "eye": 0' if MAZE else '"pos": 0'
facing = ', "ahead": 0' if MAZE else ''                                  # (which way the camera looked: the motor's affair)
sub(m, f'ROWS = {{"key": 0, "quality": 0, {where}, "world": -1, "life": -1}}',
    f'ROWS = {{"look": 0, "sharp": 0, "at": -1, "codes": 0, "there": 0, "quality": 0, {where}{facing}, "world": -1, "life": -1}}\n'
    '    key = kin = None                                                     # made from the codes, with the views as they are now, for whoever is about to ask (rekey)')
span(m, '    """The experience store of n streams, a row per frame, append-only:', '    ROWS = {',
     '    """The experience store of n streams, a row per frame, append-only. What each organ delivered at that moment, in its own code: the look of every world cell, the\n'
     '    sharp look where the eye was (`at`: at which cells), and the codes of the whole moment, side by side, with which of them are `there`; and what the denoiser wrote:\n'
     '    one value per world cell and writing layer, and the write\'s log quality. The key (asking.Fields) is made from the codes: `key` for each cell, `kin` for the moment.\n'
     '    The facts of the frame: ' + ("each cell's world point and distance, its camera's place" if MAZE else "position") + ', life, world and, by its place in the row order, time. The streams share the\n'
     '    cursor t; the first `blank` rows stand for the frames before a stream."""\n')
sub(m, "        self.key = torch.zeros(n, capacity, S, mem.H * mem.hd, **half)\n",
    '''        f = mem.fields
        self.look, self.sharp = torch.zeros(n, capacity, S, f.things["look"], **half), torch.zeros(n, capacity, G, f.things["sharp"], **half)
        self.at = torch.full((n, capacity, G), -1, dtype=torch.int16, device=device)
        self.codes = torch.zeros(n, capacity, sum(f.moments.values()), **half)
        self.there = torch.zeros(n, capacity, len(f.moments), dtype=torch.bool, device=device)
''' + ("        self.ahead = torch.zeros(n, capacity, 3, device=device)\n" if MAZE else ""))
if not MAZE:
    sub(m, "self.offset, self.sim, self.window = loc.offset[self.slots], loc.sim[self.slots][:, self.slots].contiguous(), mem.window",
        "self.offset, self.slot, self.window = loc.offset[self.slots], loc.slot, mem.window\n"
        "        far = (self.offset[:, None] - self.offset).float().square().sum(-1)   # how far the body has moved between two sightings of one spot: by the two cells\n"
        "        self.lie = torch.stack([torch.exp(-far / (4 * s * s)) for s in mem.near], -1)   # [cell then, cell now, scales]")
span(m, "    def append(self, at: slice, key, pos, world, life):", "    @torch.no_grad()\n    def compact(self, prefix):", '''    def append(self, at: slice, P, pos, world, life, codes, there):
        """The frames at rows `at`: their facts, and what each organ delivered. Their values and quality follow, layer by layer, in the pass."""
        half = lambda x: x.detach().to(self.look.dtype)
''' + ("        self.point[:, at], self.eye[:, at], self.ahead[:, at] = SP.point(pos)[:, :, self.slots], SP.eye(pos), F.normalize(SP.view(pos)[..., 2, :3], dim=-1)\n        self.world[:, at], self.life[:, at] = world, life\n" if MAZE else
       "        self.pos[:, at], self.world[:, at], self.life[:, at] = pos, world, life\n") + '''        self.look[:, at], self.sharp[:, at], self.at[:, at] = half(P.p[:, :, self.slots]), half(P.g), self.slot[window(P.fix)].to(self.at.dtype)
        self.codes[:, at], self.there[:, at] = half(codes), there

    @torch.no_grad()
    def rekey(self, fields, stop, piece=512):
        """The key of every row before `stop`, from its codes and the views as they are now."""
        (n, cap, S, _), half = self.look.shape, dict(device=self.look.device, dtype=self.look.dtype)
        self.key, self.kin = torch.zeros(n, cap, S, fields.T, **half), torch.zeros(n, cap, fields.M, **half)
        for a in range(0, stop, piece):
            s = slice(a, min(a + piece, stop))
            self.key[:, s] = fields.thing(self.look[:, s], self.sharp[:, s], self.at[:, s].long()).to(self.key.dtype)
            self.kin[:, s] = fields.moment(*self.split(fields, s)).to(self.kin.dtype)

    def split(self, fields, s):
        """The codes of the whole moments at rows s, organ by organ, and where each is there."""
        parts = self.codes[:, s].split(list(fields.moments.values()), -1)
        return dict(zip(fields.moments, parts)), {n: self.there[:, s, i] for i, n in enumerate(fields.moments)}

''')
sub(m, "        z.value = self.value[:, rows]\n        return z\n", "        z.value = self.value[:, rows]\n        if self.key is not None:\n            z.key, z.kin = self.key[rows], self.kin[rows]\n        return z\n")
sub(m, "        z.value = grow(self.value, 2, 0)\n        return z\n", "        z.value, z.key, z.kin = grow(self.value, 2, 0), None, None\n        return z\n")
sub(m, "        for k in self.ROWS:\n            getattr(self, k)[:, :self.t] = state[k].to(self.world.device)", "        for k in state.keys() - {\"value\"}:\n            getattr(self, k)[:, :self.t] = state[k].to(self.world.device)")
if not MAZE:
    sub(m, "        Returns Sightings' (src, where, spans).\"\"\"", "        Returns Recall's (src, where, spans, how two views lie to each other).\"\"\"")
    sub(m, "        return src.int(), (lane * cap + row).int(), spans.int().contiguous()\n", "        return src.int(), (lane * cap + row).int(), spans.int().contiguous(), self.lie\n")

# ---- the memory: what the denoiser writes, as before; how it asks, in the one way ----
span(m, '    """What the denoiser writes and how it reads (AGENT.md decision 6).', "    def __init__(self, cfg):", '''    """What the denoiser writes and how it asks (EYE_AND_MEMORY.md, One way of asking). Written: at the first of each pair of layers, a value per world cell, the pass's own
    coarse token plus the glimpse's at its cell (the one-pass writer). Asked: at the same layers, each world cell's token asks the sightings of its own spot, in the way
    every asker does (asking.py): its state says what each part of the question holds, how much each counts, how sharp the choice is and how much recency matters; a few
    questions share the contents and differ in the rest. It is told what comes back in its own contents, and how strong and how old the match was. Both layers of the pair
    add it through their own read-in and per-channel gate, started at zero."""

''')
memory_init = '''        a, W, p, g = m["asking"], d["width"], pc["periphery"]["token_dim"], pc["fovea"]["token_dim"]
        assert d["layers"] % m["stores"] == 0
        self.window, self.c = d["temporal_window"], m["value_channels"]
        self.share, self.actions = d["layers"] // m["stores"], cfg["data"]["actions"]   # layers per read
        self.context = math.log(sc["ramp"][0] * sc["context_signal"] / sc["k_max"] + sc["ramp"][1])   # life's quality
        self.location = LOCATION
        self.phi_v = nn.ModuleList([nn.Linear(W, self.c) for _ in range(m["stores"])])
        self.first_draws(cfg)
        self.told = TOLD                                                 # what the display or the instruction says
        with torch.random.fork_rng():                                    # its own draws: the rest of the agent begins as in the run it is compared with
            torch.manual_seed(a["seed"])
            self.fields = AS.Fields(dict(look=p, sharp=g), dict(light=pc["lighting"]["dim"], moved=MOVED, command=self.actions + 1, told=self.told, belief=cfg["belief"]["width"],
                                                                came=2, surprised=cfg["heads"]["reward"]["bins"] + 1, broken=a["broken"]), a)
            self.question = AS.Question(W, self.fields.sizes(), a["world"]["heads"], a["world"], one=True, empty=False)
        self.H, self.pairs = a["world"]["heads"], PAIRS
        self.lie = nn.Parameter(torch.zeros(W, self.H * self.pairs))     # how much it matters how the two views lie to each other, from zero
        self.tell = nn.Parameter(torch.zeros(m["stores"], 2 * self.H, self.c))   # how strong the match was and how old, from zero
'''.replace("LOCATION", "Screen(m)" if MAZE else 'Location(m["phases"])').replace("TOLD", '3' if MAZE else '(N - m["cells"]) * p').replace("MOVED", "SP.MOTION" if MAZE else "2").replace(
    "PAIRS", "SP.PAIR" if MAZE else 'len(a["world"]["near"])')
if MAZE:
    memory_init += '''        self.mix = nn.Parameter(torch.eye(self.c).repeat(m["stores"], 1, 1))   # what is recalled, turned by how its view differs from
        self.turn = nn.Parameter(torch.zeros(m["stores"], SP.PAIR, self.c))    # this one: a mix of its channels, each scaled; from zero
        self.register_buffer("pair_scale", torch.tensor(m["reader"]["pair_scale"]), persistent=False)
'''
else:
    memory_init += '''        self.near = a["world"]["near"]
'''
span(m, '        r, W = m["reader"], d["width"]\n', "        self.output = nn.Parameter(torch.eye(self.c)", memory_init)
sub(m, "        self.output = nn.Parameter(torch.eye(self.c).repeat(m[\"stores\"], self.H, 1, 1) / self.H)   # the heads' mean\n",
    "        self.output = nn.Parameter(torch.eye(self.c).repeat(m[\"stores\"], self.H, 1, 1) / self.H)   # the questions' mean\n")
memory_body = '''    def first_draws(self, cfg):
        """The old reader's first weights are drawn and thrown away, in its order: so every other part of the agent starts with the very weights it had in the run that
        this one is compared with."""
        r, W, pc = cfg["memory"]["reader"], cfg["denoiser"]["width"], cfg["perception"]
        wide = r["heads"] * cfg["memory"]["value_channels"]
        sensed = pc["periphery"]["token_dim"] + pc["lighting"]["dim"] + MOVED + self.actions + 1 + SEEN + r["where_dim"]
        nn.Embedding(N, r["where_dim"])
        for a, b in ((sensed, r["key_hidden"]), (r["key_hidden"], wide), (CLOCK, r["clock_hidden"]), (r["clock_hidden"], wide), (W, wide), (wide, r["heads"])):
            nn.Linear(a, b)

    def store(self, n, capacity, device, blank=0):
        return PlaceStore(self, n, capacity, device, blank)

    def organs(self, P: Percept, c: dict, prefix, belief, surprise):
        """What each organ delivered of the whole moment at the chunk's new frames [B, T, sizes], and which are there [B, T, fields]. belief [B, T, W]: Mamba's state once it
        has taken the frame in; surprise [B, T, bins + 1]: what came with each frame, less what was expected (Outcome.surprise). What came of a moment (the reward and the
        ending of its step), and how that surprised, arrive with the next frame of its life: the chunk's last one waits (settle). Nobody finds there the reward of the frame it
        is foreseeing: the denoiser asks only what is older than its window, or of an earlier life; Mamba, what is older than the chunk."""
        s, first = slice(prefix, None), c["first"]
        B, T = belief.shape[:2]
        next_ = lambda x: F.pad(x[:, prefix + 1:].float(), (0, 1))
        come = torch.stack([SYMLOG(next_(c["reward"])), next_(c["terminated"])], -1)
        dice = torch.Generator(P.p.device).manual_seed(int(c["world"][0, -1].clamp(min=0)) * 1_000_003 + int(c["ts"][0, -1]))
        codes = dict(light=P.v, moved=MOTION,
                     command=F.one_hot(c["prev_action"][:, s] + 1, self.actions + 1),
                     told=TOLDCODE, belief=belief, came=come, surprised=F.pad(surprise[:, 1:], (0, 0, 0, 1)),
                     broken=torch.randn(B, T, self.fields.moments["broken"], device=P.p.device, generator=dice))      # the broken organ: noise
        there = {n: c["valid"][:, s] for n in codes}
        for n in self.fields.NEXT:
            there[n] = F.pad(c["valid"][:, s][:, 1:] & ~first[:, prefix + 1:], (0, 1))
        there = {n: v & self.fields.on[i] for i, (n, v) in enumerate(there.items())}
        assert list(codes) == list(self.fields.moments)
        return {n: v.detach().float() for n, v in codes.items()}, there

    def value(self, s, h, fix, slots):
        """Hidden states [B, T, >= N + G, W] -> each world cell's value [B, T, S, c]: phi_V of its token, each glimpse
        token's added at its cell."""
        v = self.phi_v[s](h[:, :, :N + G])
        v = v[:, :, :N].scatter_add(2, window(fix)[..., None].expand(-1, -1, -1, self.c), v[:, :, N:])
        return v[:, :, slots]

    def ask(self, x):
        """The states x [Q, W] of the asking cells -> what their questions hold, and how much each part, recency, "nothing" and the lie of the two views count."""
        y, count, fresh, none = (z.squeeze(1) for z in self.question(x[:, None], self.fields.there()))
        with torch.autocast("cuda", enabled=False):
            lie = (self.question.norm(x.float()) @ self.lie).unflatten(-1, (self.H, self.pairs))
        return y, count, fresh, none, F.pad(lie, (0, (1 << (self.pairs + 1).bit_length()) - self.pairs))      # (room for what the asker is told; a power of two for the kernel)

    def hear(self, y, seen, s):
        """What the questions brought back y [Q, H, c], and the average of how the views lie, of 1 and of the log age under the same weights: -> one read [Q, c]."""
HEAR
        return r + torch.cat([seen[..., self.pairs], seen[..., self.pairs + 1] / 8], -1) @ self.tell[s]

    def read(self, s, x, store: PlaceStore, index, *fresh):
        """The frames x [B, T, n, W] at read s: every world cell's read [B, T, S, c] of its sightings `index`; fresh: the
        chunk's own keys and values, attached."""
        z = x[:, :, store.slots].flatten(0, 2)
        ask = checkpoint(self.ask, z, use_reentrant=False) if torch.is_grad_enabled() else self.ask(z)   # its steps are made again, not kept
        with torch.autocast(x.device.type, enabled=False):
            y, seen = AS.Recall.apply(*ask, store.key.flatten(0, 2), store.kin.flatten(0, 1), store.value[s].flatten(0, 2), *index, store.quality.flatten(),
                                      len(self.fields.things) * self.fields.views, x.shape[1], *fresh)
            if self.tally is not None:
                self.tally.append((s, *(q.detach() for q in ask), seen))
            y = checkpoint(self.hear, y, seen, s, use_reentrant=False) if torch.is_grad_enabled() else self.hear(y, seen, s)
        return y.view(*x.shape[:2], len(store.slots), self.c)
    tally = None                                                         # a list that receives every read's questions, when someone wants to look at them

    def inject(self, i, x, r):
        """x <- x + gamma (.) W_out r at layer i, on the world cells' coarse tokens."""
        r, slot = self.read_in[i](r), self.location.slot
        if FU.bf16_autocast(x) and x.dtype == torch.float32 and x.is_contiguous() and r.dtype == torch.bfloat16:
            return FU.Inject.apply(x, r.contiguous(), self.gate[i], slot)
        add = (r * self.gate[i])[:, :, slot.clamp(min=0).long()] * (slot >= 0)[:, None]
        return torch.cat([x[:, :, :N] + add.to(x.dtype), x[:, :, N:]], 2)

    @torch.no_grad()
    def settle(self, store: PlaceStore, c: dict, at, surprise):
        """What came of the last stored moment, and how it surprised [B, bins + 1], arrive with frame `at` of c, the first that isn't stored yet."""
        t, f = store.t, self.fields
        told = dict(came=torch.stack([SYMLOG(c["reward"][:, at].float()), c["terminated"][:, at].float()], -1), surprised=surprise)
        goes_on = c["valid"][:, at - 1] & c["valid"][:, at] & ~c["first"][:, at]
        for i, (n, first) in enumerate(zip(f.moments, itertools.accumulate((0, *f.moments.values())))):
            if n in f.NEXT:
                store.codes[:, t - 1, first:first + f.moments[n]], store.there[:, t - 1, i] = told[n].to(store.codes.dtype), goes_on & f.on[i]

    def run(self, store: PlaceStore, P: Percept, c: dict, prefix, belief, surprise, reads=True):
        """A chunk c of the store's streams (data.gather's fields [B, L]; the first `prefix` frames context only, already
        stored) whose new frames' percepts are P, Mamba's states after them `belief`, and what surprised with each `surprise`: their facts and codes are appended here, their
        values by the pass that reads (PlaceRun; reads: whether there will be one). The caller advances store.t once every stream's rows are written."""
        t, new, f = store.t, c["valid"].shape[1] - prefix, self.fields
        world, life, pos = c["world"].masked_fill(~c["valid"], -1), c["episode"], c["position"]
        codes, there = self.organs(P, c, prefix, belief, surprise)
        store.append(slice(t, t + new), P, pos[:, prefix:], world[:, prefix:], life[:, prefix:], torch.cat(list(codes.values()), -1), torch.stack(list(there.values()), -1))
        f.observe("look", P.p.detach()[:, :, store.slots]), f.observe("sharp", P.g.detach())
        for n in codes:
            f.observe(n, codes[n], there[n])
        if not reads:
            return None
        store.rekey(f, t)
        with f.asked_by("denoiser"):                                     # attached: the views learn from them
            key = f.thing(P.p.detach()[:, :, store.slots], P.g.detach(), store.at[:, t:t + new].long()), f.moment(codes, there)
        store.key[:, t:t + new], store.kin[:, t:t + new] = (k.detach().to(store.key.dtype) for k in key)
        row = torch.arange(t - prefix, t + new, device=pos.device).expand_as(world)
        lane = torch.arange(len(world), device=pos.device)[:, None].expand_as(world)
        return PlaceRun(self, store, lane, row, pos, world, life, t + new, c["fixation"], key)


'''
if MAZE:
    memory_body = (memory_body.replace("MOVED", "SP.MOTION").replace("SEEN", "2").replace("CLOCK", "1").replace("MOTION,\n", 'SP.motion(c["position"])[:, s],\n', 1)
                   .replace("SP.SP.motion", "SP.motion").replace("TOLDCODE", 'c["felt"][:, s, -self.told:]')
                   .replace("HEAR\n", '''        view = seen[..., :SP.PAIR] / seen[..., SP.PAIR:SP.PAIR + 1].clamp(min=1e-4)     # turned by how the views they chose differ from this one
        r = torch.einsum("qhj,hkj->qk", y + (y @ self.mix[s]) * (view @ self.turn[s]), self.output[s])
'''))
else:
    memory_body = (memory_body.replace("+ MOVED +", "+ 2 +").replace("SEEN", "1").replace("CLOCK", "2")
                   .replace("moved=MOTION,", 'moved=(c["position"][:, s] - c["position"][:, prefix - 1:-1]) * ~first[:, s, None],')
                   .replace("TOLDCODE", "P.p[:, :, ~self.location.world].flatten(2)")
                   .replace("HEAR\n", '''        r = torch.einsum("qhj,hkj->qk", y, self.output[s])
'''))
span(m, "        # The clock is evaluated at a few points and interpolated over every age in the kernel: Chebyshev nodes in log\n", "class PlaceReads:", memory_body.lstrip("\n"))
sub(m, "        self.gate = nn.ParameterList([nn.Parameter(torch.zeros(W)) for _ in range(d[\"layers\"])])\n    def first_draws",
    "        self.gate = nn.ParameterList([nn.Parameter(torch.zeros(W)) for _ in range(d[\"layers\"])])\n\n    def first_draws")

# ---- Mamba asks the same memory, in the same way ----
span(m, "@dataclass(frozen=True)\nclass AssociationCarry:", "class SpatialFusion(nn.Module):", '''@dataclass(frozen=True)
class Past:
    """What Mamba may ask in B streams: the earlier moments of their worlds. key [B, R, M]: their part of the shared key; what [B, R, c]: what Mamba reads of them; born [B, R]:
    the row in which each was lived (-1: no moment of this world); now [B]: the next frame's row."""
    key: Tensor
    what: Tensor
    born: Tensor
    now: Tensor

    def reset(self, first, fresh):
        """Before a frame that starts a life (first [B]) its world's past stays; before one that starts a world (fresh [B]) nothing is left."""
        return Past(self.key, self.what, torch.where(fresh[:, None], -1, self.born), self.now)


class Recollection(nn.Module):
    """How Mamba asks the memory (EYE_AND_MEMORY.md, One way of asking). Before its 4th layer, every percept token asks all the earlier moments of its world: in training, those
    before the chunk, whose frames are computed at once. At first its questions hold nothing, so each blends the whole past, over a span of its own (what served best in
    20261223_own_errors); what to put in them, to ask in moments like this one, is learned. It reads of each moment a view of its own, made from what the organs delivered, at the
    time of asking: nothing has to be learned about writing. It is told how strong the match was and how old. The answers enter through a small network that starts at zero."""

    def __init__(self, W, cfg, fields):
        super().__init__()
        a = cfg["memory"]["asking"]
        m = a["mamba"]
        self.layer, self.fields, self.room = m["layer"], [fields], 1     # (in a list: the key is the memory's, not Mamba's); room: rows of a past of constant size
        self.question = AS.Question(W, [a["view_moment"]] * (a["slots"] * a["views"]), m["heads"], m)
        self.view = nn.Linear(sum(fields.moments.values()), m["values"])
        self.read = nn.Sequential(nn.Linear(W + m["heads"] * (m["values"] + 2), m["hidden"]), nn.SiLU(), nn.Linear(m["hidden"], W))
        nn.init.zeros_(self.read[-1].weight), nn.init.zeros_(self.read[-1].bias)

    def nothing(self, n, device, rows=1):
        return Past(torch.zeros(n, rows, self.question.D, device=device), torch.zeros(n, rows, self.view.out_features, device=device),
                    torch.full((n, rows), -1, device=device), torch.zeros(n, dtype=torch.long, device=device))

    def past(self, store, rows=None, t=None):
        """The past of a store's streams, as the frames from row t on may ask it (None: those that come next). rows: how many to make room for (None: as many as there are)."""
        f, now, stop = self.fields[0], t or store.t, min(t or store.t, store.t)
        rows = rows or stop
        codes, there = store.split(f, slice(0, rows))
        world, row = store.world[:, :rows], torch.arange(rows, device=store.world.device)
        with f.asked_by("mamba"), torch.autocast(world.device.type, enabled=False):
            whole = f.whole(codes, there)
            key, what = f.moment(codes, there, whole), self.view(whole)
        return Past(key, what, torch.where((world == world[:, stop - 1:stop]) & (world >= 0) & (row < stop), row, -1), torch.full((len(world),), now, device=world.device))

    def forward(self, x, past, fresh=None):
        """The residual stream x [B, 2 T, W] of (percept, action) pairs -> x with the answers added to the percepts, and the past for the frames after these. fresh [B, T]: the
        frames that start a world."""
        with torch.autocast(x.device.type, enabled=False):
            p, a = x[:, ::2].float(), x[:, 1::2].float()
            gone = p.new_zeros(p.shape[:2], dtype=torch.bool) if fresh is None else fresh.cumsum(1) > 0
            args = p, past.key, past.what, past.born, past.now, gone
            p = p + (checkpoint(self.ask, *args, use_reentrant=False) if torch.is_grad_enabled() else self.ask(*args))      # its steps are made again, not kept
            return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype), Past(past.key, past.what, torch.where(gone[:, -1:], -1, past.born), past.now + p.shape[1])

    def ask(self, p, key, what, born, now, gone):
        """The percepts p [B, T, W] ask; gone [B, T]: whether another world has begun since. -> what they add to themselves."""
        q = self.question
        y, count, recent, none = (z.squeeze(2) for z in q(p[:, :, None], self.fields[0].there()[-q.P:]))          # [B, T, heads, ..]
        ok = (born >= 0)[:, None] & ~gone[..., None]                                                              # [B, T, R]
        age = (now[:, None, None] + torch.arange(p.shape[1], device=p.device)[:, None] - born[:, None]).clamp(min=1).float().log()
        newest = torch.where(ok, age, torch.inf).amin(-1, keepdim=True)
        z = torch.einsum("bthm,brm->bthr", y * count[..., q.part], key) - recent[..., None] * (age - newest.nan_to_num(posinf=0.))[:, :, None]
        w = torch.cat([none[..., None], z.masked_fill(~ok[:, :, None], -torch.inf)], -1).softmax(-1)[..., 1:]     # [B, T, heads, R], beside "nothing"
        told = torch.cat([w @ what[:, None], w.sum(-1, keepdim=True), (w * age[:, :, None]).sum(-1, keepdim=True) / 8], -1)
        if self.tally is not None:
            self.tally.append((y, count, recent, none, w))
        return self.read(torch.cat([q.norm(p), told.flatten(-2)], -1))
    tally = None                                                         # a list that receives every pass's questions and what they weigh, when someone wants to look at them


''')
sub(m, "        self.association = Association(W, cfg)\n", '''        r = cfg["memory"]["association"]                                 # its old memory: only the first draws are made, and thrown away (PlaceMemory.first_draws);
        for a, c in ((W, r["keys"]), (W, r["keys"]), (W, r["values"]), (W + r["values"], r["hidden"]), (r["hidden"], W)):             # M0 gives it its way of asking
            nn.Linear(a, c)
''')
sub(m, "    def initial(self, batch: int, device=None):\n        return (*(m.initial(batch, device) for m in self.mixers),\n                self.association.initial(batch, device or self.memory_out.weight.device))\n",
    "    def initial(self, batch: int, device=None, rows=1):\n        return (*(m.initial(batch, device) for m in self.mixers), self.recollection.nothing(batch, device or self.memory_out.weight.device, rows))\n")
sub(m, "The carry's last entry is the\n        association's; fresh [B, T]", "The carry's last entry is the\n        past it may ask; fresh [B, T]")
sub(m, "            if i == self.association.layer:\n                x, table = self.association(x, carry[-1], first, fresh)\n", "            if i == self.recollection.layer:\n                x, past = self.recollection(x, carry[-1], fresh)\n")
sub(m, "        return self.final_norm(x), (*out, table)\n", "        return self.final_norm(x), (*out, past)\n")
sub(m, "        self.pixels, self.tsp, self.outcome = PixelDecoder(cfg), TSP(cfg), Outcome(cfg)\n", '''        with torch.random.fork_rng():                                    # (its own draws: PlaceMemory)
            torch.manual_seed(cfg["memory"]["asking"]["seed"] + 2)
            self.belief.recollection = Recollection(cfg["belief"]["width"], cfg, self.denoiser.place.fields)
        self.pixels, self.tsp, self.outcome = PixelDecoder(cfg), TSP(cfg), Outcome(cfg)
''')
sub(m, "    def reward_logp(self, h: Tensor, r: Tensor) -> Tensor:\n", '''    @torch.no_grad()
    def surprise(self, belief, r, ended):
        """What came with a frame, its reward r and whether it ended the life, less what the belief predicted before it expected [.., bins + 1]: bin by bin, then the ending's
        chance given that reward. Signed, in the forecast's own units (Codex, 20261223_context_review: heads_belief.json, resR)."""
        h = self.features(belief, None)
        came = torch.cat([F.one_hot(self.bin_of(r), self.bins).float(), ended.float()[..., None]], -1)
        return came - torch.cat([self.bin_logp(h).exp(), torch.sigmoid(-self.cont_logit(h, r).float())[..., None]], -1)

    def reward_logp(self, h: Tensor, r: Tensor) -> Tensor:
''')
sub(m, "import copy, math\n", "import copy, itertools, math\n")

# ---- the pass that writes and asks ----
sub(m, "        new, st = self.key.shape[1], self.store\n", "        new, st = self.key[0].shape[1], self.store\n")
sub(m, "        return (self.key, v) if torch.is_grad_enabled() else ()\n", "        return (*self.key, v) if torch.is_grad_enabled() else ()\n")

# ---- living one frame at a time isn't part of this test ----
span(m, "class PlaceStream(PlaceReads):", "@torch.no_grad()\ndef place_context(", "")
sub(m, "    if place is not None:\n        place.capture = []\n", "")
sub(m, "    if place is not None:\n        place.commit(Percept(*x, fix), prev_action" + (", pos" if MAZE else "") + ")\n", "")

# ---- the trainer ----
sub(t, "   # a life in a new world: nothing remembered\n", """   # a life in a new world: nothing remembered
        carry, empty = (*carry[:-1], model.belief.recollection.past(place)), carry[-1]     # what Mamba may ask: the store's rows, all from before this chunk
""")
sub(t, "            y, after = model.belief(x, carry, seq, fresh=fresh)\n", "            y, after = model.belief(x, carry, seq, fresh=fresh)\n            state = y[:, ::2].detach()                                   # once it has taken the frame in\n")
sub(t, "            return emb, pred, nxt, after\n        _, b_pred, nxt, new_carry = believe(Pc)\n", "            return emb, pred, nxt, after, state\n        _, b_pred, nxt, new_carry, state = believe(Pc)\n")
sub(t, "        run = model.denoiser.place.run(place, Pc, t, P)\n", """        surprise = model.outcome.surprise(b_pred[:, P:].detach(), t["reward"][:, P:], t["terminated"][:, P:])
        run = model.denoiser.place.run(place, Pc, t, P, state, surprise)
""")
sub(t, "    return {k: v.float() for k, v in terms.items()}, new_carry, new_cache, new_record\n", "    return {k: v.float() for k, v in terms.items()}, (*new_carry[:-1], empty), new_cache, new_record\n")
sub(t, "update, record, place, gaze_credit=None):", "update, record, place, gaze_credit=None, aside=None):")
sub(t, "    The reward, continuation and forecast heads read a second Mamba pass over detached percepts:",
    "    aside: a list that receives what the motor watches (motor.Watcher), detached. The store's last row must be settled (PlaceMemory.settle).\n"
    "    The reward, continuation and forecast heads read a second Mamba pass over detached percepts:")
sub(t, "Mamba's (its association's table with it), ", "Mamba's (its last entry, the past that it may ask, is made here), ")
sub(t, "        bp, cells = b_pred[:, P:], M.window(fix[:, P:])\n",
    "        if aside is not None:\n            aside.append(dict(x=x0, memory=tuple(z.detach() for z in memory), before=b_pred[:, P:].detach().float(), after=state.float(), c=t))\n"
    "        bp, cells = b_pred[:, P:], M.window(fix[:, P:])\n")
sub(t, "def groups(terms: dict) -> dict:\n", '''@torch.no_grad()
def live(model, cfg, c, Pe, embs, rin, gen=None, other=None, block=64):
    """One world lived from its first moment, block by block, as in training. c: its fields [1, L]; Pe, embs: its percepts and their embeddings; rin: its spatial record as the
    denoiser reads it (on the host). gen: the noise of the denoiser's own passes, which write its notes (None: no notes). other: the finished store of another world, whose rows of
    the same age Mamba asks in place of its own. -> the belief predicted before each frame and Mamba's state after it [1, L, W], and the store."""
    place, P, dev, L = model.denoiser.place, cfg["data"]["context_prefix"], embs.device, embs.shape[1]
    st, carry, before, after = place.store(1, P + L, dev, blank=P), model.belief.initial(1, dev), [], []
    last = torch.zeros(1, 1, cfg["belief"]["width"], device=dev)         # the belief predicted for the frame after the block
    for a in range(0, L, block):
        s, first = slice(a, min(a + block, L)), c["first"][:, a:a + block]
        if a:
            now = {n: c[n][:, a - 1:a + 1] for n in ("reward", "terminated", "first")} | {"valid": torch.ones(1, 2, dtype=torch.bool, device=dev)}
            place.settle(st, now, 1, model.outcome.surprise(last[:, 0], now["reward"][:, 1], now["terminated"][:, 1]))
        past = model.belief.recollection.past(st if other is None else other, t=st.t)
        x = model.belief.tokens(embs[:, s], *(c[k][:, s] for k in ("reward", "terminated", "action", "felt") if k in c))
        y, carry = model.belief(x, (*carry[:-1], past), first.long().cumsum(1).repeat_interleave(2, 1), fresh=torch.arange(s.start, s.stop, device=dev)[None] == 0)
        before.append(torch.cat([last.to(y.dtype), y[:, 1::2][:, :-1]], 1) * (~first)[..., None]), after.append(y[:, ::2])
        last = y[:, -1:]
        j = torch.arange(a - P, s.stop, device=dev)
        ok, j = j[None] >= 0, j.clamp(min=0)
        cc = {**{n: c[n][:, j] for n in c if n != "frames"}, "valid": ok}
        run = place.run(st, M.Percept(*(z[:, s] for z in (*Pe.parts(), Pe.fix))), cc, P, after[-1], model.outcome.surprise(before[-1], c["reward"][:, s], c["terminated"][:, s]), gen is not None)
        if gen is not None:
            seen = torch.cat(before[-2:], 1)[:, j - max(0, a - block)]
            M.place_context(model.denoiser, tuple(z[:, j] for z in Pe.parts()), cc["prev_action"], (model.belief.memory(seen), rin[:, j.cpu()].to(dev)), cc["fixation"], cc["episode"],
                            ok, cc["position"], run, cfg, gen)
        st.t += s.stop - s.start
    return torch.cat(before, 1), torch.cat(after, 1), st


def groups(terms: dict) -> dict:
''')
span(t, "            x = model.belief.tokens(torch.cat(embs, 1), c[\"reward\"],", "            at = np.cumsum([0, ", '''            gc = torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + int(lives[0]) * 4_099 + 4_098)
            b_pred, _, st = live(model, cfg, c, Pe, torch.cat(embs, 1), rin, gc)
''')
sub(t, "beliefs and the spatial history from each life's start; the store written over the whole\n    world in 64-frame chunks in their context role (as in life), every window's frames reading it at each level.",
       "beliefs, the spatial history and the store from the world's first moment, in 64-frame chunks as\n    in training (live), every window's frames reading the store at each level.")
sub(t, ', "clock_error": model.denoiser.place.clock_error()}', "}")
sub(t, "rank of the periphery tokens; and the clock's interpolation error.", "rank of the periphery tokens.")

# (the training loop itself)
sub(t, "from saccade import data as D, model as M, space as SP\n" if MAZE else "from saccade import data as D, model as M\n",
    "from saccade import data as D, model as M, watch as WA" + (", space as SP" if MAZE else "") + "\nfrom saccade.motor import Watcher\n")
sensor = "None" if MAZE else 'cfg["memory"]["sensor"]'
sub(t, f'    streams = D.Streams(eps, d["streams"], P, seed=world_seed, sensor={sensor}, corpora=d["corpora"])\n', f'    streams = WA.Lessons(eps, d["streams"], P, seed=world_seed, sensor={sensor}, corpora=d["corpora"])     # the same games in the same order, with what to imitate\n')
sub(t, "    controller = Controller(model, cfg, out_dir, dev, world_seed)\n", "    controller = Controller(model, cfg, out_dir, dev, world_seed)\n    watcher = Watcher(model, cfg, dev, world_seed)                       # the motor, and all that it learns by; its draws are its own\n    fields = model.denoiser.place.fields\n")
sub(t, '    latest = out_dir / "latest.pt"\n', '    model.belief.recollection.room = place.world.shape[1]                # (the eye\'s compiled pass needs a past of one size)\n    latest = out_dir / "latest.pt"\n')
sub(t, '        controller.prepare(chunk, streams, carry, cache, record, st["frames"], st["update"])\n', """        fields.join(st["frames"])
        with torch.no_grad(), autocast(dev, cfg):                        # what came of each stream's last stored moment arrives with this chunk's first frame
            now = {n: torch.as_tensor(chunk[n][:, P - 1:P + 1], device=dev) for n in ("reward", "terminated", "first", "valid")}
            model.denoiser.place.settle(place, now, 1, model.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))
            past = model.belief.recollection.past(place, model.belief.recollection.room)
        controller.prepare(chunk, streams, (*carry[:-1], past), cache, record, st["frames"], st["update"])
        del past
""")
sub(t, '        controller.load_state(ck["fixation_controller"])\n', '        controller.load_state(ck["fixation_controller"]), watcher.load_state(ck["motor"])\n')
sub(t, '              "fixation_controller": controller.state()}\n', '              "fixation_controller": controller.state(), "motor": watcher.state()}\n')
sub(t, "        logs = []\n        route_norms = None\n", '''        logs, aside = [], []
        route_norms = None
        watcher.begin(f)
        fields.watching = True
''')
sub(t, "                place.lanes(slice(rows[0], rows[-1] + 1)), gaze_credit=controller.capture(rows))\n", "                mine, gaze_credit=controller.capture(rows), aside=aside)\n")
sub(t, "        for rows in rows_all:\n", "        for rows in rows_all:\n            mine = place.lanes(slice(rows[0], rows[-1] + 1))             # (its key is made in the world's pass, and asked again in the motor's)\n")
extra = ' + terms["distance"]' if MAZE else ""
sub(t, f'            ((model.harmoniser(groups(terms)) + terms["noise"] + terms["movement"]{extra}) / micro).backward()\n            M.carry_put(carry, rows, carry_new)\n',
    f'            loss = (model.harmoniser(groups(terms)) + terms["noise"] + terms["movement"]{extra}) / micro\n            watcher.world(loss)                                          # (the world\'s gradient, and what of it reaches the shared key)\n'
    '            watcher.learn(aside.pop(), mine, rows)\n            M.carry_put(carry, rows, carry_new)\n')
sub(t, "        del terms, carry_new\n        place.t += S\n", "        del terms, carry_new, loss, mine\n        fields.watching = False\n        place.t += S\n")
sub(t, '        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))\n', '        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))\n        watcher.step(opt)                                                # the motor\'s own step, and its share of the key\'s gradient, clipped apart\n')
sub(t, '                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},\n', '                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]}, **watcher.news(),\n')

# ---- the eye runs Mamba too ----
sub("gaze_rollout.py", '"""Mamba\'s state at a life\'s first frame; what its association read of the world stays until a new world (fresh)."""', '"""Mamba\'s state at a life\'s first frame; what it may ask of the world stays until a new world (fresh)."""')
sub("gaze_rollout.py", "isinstance(c,M.AssociationCarry)", "isinstance(c,M.Past)")
sub("predictive_eye.py", "model.belief.initial(n,dev))", "model.belief.initial(n,dev,model.belief.recollection.room))")
sub("predictive_eye.py", "denoiser reads no store, and Mamba's association holds only what the window itself showed.", "denoiser reads no store, and Mamba has nothing to ask.")

# ---- where things are ----
for name in ("data.py", t):
    sub(name, f"ROOT = Path(__file__).resolve().parents[{4 if MAZE else 1}]\n", "ROOT = Path(__file__).resolve().parents[6]\n" + ("PACKAGE = Path(__file__).resolve().parent\n" if name == t and not MAZE else ""))
if not MAZE:
    sub(t, 'yaml.safe_load((ROOT / "saccade/m0.yaml").read_text())', 'yaml.safe_load((PACKAGE / "m0.yaml").read_text())')
    sub(t, 'sources = [f"saccade/{n}" for n in ("model.py",', 'sources = [str((PACKAGE / n).relative_to(ROOT)) for n in ("asking.py", "motor.py", "watch.py", "model.py",')
else:
    sub(t, 'for n in ("space.py", "model.py",', 'for n in ("asking.py", "motor.py", "watch.py", "space.py", "model.py",')
sub(y, "  out_dir: artifacts/saccade_ap1" + ("_maze" if MAZE else "") + "\n", "  out_dir: artifacts/saccade_asking_" + ("maze" if MAZE else "craftax") + "\n")

# ---- the numbers ----
span(y, "  reader:  ", "    heads: 4", '''  cells: 62                                   # the screen cells that move with the world (the camera calibration found them). The other 19 are what the body says: the
                                              # display's two rows, and the body's own cell
'''[:0 if MAZE else None] + '''  asking:                                     # one way of asking (asking.py; EYE_AND_MEMORY.md)
    views: 2                                  # a look needs two comparisons, as it was and freed from the light (20261225_one_recall)
    view_thing: 16                            # numbers per view: as many as a look has;
    view_moment: 8                            # for a moment's fields, half; working
    slots: 8                                  # the moment's part of the key has room for eight organs, all taken now (the motor's keys leave room for no more: motor.WIDTH)
    rate: 0.01                                # the running spread of each code, at DreamerV3's normaliser rate
    floor: 0.05                               # its smallest standard deviation: a code that hardly varies isn't blown up; working
    late: {came: 2560000, surprised: 2560000, broken: 2560000}   # frames after which organs join: what came of each moment and how it surprised, and a broken one
    broken: 8                                 # that gives this many numbers of pure noise (PLAN.md, claim 3)
    seed: 1225                                # of the first weights of all this
    world:                                    # the world's questions, for each world cell
      heads: 4                                # as before
      lean: 1.0                               # how far apart the shares begin (standard deviation of their logits); working
      sharp: [4, 32]                          # and the sharpness; working
      fresh: [0.3, 30]                        # and the weight on log age: the panel's best were 1 (how does it look?) and 30 (what stands there?)
''' + ("" if MAZE else '''      near: [1, 3, 9]                         # cells: the scales at which two sightings' own places are compared
''') + '''    mamba:                                    # Mamba's, over the moments of its world
      layer: 3                                # before the 4th of 6 layers, where its old memory was read (20261223_mamba_write_depth)
      heads: 4
      lean: 1.0                               # as the world's
      sharp: [4, 32]
      fresh: [0.03, 3]                        # four spans of the past: nearly all of it alike, down to the last hundred steps or so (20261223_own_errors: all, 1,024, 256, 64)
      values: 64                              # what it reads of a moment, in numbers: as many as the denoiser's notes
      hidden: 96                              # its old read-in's width
    motor:                                    # the motor's, over everything
      heads: 4                                # 20261224_maze_motor/motor.yaml, as all of `motor` below unless said otherwise
      lean: 2.0                               # working: some lean on a single part from the start
      sharp: [1, 64]                          # the pilot's gains on a cosine went from 0 to 64
      fresh: [0.03, 30]                       # working: most don't mind age
      periods: [3, 8, 24, 72]                 # ''' + ("metres" if MAZE else "cells") + ''': the waves in which a place is written, two for near, two for far; working
  reader:                                     # the reader this one replaces: only its first draws are made, and thrown away (PlaceMemory.first_draws)
''')
files[y] = files[y].rstrip("\n") + '''

motor:                                        # AW1's motor tokens beside the world's layers, from the first update; the motor watches (PLAN.md)
  tokens: 8
  mlp_hidden: 172                             # a quarter of the world's MLP
  gate: 0.1                                   # its blocks' gates a little open from the start (Codex, 20261220_aw1_campaign/net.py)
  moment: 96                                  # numbers in which it keeps the whole moment among its contents; working
  entries: 5120                               # memories drawn per lesson; in use, all of them
  rows_at_once: 1                             # streams per backward pass (6 GB card)
  watches: 0.5                                # of the streams (each microbatch holds both corpora): the motor's time is halved, and no lesson comes twice in a fifth of a training
  lr: 1.0e-3                                  # its own optimizer; warm-up and cosine as the world's
  betas: [0.9, 0.98]
  weight_decay: 0.01
  grad_clip: 1.0
'''
