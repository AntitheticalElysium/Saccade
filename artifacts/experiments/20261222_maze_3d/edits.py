m = "model.py"
# ---- the image: C channels (colour, log depth) ----
sub(m, "from saccade import fused as FU\n", "from saccade import fused as FU, space as SP\n")
sub(m, "return f[torch.arange(len(f), device=f.device)[:, None, None], r[:, :, None], c[:, None, :]].reshape(*lead, 3 * n, 3 * n, 3)",
       "return f[torch.arange(len(f), device=f.device)[:, None, None], r[:, :, None], c[:, None, :]].reshape(*lead, 3 * n, 3 * n, f.shape[-1])")
sub(m, "x = crop_.reshape(*crop_.shape[:-3], 3, n, 3, n, 3).transpose(-4, -3)", "x = crop_.reshape(*crop_.shape[:-3], 3, n, 3, n, crop_.shape[-1]).transpose(-4, -3)")
sub(m, "return x.reshape(*crop_.shape[:-3], G, n * n * 3)", "return x.reshape(*crop_.shape[:-3], G, -1)")
sub(m, 'self.acuity, self.s = pp["acuity"], cfg["perception"]["tanh_clamp"]', 'self.acuity, self.s, C = pp["acuity"], cfg["perception"]["tanh_clamp"], cfg["data"]["channels"]')
sub(m, "nn.Linear(3 * self.acuity ** 2, h[0])", "nn.Linear(C * self.acuity ** 2, h[0])")
sub(m, "nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1)", "nn.Sequential(nn.Conv2d(C, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1)")
sub(m, "x = f.float() / 255\n", "x = f[..., :3].float() / 255                                         # colour alone: the light\n")
sub(m, "cells = f.reshape(-1, GRID, n, GRID, n, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, n, n).float()",
       "cells = f.reshape(-1, GRID, n, GRID, n, f.shape[-1]).permute(0, 1, 3, 5, 2, 4).reshape(-1, f.shape[-1], n, n).float()")
sub(m, 'h, dv = cfg["heads"]["pixel_decoder"], cfg["perception"]["lighting"]["dim"]', 'h, dv, C = cfg["heads"]["pixel_decoder"], cfg["perception"]["lighting"]["dim"], cfg["data"]["channels"]')
sub(m, "CELL * CELL * 3])", "CELL * CELL * C])", 2)

# ---- temporal attention: a past token at its world point, seen from the asking frame ----
sub(m, '''    def attend(self, q, k, v, mask=None):
        """q [..., H, n, hd]''', '''    def heads(self, h: Tensor):
        """h [B, T, n, W] -> q, k, v [B, T, H, n, hd], normalised, not rotated."""
        q, k, v = (t.transpose(-3, -2) for t in self.qkv(h).unflatten(-1, (3, self.H, self.hd)).unbind(-3))
        return self.qn(q), self.kn(k), v

    def attend(self, q, k, v, mask=None):
        """q [..., H, n, hd]''')
span(m, "        q, k, v = self.attn.project(h, ang)                              # [B, T, H, n, hd]\n        if win is not None and FU",
     "        if cur is not None:\n            k, v = (torch.cat([c[..., :N, :]", '''        (own, past, at), (q, k, v) = ang, self.attn.heads(h)             # [B, T, H, n, hd]; keys are kept unrotated, with
        q = rope(q, own.unsqueeze(-3))                                   # their tokens' world points `at`: each asking frame
        if win is not None:                                              # rotates them by where they are in its own view
            (idx, ok), n = win, h.shape[2]
            w, (B, T, H) = idx.shape[1] - 1, q.shape[:3]
            pad = lambda t: F.pad(t.transpose(1, 2), (0, 0, 0, 0, w, 0))
            old = pad(k).unfold(2, w, 1)[:, :, :T].movedim(-1, 3)        # [B, H, T, w, n, hd], oldest first
            kw = torch.cat([rope(old, past[:, None]).flatten(3, 4), rope(k, own.unsqueeze(-3)).transpose(1, 2)], 3).flatten(0, 1)
            vw = pad(v).unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4).flatten(0, 1)
            allowed = ok[:, None, :, None].repeat_interleave(n, -1)
            token = torch.arange((w + 1) * n, device=h.device)
            physical = (token % n < N) | (token % n >= N + G) | (token < w * n)

            def attend(qq, mask):
                o = F.scaled_dot_product_attention(qq.flatten(0, 1), kw, vw, attn_mask=mask.expand(-1, H, -1, -1, -1).flatten(0, 1))
                return self.attn.out(o.unflatten(0, (B, H)).permute(0, 2, 3, 1, 4).flatten(-2))
            qh = q.transpose(1, 2)
            ap = attend(torch.cat((qh[..., :N, :], qh[..., N + G:, :]), -2), allowed & physical)
            ag = attend(qh[..., N:N + G, :], allowed)
            return torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2), (k, v, at)
''')
span(m, "        new, n = (k, v), k.shape[-2]\n", "        qh = q.transpose(1, 2)                                           # [B, H, T, n, hd]\n",
     '''        new, n, k = (k, v, at), k.shape[-2], rope(k, own.unsqueeze(-3) if cur is None else cur[3].unsqueeze(-3))
        if cache is not None and cache[0] is not None:
            k, v = torch.cat([rope(cache[0], past[:, 0].unsqueeze(2)), k], 1), torch.cat([cache[1], v], 1)
        kw, vw = (t.permute(0, 2, 1, 3, 4).flatten(2, 3)[:, :, None] for t in (k, v))   # [B, H, 1, (F + 1) n, hd]
        allowed = None
''')
sub(m, "k, v = (torch.cat([c[..., :N, :], t, c[..., N + G:, :]], -2) for c, t in zip(cur, (k, v)))",
       "k, v = (torch.cat([c[..., :N, :], t, c[..., N + G:, :]], -2) for c, t in zip(cur[:2], (k, v)))")
sub(m, '''        self.spatial = d["spatial_rope"]                                 # AGENT.md decision 3 item 7: location bands
        assert 0 < self.spatial < self.hd // 2, "the location code's bands, beside time bands"
''', '''        self.spatial = d["spatial_rope"]                                 # the bands of a token's place on the asking screen,
        lo, hi = d["place_periods"]                                      # half for the column, half for the row, beside the
        period = lo * (hi / lo) ** (torch.arange(self.spatial // 2) / (self.spatial // 2 - 1))   # time bands
        self.register_buffer("f_place", 2 * math.pi / period, persistent=False)
        self.register_buffer("solid", Screen(cfg["memory"]).world, persistent=False)   # the cells that show the world
''')
span(m, "    def time_angles(self, t, pos, fix=None, glimpse=False):", "    def forward(self, x, code, prev_action, memory, fix, episode, valid, pos, place=None, hidden=None):",
     '''    def tokens_at(self, pos, fix=None, glimpse=False):
        """Each token's world point and whether it has one [B, T, n, 4]: coarse and glimpse tokens their cells', lighting and
        memory tokens none. Tokens as time_angles."""
        x = torch.cat([SP.point(pos)[..., :3], self.solid[:, None].expand(*pos.shape[:2], -1, -1)], -1)
        fine = [x.gather(-2, window(fix)[..., None].expand(-1, -1, -1, 4))] if fix is not None else []
        return fine[0] if glimpse else torch.cat([x, *fine, x.new_zeros(*pos.shape[:2], 1 + self.K, 4)], -2)

    def _rotary(self, t, uv):
        """Frame times t and screen places uv [..., n, 2] in cells -> angles [..., n, hd / 2]: 1D RoPE over frames, and the
        place's column and row in the slowest bands' stead (RayRoPE's projection with known depth, arXiv 2601.15275; periods
        down to one cell: 2612.00223)."""
        time = (t.float()[..., None] * self.f_time)[..., None, :-self.spatial].expand(*uv.shape[:-1], -1)
        return torch.cat([time, uv[..., :1] * self.f_place, uv[..., 1:] * self.f_place], -1)

    def time_angles(self, t, pos, fix=None, glimpse=False):
        """The temporal layers' rotary angles of the frames' own tokens [B, T, n, hd / 2], each at its own cell of its own
        screen (a frame's depth is never used here: it is what is being predicted). t: the frame times [T], or a scalar when
        streaming. Tokens: every frame token; with glimpse the 9 glimpse tokens; with fix None the physical tokens (the look
        pass)."""
        B, T = pos.shape[:2]
        ids = torch.arange(N, device=pos.device).expand(B, T, -1)
        if fix is not None:
            ids = window(fix) if glimpse else torch.cat([ids, window(fix)], -1)
        uv = torch.stack([ids % GRID, ids // GRID], -1) + 0.5
        uv = uv * self.solid[ids][..., None]
        if not glimpse:
            uv = torch.cat([uv, uv.new_zeros(B, T, 1 + self.K, 2)], -2)
        return self._rotary(t.expand(B, T), uv)

    def past_angles(self, t, pos, at, lags):
        """Past tokens as the frames pos [B, T, SIZE] see them: at [B, T, F, n, 4] their world points, lags [F] how many
        frames ago -> angles [B, T, F, n, hd / 2]."""
        with torch.autocast(pos.device.type, enabled=False):
            uv = SP.project(SP.view(pos)[:, :, None, None], at[..., :3])[0].clamp(-GRID, 2 * GRID) * at[..., 3:]
        return self._rotary(t.expand(pos.shape[:2])[..., None] - lags, uv)

    def _places(self, t, pos, fix, cached=None):
        """The temporal layers' (own angles, past angles, token points): chunked, or streaming over the cached frames' points."""
        at, w = self.tokens_at(pos, fix), self.window
        if cached is None:
            old = F.pad(at, (0, 0, 0, 0, w, 0)).unfold(1, w, 1)[:, :at.shape[1]].movedim(-1, 2)
        else:
            old = cached[:, None]
        lags = torch.arange(old.shape[2], 0, -1, device=pos.device)
        return self.time_angles(t, pos, fix), self.past_angles(t, pos, old, lags), at

''')
sub(m, "ang_t = self.time_angles(torch.arange(tok.shape[1], device=tok.device), pos, fix)", "ang_t = self._places(torch.arange(tok.shape[1], device=tok.device), pos, fix)")
sub(m, '''        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix)
        new, i = [], 0
''', '''        old = cache["kv"][0][2]
        ang_t = self._places(torch.tensor(float(cache["t"]), device=tok.device), pos, fix, pos.new_zeros(len(pos), 0, tok.shape[2], 4) if old is None else old)
        new, i = [], 0
''')
sub(m, "                    keep.append(kv)\n", "                    keep.append((*kv, ang_t[0]))\n")
sub(m, '''        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix, glimpse=True)
''', '''        t, old = torch.tensor(float(cache["t"]), device=tok.device), cache["kv"][0][2]
        ang_t = (self.time_angles(t, pos, fix, glimpse=True), None if old is None else
                 self.past_angles(t, pos, old[:, None], torch.arange(old.shape[1], 0, -1, device=tok.device)), None)
''')
sub(m, 'return {"t": 0, "kv": [(None, None) for b in self.blocks if b.temporal]}', 'return {"t": 0, "kv": [(None, None, None) for b in self.blocks if b.temporal]}')
sub(m, '''        for (k0, v0), (k, v) in zip(cache["kv"], new):                  # [B, frames, H, n, hd]: every token of a frame
            k, v = (k, v) if k0 is None else (torch.cat([k0, k], 1), torch.cat([v0, v], 1))
            kv.append((k[:, -self.window:], v[:, -self.window:]))
''', '''        for old, now in zip(cache["kv"], new):                          # keys, values and token points of every token [B, F, ..]
            kv.append(tuple((b if a is None else torch.cat([a, b], 1))[:, -self.window:] for a, b in zip(old, now)))
''')

# ---- the store: a world point per cell, read where it projects ----
span(m, "class Location(nn.Module):", "class PlaceStore:", '''class Screen(nn.Module):
    """Which cells of the screen show the world: the first `cells` (a display follows them) but the ones the agent's own body
    `covers`; and each one's index among them."""

    def __init__(self, m):
        super().__init__()
        world = torch.arange(N) < m["cells"]
        world[m["covers"]] = False
        self.register_buffer("world", world, persistent=False)
        self.register_buffer("slot", torch.where(world, world.cumsum(0) - 1, -1).int(), persistent=False)


''')
sub(m, "the write's log quality, and the facts of the frame: position, life, world and,", "the write's log quality, each cell's world point and distance, and the facts of the frame: its camera's place, life, world and,")
sub(m, 'ROWS = {"key": 0, "quality": 0, "pos": 0, "world": -1, "life": -1}', 'ROWS = {"key": 0, "quality": 0, "point": 0, "eye": 0, "world": -1, "life": -1}')
sub(m, '''        assert S and bool((loc.slot >= 0).any()), "the location code is not calibrated (train.set_location)"
        self.offset, self.sim, self.window = loc.offset[self.slots], loc.sim[self.slots][:, self.slots].contiguous(), mem.window
''', '''        self.slot, self.window, self.scale = loc.slot, mem.window, mem.pair_scale
''')
sub(m, "self.pos = torch.zeros(n, capacity, 2, dtype=torch.long, device=device)", "self.point, self.eye = torch.zeros(n, capacity, S, 4, device=device), torch.zeros(n, capacity, 3, device=device)")
sub(m, "self.key[:, at], self.pos[:, at], self.world[:, at], self.life[:, at] = key.detach().to(self.key.dtype), pos, world, life",
       "self.key[:, at], self.world[:, at], self.life[:, at] = key.detach().to(self.key.dtype), world, life\n        self.point[:, at], self.eye[:, at] = SP.point(pos)[:, :, self.slots], SP.eye(pos)")
span(m, '''        """Every sighting that the frames [F] (their stream, row and facts; world -1: no frame) may read''', "class PlaceMemory(nn.Module):",
     '''        """Every sighting that the frames [F] (their stream, row, geometry and facts; world -1: no frame) may read, of the rows
        before `stop`: those whose world point projects into the asking cell (Mirage's candidates, arXiv 2606.09828, all of
        them, not the frontmost), of the same world, of an earlier life or older than the denoiser's window. Returns
        Sightings' (src, where, spans, pair); pair [candidates, PAIR]: what the two views say of each other (SP.terms)."""
        cap, S, found = self.world.shape[1], len(self.slots), []
        rows, v, eye, (mean, std) = torch.arange(stop, device=row.device), SP.view(pos), SP.eye(pos), self.scale
        for f in range(0, len(row), 32):
            z = slice(f, f + 32)
            old = (rows < row[z, None]) & ((self.life[lane[z], :stop] != life[z, None]) | (rows < row[z, None] - self.window))
            old &= (self.world[lane[z], :stop] == world[z, None]) & (world[z, None] >= 0)
            i, r = old.nonzero(as_tuple=True)                            # (asking frame, stored row)
            x = self.point[lane[z][i], r]                                # [pairs of frames, S, 4]
            u, w = SP.project(v[z][i][:, None], x[..., :3])
            cell = u.floor()
            inside = (w > SP.NEAR) & ((cell >= 0) & (cell < GRID)).all(-1)
            a, s = inside.nonzero(as_tuple=True)
            c, u, w, i, r = cell[a, s], u[a, s], w[a, s], i[a], r[a]
            to = self.slot[(c[:, 1] * GRID + c[:, 0]).long()].long()
            keep = to >= 0
            pair = (SP.terms(x[a, s], w, u - c - 0.5, eye[z][i], self.eye[lane[z][i], r]) - mean) / std
            found.append([q[keep] for q in ((i + f) * S + to, (lane[z][i] * cap + r) * S + s, pair)])
        key, src, pair = (torch.cat(q) for q in zip(*found))
        key, order = key.sort(stable=True)                               # by asking cell, then time
        count = torch.bincount(key, minlength=len(row) * S)
        spans = torch.stack([count.cumsum(0) - count, count], -1)
        return src[order].int(), (lane * cap + row).int(), spans.int().contiguous(), pair[order]


''')
sub(m, "        self.null = m[\"null_score\"]\n", "")
sub(m, 'self.location = Location(m["phases"])', 'self.location = Screen(m)')
sub(m, 'sensed = pc["periphery"]["token_dim"] + pc["lighting"]["dim"] + 2 + self.actions + 1 + 1 + r["where_dim"]',
       'sensed = pc["periphery"]["token_dim"] + pc["lighting"]["dim"] + SP.MOTION + self.actions + 1 + 2 + r["where_dim"]')
sub(m, 'self.clock = nn.Sequential(nn.Linear(2, r["clock_hidden"])', 'self.clock = nn.Sequential(nn.Linear(1, r["clock_hidden"])')
sub(m, '''        self.query = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, self.H * self.hd))
''', '''        self.pair = nn.Parameter(torch.zeros(SP.PAIR, self.H, self.hd))   # the two views' terms of the key, from zero
        self.mix = nn.Parameter(torch.eye(self.c).repeat(m["stores"], 1, 1))   # what is recalled, turned by how its view differs from
        self.turn = nn.Parameter(torch.zeros(m["stores"], SP.PAIR, self.c))    # this one: a mix of its channels, each scaled; from zero
        self.register_buffer("pair_scale", torch.tensor(r["pair_scale"]), persistent=False)
        self.query = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, self.H * self.hd))
''')
span(m, "        ages, slopes, limit = r[\"clock_nodes\"]", "    @torch.no_grad()\n    def clock_error(self):", '''        ages, limit = r["clock_nodes"], r["clock_limit"]
        top, x = math.log(limit), torch.arange(limit + 1, dtype=torch.float64).clamp(min=1).log()
        node = lambda n: torch.cos((torch.arange(n, dtype=torch.float64) + 0.5) * math.pi / n)
        poly = lambda y, n: torch.cos(torch.arange(n) * y.clamp(-1, 1).acos()[:, None])       # T_0 .. T_(n - 1)
        fit = lambda n: poly(2 * x / top - 1, n) @ torch.linalg.inv(poly(node(n), n))
        self.ages = ages
        self.register_buffer("clock_points", ((node(ages) + 1) * top / 2)[:, None].float(), persistent=False)
        modes = 1 << (ages + SP.PAIR - 1).bit_length()                   # the kernel counts in powers of two
        self.register_buffer("clock_basis", F.pad(fit(ages), (0, modes - ages)).float().contiguous(), persistent=False)

    def clock_nodes(self):
        """The clock's coefficients on clock_basis, then the pair terms', then zeros [modes, H, hd]."""
        y = torch.cat([self.clock(self.clock_points).view(-1, self.H, self.hd), self.pair])
        return F.pad(y, (0, 0, 0, 0, 0, self.clock_basis.shape[1] - len(y)))

    def turned(self, y, seen, s):
        """The heads' reads y [Q, H, c], each channel scaled by how the views they chose differ from this one on average (seen: the
        weighted sums of the pair terms, then of 1), then summed over the heads [Q, c]."""
        view = seen[..., :SP.PAIR] / seen[..., SP.PAIR:SP.PAIR + 1].clamp(min=1e-4)
        return torch.einsum("qhj,hkj->qk", y + (y @ self.mix[s]) * (view @ self.turn[s]), self.output[s])

''')
span(m, '''        slots = self.location.world
        sim =''', "    def store(self, n, capacity, device, blank=0):", '''        age = torch.arange(1, len(self.clock_basis), device=self.clock_basis.device)
        with torch.autocast(age.device.type, enabled=False):
            exact = self.clock(age.float().log()[:, None])
            near = self.clock_basis[1:, :self.ages] @ self.clock_nodes()[:self.ages].flatten(1)
        return float((near - exact).abs().max() / exact.square().mean().sqrt())

''')
sub(m, "The interpolated clock's largest departure from the clock itself over every age and calibrated match,", "The interpolated clock's largest departure from the clock itself over every age,")
sub(m, "    def sight(self, P: Percept, motion, prev_action, slots):", "    def sight(self, P: Percept, motion, prev_action, slots, distance):")
sub(m, "look[..., None].float(),\n", "look[..., None].float(), distance[..., None].clamp(min=1e-3).log(),\n")
sub(m, "the lighting, the sensed step into the frame,", "the lighting, its distance, the sensed step into the frame,")
sub(m, '''            z = torch.einsum("nhd,khd->nhk", q.float(), self.clock_nodes()).contiguous()
            y = FU.Sightings.apply(q, z, empty,''', '''            nodes = self.clock_nodes().transpose(0, 1).contiguous()
            y, seen = FU.Sightings.apply(q, nodes, empty,''')
sub(m, '''store.value[s].flatten(0, 2), *index,
                                   self.match(store.sim), store.quality.flatten(), self.clock_basis, self.centre, self.ages,
                                   self.soft, x.shape[1], *fresh)
        return torch.einsum("qhj,hkj->qk", y, self.output[s]).view(''', '''store.value[s].flatten(0, 2), *index,
                                   store.quality.flatten(), self.clock_basis, self.ages, self.soft, x.shape[1], *fresh)
            y = checkpoint(self.turned, y, seen, s, use_reentrant=False)   # its intermediates are made again, not kept
        return y.view(''')
sub(m, '''        motion = (pos[:, prefix:] - pos[:, prefix - 1:-1]) * ~c["first"][:, prefix:, None]
        key = self.sight(P, motion, c["prev_action"][:, prefix:], store.slots).to(store.key.dtype)
''', '''        key = self.sight(P, SP.motion(pos)[:, prefix:], c["prev_action"][:, prefix:], store.slots,
                         SP.point(pos)[:, prefix:, store.slots, 3]).to(store.key.dtype)
''')
sub(m, "        src, where, spans = self.index\n", "        src, where, spans, pair = self.index\n")
sub(m, "spans.view(len(where), -1, 2)[ix].flatten(0, 1).contiguous()\n", "spans.view(len(where), -1, 2)[ix].flatten(0, 1).contiguous(), pair\n")
sub(m, "    def commit(self, P: Percept, prev_action):\n", "    def commit(self, P: Percept, prev_action, pos):\n")
sub(m, "t, mem, (pos, life, world) = self.rows.t, self.mem, self.frame", "t, mem, (_, life, world) = self.rows.t, self.mem, self.frame")
sub(m, '"""This frame\'s row, its values from the context pass\'s hidden states."""', '"""This frame\'s row, its values from the context pass\'s hidden states; pos: its geometry, now with its depth."""')
sub(m, "        motion = (pos - st.pos[:, t - 1:t]) * (st.life[:, t - 1:t] == life)[..., None] if t else torch.zeros_like(pos)\n", "")
sub(m, "st.append(at, mem.sight(P, motion, prev_action, st.slots), pos, world, life)", "st.append(at, mem.sight(P, SP.motion(pos), prev_action, st.slots, SP.point(pos)[:, :, st.slots, 3]), pos, world, life)")
sub(m, "place.commit(Percept(*x, fix), prev_action)", "place.commit(Percept(*x, fix), prev_action, pos)")

# ---- the movement head: the sensed displacement, one coordinate after the other; the distance readout ----
span(m, "class Movement(nn.Module):", "class M0(nn.Module):", '''class Movement(nn.Module):
    """The movement head (AGENT.md decision 6 item 8): the command's query attends over a frame's last-block tokens and gives
    the sensed displacement's coordinates one after the other, each a categorical over bins given the ones before. Its caller
    detaches the tokens: no gradient into the world."""

    def __init__(self, cfg, n):
        super().__init__()
        h, W = cfg["heads"]["movement"], cfg["denoiser"]["width"]
        lo, hi = torch.tensor(h["support"]).T
        self.register_buffer("lo", lo), self.register_buffer("width", (hi - lo) / h["bins"])
        self.bins = h["bins"]
        self.command = nn.Embedding(cfg["data"]["actions"], h["command_dim"])
        self.key = nn.Sequential(nn.Linear(h["command_dim"] + len(lo), h["query_dim"]), nn.GELU())
        self.query, self.position = nn.Linear(h["query_dim"], h["heads"] * W), nn.Linear(h["query_dim"], h["heads"] * n)
        self.read = nn.Sequential(nn.Linear(h["heads"] * W, h["query_dim"]), nn.LayerNorm(h["query_dim"]), nn.GELU())
        self.out = nn.ModuleList([mlp([h["query_dim"] + i, *h["hidden"], self.bins]) for i in range(len(lo))])
        self.H, self.W = h["heads"], W

    def unit(self, x):
        """The first coordinates of a motion [B, i], in half-ranges from the middle."""
        i = x.shape[-1]
        return (x - self.lo[:i]) / (self.width[:i] * self.bins) * 2 - 1

    def features(self, tok: Tensor, action: Tensor, last: Tensor) -> Tensor:
        """tok [B, n, W], action [B], last [B, D]: the motion sensed into the frame, which momentum carries on -> [B, query_dim]."""
        k = F.layer_norm(tok.float(), (self.W,))
        q = self.key(torch.cat([self.command(action), self.unit(last)], -1))
        att = (torch.einsum("bhw,bnw->bhn", self.query(q).view(-1, self.H, self.W), k) * self.W ** -0.5
               + self.position(q).view(-1, self.H, k.shape[1])).softmax(-1)
        return self.read(torch.einsum("bhn,bnw->bhw", att, k).flatten(1))

    def logits(self, h, i, before):
        """The i-th coordinate's, given the ones before it [B, i]."""
        return self.out[i](torch.cat([h, self.unit(before)], -1)).float()

    def forward(self, tok, action, last, motion):
        """-log P(bins of motion [B, D]), summed over the coordinates [B]."""
        h, at = self.features(tok, action, last), ((motion - self.lo) / self.width).floor().long().clamp(0, self.bins - 1)
        return sum(F.cross_entropy(self.logits(h, i, motion[:, :i]), at[:, i], reduction="none") for i in range(len(self.out)))

    def sample(self, tok, action, last, gen=None):
        """One displacement [B, D], uniform within its bins."""
        h, x = self.features(tok, action, last), tok.new_zeros(len(tok), 0).float()
        for i in range(len(self.out)):
            k = torch.multinomial(self.logits(h, i, x).softmax(-1), 1, generator=gen)
            x = torch.cat([x, self.lo[i] + self.width[i] * (k + torch.rand(k.shape, device=k.device, generator=gen))], -1)
        return x


class Distance(nn.Module):
    """Each cell's log distance from its coarse token: where a dreamed frame's cells are, once drawn. Its caller detaches."""

    def __init__(self, cfg):
        super().__init__()
        h = cfg["heads"]["distance"]
        self.cell = nn.Embedding(N, h["position_dim"])
        self.net = mlp([cfg["perception"]["periphery"]["token_dim"] + h["position_dim"], *h["hidden"], 1])

    def forward(self, p):
        return self.net(torch.cat([p.float(), self.cell.weight.expand(*p.shape[:-1], -1)], -1))[..., 0]


''')
sub(m, "        self.movement = Movement(cfg, NT + self.denoiser.K)\n", "        self.movement, self.distance = Movement(cfg, NT + self.denoiser.K), Distance(cfg)\n")

# ---- the kernel: a term per candidate pair instead of a table per pair of cells ----
f = "fused.py"
sub(f, "def _sightings(Q, C, Empty, K, V, Src, Where, Spans, Sim, Quality, Basis,", "def _sightings(Q, C, Empty, K, V, Src, Where, Spans, Pair, Quality, Basis,")
sub(f, "Basis, O, Stats, GO, DQ, DC, DE, Edge, Dest, LIMIT,", "Basis, O, Seen, Stats, GO, GS, DQ, DC, DE, Edge,\n               Dest, LIMIT,")
sub(f, "    c = tl.load(C + ih * MODES + f)\n", "    c = tl.sum(tl.load(C + (head * MODES + f[:, None]) * D + a[None, :]) * q[None, :], 1)\n    p = tl.arange(0, WIDE)\n")
sub(f, "    acc = tl.full((D,), 0., tl.float32)\n    if BACK:\n        go =", "    acc, seen = tl.full((D,), 0., tl.float32), tl.full((WIDE,), 0., tl.float32)\n    if BACK:\n        gs = tl.load(GS + ih * WIDE + p)\n        go =")
sub(f, "        total = tl.sum(go * tl.load(O + ih * D + a), 0)\n", "        total = tl.sum(go * tl.load(O + ih * D + a), 0) + tl.sum(gs * tl.load(Seen + ih * WIDE + p), 0)\n")
sub(f, "        key = tl.load(K +", "        said = tl.load(Pair + at[:, None] * PAIR + p[None, :], ok[:, None] & (p[None, :] < PAIR), other=0.)\n        said = tl.where(p[None, :] == PAIR, 1., said)\n        key = tl.load(K +")
sub(f, "                acc = acc * adjust\n", "                acc = acc * adjust\n                seen = seen * adjust\n")
sub(f, "            g = w * tl.sum(go[None, :] * val, 1)\n", "            g = w * (tl.sum(go[None, :] * val, 1) + tl.sum(gs[None, :] * said, 1))\n")
sub(f, "            acc += tl.sum(w[:, None] * val, 0)\n", "            acc += tl.sum(w[:, None] * val, 0)\n            seen += tl.sum(w[:, None] * said, 0)\n")
sub(f, "        tl.store(O + ih * D + a, tl.where(soft, acc / denom, acc))\n", "        tl.store(O + ih * D + a, tl.where(soft, acc / denom, acc))\n        tl.store(Seen + ih * WIDE + p, tl.where(soft, seen / denom, seen))\n")
sub(f, "        out, stats = torch.empty_like(q, dtype=torch.float32), torch.empty_like(empty, dtype=torch.float32)\n",
       "        out, stats = torch.empty_like(q, dtype=torch.float32), torch.empty_like(empty, dtype=torch.float32)\n        wide = 1 << pair.shape[1].bit_length()\n        seen = torch.empty((*q.shape[:2], wide), device=q.device)\n")
sub(f, "(*tensors, out, stats, *([None] * 6), len(basis) - 1, BACK=False", "(*tensors, out, seen, stats, *([None] * 7), len(basis) - 1, BACK=False")
sub(f, "        ctx.save_for_backward(*tensors, out, stats)\n        ctx.like = [f.dtype for f in fresh]\n        return out\n", "        ctx.save_for_backward(*tensors, out, seen, stats)\n        ctx.like = [f.dtype for f in fresh]\n        return out, seen\n")
sub(f, "    def backward(ctx, grad):\n        q, z, empty, *_, basis, out, stats = ctx.saved_tensors\n", "    def backward(ctx, grad, turn):\n        q, nodes, empty, *_, basis, out, _, stats = ctx.saved_tensors\n")
sub(f, "        dq, dz, de = torch.empty_like(out), torch.empty_like(z), torch.empty_like(stats)\n", "        dq, dz, de = torch.empty_like(out), torch.empty((n, H, nodes.shape[1]), device=q.device), torch.empty_like(stats)\n")
sub(f, "_sightings[(n, H)](*ctx.saved_tensors, grad, dq,", "_sightings[(n, H)](*ctx.saved_tensors, grad, turn.contiguous(), dq,")
sub(f, "        fresh = ()\n        if new:\n            dk, dv =", "        dn = torch.einsum(\"qhf,qhd->hfd\", dz, q.float())               # the terms' shares of the key, and theirs of the query\n        dq += torch.einsum(\"qhf,hfd->qhd\", dz, nodes)\n        fresh = ()\n        if new:\n            dk, dv =")
sub(f, "        return (dq.to(q.dtype), dz, de", "        return (dq.to(q.dtype), dn, de")
sub(f, "MODES=z.shape[2], BLOCK=32,", "MODES=z.shape[1], WIDE=wide, BLOCK=32,")
sub(f, "z [Q, H, modes] the\n    clock's coefficients for that query (PlaceMemory.read);", "z [H, modes, D] the\n    clock's and the pair terms' shares of a key (PlaceMemory.clock_nodes);")
sub(f, "others stick-breaking from the newest sighting (Tan et al. 2024): what no sighting takes stays empty. fresh:", "others stick-breaking from the newest sighting (Tan et al. 2024): what no sighting takes stays empty. Also returns, with\n    the same weights, the sums of the sightings' pair terms, then of 1 [Q, H, wide]. fresh:")
sub(f, "               CENTRE: tl.constexpr, TLEN: tl.constexpr,", "               PAIR: tl.constexpr, WIDE: tl.constexpr, TLEN: tl.constexpr,")
sub(f, "    idx, cell = i // NS, i % NS\n", "    idx = i // NS\n")
sub(f, "        off = tl.load(Src + base + count - 1 - start - r, ok, other=0)\n", "        at = base + count - 1 - start - r\n        off = tl.load(Src + at, ok, other=0)\n")
sub(f, "        basis = tl.where(f[None, :] < AGES, basis, basis * (tl.load(Sim + (off % NS) * NS + cell)[:, None] - CENTRE))\n",
       "        young = f[None, :] < AGES\n        basis = tl.where(young, basis, tl.load(Pair + at[:, None] * PAIR + f[None, :] - AGES, ok[:, None] & ~young & (f[None, :] < AGES + PAIR), other=0.))\n")
sub(f, "without gradient; src the rows' ids sorted by cell of the world, then time;", "without gradient; src the rows' ids sorted by asking cell, then time; pair [candidates, PAIR] each one's terms, after the clock's in modes;")
sub(f, "spans [Q, 2] each query's (start, count) in src; sim [S, S]; quality", "spans [Q, 2] each query's (start, count) in src; quality")
sub(f, "def forward(ctx, q, z, empty, key, val, src, where, spans, sim, quality, basis, centre, ages, soft, length, *fresh):",
       "def forward(ctx, q, z, empty, key, val, src, where, spans, pair, quality, basis, ages, soft, length, *fresh):")
sub(f, "tensors = (q, z, empty, key, val, src, where, spans, sim, quality, basis)", "tensors = (q, z, empty, key, val, src, where, spans, pair, quality, basis)")
sub(f, "ctx.args = dict(CENTRE=centre, TLEN=length if fresh else 1, NEW=ctx.new, NS=len(sim),", "ctx.args = dict(PAIR=pair.shape[1], TLEN=length if fresh else 1, NEW=ctx.new, NS=len(q) // len(where),")
sub(f, "de.to(empty.dtype), *([None] * 12), *fresh)", "de.to(empty.dtype), *([None] * 11), *fresh)")

# ---- what the agent feels with a frame, beside the picture: its own motion, and what it is asked for ----
sub(m, "        self.outcome_in = nn.Linear(2, W)\n", '        self.outcome_in = nn.Linear(2 + cfg["data"]["felt"], W)\n')
sub(m, "    def tokens(self, embed: Tensor, reward: Tensor, terminated: Tensor, action: Tensor) -> Tensor:\n        \"\"\"[B, T, W] percept embeddings + outcomes, actions [B, T] -> interleaved [B, 2T, W].\"\"\"\n",
       '    def tokens(self, embed: Tensor, reward: Tensor, terminated: Tensor, action: Tensor, felt: Tensor) -> Tensor:\n'
       '        """[B, T, W] percept embeddings + outcomes and what is felt [B, T, F] (data.gather), actions [B, T] -> interleaved\n'
       '        [B, 2T, W]. The denoiser hears of the instruction only through the belief: it changes no wall."""\n')
sub(m, "self.outcome_in(torch.stack([SYMLOG(reward), terminated.float()], -1).to(embed.dtype))",
       "self.outcome_in(torch.cat([torch.stack([SYMLOG(reward), terminated.float()], -1), felt], -1).to(embed.dtype))")
t = "train.py"
sub(t, 'x = model.belief.tokens(emb, t["reward"][:, P:], t["terminated"][:, P:], t["action"][:, P:])', 'x = model.belief.tokens(emb, *(t[k][:, P:] for k in ("reward", "terminated", "action", "felt")))')
sub(t, 'x = model.belief.tokens(torch.cat(embs, 1), c["reward"], c["terminated"], c["action"])', 'x = model.belief.tokens(torch.cat(embs, 1), c["reward"], c["terminated"], c["action"], c["felt"])')
sub("gaze_credit.py", '*(data[q][r,tt,None] for q in ("reward","terminated","action"))', '*(data[q][r,tt,None] for q in ("reward","terminated","action","felt"))')
sub("gaze_credit.py", '("frames","prev_action","reward","terminated","action","position")', '("frames","prev_action","reward","terminated","action","felt","position")')
sub("gaze_rollout.py", "raw,p,v,rst,pred,first,fresh,valid,reward,done,action,uniform,pos,*tail", "raw,p,v,rst,pred,first,fresh,valid,reward,done,action,felt,uniform,pos,*tail")
sub("gaze_rollout.py", "model.belief.tokens(emb,reward,done,action)", "model.belief.tokens(emb,reward,done,action,felt)")
sub("gaze_rollout.py", '("reward","terminated","action")', '("reward","terminated","action","felt")')
sub("predictive_eye.py", '("frames","prev_action","first","valid","reward","terminated","action","position","world")', '("frames","prev_action","first","valid","reward","terminated","action","felt","position","world")')
sub("predictive_eye.py", 'fields=("reward","terminated","action")', 'fields=("reward","terminated","action","felt")')

# ---- the loader ----
d = "data.py"
sub(d, 'out = {"train": [], "monitor": [], "dev": [], "final": []}', 'out = {k: [] for k in ("train", "monitor", "dev", "final", "turns", "probe")}   # (the last two: held out for their own tests)')
sub(d, "ROOT = Path(__file__).resolve().parents[1]\n", "from saccade import space as SP\n\nROOT = Path(__file__).resolve().parents[4]\n")
span(d, "@functools.cache\ndef _sensor(directory: str):", "class Streams:", '''def position(sensor: str, ep: Episode, ts) -> np.ndarray:
    """Each frame's geometry (space.py) [len(ts), SIZE], from the camera pose and depth the corpus records."""
    return episode_fields(ep)["geometry"].numpy()[np.asarray(ts)]


''')
sub(d, '    s = episode_fields(episodes[next(r for row in recs for r in row if r is not None)[0]])["observations"].shape[1]\n    c = {"frames": np.zeros((n, L, s, s, 3), np.uint8),',
       '    s = episode_fields(episodes[next(r for row in recs for r in row if r is not None)[0]])["observations"].shape[1:]\n    c = {"frames": np.zeros((n, L, *s), np.uint8),')
sub(d, '"position": np.zeros((n, L, 2), np.int64)}', '"position": np.zeros((n, L, SP.SIZE), np.float32),\n         "felt": np.zeros((n, L, SP.MOTION + 3), np.float32)}')
sub(d, '            c["position"][i, j:k + 1] = position(sensor, ep, ts)\n', '            c["position"][i, j:k + 1] = position(sensor, ep, ts)\n'
       '            c["felt"][i, j:k + 1] = np.concatenate([SP.motion(c["position"][i, j:k + 1]), f["asked"].numpy()[ts]], 1)\n')
sub(d, "time in its life, position = the motion sensor's (position).", "time in its life, position = its geometry (position), felt = the motion into it and the colour asked for.")

# ---- the trainer ----
t = "train.py"
sub(t, "ROOT = Path(__file__).resolve().parents[1]\n", "ROOT = Path(__file__).resolve().parents[4]\nPACKAGE = Path(__file__).resolve().parent\n")
sub(t, "from saccade import data as D, model as M\n", "from saccade import data as D, model as M, space as SP\n")
sub(t, 'yaml.safe_load((ROOT / "saccade/m0.yaml").read_text())', 'yaml.safe_load((PACKAGE / "m0.yaml").read_text())')
sub(t, 'sources = [f"saccade/{n}" for n in ("model.py",', 'sources = [str((PACKAGE / n).relative_to(ROOT)) for n in ("space.py", "model.py",')
sub(t, '''    mem = cfg["memory"]                                                  # its frozen inputs
    inputs = (mem["location"], *(f"{mem['sensor']}/{n}" for n in ("s0_train_labels.npz", "s0_dev_labels.npz")))
''', "")
sub(t, '            "inputs_sha256": {p: file_sha256(ROOT / p) for p in inputs},\n', "")
sub(t, 'for key in ("source_sha256", "inputs_sha256", "manifest_sha256", "torch"):', 'for key in ("source_sha256", "manifest_sha256", "torch"):')
span(t, "def set_location(model: M.M0, cfg):", "def lr_factor(", "")
sub(t, "    set_location(model, cfg)\n", "")
span(t, "        d = t[\"position\"][:, P + 1:] - t[\"position\"][:, P:-1]", "        movement = (ce", '''        ok = t["valid"][:, P:-1] & t["valid"][:, P + 1:] & ~first[:, P + 1:]   # command at t -> the sensed motion into
        motion = SP.motion(t["position"])                                # t + 1, given the one into t; each frame weighted by
        ce = model.movement(tok[:, P:-1].detach()[ok], t["action"][:, P:-1][ok], motion[:, P:-1][ok], motion[:, P + 1:][ok])   # its
''')
sub(t, "        nf = ~first[:, P:] & t[\"valid\"][:, P:]\n", '''        distance = (model.distance(Pc.p.detach()) - SP.point(t["position"])[:, P:, :, 3].clamp(min=1e-3).log()).square().mean()
        nf = ~first[:, P:] & t["valid"][:, P:]
''')
sub(t, '"movement": movement, "noise": noise}', '"movement": movement, "distance": distance, "noise": noise}')
sub(t, 'terms["noise"] + terms["movement"]) / micro', 'terms["noise"] + terms["movement"] + terms["distance"]) / micro')
sub(t, "single = [e for e in split[\"monitor\"] if not e.world]", "single = split[\"monitor\"]")

sub(t, 'cfg["memory"]["sensor"]', "None", 2)

# ---- the eye: its prefix pass takes the place angles; a maze has no deaths, so no death guard ----
sub("predictive_eye.py", 'cfg["memory"]["sensor"]', "None")
sub("predictive_eye.py", 'GUARDS=("visual","reward","changed_reward","continued","termination")', 'GUARDS=("visual","reward","changed_reward","continued")')
# ... and rewards are rare in one window per maze: 13 events in all. Windows over each whole maze give about 200 (the user, 22 December)
sub("predictive_eye.py", """            roots.append((i,int(rng.integers(L-1,ep.T)),0))
""", """            ends=np.linspace(L-1,ep.T-1,min(r["windows"],1+(ep.T-L)//(r["looks"]+1))).astype(int)
            roots+=[(i,int(t),0) for t in ends]
""")
sub("predictive_eye.py", "Held-out windows: each monitor episode's interior window and, when it\n    terminates, its ending window.", "Held-out windows: `windows` over each monitor maze, their looks\n    apart, from end to end.")
sub("gaze_credit.py", "angle=den.time_angles(torch.arange(code.shape[1],device=code.device),pos,fix)", "angle=den._places(torch.arange(code.shape[1],device=code.device),pos,fix)")

# ---- the numbers ----
y = "m0.yaml"
span(y, "  corpora:  ", "  streams: 16", '''  corpora:
    - store: artifacts/maze_v2                # Memory Maze 9x9 and 15x15, 1,000 steps each (20261223_maze_judge/collect.py; convert.py)
      share: 1.0
  monitor_fraction: 0.0                       # the corpus names its monitor mazes
  channels: 4                                 # colour and log depth, 8 bits each
  felt: 6                                     # beside the picture: the motion into the frame (3), the colour asked for (3)
''')
sub(y, "  actions: 17                                 # Craftax-Classic action count", "  actions: 6                                  # Memory Maze's")
span(y, "  location: artifacts/experiments/20261125", "  stores: 4", '''  cells: 81                                   # the screen cells that show the world: all, there is no display,
  covers: []                                  # and nothing of the agent's own body is in view
''')
sub(y, "    clock_slope_nodes: 6                      # match from fewer (same source, fast.py): relative error 7.7e-6 on its\n    clock_match: [0.94, 0.99, 1.0]            # fixtures, read again at every monitor (clock_error)\n", "")
sub(y, "    where_dim: 8  ", '''    pair_scale:                               # mean and spread of the two views' terms (space.terms) over 734k sightings of
      - [1.464, 2.619, -0.886, 1.578, 0.166, -1.754, 0.242, 0.0, 0.0, 0.0]   # 240 training mazes (20261223_maze_memory_facts):
      - [0.690, 2.093, 0.890, 2.012, 0.104, 1.960, 0.643, 0.592, 0.292, 0.285]   # they ranged from 0.5 to 20
    where_dim: 8  ''')
span(y, "    displacements: [[0, 0]", "    command_dim: 64", '''    support: [[-0.1, 0.55], [-0.16, 0.16], [-0.42, 0.42]]   # forward, left (m), turn (rad): the corpus's range
    bins: 64                                  # per coordinate; working
''')
sub(y, "losses:  ", '''  distance: {hidden: [128], position_dim: 8}  # each cell's log distance from its coarse token; working

losses:  ''')
sub(y, "  spatial_rope: 16 ", "  place_periods: [1.0, 32.0]                  # in cells, log-spaced per axis: arXiv 2612.00223 (down to one patch)\n  spatial_rope: 16 ")
sub(y, "  out_dir: artifacts/saccade_ap1\n", "  out_dir: artifacts/saccade_ap1_maze\n")
sub(y, "      looks: 32  ", """      windows: 15                             # per maze of 1,000 steps: 48 x 15 x 32 looks, about 200 rewards (20261223_maze_judge)
      looks: 32  """)
