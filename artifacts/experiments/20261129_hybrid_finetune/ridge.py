"""Shared geometry scan and the linear causal value update and adjoint."""

from dataclasses import dataclass
import importlib

import torch


SCHEDULED = importlib.import_module('artifacts.experiments.20261129_fast_place_bank.scheduled')
UPDATE = importlib.import_module('artifacts.experiments.20261129_fast_place_bank.update')
apply_sparse = UPDATE.apply_sparse


@dataclass
class Commit:
    lanes: torch.Tensor
    gain: torch.Tensor
    reciprocal: torch.Tensor


@dataclass
class Step:
    reset: torch.Tensor
    commit: Commit | None
    start: torch.Tensor
    write_ids: torch.Tensor
    write_key: torch.Tensor
    active: torch.Tensor
    query_ids: torch.Tensor
    query_key: torch.Tensor
    query_gain: torch.Tensor
    reciprocal: torch.Tensor
    valid: torch.Tensor


@dataclass
class Scan:
    steps: list
    final: Commit | None


class Geometry(SCHEDULED.ScheduledWrites):
    def __init__(self, place, state, inplace):
        p, uid = state['P'], state['uid']
        lanes = len(uid)
        store = {'P': p if inplace else p.clone(), 'uid': uid if inplace else uid.clone(),
                 'W': p.new_zeros((lanes, place.Nh, 1), dtype=torch.float32)}
        super().__init__(place, lanes, 1, state=store)
        self.mapping = state['mapping'] if inplace else state['mapping'].clone()
        self.n_features = state['n_features'] if inplace else state['n_features'].clone()

    def commit_terms(self, lanes, width, lower):
        if not len(lanes):
            return None
        factor = lower[lanes]
        pht = self.ph[lanes, :width].mT
        u = torch.linalg.solve_triangular(factor, pht, upper=False)
        gain = torch.linalg.solve_triangular(factor.mT, u, upper=True).mT.float()
        UPDATE.change_covariance(self.p, u.mT, 'split5', lane_map=lanes)
        result = Commit(lanes, gain, self.count[lanes, None, None].float().reciprocal())
        self.count[lanes] = 0
        return result

    @torch.no_grad()
    def compile(self, pos, ids, key, write_index, read_index, wrote, uid, valid, read_valid):
        plan = self.plan(pos, ids, key, write_index, wrote, uid, valid)
        steps = []
        lower = None
        for t, (reset, stop, start, stop_width, start_width) in enumerate(plan):
            if len(reset):
                self.reset_lanes(reset, uid[:, t])
            commit = self.commit_terms(stop, stop_width, lower)
            if len(start):
                w = write_index[start, t]
                write_key = key[w]
                write_ids, _ = self.register_keys(start, ids[w], write_key, start_width)
                ph = UPDATE.project_rows(self.p, write_ids, write_key, start, start_width).mT
                gram = apply_sparse(write_ids, write_key, ph)
                self.gram[start] = .5 * (gram + gram.mT)
                self.ph[start, :start_width] = ph
                self.where[start] = pos[start, t]
            else:
                write_ids, write_key = ids[:0], key[:0]
            self.count.add_(wrote[:, t].long())
            used = (self.count > 0)[:, None, None]
            divisor = self.count.clamp_min(1).double()[:, None, None]
            lower, info = torch.linalg.cholesky_ex(self.gram + self.eye / divisor)
            self.check_innovation(info)
            read_at = read_index[:, t]
            qid, qkey = self.align_keys(ids[read_at], key[read_at])
            cross = apply_sparse(qid, qkey, self.ph)
            q = torch.cholesky_solve(cross.mT, lower).mT.float() * used
            steps.append(Step(reset, commit, start, write_ids, write_key,
                              wrote[:, t, None, None], qid, qkey, q,
                              used.float() / divisor.float(), read_valid[:, t, None, None]))
        stop = (self.count > 0).nonzero(as_tuple=True)[0]
        width = self.active_width(stop) if len(stop) else 0
        final = self.commit_terms(stop, width, lower)
        self.validate()
        return Scan(steps, final), dict(P=self.p, uid=self.state['uid'], mapping=self.mapping, n_features=self.n_features)


def add_key_grad(dest, ids, strengths, grad):
    """Transpose of apply_sparse, with all nonzero key support."""
    value = grad[:, :, None, :] * strengths[..., None]
    dest.scatter_add_(1, ids.flatten(1)[..., None].expand(-1, -1, grad.shape[-1]), value.flatten(1, 2))


class Values(torch.autograd.Function):
    """The geometry is constant. The adjoint needs no saved write values."""

    @staticmethod
    @torch.autocast('cuda', enabled=False)
    def forward(ctx, payload, carried, scan):
        w = carried.clone()
        total = torch.zeros_like(payload[:, 0], dtype=torch.float64)
        initial = torch.zeros_like(payload[:, 0])
        recalls = []

        def commit(event):
            lanes, gain = event.lanes, event.gain
            residual = (total[lanes] * event.reciprocal - initial[lanes]).float()
            w[lanes, :gain.shape[1]] += gain @ residual

        for t, s in enumerate(scan.steps):
            if len(s.reset):
                w[s.reset] = 0
                total[s.reset] = 0
                initial[s.reset] = 0
            if s.commit is not None:
                commit(s.commit)
            if len(s.start):
                total[s.start] = 0
                initial[s.start] = apply_sparse(s.write_ids, s.write_key, w[s.start])
            total.add_(payload[:, t].double() * s.active)
            residual = (total * s.reciprocal - initial).float()
            read = apply_sparse(s.query_ids, s.query_key, w) + s.query_gain @ residual
            recalls.append(read * s.valid)
        if scan.final is not None:
            commit(scan.final)
        ctx.scan = scan
        ctx.n_units = w.shape[1]
        ctx.mark_non_differentiable(w)
        return torch.stack(recalls, 1), w

    @staticmethod
    @torch.autocast('cuda', enabled=False)
    def backward(ctx, grad, _carried):
        scan = ctx.scan
        dw = grad.new_zeros(len(grad), ctx.n_units, grad.shape[-1])
        dt = torch.zeros_like(grad[:, 0])
        di = torch.zeros_like(dt)
        result = torch.empty_like(grad)
        for t in range(len(scan.steps) - 1, -1, -1):
            s = scan.steps[t]
            d = grad[:, t] * s.valid
            add_key_grad(dw, s.query_ids, s.query_key, d)
            dx = s.query_gain.mT @ d
            di -= dx
            dt += dx * s.reciprocal
            result[:, t] = dt * s.active
            if len(s.start):
                buf = dw[s.start]
                add_key_grad(buf, s.write_ids, s.write_key, di[s.start])
                dw[s.start] = buf
                dt[s.start] = 0
                di[s.start] = 0
            if s.commit is not None:
                ls, gain = s.commit.lanes, s.commit.gain
                dx = gain.mT @ dw[ls, :gain.shape[1]]
                di[ls] -= dx
                dt[ls] += dx * s.commit.reciprocal
            if len(s.reset):
                dw[s.reset] = 0
                dt[s.reset] = 0
                di[s.reset] = 0
        return result, None, None
