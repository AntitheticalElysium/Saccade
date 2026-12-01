"""Which frames do the blocks retrieve? (the user, 11-27: are they genuinely different, clips of previously seen
terrain, or the same frames?) Statistics and rendered examples from granularity.py's recorded picks.

    PYTHONPATH=$PWD .venv/bin/python -m artifacts.experiments.20261127_cache_free.picks stats | figures
"""
import json
import sys

import numpy as np

from . import cache_free as C

OUT = C.OUT
LV = (0, 6)
NB = 9                                                                   # the 9 map blocks (groups 0-8)


def load(mode):
    a, d = np.load(OUT / f'gran_{mode}.npz'), np.load(OUT / f'gran_{mode}_diag.npz')
    ok = d['poolable'].astype(bool)
    return a, d, ok


def relation(rel, pdx):
    """The view relation row of recorded offsets pdx [..., 2] (= dx / WIDTH), binned as FrameMemory.facts; -1 none."""
    import torch
    q = torch.round(torch.as_tensor(pdx)).long() - rel['lo'].cpu()
    span = rel['span'].cpu()
    inr = (q >= 0).all(-1) & (q < span).all(-1)
    qc = torch.minimum(q.clamp(min=0), span - 1)
    return torch.where(inr, rel['lut'].cpu()[qc[..., 0], qc[..., 1]], -1)


def shift_cells(rel, row):
    """[..., 2] the (row, column) screen shift of each relation: a drawn cell at p appears at p + shift; nan none."""
    import torch
    cmap = rel['cmap'].cpu()                                             # [R, NCELL] drawn world cell shown at each stored cell
    cells = rel['cells'].cpu()
    out = torch.full((*row.shape, 2), float('nan'))
    for r in torch.unique(row[row >= 0]).tolist():
        c_ = torch.nonzero(cmap[r] >= 0)[0, 0]
        i = cells[cmap[r, c_]]
        out[row == r] = torch.tensor([float(c_ // 9 - i // 9), float(c_ % 9 - i % 9)])
    return out.numpy()


def visits(ids, gap=2):
    """Distinct visits among frame ids: runs of ids no more than `gap` apart."""
    u = np.unique(ids[ids >= 0])
    return 0 if len(u) == 0 else 1 + int((np.diff(u) > gap).sum())


def stats():
    global REL
    model, cfg, parts = C.U.load('native')
    REL = C.FR.relations(parts)
    out = {}
    for mode in ('block', 'block_mean', 'cell', 'map'):
        if not (OUT / f'gran_{mode}_diag.npz').exists():
            continue
        a, d, ok = load(mode)
        o = {}
        for lv in LV:
            pid = d[f'L{lv}_pick_ids'][ok]
            G = pid.shape[1] // 2
            pid = pid.reshape(len(pid), G, 2).astype(np.int64)
            t = a['time'][ok][:, None, None]
            blk = pid[:, :min(NB, G)] if mode != 'cell' else pid[:, :0]
            r = {}
            if mode in ('block', 'block_mean'):
                flat = blk.reshape(len(blk), -1)
                distinct = np.array([len(np.unique(f[f >= 0])) for f in flat])
                share = []
                for row in blk:
                    sets = [set(x[x >= 0].tolist()) for x in row]
                    pairs = [(i, j) for i in range(NB) for j in range(i + 1, NB)]
                    share.append(np.mean([len(sets[i] & sets[j]) > 0 for i, j in pairs]))
                gap = np.abs(blk[..., 0] - blk[..., 1])[(blk >= 0).all(-1)]
                age = (t - blk)[blk >= 0]
                cells, shown, rec = (d[f'L{lv}_{k}'][ok][:, :NB] for k in ('g_cells', 'g_shown', 'g_recent'))
                arch, arch_shown = (d[f'L{lv}_{k}'][ok][:, :NB] for k in ('g_arch', 'g_arch_shown'))
                dx = shift_cells(REL, relation(REL, d[f'L{lv}_pick_dx'][ok].reshape(len(pid), G, 2, 2)[:, :NB]))   # cells
                col = np.arange(NB) // 3                                 # block b: column band b // 3, row band b % 3
                band = np.arange(NB) % 3
                valid = (blk >= 0)
                mdx = {f'col{c}': np.nanmean(np.where(valid[:, col == c][..., None], dx[:, col == c], np.nan).reshape(-1, 2), 0).round(2).tolist() for c in range(3)}
                mdy = {f'band{c}': np.nanmean(np.where(valid[:, band == c][..., None], dx[:, band == c], np.nan).reshape(-1, 2), 0).round(2).tolist() for c in range(3)}
                has_arch = arch > 0
                age_blk = (t[:, :, 0] - blk.max(-1))                     # the newer of the two picks
                r.update(distinct_of_18=[float(distinct.mean()), float(np.median(distinct))],
                         visits_among_18=float(np.mean([visits(f) for f in flat])),
                         block_pairs_sharing_a_frame=float(np.mean(share)),
                         within_block_gap_median=float(np.median(gap)), within_block_gap_le2=float((gap <= 2).mean()),
                         pick_age_median=float(np.median(age)), pick_age_quartiles=np.quantile(age, (.25, .75)).tolist(),
                         newer_pick_age_median_blocks_with_history_cells=float(np.median(age_blk[has_arch])) if has_arch.any() else None,
                         newer_pick_age_median_other_blocks=float(np.median(age_blk[~has_arch & (blk >= 0).all(-1)])),
                         block_cells_shown_by_its_picks=float(np.nansum(shown) / np.nansum(cells)),
                         block_cells_shown_by_recent_frames=float(np.nansum(rec) / np.nansum(cells)),
                         history_cells_shown_by_own_block_picks=float(np.nansum(arch_shown) / max(np.nansum(arch), 1)),
                         blocks_with_history_cells=float(has_arch.mean()),
                         mean_offset_cells_by_column=mdx, mean_offset_cells_by_row_band=mdy)
            if mode == 'map':
                two = pid[:, 0]
                age = (t[:, 0] - two)[two >= 0]
                r.update(pick_age_median=float(np.median(age)), pick_age_quartiles=np.quantile(age, (.25, .75)).tolist(),
                         within_gap_median=float(np.median(np.abs(two[:, 0] - two[:, 1])[(two >= 0).all(-1)])))
            if mode == 'cell':
                cellp = pid[:, :C.N].reshape(len(pid), -1)
                r.update(distinct_of_cell_picks=float(np.mean([len(np.unique(f[f >= 0])) for f in cellp])),
                         visits_among_cell_picks=float(np.mean([visits(f) for f in cellp])))
            o[f'level_{lv}'] = r
        out[mode] = o
    (OUT / 'picks.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def figures(n_fig=4, mode='block'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import torch
    model, cfg, parts = C.U.load('native')
    rel = C.FR.relations(parts)
    cmap, cells_ = rel['cmap'].cpu(), rel['cells'].cpu()
    split = C.D.load_split(cfg)
    episodes = [e for e in split['dev'] if e.T >= 256]
    episodes = [episodes[i] for i in np.random.default_rng(66211).choice(len(episodes), size=48, replace=False)]
    a, d, ok = load(mode)
    lv = 0
    pid = d[f'L{lv}_pick_ids'].reshape(len(ok), -1, 2)
    dx = d[f'L{lv}_pick_dx'].reshape(len(ok), -1, 2, 2)
    arch = d[f'L{lv}_g_arch']
    rng = np.random.default_rng(7)
    rich = np.nonzero(ok & (np.nan_to_num(arch[:, :NB]).sum(1) >= 6))[0]  # requests with several history cells
    chosen = rng.choice(rich, size=min(n_fig, len(rich)), replace=False)
    cols = lambda b: (b // 3 * 3, b // 3 * 3 + 3)                        # block b's screen columns
    rows = lambda b: [(0, 2), (2, 4), (4, 7)][b % 3]                     # and rows (rows 0-1 / 2-3 / 4-6)
    names = []
    for k, i in enumerate(chosen):
        ep = episodes[int(a['ep'][i])]
        obs = C.D.RP.episode_fields(ep.shard, ep.slot)['observations']
        t = int(a['time'][i])
        img = lambda f: obs[int(f)].numpy()
        fig = plt.figure(figsize=(15, 13))
        gs = fig.add_gridspec(4, 6)
        def show(ax, f, title, marks=()):
            ax.imshow(img(f), interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=7)
            for c_ in marks:                                             # stored screen cells showing the block's cells
                ax.add_patch(Rectangle(((c_ % 9) * 7 - .5, (c_ // 9) * 7 - .5), 7, 7, fill=False, ec='red', lw=1.0))
        ax = fig.add_subplot(gs[0, 0:2]); show(ax, t, f'drawn frame t={t} (blocks outlined)')
        for b in range(NB):
            (c0, c1), (r0, r1) = cols(b), rows(b)
            ax.add_patch(Rectangle((c0 * 7 - .5, r0 * 7 - .5), (c1 - c0) * 7, (r1 - r0) * 7, fill=False, ec='yellow', lw=.8))
            ax.text(c0 * 7 + 1, r0 * 7 + 5, str(b), color='yellow', fontsize=7)
        show(fig.add_subplot(gs[0, 2]), t - 1, 'recent t-1'); show(fig.add_subplot(gs[0, 3]), t - 2, 'recent t-2')
        for b in range(NB):
            gr, gc = 1 + b % 3, (b // 3) * 2
            for j in range(2):
                f = int(pid[i, b, j])
                ax = fig.add_subplot(gs[gr, gc + j])
                if f < 0:
                    ax.axis('off'); continue
                row = int(relation(rel, dx[i, b, j][None])[0])
                blockw = [w for w, c_ in enumerate(cells_.tolist()) if cols(b)[0] <= c_ % 9 < cols(b)[1] and rows(b)[0] <= c_ // 9 < rows(b)[1]]
                marks = [] if row < 0 else [c_ for c_ in range(cmap.shape[1]) if int(cmap[row, c_]) in blockw]
                sh = shift_cells(rel, torch.tensor([row]))[0]
                show(ax, f, f'block {b} pick {j + 1}: age {t - f}, view shift r{sh[0]:+.0f} c{sh[1]:+.0f}' +
                     (f' [{int(arch[i, b])} hist]' if arch[i, b] > 0 else ''), marks)
        fig.suptitle(f'{mode}: request {i} (episode {int(a["ep"][i])}), level {lv}; red: the stored cells that show the block\'s cells (the model\'s own view relation)', fontsize=10)
        name = OUT / f'picks_{mode}_{k}.png'
        fig.savefig(name, dpi=90, bbox_inches='tight'); plt.close(fig)
        names.append(str(name))
    print('\n'.join(names))


if __name__ == '__main__':
    stats() if sys.argv[1] == 'stats' else figures(mode=sys.argv[2] if len(sys.argv) > 2 else 'block')
