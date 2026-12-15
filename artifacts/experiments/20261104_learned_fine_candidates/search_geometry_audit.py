"""CPU-only source census: isolate the old guaranteed-visibility filter.

No model, reader, simulator step, GPU or F3 output is used. All other far_catalogue
filters remain fixed. 'Recent absence' means no geometric visibility of that
simulator slot in the preceding eight frames, not first-ever identity or absence
of useful prior memory. These are candidate opportunities, not qualified fine gains.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = ROOT / 'artifacts/eda/s0/s0_dev_labels.npz'
DIR = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])
KINDS = ('cows', 'zombies', 'skeletons')


def census():
    names = ['ep_T', 's_pos', 's_sleep', 's_body', 's_light', 't_action']
    names += [f's_{kind}_{part}' for kind in KINDS for part in ('m', 'p')]
    with np.load(LABELS) as f:
        labels = {k: f[k] for k in names}
    so = np.r_[0, np.cumsum(labels['ep_T'] + 1)]
    ao = np.r_[0, np.cumsum(labels['ep_T'])]
    expected = json.loads((HERE / 'far_catalogue.json').read_text())['counts']
    result = {}
    for kind in KINDS:
        total = np.zeros(4, dtype=np.int64)
        before_eps, kept_eps = set(), set()
        for e, length in enumerate(labels['ep_T'][:400]):
            st, en = so[e:e + 2]
            mask = labels[f's_{kind}_m'][st:en].astype(bool)
            pos = labels[f's_{kind}_p'][st:en]
            rel = pos - labels['s_pos'][st:en, None]
            visible = mask & (abs(rel[..., 0]) <= 3) & (abs(rel[..., 1]) <= 4)
            cs = np.concatenate([np.zeros((1, mask.shape[1]), int), np.cumsum(visible, axis=0)])
            previous8 = np.zeros_like(mask)
            previous8[8:] = (cs[8:-1] - cs[:-9]) > 0
            actions = labels['t_action'][ao[e]:ao[e + 1]]
            move = DIR[np.clip(actions, 0, 4)]
            common = (~labels['s_sleep'][st:en - 1].astype(bool)
                      & (labels['s_body'][st:en - 1, 0] > 2)
                      & (labels['s_light'][st:en - 1] < .5)
                      & (actions >= 0) & (actions <= 4) & (np.arange(length) >= 8))
            sep = abs(pos[:-1, :, None] - pos[:-1, None, :]).sum(-1)
            near = ((sep <= 3) & mask[:-1, None, :]
                    & ~np.eye(mask.shape[1], dtype=bool)[None])
            base = (visible[:-1] & (abs(rel[:-1]).sum(-1) >= 3)
                    & ~near.any(-1) & common[:, None])
            row, col = rel[:-1, :, 0] + 3, rel[:-1, :, 1] + 4
            moved_row, moved_col = row - move[:, 0, None], col - move[:, 1, None]
            interior = ((row >= 1) & (row <= 5) & (col >= 1) & (col <= 7)
                        & (moved_row >= 1) & (moved_row <= 5)
                        & (moved_col >= 1) & (moved_col <= 7))
            old = base & interior
            recent = base & ~previous8[:-1]
            kept = old & ~previous8[:-1]
            total += [base.sum(), recent.sum(), old.sum(), kept.sum()]
            if recent.any():
                before_eps.add(e)
            if kept.any():
                kept_eps.add(e)
        assert total[2] == expected[f'mob/{kind}']['rows'], (kind, total)
        result[kind] = dict(
            source_entity_frames_before=int(total[0]), recent_absence_before=int(total[1]),
            original_catalogue_frames=int(total[2]), recent_absence_kept=int(total[3]),
            recent_absence_episodes_before=len(before_eps), recent_absence_episodes_kept=len(kept_eps),
            excluded_fraction=float(1 - total[3] / total[1]))
    return result


if __name__ == '__main__':
    rows = census()
    with LABELS.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    output = dict(label_sha256=sha, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  episodes=400, matched_original_catalogue_counts=True,
                  limitation='Source opportunities only; no coarse/fine readability or predictive competence tested.',
                  by_kind=rows,
                  total_recent_absence_before=sum(r['recent_absence_before'] for r in rows.values()),
                  total_recent_absence_kept=sum(r['recent_absence_kept'] for r in rows.values()))
    (HERE / 'search_geometry_audit.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))
