"""Summarize the same replay roots and the exact 500-update acquisition interval."""
import json

import numpy as np

from .replay import RUN, STEM


def totals(rows):
    blocks = [r['scores'] for r in rows]
    def sum_actor(key, start, end):
        return sum(sum(r[key][start:end]) for r in blocks)
    return dict(
        frames=sum(r['frames'] for r in blocks), active=sum(r['actual_active'] for r in blocks),
        pacman_misses=sum_actor('misses', 0, 1), pacman_targets=sum_actor('visible', 0, 1),
        pacman_within8=sum_actor('within_8px', 0, 1),
        longest_pacman_miss=max(r['longest_pacman_miss'] for r in blocks),
        ghost_misses=sum_actor('misses', 1, 5), ghost_targets=sum_actor('visible', 1, 5),
        ghost_switches=sum(r['ghost_switches'] for r in blocks),
        phase_misses=sum(r['phase_non_play_when_actual_play'] for r in blocks),
        ended=[r['episode'] for r in rows if r['ended']],
    )


def main():
    acquisition = STEM / 'regraded/predictive_gaze.jsonl'
    rows = [json.loads(l) for l in acquisition.read_text().splitlines()][1500:2000]
    assert len(rows) == 500 and all(r['learned_fraction'] == .2 and r['served_version'] == 501 for r in rows)
    out = dict(eye_training=dict(updates=len(rows), expanded_frames=sum(r['chunk_frames'] for r in rows),
                                 mixture=.2, served_version=501), arms={})
    signatures = []
    for label, mode in (('step500', 'uniform'), ('step2000', 'uniform'), ('step2500', 'uniform'), ('step2500', 'eye20')):
        directory = RUN / label
        scores = json.loads((directory / (mode + '-scores.json')).read_text())
        signatures.append([(q['episode'], q['prefix'], q['seed']) for q in scores])
        out['arms'][label + '_' + mode] = dict(long=totals(scores[:1]), short=totals(scores[1:]))
    assert all(other == signatures[0] for other in signatures)
    date = json.loads((RUN / 'steering.json').read_text()) if (RUN / 'steering.json').exists() else None
    if date is not None:
        out['steering'] = date
    trajectory = np.dtype([('episode', '<i8'), ('time', '<i4'), ('window', 'u1'), ('probability', '<f4')])
    out['actual_trace'] = {}
    for label, index in (('preceding_uniform', 1000), ('learned_20', 1500)):
        t = np.fromfile(acquisition.with_name('predictive_gaze.bin'), dtype=trajectory,
                        offset=index * 1024 * trajectory.itemsize, count=500 * 1024)
        assert len(t) == 500 * 1024
        same = (t['episode'][1:] == t['episode'][:-1]) & (t['time'][1:] == t['time'][:-1] + 1)
        w = t['window'].astype(int)
        delta = np.hypot(np.diff(w // 7), np.diff(w % 7))[same]
        out['actual_trace'][label] = dict(change=float((delta > 0).mean()), mean_jump=float(delta.mean()))
    (RUN / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    for key, row in out['arms'].items():
        print(key, row)


if __name__ == '__main__':
    main()
