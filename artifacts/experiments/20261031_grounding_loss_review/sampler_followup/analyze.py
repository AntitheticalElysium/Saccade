"""Save all sampler readings, including the model-dependent real movement references."""
import importlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
E = importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.analyze').estimate


def main():
    d = json.loads((HERE/'results.json').read_text())
    lines = ['# Frozen sampler factorial: results', '',
             '2026-10-31. Two frozen checkpoint-10 models; uniform gaze; first 150 dev episodes; '
             '256 input-selected count contexts (512 futures, 89 episode clusters), '
             '128 input-defined free-movement contexts (256 futures, 59 clusters). '
             'Completed in %.1f seconds. Both models passed exact production parity in both panels.' % d['elapsed_seconds'], '',
             'No learned-model, optimizer or canonical-code changes. Context IDs, Gaussian starts and context-noise draws '
             'match across algorithms/models. Different churn schedules inject different additional noise. '
             'Results are conditional on these two trained checkpoints; no world-seed interval.', '']
    for name, m in d['models'].items():
        c = m['panels']['counts']['summary']; v = m['panels']['move']['summary']
        lines += ['## ' + name, '',
                  'Frozen reader real-cell kind accuracy %.4f. Counts per real frame (reader / simulator): %s. '
                  'The high pooled accuracy includes mostly background; the per-kind count misses remain explicit.' % (
                      c['real_cell_accuracy'], ', '.join('%s %.3f / %.3f' % (k, x['mean'], c['truth_count'][k]['mean'])
                          for k,x in c['real_count'].items())), '',
                  'Recorded movement functional %.4f [%.4f, %.4f]. This is a linear projection in this model\'s token '
                  'coordinates, NOT a probability or a calibrated physical movement reader.' % (
                      v['real']['mean'], *v['real']['ci95']), '',
                  '| Sampler | Zombies | Cows | Skeletons | Arrows | Generated movement functional |',
                  '|---|---:|---:|---:|---:|---:|']
        for alg in d['algorithms']:
            nums = [c[alg][k]['count']['mean'] for k in c['real_count']]
            lines.append('| %s | %s | %.4f |' % (alg, ' | '.join('%.3f'%x for x in nums), v[alg]['shift']['mean']))
        lines += ['', 'P1-F\'s skeleton changes versus production, with paired episode-bootstrap 95% intervals:' if name == 'p1f_random'
                  else 'Skeleton changes versus production, with paired episode-bootstrap 95% intervals:', '']
        for alg in d['algorithms']:
            x = c[alg]['skeletons']['change_vs_production']
            lines.append('- %s: %+.4f [%+.4f, %+.4f].' % (alg, x['mean'], *x['ci95']))
        lines += ['']
    lines += ['## What changes the causal reading', '',
              '1. Step count matters even without changing integration order or removing churn. P1-F skeleton count '
              'is 0.051 with Euler-3/churn-1, 0.107 with Euler-8/churn-1 and 0.182 with Euler-32/churn-1. '
              'Removing churn also changes counts at fixed steps. Eight Euler steps without churn give 0.162; '
              '32 without churn give 0.223 and Heun-32 gives 0.244, overshooting the reader\'s real 0.133 '
              '(simulator 0.152). These are count statistics, not proof of correct objects or trajectories.', '',
              '2. More integration does not improve the movement projection on this panel. P1-F production '
              'is 0.8652 versus recorded 0.8619; Euler-32/churn-1 is 0.8492. Its change from production '
              'is -0.0160 [-0.0245, -0.0077]. Original production is 0.9252 versus recorded 0.9414. '
              'Therefore comparing only raw generated 0.925 versus 0.865 would misleadingly label a 0.060 '
              'physical regression: the real token projection also changes by about 0.080. This test does '
              'not reproduce a movement deficit after comparison with each model\'s own recorded reference. '
              'It also cannot certify physically correct movement: a single projection is incomplete.', '',
              '3. The sampler result qualifies the statement that missing skeletons must be a defective learned '
              'distribution. It does NOT prove that the field is correct or rule out a loss-induced representation '
              'being harder for the production sampler. The TSP -> representation -> sampling-difficulty pathway '
              'remains open. Both loss and inference can contribute.', '',
              '4. Earlier A changed step count, integration order and churn together. This factorial isolates '
              'the first two sampler settings separately within Euler. It remains a fixed-weight test, not a '
              'historical loss intervention. No recipe is selected by taking the best row.', '',
              '## Instrument and source notes', '',
              'The first smoke stopped at a parity check (max absolute difference 0.01092): the older solver '
              'helper uses a CPU schedule and a different arithmetic ordering. The retained failure log precedes '
              'the full run. Copying the native GPU schedule and Euler arithmetic gives max difference exactly '
              'zero for both panels and models. This is bf16 numerical-path sensitivity, not evidence of a '
              'mathematical error in the old algorithm. No full data were read before this correction.', '',
              '[EDM\'s reference implementation](https://github.com/NVlabs/edm/blob/main/generate.py) exposes '
              'step count, churn and the Heun correction separately. This diagnostic extends the project\'s '
              'native arithmetic/precision rather than changing to all of NVIDIA\'s numerical conventions.', '',
              'Raw per-sample arrays, checkpoint/reader hashes, plan/source hashes, parity checks and all '
              'intervals are in results.json. Reproduce with the project venv: python -m '
              'artifacts.experiments.20261031_grounding_loss_review.sampler_followup.run; then the same module '
              'path ending in analyze.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('saved', HERE/'REPORT.md')


if __name__ == '__main__': main()
