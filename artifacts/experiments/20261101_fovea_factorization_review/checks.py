"""Logical counterexamples to universal claims, NOT learned-model ablations or performance measurements."""
import itertools
import json
from pathlib import Path
import torch
from saccade.model import precondition

HERE = Path(__file__).resolve().parent


def main():
    # One valid single-view conditional does not specify the coupling of two queries.
    pairs = list(itertools.product((0, 1), repeat=2))
    disagreement = sum(a != b for a,b in pairs) / len(pairs)
    assert disagreement == .5
    # Correct average under one look distribution does not establish invariance to choosing a look.
    predictions = (.9, .1)
    assert sum(predictions)/2 == .5 and predictions[0] != .5
    # Average loss does not bound recall on a rare decision-relevant subgroup.
    prevalence = .005
    average_extra_loss = prevalence * 1 + (1-prevalence) * 0
    # UniDiffuser's clean discrete timestep cannot be inserted as sigma=0 in native EDM code.
    cs, co, ci, cn = precondition(torch.tensor(0.))
    assert co == 0 and torch.isneginf(cn)
    out = {
        'scope': 'Deterministic logical/implementation-contract checks only. No trained world evaluated or changed.',
        'multi_query': {'single_view_p_object': .5,
                        'independent_queries_disagree': disagreement,
                        'same_hidden_object_queries_disagree': 0.,
                        'interpretation': 'A correct single-query conditional is insufficient to specify coherent repeated queries.'},
        'reward': {'uniform_look_mean': sum(predictions)/2,
                   'choose_first_look_mean': predictions[0], 'true_passive_reward_mean': .5,
                   'interpretation': 'An averaged-over-looks check alone can conceal a view-dependent reward model. This example is not a conditionally calibrated head.'},
        'rare_event': {'average_loss_increase': average_extra_loss, 'subgroup_recall_drop': 1.,
                       'interpretation': 'A small average proxy-loss change is not a numerical bound on rare-event or decision loss.'},
        'edm_sigma_zero': {'c_out': float(co), 'c_noise_finite': bool(torch.isfinite(cn)),
                           'interpretation': 'Clean conditioning needs an explicit convention; native log(sigma)/4 and the raw-target division do not support sigma zero.'}}
    (HERE/'checks.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
