"""Exact finite-distribution checks of objective claims, not model experiments.

Only Python's standard library; no model, checkpoint, dataset, fitting or GPU.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mi(joint):
    px, py = {}, {}
    for (x, y), probability in joint.items():
        px[x] = px.get(x, 0.0) + probability
        py[y] = py.get(y, 0.0) + probability
    return sum(p * math.log2(p / (px[x] * py[y])) for (x, y), p in joint.items() if p)


def kl(q, p):
    return sum(v * math.log(v / p[k]) for k, v in q.items() if v)


def energy(forecast, truth):
    def distance(x, y):
        return math.sqrt(sum((a-b)**2 for a, b in zip(x, y)))
    first = sum(px * py * distance(x, y) for x, px in forecast.items() for y, py in truth.items())
    spread = sum(px * py * distance(x, y) for x, px in forecast.items() for y, py in forecast.items())
    return first - .5 * spread


def run():
    # S' is a fresh fair bit independent of S and A. Thus even the full-state
    # transition MI is zero, and any compressed representation maximizes it.
    # Reward depends on S and A: r=1 iff A=S; gamma=.9, full-state V*=10.
    transition_joint = {(future, (state, action)): 1/8
                        for future, state, action in itertools.product((0, 1), repeat=3)}
    full_mi = mi(transition_joint)
    collapsed_mi = mi({(0, 0): 1.0})
    gamma = .9
    q = {(state, action): float(state == action) + gamma / (1-gamma)
         for state, action in itertools.product((0, 1), repeat=2)}
    q_gap = abs(q[0, 0]-q[1, 0])
    # Strengthen this beyond the zero-information case: augment S with a static
    # fair distractor N. Keeping N alone attains the full predictive MI=1 bit,
    # is noncollapsed, and still discards the bit required for current reward.
    augmented_joint = {((future, nuisance), (state, nuisance, action)): 1/16
                       for future, state, nuisance, action in itertools.product((0, 1), repeat=4)}
    distractor_joint = {(nuisance, (nuisance, action)): .25
                        for nuisance, action in itertools.product((0, 1), repeat=2)}
    augmented_mi = mi(augmented_joint)
    distractor_mi = mi(distractor_joint)
    # A noncollapsed static distractor N is perfectly predictable but irrelevant
    # to R. Keeping N has zero future-MSE; keeping iid S has best future-MSE=.25.
    assert full_mi == collapsed_mi == 0 and math.isclose(q_gap, 1.0)
    assert math.isclose(augmented_mi, 1.0) and math.isclose(distractor_mi, augmented_mi)
    future_only = dict(full_state_future_MI_bits=full_mi,
                       collapsed_representation_MI_bits=collapsed_mi,
                       maximized_MI_loses_Q_difference=q_gap,
                       with_static_distractor_full_state_MI_bits=augmented_mi,
                       keeping_only_distractor_MI_bits=distractor_mi,
                       important_bit_prediction_MSE=.25,
                       static_distractor_prediction_MSE=0.0,
                       both_bit_representations_variance=.25,
                       scope='Counterexample to future-state prediction/MI alone guaranteeing arbitrary reward sufficiency; no claim about complete TACO including its reward/critic losses.')

    # A perfect prior equals the mixture of informative posteriors. Average
    # posterior-prior KL still costs the information in the realized outcome.
    prior = {0: .5, 1: .5}
    posteriors = [{0: 1.0, 1: 0.0}, {0: 0.0, 1: 1.0}]
    mixture = {i: sum(qi[i] for qi in posteriors)/2 for i in (0, 1)}
    expected_kl = sum(kl(qi, prior) for qi in posteriors)/2
    matching_kl = kl(mixture, prior)
    information = sum(kl(qi, mixture) for qi in posteriors)/2
    assert abs(expected_kl - matching_kl - information) < 1e-14
    compression = dict(expected_posterior_prior_KL_nats=expected_kl,
                        predictive_mixture_matching_KL_nats=matching_kl,
                        realized_outcome_information_nats=information,
                        collapsed_encoder_and_prior_KL_nats=0.0,
                        scope='Jointly changing the encoder can reduce this KL by erasing an unpredictable outcome. With a fixed informative target, fitting the prior is proper; no diagnosis of a particular D4MJ optimizer.')

    # A static unknown bit sampled once, versus a fresh independent bit each step.
    # Identical marginals; different branch persistence and joint laws.
    persistent = {(0, 0): .5, (1, 1): .5}
    refreshed = {x: .25 for x in itertools.product((0, 1), repeat=2)}
    def marginal(law, t):
        return sum(p*x[t] for x, p in law.items())
    assert all(marginal(persistent, t) == marginal(refreshed, t) == .5 for t in (0, 1))
    changes = lambda law: sum(p for x, p in law.items() if x[0] != x[1])
    coherence = dict(marginal_probabilities_both=[.5, .5],
                      expected_marginal_Brier_both=.25,
                      probability_of_change_persistent=changes(persistent),
                      probability_of_change_refreshed=changes(refreshed),
                      expected_joint_energy_correct=energy(persistent, persistent),
                      expected_joint_energy_refreshed=energy(refreshed, persistent),
                      scope='Exact population scores of two finite laws, not a repeat of any empirical trajectory-shuffle experiment.')
    assert coherence['expected_joint_energy_correct'] < coherence['expected_joint_energy_refreshed']

    # Two environments give exactly the same behaviour-policy records A=S,R=1.
    # One pays only for matching S; the other pays for every action. Each action
    # occurs in the dataset, but its alternative at that history is unsupported.
    behaviour_records = [(s, s, 1) for s in (0, 1)]
    root_pairs = [(s, a) for s, a in itertools.product((0, 1), repeat=2)]
    observed_error = sum((1-int(s == a))**2 for s, a, _ in behaviour_records)/2
    intervention_error = sum((1-int(s == a))**2 for s, a in root_pairs)/4
    assert observed_error == 0 and intervention_error == .5
    coverage = dict(behaviour_records=behaviour_records,
                     behaviour_reward_MSE_constant_one=observed_error,
                     uniform_within_root_action_reward_MSE_constant_one=intervention_error,
                     distinct_environments_observationally_indistinguishable=True,
                     scope='No passive objective identifies the missing counterfactual without extra coverage or structural assumptions. Both actions occurring globally is insufficient.')

    report = dict(complete=True, kind='exact_logical_checks_not_trained_model_results',
                  future_only=future_only, compression=compression,
                  coherence=coherence, action_coverage=coverage,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'counterexamples.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
