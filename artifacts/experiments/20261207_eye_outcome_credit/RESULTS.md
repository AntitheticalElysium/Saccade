# Predictive eye outcome credit

## What the current eye learns

Saccade's world model trains reward and continuation, including before-observation forecasts. The gaze teacher uses only the next-reward log probability and the visual score. Continuation is separately tested at publication. This is a mismatch between the eye's labels and the gate.

The joint one-step outcome score is log P(reward) + log P(observed continuation | reward), plus the existing separate visual credit. It uses the same sharp crop and Mamba output, followed by the already-trained continuation readout. A teacher parity test on Pac-Man v4 and the mature strictly-past Craftax checkpoint preserves visual labels bit-for-bit and changes the outcome label by the independently computed continuation score within 1.2e-7. [Teacher adapter](teacher.py) · [Parity](run/teacher-contract.json)

By update 3,500 the live site sampler had chosen 14,000 *online* teaching sites, before counting the separately fitted bootstrap tape. Exactly 12 targeted game over, all with zero reward. The chance of selecting a terminal scene remains low because the rare branch stratifies by reward bins alone.

## Why the older eyes looked stronger

Earlier comparisons measured different downstream behavior. The selected frozen V3 eye, trained with 49 reward alternatives and four visual alternatives, shows +0.0443 nats at uncommon rewards on its common-history panel, and −0.0173 on terminal continuation. The v2 eye already loses reward accuracy after its own acquisition history, despite good common-history looks. The long Craftax head-only continuation likewise preserved a modest rare reward gain with a broad interval and no release pass. The older results do not establish that additional training time or denser existing labels would fix game-over forecasts.

On the current held-out tapes all 26 Pac-Man game overs carry zero reward, while all 40 Craftax ends carry negative reward. Across the 49 alternatives, the Pac-Man reward score spans just 0.000070 nats on average at game over, against 0.452 nats of continuation. Craftax reward spans 0.459 and continuation 0.225 nats. Thus reward supervision has a much stronger indirect signal about endings on this Craftax tape. [Live label census](run/teaching_coverage.json) · [Earlier V3 eye](../20261206_v3_result_audit/RESULTS.md) · [Earlier v2 eye](../20261206_pacman_eye_cpu/RESULTS.md) · [Craftax long continuation](../20261205_eye_long/RESULTS.md)

## What the label change fixes

All comparisons used frozen world checkpoints. The two fitted policies see identical TRAIN scenes and 49 factual branches. The existing visual output is held fixed. A regularized update to the existing reward row fits either the old reward target, or the joint target with reward and continuation. An appendix control adds only the missing continuation prediction to the incumbent. The strength is chosen on a separate monitor panel. Quoted terminal differences are in nats against the incumbent at 40% learned looks.

| Frozen comparison | Pac-Man | Craftax |
|---|---:|---:|
| Same history, reward-only fit | +0.00995 | −0.00194 |
| Same history, visual plus joint outcome | +0.06562 [0.04476, 0.08797] | +0.00505 [−0.00852, 0.01995] |
| Same history, shuffled continuation control | +0.01059 | +0.00022 |
| 16 looks acquired by each policy, visual plus joint outcome | −0.00276 [−0.05762, +0.05358] | +0.03408 [+0.00185, +0.07776] |

The single-look Pac-Man gain remains +0.0371 to +0.0523 with four alternatives across three teaching draws. Removing terminal anchors reduces it to 0 to +0.0219. On Craftax the four-look joint fit gains at most +0.00039 in this fixture. Densifying outcome credit only on rare transitions would be a reasonable compute allocation to test there, while keeping four visual comparisons.

On Craftax, the improved acquired-history terminal reading comes with a changed-reward loss of −0.0442 [−0.0909, −0.0098] against the incumbent. The incumbent-plus-continuation update improves terminal by +0.0262 [0.0019, 0.0666], but its ordinary reward contrast is −0.0227 [−0.0676, +0.00025]. The visual panel remains close. The joint head does not qualify as a general replacement.

On Pac-Man the full CPU terminal release replay, with 24 acquired looks, also fails the same −0.01005 guard. Monitor averages +0.00071 against uniform, with lower bound −0.04232. The 100 DEV games score −0.00741 with lower bound −0.02884. The release candidate used the monitor split for strength calibration, so the DEV bank is the independent result. On the separate 24 ordinary-scene visual panel, the joint-policy contrast is +0.0000184 [−0.0000084, +0.0000489] nats per RGB scalar against the incumbent. No live setting changed.

An earlier-look diagnostic preserves the same following factual crops. Four frames before the terminal target the mean span across alternative looks falls from 0.478 to 0.080 nats in Pac-Man, and 0.277 to 0.042 in Craftax, on 16 matched episodes each. A useful last-look target and stable history acquisition are different claims.

[Pac-Man shared histories](run/pacman/results.json) · [Craftax shared histories](run/craftax/results.json) · [Pac-Man acquired histories](run/pacman/acquired.json) · [Craftax acquired histories](run/craftax/acquired.json) · [Pac-Man release replay](run/pacman/visual_plus_joint-release.json) · [Pac-Man label budget](run/pacman/label-ablation.json) · [Earlier-look diagnostic](run/early-look.json)

## Checkpoint migration and missed exposure

A label change belongs in a versioned continuation from a complete checkpoint. Keep the world, optimizer, carry, stream cursors and current published 20% eye. Warm-start the candidate, version the labels, and recalibrate its outcome scale and optimizer against newly scored joint targets. Existing reward-only cached scores cannot be used as joint scores. The candidate still needs acquired-history qualification.

Starting this teacher earlier could have given the world more time to adapt to a different eye. The measured head still fails the current acquired-history guard, so earlier promotion under the corrected objective is a counterfactual, not an inferred event. The original run already sees its sharp crop every frame and has trained at 20% learned gaze since 2,000. Starting at 4,000 leaves 1,000 joint updates. The supervised eye correction itself can be fitted after training, with the world frozen, without claiming the benefits of earlier co-training.

## Replaying the original site budget

The isolated joint teacher also uses a domain-independent sampler. It retains the ordinary half of the sites and stratifies the other half by the joint next reward bin and observed continuation. Replaying the original streams through update 3,500, with identical scene counts and seeds, raises exact terminal teaching sites from **12 to 557** among the same **14,000** online sites. By update 500 the counts would have been **2 and 85**, respectively. These are collection opportunities (some source games repeat). This replay does not establish earlier qualification.

[Joint teacher and sampler](teacher.py) · [Paired site replay](run/sampler_replay.json)
