# Supplemental read-only arrival provenance audit

Registered 2026-10-19 while the two frozen diagnostics are running, before counting arrival provenance. No new simulator
forks, fitting or model calls. The completed census/fan tests establish missing visible arrivals but do not separate their
physical origin. The unresolved question is whether this is entirely new entity creation, or includes history-recoverable
entities returning to the view. Reuse `pi_dynamics_diagnosis_v1/replayed_truth.pt` and its exact 32-frame visible parity.

Reconstruct visible mob cells from saved full-state slot masks/positions and camera position, and require exact equality to
the panel labels. Track slot generations, splitting when a mask turns on or an active position jumps farther than one
Manhattan step. Inspect spawn/despawn and movement source before treating this as identity. Report ambiguous slot reuse
rather than assuming identity. Count the first future visibility of each entity absent from the root view, separating:

- already active at root, previously visible in the model's 15-observation initial context;
- already active at root, not visible anywhere in that context;
- activated after root.

Report all three mob types, independent episodes, first-arrival times, and the type-absent-at-root subset used by the prior
arrival metrics. Separately distinguish the last-step effect of camera movement and mob movement where identity is valid.
Visibility is observation support, not knowledge of the true off-screen location; an exact-state provenance label is used
only for diagnosis. An entity seen within context is potentially recallable, not proof that its unobserved trajectory is
deterministic. No claim about unseen pre-window history or cross-key arrival probabilities follows from one factual path.

This can falsify the claim that the entire missing-arrival problem is fresh entity creation. It cannot demonstrate that a
longer learned memory or a different generator will improve decisions. It neither tests nor reintroduces PI_ENTER.
