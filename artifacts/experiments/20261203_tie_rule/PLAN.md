# Should the aligned read route exact ties with the last 8 frames? (12-03)

**The question (the user, 12-03):** the canonical place memory doesn't route a cell whose best earlier match ties
exactly with a sighting of the last 8 frames. That is the declared rule, AGENT.md decision 6 item 4: the match must
"beat every sighting of the last 8 frames". The trained four-store arm routed many such cells by rounding
(`20261203_place_canonical`, section 5). Should ties route?
- **The user's argument for routing:** the store may hold information the recent frames don't. In particular the
  fine glimpse, if the eye looked at that place in an earlier visit but not in the last 8 frames.
- **The argument against:** the temporal attention already holds the recent view. The store's read is an average over
  past visits, so it can be stale where the place changed.

**Claim:** routing tie cells at the drawn frame lowers the world's error there because the store adds information.
- **Competing explanation:** the frozen checkpoint trained on a mix of routed and unrouted ties, so it may simply
  prefer one pattern, whatever the content.
- **Separating splits of the tie cells:**
  - **Fine detail:** whether a stored visit of the donor pose had its glimpse window over the donor cell while no
    recent frame (the last 8) glimpsed that place. The store then holds full-resolution content the recent context
    lacks.
  - **Reach:** whether the matching recent sighting is 1–4 frames back, inside the temporal layers' direct window,
    or 5–8 back, reachable only through two temporal layers.
- **What it would show:** information predicts a larger gain where the store holds unseen fine detail, and at 5–8
  frames. A preference for the trained mix predicts a gain that doesn't depend on either split.

**Setup** (frozen; nothing trains):
- **Weights:** the four-store weights at 3,000 (`20261202_t3_shared_stores`), loaded into the canonical code.
- **Panel:** the evaluator's DEV panel, `20261128_t3_finetune` config `eval`. 48 DEV episodes of at least 256 frames,
  seed 66211, 12 chunks of 64 frames, the first 2 warm. Requests every 5 frames, scored at signal levels 0, 2, 4 and
  6, with the evaluator's own noise seeds.
- **The stores** are written by the canonical context pass (`place_context`, strict rule) on every chunk.
- **At each request,** only the target frame's reads differ between the two arms: strict (as written) and inclusive
  (ties routed: "at least as good as" the best recent sighting). The window's earlier frames keep the strict reads,
  as the evaluator's target-only arms do.

**Readings:**
- the per-cell error of the target frame at the tie cells, by split, and on the whole frame;
- inclusive minus strict, paired per request, with a 95% episode-bootstrap interval;
- the number of tie cells per split.

**The decision it informs:** the rule AP1 trains with, which is decided with the user. It doesn't select anything
by itself.
