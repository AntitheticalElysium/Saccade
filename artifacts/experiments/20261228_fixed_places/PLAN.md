# Is it worth correcting where a memory was filed?

**For:** the user and Codex. 28 December 2026, written before any result. The user: "didn't we say memories never get corrected? If the brain can do it, why can't we?"

**What is at stake.** Codex's candidate for AP1.6 recomputes, every 64 steps, *where* the moments of the last 128 steps lie, as [PLACE.md](../../../saccade/design/PLACE.md) proposed. What was seen, felt and done is never touched. Its worth was measured only with a small module beside the world: +6.6 points [4.0, 9.4] with true distances, +0.5 [−1.0, 2.1] with distances guessed from pictures
([COMBINED.md](../20261228_sensed_place/COMBINED.md)). AP1.6 will guess its distances. Nobody has measured it in the joint world.

**The test.** No training. Codex's joint world (`20261228_camera_world`, 524,288 observations from scratch, guessed distances, Mamba as the judge) replays the same walks, with the same movement, looks and noise, twice: places corrected for 128 steps, as it was trained, or left as first written.
- on its 24 walks and its other 72; with a poor sense of movement, and with an exact one;
- as AP1.6 would train (`plain`), and with the two extra corrections of Codex's best reading (`both`).

**Claim (mine):** with guessed distances it brings nothing that matters. **Rival:** a few points, as with true distances. **Check of the instrument:** replayed with the correction on, it must give Codex's own saved numbers.

| On the 72 walks, poor movement: newest old sighting in the right cell | Then |
|---|---|
| Under 2 points better with the correction | Leave it out. The rule stands: a memory's place is written once |
| 2 points or more, interval above zero | It is worth its price; we discuss it with the user |

Read beside it: any old sighting, how far off the agent is, and the world's own error where it returns. The world grew up with the correction, so leaving it out here can only look worse than it would in a world that never had it.
