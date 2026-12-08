# Death and restart in the Saccade demo

The display used to run the death animation clock from the raw, frame-by-frame phase classification. A contradictory frame could reset the animation. Pac-Man's position could also change while it played. The renderer got its lives from a separate visual classifier. Its phase could still be “playing” or “dying” on the last frame, even when Saccade's native continuation head had ended the game.

The pinned game renderer holds actor positions at death and takes about 40 of our recorded steps to reach READY. The spare-life counter decreases on entering READY. The factual benchmark confirms both. The updated display keeps a confirmed death anchored to the first supported pose, holds the animation clock through isolated conflicting observations, and listens for a high-confidence READY cue from the preprojection features late in the animation. It reflects the spare-life charge once when that observed restart occurs and reconciles later HUD readings without charging twice. Trailing death predictions can no longer start another animation before play resumes. Game over is shown when Saccade itself terminates.

The display uses no contact geometry to decide whether to enter death. Position, actions, rewards, continuation and the model's recurrent state still come from the same frozen Saccade checkpoint. HUD reconciliation affects presentation only.

## Engine-labeled contact panel

The test uses 24 factual roots in each cohort and two draws of the deployed eight-proposal sampler from each real history.

| Stage | Ordinary phase read of the selected sample | Other model evidence |
|---|---:|---|
| First lethal-contact frame | 1/48 death | 22/48 death from the richer latent probe |
| First READY frame after death | 3/48 READY | 48/48 READY from the richer latent probe, and 1/48 correct extra-life read |
| Actual game-over frame | 4/48 game over | Native continuation ended 9/48 |
| Frightened ghost capture controls | 47/48 active | Native continuation ended 0/48 |

The richer probe also reports death on 30/48 samples two frames before each actual lethal contact, and 11/48 frightened-capture samples. It corroborates death when both readers agree. At READY the richer read is substantially stronger. We use it only after a confirmed death and the nominal animation, with an available extra life, then require repeated evidence. The native one-step sampler rarely expresses an on-time lower life read or a correctly timed game over. Correct collision and termination timing remain world-model prediction problems.

## Matched rendering tests

On 40 factual death-to-READY windows, both versions show READY within two frames on all 40 and have the correct spare-life total by three frames after READY. The stable clock improves death detection within two frames from 16 to 17 of 40 and eliminates 191 coordinate changes during uninterrupted displayed death. On the same two-minute generated latent tape, the longest uninterrupted displayed death drops from 81 to 35 steps. The previous viewer shows one death-to-READY transition with no HUD decrement. The updated display shows two and reflects one debit for each. The frozen pose removes 120 within-animation position changes. The separate terminal tape ends on GAME OVER once the native model ends it.

[Same model output, two death displays](run/death-restart-comparison.mp4) · [Exact contact panel](run/contact-summary.json) · [Matched presentation tests](run/presentation-audit.json) · [Native contact rollouts](run/native-contacts.json)
