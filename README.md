# Saccade

**Towards intelligence that learns throughout its life.**

For an animal, learning is part of living. It builds knowledge through experience, puts it to use, and revises it as the world changes. **Saccade investigates the computations that make this possible.** We want an agent that can keep acquiring knowledge and improving its behaviour after its initial training.

A world model is the foundation of that investigation. Experience teaches the agent how its environment works. Imagination lets it use what it has learned to practise behaviours it has yet to try. The architecture connects the two so the agent can seek evidence, draw on earlier experience, and revise what it expects as it acts.

## From Dreamer 4 to Saccade

D4MJ began as an attempt to make Dreamer 4-style imagination more efficient. Could we predict directly in a learned feature space and use Mamba to carry useful history forward in a fixed-size state? We first established a working Transformer baseline on CartPole. Its imagination-trained policy averaged **281.33 return**, compared with **249.32** for behaviour cloning across 100 fresh evaluation seeds. [Dreamer 4 paper](https://arxiv.org/abs/2509.24527) · [CartPole results](d4_mamba_jepa/README.md)

In Craftax-Classic we compared two choices independently, using a shared frozen visual representation. Flow refined a latent prediction over several passes, while Direct predicted it in one pass. Both ran with temporal attention or Mamba. Widening the visual interface and changing where the action entered the predictor recovered some useful information, but the Direct-Mamba policy still trailed its behaviour-cloning baseline. [Direct and Flow experiments](d4mj/spec/DECISIONS.md)

We then used LeWorldModel to learn the visual representation and dynamics together. Its short imagined rollouts exposed a different failure. A reader of generated successors chose safe actions on **45.1%** of tested states, compared with **65.7%** for a control using global action averages. Follow-up tests showed that a reader fitted on observed states could miss information available in generated ones. Both the representation and the way a decision accessed it mattered. [LeWorldModel paper](https://arxiv.org/abs/2603.19312) · [Action-selection test](artifacts/experiments/20260921_m4_baseline/RESULT.md) · [Readout transfer](artifacts/experiments/20260917_generated_readout/README.md)

Keeping local features helped. In a controlled test of 800 Craftax states, actions chosen from spatial features had **73.2% expected survival**, compared with **65.2%** from a single summary token. Per-tile Mamba also carried terrain information beyond the recent context, mostly when it returned to the same screen position. A camera move could break that correspondence, and a model that remembered the terrain could still miss the moment a zombie struck. Saccade grew out of asking how the agent could acquire, retain, and use the evidence behind those consequences. [Spatial readout](artifacts/experiments/20260921_readout_ladder/BOUNDARY.md) · [Controlled history test](artifacts/experiments/20260927_levers/evals/e17_fixed_clock_contrasts.json)

## The anatomy of Saccade

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 24, "padding": 9}}}%%
flowchart TB
    S["Peripheral view + selected glimpse"] --> E["Spatial latent tokens + lighting"]
    E --> B["Mamba belief"]
    E --> R["Spatial record + recent observations"]
    E -->|Index by learned location| M["Place memory"]
    B --> W["Action-conditioned latent denoiser"]
    R --> W
    M -->|Align earlier views| W
    A["Motor action"] --> W
    W --> P["Sampled next observation"]
    W -->|One-way attention to internal features| C["Agent tokens"]
    C -->|Choose a fixation| S
    C -->|Choose the next action| A
```

Saccade encodes a low-resolution peripheral view as a grid of latent tokens and a selected high-resolution crop as local glimpse tokens. It also encodes lighting, which helps the model interpret changes in appearance. Observations, actions, and outcomes update a recurrent Mamba belief about the current situation, while visual history remains accessible through complementary memory paths. [Mamba](https://arxiv.org/abs/2312.00752)

At the centre is an **action-conditioned latent denoiser**, a space-time transformer that starts from noise and iteratively generates a possible next observation. It samples the coarse view and lighting before generating the requested glimpse. The denoiser reads the belief for what matters now, a structured temporal record and recent observations for how the scene has changed, and location-aware memory for evidence that has left the view.

**Agent tokens** read the world model’s internal activations through one-way attention. Look tokens choose a fixation from the coarse scene. Motor tokens choose the next action after taking in the resulting glimpse. Both decisions draw on the same computation the agent uses to imagine consequences. [Dreamer 4’s agent tokens](https://arxiv.org/html/2509.24527v1#S3.SS3)

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 24, "padding": 9}}}%%
flowchart TB
    X["Noisy observation latents"] --> T["Space-time transformer"]
    A["Previous action, noise level and step size"] --> T
    M["Belief, temporal history and place memory"] --> T
    T -->|Denoising predictions| O["Sample coarse view and lighting"]
    T -->|Internal activations| G["Look tokens choose a fixation"]
    O --> G
    G -->|Crop location| F["Generate the glimpse"]
    T -->|Conditional refinement| F
    F --> C["Motor tokens choose an action"]
    T -->|Internal activations| C
```

## Perception

A look is a choice about what evidence the agent will have for its next decision. Under a limited processing budget, peripheral vision can cover the scene while a small fovea concentrates full-resolution processing on what warrants a closer look. A creature at the edge of the view or a change in the interface can prompt a fixation. Saccade learns to predict what a crop would show before seeing it, so the coarse representation can carry clues about where more detail is available. [Recurrent Models of Visual Attention](https://arxiv.org/abs/1406.6247) · [Look, Focus, Act](https://arxiv.org/abs/2507.15833)

The learned chooser increasingly sought creatures, newly visible terrain, and interface changes. In a night-time diagnostic, fine glimpses cut next-glimpse prediction error by about **40%** for a fitted reader. The native world model often made little use of that extra detail in its forecasts. Once the agent has seen something useful, how does it learn what that evidence implies? [Learned gaze](artifacts/experiments/20261104_p1f2_review/RESULTS.md) · [Fine-evidence prediction](artifacts/experiments/20261102_foveal_prediction/RESULTS.md) · [Use of fine evidence](artifacts/experiments/20261102_foveal_information/RESULTS.md)

![A recorded Craftax scene, the peripheral input, and the full-resolution crop selected during training](docs/figures/saccade-foveation.png)

## Learning the dynamics of the world

When the player mined coal, the world model usually removed the block from the map but often left the old inventory count in place. One action had two consequences, and the model had learned only one reliably. Copying the previous observation gets much of a frame right. Small, infrequent changes can matter far more to the agent than their contribution to the average prediction loss suggests. [Consequence tests](artifacts/experiments/20261105_consequence_trace/RESULTS.md) · [Mining intervention](artifacts/experiments/20261119_increment_localization/RESULTS.md)

![Craftax mining replay. The recorded next frame clears the coal block and raises the inventory from one to two. P1.5 predicts the block clearing and keeps the count at one.](docs/figures/saccade-dynamics.png)

*The model panel shows the tile and inventory readouts from one sampled P1.5 forecast. The first two panels are recorded frames.*

Generating an outcome introduces a second failure mode. In a controlled test with an analytically exact denoiser and two possible outcomes, a **15% event appeared in only about 2–3% of three-step samples**. The large first step produced a blend that later steps usually resolved to the more common outcome. In Craftax, increasing the step count of the same model also brought sampled damage in risky scenes closer to the recorded rate, from **2.9% to 11.2%** against **12.5%** in the data. [Sampler diagnostic and Craftax step sweep](artifacts/experiments/20261105_consequence_trace/RESULTS.md)

More denoising steps make each dreamed frame more expensive. Dreamer 4’s **shortcut forcing** tells the denoiser how large a step to take and teaches one large step to reach the same result as two smaller ones. We paired it with dense temporal attention, giving inventory tokens access to recent changes elsewhere in the frame. Together they raised correct first inventory increments from **28% to 99% for coal** and **18% to 92% for iron**. Damage and death remained underpredicted. [Shortcut Models](https://arxiv.org/abs/2410.12557) · [Dreamer 4’s shortcut forcing](https://arxiv.org/html/2509.24527v1#S3.SS2) · [Combined-recipe results](artifacts/experiments/20261106_p1f4/RESULTS.md)

At a fixed training budget, a more diverse corpus helped the model generate some events, such as waking up, but left the damage and death deficit largely intact, including on held-out scenes rich in danger. An agent that seldom encounters danger in dreams can learn to favour actions that look safer in imagination than they are in the world. **The ultimate test of a world model is what the agent can learn from it.** [Data coverage test](artifacts/experiments/20261105_consequence_trace/F21_READING.md)

## Understanding and memory

The energy counter in Craftax drops on a hidden timer. Two histories can end with the same recent observations and the same energy value, yet the next frame should show a drop in only one. Copying the displayed value works until the drop is due. What if we were asking the belief to carry every detail the world model might someday need? [The Clock Problem](https://www.linkedin.com/pulse/clock-problem-arthur-guelennoc-womkc/)

Mamba learned to retain whether a zombie was ready to strike, while other timers remained hard to predict. The belief can specialise in what matters about the current situation. An **S4D-inspired spatial record** gives the denoiser access to a trace of earlier observations at each peripheral cell. With that record, the model drew the energy drop **99.5%** of the time when due and **0%** when delayed in matched histories. Swapping the record between histories moved the timing with it. Retaining evidence, making it accessible, and deciding when it matters each became a question we could test. [S4D](https://arxiv.org/abs/2206.11893) · [Belief and reward forecasts](artifacts/experiments/20261111_p1f5/RESULTS.md) · [Clock experiments](artifacts/experiments/20261116_p15/RESULTS.md)

Space poses the same problem in a different form. Walk away from a patch of lava and it may reappear on the other side of the screen. Our baseline had no reliable recall advantage when the surrounding tiles gave no clue. **Place memory** uses a learned location code and aligns recalled evidence to the current view. In a 3,000-update comparison using World-T3’s fast weights, training with aligned reads and single-pass writes reduced denoising error on revisits by **23%** against the earlier model evaluated with aligned reads. First-sighting error rose **10%**, and overall error was similar on that panel. The trade-off matters for an agent that has to use prior knowledge while staying responsive to new evidence. [TEM-t](https://arxiv.org/abs/2112.04035) · [World-T3](https://arxiv.org/abs/2610.17434) · [Revisit test](artifacts/experiments/20261123_place_memory/RESULTS.md) · [Matched memory run](artifacts/experiments/20261130_t3_matched/RESULTS.md)

![A patch of terrain retrieved from 70 steps earlier and aligned to the current view](docs/figures/saccade-revisit.png)

## Imagination and choice

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 24, "padding": 9}}}%%
flowchart TB
    O["Coarse scene and outcome<br/>Observed while living · sampled while dreaming"] --> G["Choose a look"]
    G -->|Living| LG["Acquire a real glimpse"]
    G -->|Dreaming| DG["Generate the requested glimpse"]
    LG --> U["Update belief and memory"]
    DG --> U
    U --> A["Choose a motor action"]
    A -->|Act or advance the dream| O
```

Each dream branches from a real moment and updates its own copy of belief and memory. We found that changing an imagined crop could change the estimated consequence of the same action. Committing the scene and outcome before choosing a crop gives the look a consistent role. A glance at the health indicator can reveal a hit that has already happened. [Outcome and gaze tests](artifacts/experiments/20261122_dream_commitment/RESULTS.md)

A dream can look convincing and still lead to the wrong choice. In simulator comparisons, some first-step consequences matched closely, then creatures faded as the model used more of its own predictions. To test whether errors change which action looks better, we compare the return gap between two actions with its sampling error across repeated dreams. At four imagined steps, low confidence detected incorrect action rankings with an **AUROC of 0.85** against the simulator’s consensus. [Self-fed rollouts](artifacts/experiments/20261119_s2/RESULTS.md) · [Biased Dreams](https://arxiv.org/abs/2604.25416) · [Dreamed action rankings](artifacts/experiments/20261123_dream_trust/RESULTS.md)

![Decoded simulator and imagined trajectories from the same starting scene under the same commands](docs/figures/saccade-dream.png)

*The dream loses a creature that remains visible in the simulator.*

## The life of an agent

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 24, "padding": 9}}}%%
flowchart TB
    P["Pretrain on recorded observations"] --> W["Watch demonstrations and learn a starting policy"]
    W --> L["Live<br/>Look, act and collect experience"]
    L --> R["Replay real experience"]
    R -->|Train prediction| M["World model"]
    R -->|Learn from real outcomes| C["Gaze, action and value"]
    R -->|Branch from real moments| D["Dream practice"]
    M -->|Generate possible futures| D
    D -->|Practise choices| C
    C -->|Use what was learned| L
```

Pretraining gives the agent an initial model of the world, and watching demonstrations gives its behaviour a starting point. As it looks and acts, the agent can update its belief and recall earlier experiences immediately, with its trained parameters fixed. Learning from batches of experience changes those parameters over a longer timescale. Real replay teaches the world model and can improve behaviour. Dream practice starts from real moments and trains gaze, motor choices, and value estimates. [Dyna](https://www.sciencedirect.com/science/article/abs/pii/B9781558601413500304) · [Hippocampal replay during sleep](https://pubmed.ncbi.nlm.nih.gov/8036517/)

## What’s next

The immediate objective is to close the loop and test whether dream practice improves behaviour at a fixed budget of real interactions. We’ll compare the same continuing agent with and without dream practice, and report compute and wall time. A second test asks how quickly it can revise what it knows. When water started restoring two units of thirst, the model usually kept predicting one even after seeing the new effect. That gives us a concrete test of the gap between remembering an experience and inferring the rule behind it. [Agent evaluation](saccade/design/AGENT.md#the-judge) · [Changed-rule experiment](artifacts/experiments/20261122_rule_change/RESULTS.md)

We plan to use **LeKiwi**, a mobile robot with an arm, to study learning through physical interaction. A robot can revisit the same space, encounter changes, and practise skills over time. [DayDreamer](https://arxiv.org/abs/2206.14176) · [LeKiwi](https://huggingface.co/docs/lerobot/lekiwi)

The longer question is whether accumulated experience makes the agent better at learning itself. Can it adapt more quickly to an unfamiliar situation, retain earlier knowledge, and use what it already knows to pick up a new task with less experience?

## Research and documentation

- [Agent design](saccade/design/AGENT.md), [model implementation](saccade/model.py), and [evaluation specification](saccade/design/TEST_SPEC.md).
- [Experiment records](artifacts/experiments/) with individual methods, controls, results, and corrections.
- [Research background](saccade/design/READING.md) and [pinned implementation sources](third_party/SOURCES.lock).

[MIT license](LICENSE)
