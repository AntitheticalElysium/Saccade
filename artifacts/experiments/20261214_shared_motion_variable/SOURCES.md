# Research and design decisions

## Why a paired example

[Li et al., World Models as Native Latent Action Models, §3.2](https://arxiv.org/html/2611.30898v1) addresses the risk of a pretrained generator ignoring a new motion representation. The authors retime one clip to get two futures from one starting frame and match context, diffusion time and noise. Their learned registers encode movement. Saccade already has a body-motion predictor grounded by sensed motion. Our pairing changes the viewpoint of the same recorded future, rather than the time or underlying event. At pure noise the adapted decoder must distinguish the two views from the motion condition. At higher signals the noised target also carries evidence.

[Shi et al., Overcoming Statistical Bias in Action-Controllable World Models](https://arxiv.org/pdf/2608.04653) motivates intervention tests at fixed history. Their inverse-action, zero-action and mirror constraints require assumptions that fail in parts of Saccade's world. Waiting can be eventful. The new data here leave time and events unchanged and only supervise what is already visible.

[Direct-a-Video, §§3.1–3.2](https://arxiv.org/html/2402.03162v1) simulates viewpoint changes by changing crops in stationary-camera video. Saccade's original footage contains both motion and scene changes. We derive the *relative* change from the factual to the alternate view and map only the overlapping, camera-calibrated tokens. This assumes a static projection over a single time slice. There is no claim that a different physical move would give the same interactions or expose the same surface. Parallax, occlusion and moving-body visibility would need independently valid correspondences before applying this to a robot.

## Why inside the denoiser

[ControlNet, §§2–3](https://arxiv.org/html/2302.05543v1) connects conditioning to the activations of a frozen generator with zero-start projections. I used that initialization and a much smaller block, a single shared token MLP on Saccade's hidden stream. It does not compute a spatial registration of a draft visual prediction or patch the completed frame. The chosen displacement and previous real or dreamed features are available before the first random image draw.

[AC3D, §§3–4](https://arxiv.org/html/2411.18673v1) investigates where camera motion is carried and how much of the diffusion schedule should be conditioned. We tested truncation at inference on a four-step sampler. This is a sensitivity test using one fit, not a replication of their training schedule. Factual preservation by matching the parent's output during training is our control. The teacher sees the factual case only and is never called for an extra prediction during a dream.

[Unified World Models, §3](https://arxiv.org/html/2504.02792v2) motivates coupling the stochastic variables while allowing different observation and action noise levels. Their action variable and our realized movement are different. For Saccade the memory address must be known before the first denoiser call. Sampling the displacement first gives the required factorization without jointly diffusing or revising the address.

## Biological scope

[Bicanski and Burgess, simulation 4](https://elifesciences.org/articles/33752) model internally generated self-motion updating the represented location and the imagined egocentric view. [Sommer and Wurtz](https://doi.org/10.1038/nature05279) provide experimental evidence for a corollary-discharge contribution to spatial remapping in primate eye movements. These motivate sharing an internal movement signal between location and visual anticipation. Neither establishes the particular adapter, the virtual training intervention or a biological equivalent of denoising. A motor command alone may have several possible physical outcomes. The experiment shares a sampled displacement conditional on the command, retaining the command for the other consequences.

[FiLM, Pérez et al.](https://arxiv.org/abs/1709.07871) supplies the precedent for multiplicative feature conditioning in the exploratory follow-up. Subtracting the TRAIN command mean, omitting the bias to impose an exact zero at the mean and measuring false stops at cleared terrain were choices specific to this study. Nothing in the paper establishes that this particular origin or a hard support test is suitable for an agent.
