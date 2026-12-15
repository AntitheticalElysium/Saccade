# Corpus renderer and display contract audit

## Source and licenses

The v2 manifest pins Shaun Williams' `masonicGIT/pacman` at `7407174c1d6a38be8cd230577489e39e0873145b`. The local source checkout has the same clean revision and points to that repository. The corpus collector uses the debug page and takes 224×288 pixels from the renderer canvas. The data loader pads these observations to 288×288 for Saccade.

The pinned README licenses the program under GPL version 3. Its debug page loads `font/ARCADE_R.TTF` for the on-screen arcade type. That binary credits Yuji Adachi and contains no license or license-URL metadata. The separate bundled SIL OFL notice names Cody Boisclair's Press Start 2P, and the debug page comments out the alternative Press Start 2P source. The source implements arcade sprite outlines using Canvas paths and credits Namco for the original. Bandai Namco separately claims the original PAC-MAN copyright and trademark. A separate rights grant covering the original game artwork and branding was not found in the checked material.

[Corpus manifest](../../pacman_v2/manifest.json) · [Upstream license](https://github.com/masonicGIT/pacman/blob/master/LICENSE) · [Debug page](https://github.com/masonicGIT/pacman/blob/master/debug.htm) · [Press Start 2P license](https://github.com/google/fonts/blob/main/ofl/pressstart2p/OFL.txt) · [Bandai Namco rights notice](https://pacman.com/images/news/2021/03/f19eae504ef3c693f451f1e14a57ec96.pdf).

## What a detailed renderer needs from the world

The current presentation emits marker types and positions, coarse region densities, phase, lives, reward and terminal status. The corpus renderer additionally reads individual pellet states, sprite orientation and animation, fruit state, and maze presentation state. Current density is a lossy readout even with perfect factual input.

CPU check on 768 playing frames across 16 v2 DEV episodes. Using the existing factual pixel judge, group pellets by the display's 9×9 cells, retain observations with every pellet in that cell unoccluded, and group by display cell and exact count. Of 196 observed cell-and-count groups, 30 contained different pellet arrangements. Those groups account for 2,747 of 32,301 complete cell observations. The best in-sample static lookup per location and count gets 31,660 of 32,301 exact arrangements. This readout test uses perfect counts and does not establish what per-pellet state is recoverable from Saccade's latents. No frames or assets were exported by the check.

[State contract](../../../artifacts/pacman_display/state.py) · [Density labels](fit.py) · [Factual pixel judge](../20261204_ap1p_world_test/judge.py).
