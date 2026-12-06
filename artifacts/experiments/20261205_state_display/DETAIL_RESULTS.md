# Detailed arcade-style display

The pinned source in the corpus collector is Shaun Williams' third-party Pac-Man remake. Its seeded replay is reused for offline supervision. The application draws original icons, groups the individual pellet predictions within coarse observation cells, and uses the 224×248 playfield crop of the 224×288 training image. It combines a dark background and cobalt structure with an original layout and palette. The world receives the held action as before.

## Factual qualification

Telemetry replay matched the recorded actions, score, lives, level, and phase, and two playfield hashes each, on 127 of 128 selected episodes. The single mismatching TRAIN episode was excluded. Fit and calibration use disjoint TRAIN games. Pellet and fruit metrics use 5,120 selected real frames held out across 40 DEV games. The causal heading measurement uses a separate factual frame-pair panel drawn from those games.

| Field | Reading |
|---|---|
| Pellets | 95.0% precision, 96.2% recall at their factual sites, ignoring occlusions |
| Power pellets | 99.5% precision, 99.8% recall |
| Pellet count | Mean absolute error 0.173 per fully observed pellet-bearing cell, against 1.761 for a fitted site prior |
| Known pellet sites currently empty | 94.2% recognized as empty, against 44.7% for the site prior |
| Heading | 93.5% accurate on displayed headings, appearing on 81.5% of active frames with a detected player. Appearance alone was 72.0% at 72.2% coverage on the same panel |
| Fruit | 84.9% precision and 95.3% recall for a detected center within 8 pixels. The precision target remains unmet |

Heading uses appearance and the preceding observed player position. The head never reads the held command. Its initial frame can abstain. Fruit remains subject to false positives. Fine wall contours and exact pellet placement are outside the presentation contract. The factual screenshot presents a held-out latents example where the reader identified heading and found the fruit center within one pixel. The live image and animation come from the fixed-input model run.

## Integrated verification

On CPU, two 40-step native v2 trajectories with identical commands and seeds match bit for bit with the detailed display enabled or bypassed. The checks include output tokens, rewards and terminal flags, record, belief carry, temporal cache, and RNG state. A change to the first command changes the first predicted frame. Median readout is 2.64 ms and draw is 1.44 ms on the tested CPU path. The renderer tests exercise geometry, counts, bonus marker position, and the independence of rendered heading from the held key. The persistent-record run continued on the GPU throughout. Its final native-readout accuracy and steering await the matching checkpoint fit.

[Collector provenance](RENDERER_PROVENANCE.md) · [Pellet results](run/detail_report.json) · [Heading and fruit results](run/detail_motion.json) · [Paired integration trace](run/detail_verify.json).
