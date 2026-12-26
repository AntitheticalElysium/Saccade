# The mazes: the readings

Made by `results.py` from what the judges saved; 95% intervals, whole worlds drawn again.

**Claim 1, after a tenth of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 218,275 | 1.097 [1.088, 1.106] |  | 1.089 [1.081, 1.097] | 1.04 [1.03, 1.05]× | 1.05 [1.04, 1.05]× | 1.112 [1.098, 1.126] |
| out of view | 8,165 | 1.037 [1.015, 1.058] | 1.018 [0.989, 1.045] | 1.034 [1.021, 1.046] | 1.85 [1.77, 1.92]× | 1.86 [1.78, 1.93]× | 1.063 [1.033, 1.093] |
| other angle | 3,184 | 1.039 [1.006, 1.072] | 1.020 [0.975, 1.064] | 1.035 [1.018, 1.052] | 1.51 [1.42, 1.62]× | 1.52 [1.43, 1.62]× | 1.065 [1.023, 1.109] |
| never seen | 721 | 1.098 [1.028, 1.170] | 1.098 [1.016, 1.184] | 1.075 [1.036, 1.116] | 1.06 [0.97, 1.16]× | 1.08 [0.98, 1.19]× | 1.073 [0.998, 1.152] |

**Claim 1, after a fifth of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 218,275 | 0.869 [0.862, 0.876] |  | 0.881 [0.874, 0.888] | 1.11 [1.09, 1.12]× | 1.09 [1.08, 1.10]× | 0.873 [0.862, 0.885] |
| out of view | 8,165 | 0.896 [0.870, 0.920] | 0.906 [0.871, 0.939] | 0.980 [0.967, 0.993] | 2.72 [2.57, 2.87]× | 2.49 [2.37, 2.61]× | 0.884 [0.841, 0.921] |
| other angle | 3,184 | 0.914 [0.877, 0.952] | 0.930 [0.880, 0.982] | 0.957 [0.933, 0.979] | 1.89 [1.72, 2.08]× | 1.80 [1.65, 1.98]× | 0.909 [0.858, 0.960] |
| never seen | 721 | 1.008 [0.922, 1.093] | 1.029 [0.930, 1.127] | 0.993 [0.936, 1.047] | 1.15 [1.02, 1.29]× | 1.17 [1.04, 1.30]× | 1.051 [0.939, 1.162] |

**Claims 2 and 3, the motor, after a tenth.** How often it does what is best, in %, and the points it loses when something is taken from it (48 held-out worlds)

|  | old memory (9,591 moments) | recent will do (11,838 moments) |
|---|---:|---:|
| as it is | 41.4 [38.9, 43.7] | 51.8 [49.9, 53.9] |
| another world's | +1.0 [-0.2, +2.1] | +0.9 [-0.0, +1.9] |
| none | +5.2 [+2.9, +7.5] | +3.4 [+1.5, +5.5] |
| last 64 steps | +2.4 [+0.8, +3.9] | +0.8 [-0.2, +1.8] |
| handed over | -3.0 [-4.7, -1.3] | -1.1 [-2.5, +0.4] |
| without look | +0.1 [-0.2, +0.3] | +0.1 [-0.2, +0.4] |
| without sharp | +0.1 [-0.0, +0.3] | +0.1 [-0.1, +0.2] |
| without light | -0.1 [-0.4, +0.2] | +0.2 [+0.0, +0.5] |
| without moved | +0.1 [-0.2, +0.4] | +0.0 [-0.3, +0.3] |
| without command | +0.4 [+0.1, +0.8] | -0.1 [-0.4, +0.3] |
| without told | +0.0 [-0.1, +0.1] | +0.2 [+0.0, +0.3] |
| without belief | +0.2 [-0.2, +0.5] | +0.1 [-0.2, +0.4] |
| without where | +1.0 [+0.1, +1.8] | +1.0 [+0.4, +1.5] |
| without stood | +0.9 [+0.1, +1.8] | +2.0 [+1.2, +2.8] |

**Claims 2 and 3, the motor, after a fifth.** How often it does what is best, in %, and the points it loses when something is taken from it (48 held-out worlds)

|  | old memory (9,591 moments) | recent will do (11,838 moments) |
|---|---:|---:|
| as it is | 44.3 [41.3, 47.2] | 51.7 [49.1, 54.2] |
| another world's | +1.9 [-0.2, +4.1] | +0.9 [-0.9, +2.6] |
| none | +7.6 [+4.9, +10.1] | +2.0 [+0.0, +4.0] |
| last 64 steps | +4.8 [+2.6, +6.9] | +0.2 [-1.5, +1.9] |
| handed over | -0.8 [-3.1, +1.5] | -2.9 [-4.6, -1.1] |
| without look | +0.3 [-0.1, +0.7] | -0.1 [-0.5, +0.4] |
| without sharp | +0.2 [+0.0, +0.4] | -0.0 [-0.2, +0.1] |
| without light | -0.1 [-0.3, +0.1] | -0.1 [-0.2, +0.1] |
| without moved | +0.5 [+0.2, +0.8] | -0.1 [-0.4, +0.3] |
| without command | -0.1 [-0.4, +0.2] | -0.2 [-0.6, +0.2] |
| without told | +0.6 [-0.8, +2.0] | +0.4 [-0.9, +1.6] |
| without belief | +1.2 [-0.0, +2.5] | -0.4 [-1.2, +0.4] |
| without came | +0.0 [-0.1, +0.2] | -0.0 [-0.2, +0.2] |
| without surprised | +0.1 [-0.3, +0.5] | +0.1 [-0.3, +0.4] |
| without broken | -0.0 [-0.2, +0.2] | -0.1 [-0.2, +0.1] |
| without where | +1.6 [+0.7, +2.5] | +0.6 [-0.1, +1.4] |
| without stood | +0.8 [-0.2, +1.8] | +2.1 [+1.4, +2.9] |

**The thing asked for in view, or unseen for 65 steps or more, after a tenth** (seen after the readings). How often the motor does what is best, in %, and the points it loses

|  | in view (495 moments, 36 mazes) | unseen, never paid (10,088 moments, 42 mazes) | unseen, has paid before (1,597 moments, 10 mazes) | unseen, the same mazes, never paid (1,477 moments, 7 mazes) | unseen, the same mazes, has paid (857 moments, 7 mazes) |
|---|---:|---:|---:|---:|---:|
| as it is | 67.7 [63.1, 72.5] | 49.0 [47.0, 51.3] | 48.1 [39.9, 54.4] | 46.6 [40.2, 53.2] | 51.2 [43.9, 60.1] |
| another world's | +9.3 [+4.5, +13.4] | +1.5 [+0.4, +2.6] | +1.8 [-2.2, +4.8] | +0.8 [-2.7, +5.2] | +0.4 [-5.6, +4.6] |
| none | -5.3 [-9.7, -0.6] | +7.6 [+5.9, +9.4] | +10.1 [+3.4, +14.5] | +2.6 [-1.5, +7.6] | +12.4 [+9.2, +17.1] |
| last 64 steps | -0.6 [-3.4, +2.5] | +4.1 [+2.8, +5.6] | +4.1 [+0.6, +7.4] | +3.1 [-0.4, +6.8] | +6.9 [+2.8, +10.8] |
| handed over | -8.5 [-12.5, -4.4] | -1.2 [-3.0, +0.7] | -6.5 [-13.0, -1.7] | -2.6 [-5.4, +0.4] | -8.4 [-13.2, -5.0] |
| without look | +1.4 [+0.5, +2.5] | +0.1 [-0.2, +0.4] | -0.3 [-1.0, +0.2] | +0.2 [-0.5, +0.9] | -0.4 [-1.0, +0.3] |
| without sharp | +0.8 [+0.2, +1.5] | +0.1 [-0.1, +0.3] | +0.2 [-0.2, +0.5] | -0.2 [-0.4, +0.0] | +0.2 [-0.3, +0.7] |
| without light | +0.4 [-0.4, +1.2] | +0.0 [-0.3, +0.2] | -0.3 [-0.6, -0.1] | +0.1 [-0.7, +1.0] | -0.4 [-0.8, -0.1] |
| without moved | +0.2 [-1.1, +1.8] | +0.3 [+0.0, +0.5] | +0.1 [-0.7, +0.7] | -0.1 [-0.5, +0.3] | +0.4 [-0.6, +1.0] |
| without command | -0.4 [-2.1, +1.2] | +0.4 [-0.0, +0.9] | +0.2 [-0.6, +1.2] | -0.2 [-2.0, +1.6] | +0.6 [-0.9, +2.3] |
| without told | -0.6 [-1.7, +0.0] | +0.1 [-0.1, +0.3] | -0.1 [-0.5, +0.4] | +0.0 [-0.5, +0.3] | -0.4 [-0.7, +0.2] |
| without belief | +1.6 [+0.3, +3.1] | +0.4 [+0.0, +0.7] | -0.1 [-1.1, +0.7] | +0.0 [-0.8, +1.0] | -0.6 [-1.7, +0.9] |
| without where | +1.8 [-0.2, +3.9] | +1.4 [+0.6, +2.2] | +3.2 [+0.7, +4.9] | +1.7 [-1.1, +3.5] | +2.1 [-0.7, +4.8] |
| without stood | +4.0 [+1.3, +7.1] | +1.8 [+0.9, +2.7] | +1.8 [+0.6, +3.7] | +1.6 [+0.3, +2.7] | +1.8 [-0.1, +5.2] |

**The thing asked for in view, or unseen for 65 steps or more, after a fifth** (seen after the readings). How often the motor does what is best, in %, and the points it loses

|  | in view (495 moments, 36 mazes) | unseen, never paid (10,088 moments, 42 mazes) | unseen, has paid before (1,597 moments, 10 mazes) | unseen, the same mazes, never paid (1,477 moments, 7 mazes) | unseen, the same mazes, has paid (857 moments, 7 mazes) |
|---|---:|---:|---:|---:|---:|
| as it is | 82.8 [77.9, 87.5] | 50.5 [47.9, 53.4] | 57.0 [48.5, 64.5] | 49.8 [42.3, 58.9] | 63.1 [54.0, 71.4] |
| another world's | +14.1 [+9.3, +18.7] | +0.7 [-1.0, +2.4] | +14.1 [+8.9, +20.6] | +2.7 [-1.7, +8.6] | +16.6 [+9.4, +22.5] |
| none | -4.0 [-7.9, -0.2] | +8.1 [+5.9, +10.5] | +17.7 [+11.6, +23.2] | +3.7 [-3.3, +10.3] | +21.8 [+15.3, +27.6] |
| last 64 steps | -2.6 [-6.8, +1.3] | +5.6 [+3.7, +7.6] | +12.6 [+6.6, +19.0] | +3.2 [-1.2, +6.9] | +17.9 [+8.7, +24.8] |
| handed over | -3.2 [-7.0, +0.6] | -0.7 [-3.5, +2.5] | +1.3 [-4.3, +4.7] | -1.6 [-8.3, +4.7] | +0.9 [-9.3, +6.5] |
| without look | -0.2 [-1.2, +0.9] | +0.5 [+0.0, +0.9] | -0.4 [-0.7, +0.1] | +1.2 [+0.4, +2.4] | -0.1 [-0.6, +0.5] |
| without sharp | +0.2 [+0.0, +0.6] | +0.1 [-0.1, +0.3] | +0.2 [-0.1, +0.6] | +0.4 [-0.2, +1.2] | +0.4 [+0.0, +0.7] |
| without light | -0.2 [-0.9, +0.5] | -0.1 [-0.2, +0.1] | -0.6 [-1.2, +0.0] | -0.1 [-0.3, +0.0] | -0.9 [-1.7, +0.1] |
| without moved | +0.0 [-0.7, +0.8] | +0.5 [+0.2, +0.8] | +0.6 [-0.5, +1.3] | +0.1 [-0.7, +1.0] | +0.6 [-1.0, +1.7] |
| without command | +0.2 [-0.9, +1.5] | -0.2 [-0.5, +0.1] | -0.8 [-1.2, +0.1] | +0.5 [-0.2, +1.3] | -0.8 [-1.5, +0.3] |
| without told | +9.1 [+5.6, +12.8] | +0.3 [-1.2, +1.9] | +1.2 [-2.0, +6.2] | +1.5 [-1.1, +3.1] | +0.4 [-4.0, +8.8] |
| without belief | -3.4 [-6.1, -1.2] | +0.5 [-0.8, +1.8] | +6.7 [+3.4, +11.1] | -1.3 [-5.0, +1.7] | +8.1 [+3.1, +13.3] |
| without came | +0.0 [-0.6, +0.6] | +0.0 [-0.1, +0.2] | -0.1 [-0.5, +0.4] | +0.1 [-0.2, +0.7] | +0.0 [-0.5, +0.5] |
| without surprised | +1.0 [+0.0, +2.5] | +0.0 [-0.4, +0.4] | -0.3 [-0.7, +0.3] | +0.9 [-0.1, +2.3] | +0.0 [-0.8, +0.6] |
| without broken | -0.2 [-0.8, +0.5] | +0.1 [-0.1, +0.3] | -0.4 [-1.0, +0.3] | +0.0 [-0.4, +0.4] | +0.1 [-0.3, +0.6] |
| without where | -0.4 [-2.5, +1.7] | +1.8 [+1.0, +2.6] | +3.1 [+1.7, +5.0] | +2.6 [+0.6, +5.3] | +3.3 [+1.7, +5.6] |
| without stood | +4.0 [+1.0, +7.5] | +1.2 [+0.3, +2.2] | +1.8 [-0.6, +6.3] | +2.0 [+0.1, +4.1] | +2.3 [-1.3, +8.4] |

**The motor's habit, after a tenth** (seen after the readings). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (2,509) | old memory: right, best is another (7,082) | recent will do: it repeats | recent will do: right, best is to repeat (3,370) | recent will do: right, best is another (8,468) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 26.2 |  |  | 28.5 |  |  |
| as it is | 31.7 [30.3, 32.9] | 51.6 [48.3, 54.9] | 37.7 [35.1, 40.2] | 35.1 [33.4, 36.7] | 66.8 [63.9, 69.6] | 45.9 [43.9, 48.0] |
| another world's | 31.3 [29.9, 32.7] | 50.4 [47.2, 53.5] | 36.8 [34.2, 39.6] | 34.3 [32.7, 35.8] | 64.9 [62.2, 67.4] | 45.4 [43.3, 47.5] |
| none | 32.7 [31.2, 34.2] | 47.7 [44.5, 50.8] | 32.0 [29.9, 34.3] | 35.1 [33.4, 36.6] | 63.8 [60.2, 67.2] | 42.3 [39.7, 45.1] |
| last 64 steps | 31.0 [29.5, 32.5] | 47.8 [44.5, 51.3] | 35.9 [33.7, 38.0] | 34.3 [32.7, 36.0] | 64.8 [61.9, 67.6] | 45.6 [43.9, 47.4] |

**The motor's habit, after a fifth** (seen after the readings). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (2,509) | old memory: right, best is another (7,082) | recent will do: it repeats | recent will do: right, best is to repeat (3,370) | recent will do: right, best is another (8,468) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 26.2 |  |  | 28.5 |  |  |
| as it is | 34.6 [33.0, 36.2] | 60.3 [56.3, 64.1] | 38.6 [35.8, 41.5] | 37.1 [35.5, 38.8] | 69.3 [65.9, 72.6] | 44.6 [42.3, 47.1] |
| another world's | 33.5 [31.8, 35.3] | 55.6 [51.8, 59.0] | 37.7 [34.9, 40.4] | 35.4 [33.5, 37.3] | 65.8 [62.2, 69.2] | 44.7 [42.1, 47.3] |
| none | 34.9 [33.1, 36.7] | 52.6 [49.5, 55.6] | 31.1 [29.0, 33.2] | 37.2 [35.2, 39.1] | 67.2 [63.5, 70.6] | 42.8 [40.0, 45.8] |
| last 64 steps | 33.6 [32.0, 35.3] | 53.2 [49.7, 56.8] | 34.6 [32.3, 37.0] | 35.4 [33.9, 37.0] | 66.9 [63.3, 70.3] | 45.4 [43.0, 47.8] |

**What each asker's questions lean on,** in % of a question: at the start, after a tenth, after a fifth

| Asker | look | sharp | light | moved | command | told | belief | came | surprised | broken | where | stood | sharpness | recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the denoiser: start | 12 | 10 | 11 | 6 | 4 | 8 | 7 | 11 | 16 | 15 |  |  |  |  |
| the denoiser: after a tenth | 31 | 18 | 15 | 11 | 9 | 11 | 5 |  |  |  |  |  | 14.5 | 0.33 |
| the denoiser: after a fifth | 24 | 11 | 9 | 7 | 7 | 6 | 3 | 12 | 15 | 6 |  |  | 15.8 | 0.19 |
| Mamba: start |  |  | 7 | 16 | 10 | 9 | 12 | 5 | 19 | 23 |  |  |  |  |
| Mamba: after a tenth |  |  | 11 | 19 | 16 | 37 | 18 |  |  |  |  |  | 21.2 | 0.10 |
| Mamba: after a fifth |  |  | 5 | 12 | 6 | 41 | 10 | 2 | 10 | 14 |  |  | 31.0 | 0.06 |
| the motor: start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | 8 | 9 | 10 |  |  |
| the motor: after a tenth | 8 | 6 | 6 | 5 | 7 | 7 | 7 |  |  |  | 28 | 25 | 20.8 | 0.58 |
| the motor: after a fifth | 6 | 6 | 4 | 5 | 5 | 9 | 6 | 6 | 4 | 4 | 22 | 23 | 19.2 | 0.17 |

**Each asker, field by field, after a fifth.** What its questions lean on, in %; and what it costs when that field counts for nothing in them: the denoiser, % more error on remembered places; Mamba, thousandths of a nat per step of its forecast of the next reward, late in a world; the motor, points in how often it does what is best

| Field | denoiser leans | without it | Mamba leans | without it | motor leans | without it |
|---|---:|---:|---:|---:|---:|---:|
| look | 24 | +11.1 [+7.0, +16.0] |  |  | 6 | +0.1 [-0.3, +0.4] |
| sharp | 11 | +0.4 [-0.4, +1.2] |  |  | 6 | +0.1 [-0.0, +0.2] |
| light | 9 | +0.3 [-0.4, +1.0] | 5 | -0.0 [-0.0, +0.0] | 4 | -0.1 [-0.2, +0.1] |
| moved | 7 | +0.9 [+0.3, +1.5] | 12 | -0.0 [-0.0, +0.0] | 5 | +0.2 [-0.1, +0.4] |
| command | 7 | +0.5 [-0.2, +1.3] | 6 | -0.0 [-0.0, +0.0] | 5 | -0.2 [-0.4, +0.1] |
| told | 6 | +0.0 [-0.2, +0.3] | 41 | -0.0 [-0.0, +0.0] | 9 | +0.5 [-0.4, +1.4] |
| belief | 3 | -0.1 [-0.2, +0.1] | 10 | +0.0 [-0.0, +0.1] | 6 | +0.3 [-0.5, +1.2] |
| came | 12 | +0.9 [-0.1, +2.0] | 2 | +0.0 [-0.0, +0.0] | 6 | +0.0 [-0.1, +0.1] |
| surprised | 15 | +0.6 [-0.4, +1.6] | 10 | +0.0 [-0.0, +0.0] | 4 | +0.1 [-0.2, +0.3] |
| broken | 6 | +0.1 [-0.1, +0.2] | 14 | -0.0 [-0.0, +0.0] | 4 | -0.0 [-0.2, +0.1] |
| where |  |  |  |  | 22 | +1.1 [+0.5, +1.6] |
| stood |  |  |  |  | 23 | +1.5 [+0.8, +2.2] |

**Focus, depth and the key.** The same costs. Best only: each question takes the memory it likes best; sharper, softer: its choice four times; first key: the shared views as they were before any training; seen, felt only: its questions may use only what is seen (looks and light), or only the rest; without a round: its answers withheld; chain cut: every question formed before any answer is heard

|  | denoiser: out of view | denoiser: other angle | Mamba | motor: old memory | motor: recent will do |
|---|---:|---:|---:|---:|---:|
| no recency | +0.1 [-0.2, +0.5] | +0.3 [-0.1, +0.7] | -0.0 [-0.0, +0.0] | -0.1 [-0.6, +0.4] | +0.7 [+0.3, +1.1] |
| best only | +10.7 [+6.6, +15.0] | +10.0 [+5.2, +17.1] | -0.0 [-0.1, +0.0] | +0.2 [-0.5, +0.9] | +1.8 [+1.3, +2.5] |
| sharper | +6.3 [+2.8, +9.9] | +5.6 [+1.0, +11.4] | -0.0 [-0.1, +0.0] | +0.0 [-0.5, +0.6] | +0.8 [+0.2, +1.4] |
| softer | +46.6 [+34.8, +60.5] | +29.2 [+17.7, +45.5] | +0.1 [-0.0, +0.2] | +1.9 [+0.8, +3.0] | -0.8 [-1.7, +0.0] |
| first key | +0.0 [-0.3, +0.4] | -0.1 [-0.6, +0.4] | +0.0 [-0.0, +0.0] | -0.0 [-0.9, +0.8] | +0.1 [-0.7, +0.8] |
| seen only | +12.4 [+7.5, +17.4] | +8.9 [+3.9, +15.1] |  |  |  |
| felt only | +36.0 [+23.8, +50.8] | +22.4 [+11.9, +36.4] |  |  |  |
| without round 1 | +7.2 [+4.1, +10.7] | +3.9 [+0.4, +8.4] |  | +1.1 [+0.3, +1.9] | -0.5 [-1.1, +0.0] |
| without round 2 | +71.6 [+53.2, +93.3] | +31.7 [+20.1, +44.8] |  | +1.3 [+0.5, +2.0] | +0.2 [-0.4, +0.9] |
| without round 3 | +94.7 [+75.5, +119.4] | +50.2 [+34.4, +71.6] |  | +3.4 [+1.7, +5.0] | +0.1 [-0.9, +1.2] |
| without round 4 | +63.7 [+46.8, +82.6] | +20.8 [+11.5, +35.0] |  | +0.8 [+0.1, +1.4] | -0.5 [-1.2, +0.2] |
| chain cut | +11.7 [+6.6, +17.5] | +8.0 [+3.2, +14.4] |  | -0.1 [-0.6, +0.5] | -0.5 [-0.9, -0.1] |

**How a question spreads.** How many memories it blends (the exponential of its entropy), the weight of the best one, of "nothing"; and how many different ones are the best of some question

| Asker | memories within reach | blended by a question | the best one's weight | nothing | different ones brought back, of how many questions |
|---|---:|---:|---:|---:|---:|
| the denoiser, a spot | 198 sightings | 8 | 40% | 32% | 7.3 of 16 |
| Mamba, question 1 | 744 moments | 36 | 29% | 0% | 3.9 of 4 |
| Mamba, question 2 | 744 moments | 115 | 9% | 25% |  |
| Mamba, question 3 | 744 moments | 38 | 16% | 1% |  |
| Mamba, question 4 | 744 moments | 7 | 48% | 4% |  |
| the motor, round 1 | 5901 drawn | 127, from 17 moments | 13% | 8% | 84 of 128 |
| the motor, round 2 | 5901 drawn | 213, from 25 moments | 9% | 20% |  |
| the motor, round 3 | 5901 drawn | 147, from 20 moments | 11% | 2% |  |
| the motor, round 4 | 5901 drawn | 58, from 11 moments | 26% | 11% |  |

**What training made of the shared key.** For each field, how the likenesses between 1,000 stored codes under today's key go with those under the untrained one (1: the same): light 1.00, moved 1.00, command 1.00, told 1.00, belief 0.91, came 1.00, surprised 1.00, broken 1.00, look 1.00, sharp 1.00

**Claim 4, updates 1 to 5000.** Of what an asker's own steps on the shared key gain it, how much another's steps undo, in % (less than nothing: they help)

| Whose gain | undone by the denoiser | undone by Mamba | undone by the motor | how hard it pulls (root of its own gain) |
|---|---:|---:|---:|---:|
| the denoiser |  | -0.2 [-0.5, -0.0] | -5.8 [-25.5, 8.5] | 0.37 |
| Mamba | -0.1 [-0.2, -0.0] |  | 177.7 [-326.0, 764.3] | 0.52 |
| the motor | -0.0 [-0.0, 0.0] | 0.2 [-2.4, 2.1] |  | 16 |

**Claim 5, after a tenth.** Mamba's loss, in thousandths of a nat per step (96 held-out worlds); above zero: worse than today's agent, or a cost

|  | new | today's | new − today's | asking another world's past | asking nothing |
|---|---:|---:|---:|---:|---:|
| next reward, early | 7.5 | 7.8 | -0.3 [-1.4, +0.8] | -0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| next reward, late | 6.0 | 6.2 | -0.2 [-1.2, +0.8] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] |
| life's end, early | 0.0 | 0.0 | +0.0 [-0.0, +0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| life's end, late | 0.0 | 0.0 | +0.0 [-0.0, +0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| next reward, step 0 to 64 | 8.8 | 7.0 | +1.8 [-1.9, +5.6] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| next reward, step 64 to 256 | 8.3 | 9.1 | -0.8 [-2.8, +1.0] | -0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| next reward, step 256 to 512 | 6.5 | 6.8 | -0.3 [-1.6, +1.0] | -0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| next reward, step 512 to 1024 | 6.1 | 6.3 | -0.3 [-1.4, +0.7] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] |

**Claim 5, after a fifth.** Mamba's loss, in thousandths of a nat per step (96 held-out worlds); above zero: worse than today's agent, or a cost

|  | new | today's | new − today's | asking another world's past | asking nothing |
|---|---:|---:|---:|---:|---:|
| next reward, early | 5.5 | 4.7 | +0.9 [-0.2, +2.1] | +0.0 [-0.1, +0.1] | +0.0 [-0.0, +0.1] |
| next reward, late | 3.9 | 3.8 | +0.2 [-0.4, +0.7] | +0.1 [-0.0, +0.3] | +0.0 [-0.0, +0.1] |
| life's end, early | 0.0 | 0.0 | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| life's end, late | 0.0 | 0.0 | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] |
| next reward, step 0 to 64 | 7.3 | 4.2 | +3.1 [+0.7, +6.5] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| next reward, step 64 to 256 | 5.6 | 6.3 | -0.7 [-2.0, +0.5] | +0.2 [+0.0, +0.3] | +0.1 [-0.0, +0.2] |
| next reward, step 256 to 512 | 4.9 | 3.5 | +1.4 [-0.1, +3.6] | -0.1 [-0.3, +0.1] | +0.0 [-0.1, +0.1] |
| next reward, step 512 to 1024 | 4.0 | 3.8 | +0.2 [-0.4, +0.7] | +0.2 [-0.0, +0.3] | +0.0 [-0.0, +0.1] |

**Claim 2, the search for better weights,** after a fifth (as printed by `exam.py`)

```
the motor: misses, in %: chosen on half of the worlds (45.0 there), read on the others: 58.3 -> 59.8; turned {'look': 1.5, 'surprised': -3.0}
the motor: misses, in %: chosen on half of the worlds (56.4 there), read on the others: 46.2 -> 48.7; turned {'command': 1.5, 'surprised': 3.0}
the motor: misses, in %: with its own weights 52.2, with the best found 54.2; 257 s
the world: error, in % of what it is: chosen on half of the worlds (98.8 there), read on the others: 100.0 -> 100.8; turned {'sharp': -3.0, 'command': -1.5, 'belief': 1.5, 'broken': -3.0, 'fresh': -0.75}; {'out of view': 101.1, 'other angle': 100.6}
the world: error, in % of what it is: chosen on half of the worlds (99.0 there), read on the others: 100.0 -> 100.0; turned {'sharp': -1.5, 'moved': 1.5, 'told': -3.0, 'belief': -3.0, 'surprised': -1.5, 'broken': 1.5, 'fresh': 0.75}; {'out of view': 100.7, 'other angle': 99.3}
the world: error, in % of what it is: with its own weights 100.0, with the best found 100.4; 313 s
```
