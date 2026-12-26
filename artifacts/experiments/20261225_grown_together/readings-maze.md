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

**Claim 1, after three tenths of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 218,275 | 0.999 [0.990, 1.008] |  | 0.995 [0.987, 1.002] | 1.14 [1.12, 1.16]× | 1.14 [1.13, 1.16]× | 1.011 [0.995, 1.026] |
| out of view | 8,165 | 0.908 [0.884, 0.932] | 0.877 [0.845, 0.910] | 0.984 [0.970, 0.998] | 3.21 [3.01, 3.41]× | 2.96 [2.79, 3.14]× | 0.904 [0.869, 0.939] |
| other angle | 3,184 | 0.931 [0.891, 0.966] | 0.910 [0.859, 0.956] | 0.980 [0.954, 1.006] | 2.12 [1.88, 2.37]× | 2.01 [1.82, 2.22]× | 0.956 [0.909, 1.001] |
| never seen | 721 | 0.958 [0.858, 1.064] | 0.953 [0.840, 1.072] | 0.993 [0.938, 1.052] | 1.28 [1.12, 1.46]× | 1.24 [1.07, 1.41]× | 1.029 [0.892, 1.178] |

**Claim 1, after two fifths of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 218,275 | 1.067 [1.041, 1.089] |  | 1.079 [1.055, 1.102] | 1.17 [1.15, 1.19]× | 1.15 [1.13, 1.18]× | 1.062 [1.032, 1.088] |
| out of view | 8,165 | 1.005 [0.973, 1.039] | 0.983 [0.942, 1.027] | 1.049 [1.026, 1.074] | 3.46 [3.25, 3.69]× | 3.31 [3.08, 3.54]× | 1.006 [0.967, 1.049] |
| other angle | 3,184 | 1.001 [0.959, 1.054] | 0.982 [0.928, 1.047] | 1.067 [1.024, 1.117] | 2.30 [2.03, 2.60]× | 2.16 [1.92, 2.46]× | 1.009 [0.958, 1.074] |
| never seen | 721 | 1.016 [0.931, 1.107] | 1.010 [0.918, 1.111] | 1.024 [0.957, 1.090] | 1.24 [1.07, 1.42]× | 1.23 [1.06, 1.41]× | 1.057 [0.955, 1.168] |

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

**Claims 2 and 3, the motor, after three tenths.** How often it does what is best, in %, and the points it loses when something is taken from it (48 held-out worlds)

|  | old memory (9,591 moments) | recent will do (11,838 moments) |
|---|---:|---:|
| as it is | 44.0 [40.5, 47.5] | 57.8 [55.0, 60.7] |
| another world's | +2.7 [-0.1, +5.4] | +5.7 [+3.4, +8.2] |
| none | +8.4 [+5.2, +11.7] | +4.0 [+1.9, +6.1] |
| last 64 steps | +9.1 [+6.5, +11.8] | +2.2 [+0.3, +4.1] |
| handed over | -3.5 [-5.6, -1.3] | -2.3 [-4.1, -0.7] |
| without look | -0.4 [-0.8, -0.1] | +0.2 [-0.2, +0.5] |
| without sharp | -0.1 [-0.3, +0.1] | +0.1 [-0.1, +0.2] |
| without light | +0.1 [-0.4, +0.6] | +0.1 [-0.3, +0.5] |
| without moved | +0.4 [+0.1, +0.8] | +0.1 [-0.3, +0.4] |
| without command | +0.4 [+0.0, +0.9] | +0.2 [-0.1, +0.5] |
| without told | +0.3 [-2.2, +3.0] | +5.2 [+3.1, +7.5] |
| without belief | +1.8 [+0.5, +3.1] | -0.3 [-1.3, +0.6] |
| without came | +0.8 [+0.2, +1.4] | -0.0 [-0.5, +0.5] |
| without surprised | -0.2 [-0.7, +0.3] | +0.1 [-0.3, +0.4] |
| without broken | -0.1 [-0.3, +0.1] | +0.1 [+0.0, +0.2] |
| without where | +1.1 [-0.0, +2.3] | +1.7 [+0.4, +3.0] |
| without stood | +0.1 [-1.0, +1.2] | +2.9 [+1.9, +3.8] |

**Claims 2 and 3, the motor, after two fifths.** How often it does what is best, in %, and the points it loses when something is taken from it (48 held-out worlds)

|  | old memory (9,591 moments) | recent will do (11,838 moments) |
|---|---:|---:|
| as it is | 48.7 [45.1, 52.0] | 57.8 [54.9, 60.8] |
| another world's | +5.5 [+1.8, +8.9] | +6.4 [+3.6, +9.2] |
| none | +13.4 [+9.8, +16.9] | +4.1 [+1.0, +7.5] |
| last 64 steps | +11.8 [+8.4, +15.1] | +1.1 [-1.1, +3.4] |
| handed over | -1.1 [-3.5, +1.3] | -3.8 [-6.2, -1.5] |
| without look | +0.4 [-0.1, +0.9] | +0.7 [+0.3, +1.2] |
| without sharp | -0.0 [-0.2, +0.1] | -0.0 [-0.2, +0.1] |
| without light | +0.3 [-0.2, +0.8] | +0.0 [-0.4, +0.4] |
| without moved | +1.2 [+0.6, +1.8] | -0.5 [-1.1, +0.1] |
| without command | +0.3 [-0.2, +0.8] | -0.2 [-0.5, +0.2] |
| without told | +1.8 [-1.5, +5.5] | +6.2 [+3.8, +8.7] |
| without belief | +3.4 [+1.2, +5.7] | -1.7 [-3.4, -0.1] |
| without came | +0.4 [-0.1, +0.9] | -0.1 [-0.3, +0.2] |
| without surprised | -0.1 [-0.4, +0.2] | +0.6 [+0.1, +1.2] |
| without broken | +0.0 [-0.1, +0.2] | +0.0 [-0.1, +0.2] |
| without where | +0.6 [-0.7, +2.1] | +1.8 [+0.7, +2.8] |
| without stood | +0.1 [-1.1, +1.3] | +3.0 [+2.0, +4.1] |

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

**The thing asked for in view, or unseen for 65 steps or more, after three tenths** (seen after the readings). How often the motor does what is best, in %, and the points it loses

|  | in view (495 moments, 36 mazes) | unseen, never paid (10,088 moments, 42 mazes) | unseen, has paid before (1,597 moments, 10 mazes) | unseen, the same mazes, never paid (1,477 moments, 7 mazes) | unseen, the same mazes, has paid (857 moments, 7 mazes) |
|---|---:|---:|---:|---:|---:|
| as it is | 84.2 [80.3, 87.9] | 50.4 [47.7, 53.4] | 66.9 [56.1, 74.7] | 51.1 [45.5, 57.0] | 72.8 [64.1, 82.0] |
| another world's | +22.6 [+15.4, +30.1] | +2.0 [-0.8, +4.6] | +23.7 [+18.8, +30.0] | +7.2 [+4.6, +10.9] | +29.4 [+23.5, +35.5] |
| none | -4.0 [-7.3, -0.8] | +7.9 [+5.5, +10.2] | +25.2 [+14.7, +31.8] | +7.0 [+3.8, +9.8] | +28.0 [+20.6, +35.0] |
| last 64 steps | -3.2 [-6.6, +0.2] | +8.6 [+6.6, +10.6] | +26.2 [+17.0, +33.2] | +2.8 [-0.7, +5.5] | +30.3 [+21.5, +39.5] |
| handed over | -1.4 [-5.3, +2.7] | -4.6 [-7.1, -2.2] | +4.4 [-2.8, +11.1] | -3.7 [-9.0, +0.1] | +8.2 [-1.9, +17.5] |
| without look | +0.2 [-1.1, +1.3] | -0.2 [-0.7, +0.2] | -0.3 [-1.0, +0.3] | +0.1 [-0.6, +0.5] | -0.1 [-1.2, +0.7] |
| without sharp | -0.2 [-1.2, +0.9] | -0.0 [-0.2, +0.2] | +0.2 [-0.2, +0.6] | -0.2 [-0.4, +0.0] | +0.2 [-0.3, +0.6] |
| without light | +0.4 [-0.5, +1.5] | +0.1 [-0.4, +0.6] | +0.6 [-0.1, +1.0] | +0.0 [-0.8, +0.5] | +0.2 [-0.8, +0.8] |
| without moved | -0.4 [-1.8, +1.0] | +0.3 [+0.0, +0.6] | +0.8 [-0.6, +2.0] | -0.3 [-0.8, +0.3] | +0.0 [-1.5, +2.2] |
| without command | +0.6 [-0.6, +2.0] | +0.4 [+0.1, +0.7] | +0.9 [+0.1, +1.6] | +0.3 [-0.6, +1.3] | +0.7 [+0.0, +1.4] |
| without told | +21.4 [+15.0, +27.8] | +1.2 [-1.6, +4.2] | +9.9 [+2.6, +20.0] | +5.5 [-3.4, +12.4] | +7.7 [-2.9, +26.5] |
| without belief | -0.4 [-3.7, +2.6] | +0.8 [-0.6, +2.2] | +6.9 [+3.5, +11.5] | +1.3 [-1.7, +4.3] | +7.9 [+3.5, +12.6] |
| without came | +0.8 [-0.5, +2.3] | +0.4 [-0.0, +0.8] | +3.6 [+1.8, +5.8] | +0.5 [-0.1, +1.1] | +3.0 [+1.0, +6.2] |
| without surprised | +0.0 [-0.8, +0.8] | -0.3 [-0.8, +0.1] | +0.3 [-1.3, +1.2] | +0.3 [-0.3, +1.2] | +0.4 [-0.5, +1.5] |
| without broken | +0.2 [-0.4, +1.0] | +0.0 [-0.2, +0.2] | -0.1 [-0.6, +0.3] | +0.2 [-0.2, +0.5] | -0.1 [-0.9, +0.4] |
| without where | +0.8 [-1.8, +3.2] | +1.0 [-0.3, +2.3] | +3.9 [-0.9, +9.9] | +1.2 [+0.1, +2.2] | +9.1 [+3.9, +15.8] |
| without stood | +4.2 [+1.9, +6.8] | +0.0 [-1.2, +1.1] | +5.7 [+1.9, +8.8] | +2.0 [-0.4, +4.3] | +5.3 [+0.2, +11.0] |

**The thing asked for in view, or unseen for 65 steps or more, after two fifths** (seen after the readings). How often the motor does what is best, in %, and the points it loses

|  | in view (495 moments, 36 mazes) | unseen, never paid (10,088 moments, 42 mazes) | unseen, has paid before (1,597 moments, 10 mazes) | unseen, the same mazes, never paid (1,477 moments, 7 mazes) | unseen, the same mazes, has paid (857 moments, 7 mazes) |
|---|---:|---:|---:|---:|---:|
| as it is | 81.8 [76.8, 86.9] | 55.1 [52.1, 58.0] | 69.4 [58.8, 76.5] | 51.7 [46.7, 57.6] | 73.7 [67.5, 82.7] |
| another world's | +22.0 [+13.9, +30.1] | +4.9 [+0.7, +8.9] | +24.7 [+17.9, +32.4] | +1.3 [-6.4, +11.3] | +27.7 [+15.1, +39.6] |
| none | -9.7 [-14.1, -5.4] | +12.7 [+9.5, +15.7] | +31.3 [+22.3, +37.4] | +6.8 [+2.4, +11.3] | +34.7 [+30.0, +41.4] |
| last 64 steps | -5.9 [-10.1, -1.9] | +10.9 [+7.8, +13.8] | +26.2 [+20.5, +31.7] | +4.4 [-1.5, +8.5] | +30.3 [+25.0, +37.1] |
| handed over | -5.5 [-10.8, +0.0] | -3.0 [-6.1, +0.0] | +8.8 [+4.3, +13.0] | -3.6 [-8.8, +2.0] | +10.9 [+5.3, +17.7] |
| without look | +1.4 [+0.0, +3.0] | +0.7 [+0.3, +1.2] | +0.2 [-0.5, +1.4] | +0.9 [-0.4, +2.6] | +0.7 [-0.2, +1.9] |
| without sharp | +0.8 [+0.2, +1.5] | -0.0 [-0.2, +0.1] | -0.1 [-0.3, +0.1] | +0.0 [-0.4, +0.4] | +0.0 [-0.3, +0.2] |
| without light | +0.8 [-0.4, +2.2] | +0.3 [-0.3, +0.9] | -0.4 [-1.2, +0.1] | +2.4 [+0.7, +3.9] | -0.7 [-1.9, +0.0] |
| without moved | -2.2 [-3.9, -0.8] | +1.0 [+0.4, +1.7] | -0.1 [-1.6, +1.0] | +0.5 [-0.1, +1.3] | -0.6 [-1.5, +0.8] |
| without command | +0.6 [-0.2, +1.9] | +0.1 [-0.2, +0.5] | -0.1 [-1.7, +0.8] | +0.5 [-0.4, +1.7] | +0.0 [-1.4, +1.1] |
| without told | +17.2 [+10.8, +24.5] | +3.5 [-0.4, +8.1] | +9.3 [+2.5, +20.4] | +5.9 [-1.4, +11.2] | +8.6 [-1.5, +28.9] |
| without belief | -3.0 [-6.1, -0.2] | +1.9 [-0.7, +4.5] | +8.6 [+4.8, +14.4] | -0.9 [-3.4, +1.7] | +8.9 [+3.1, +16.7] |
| without came | +0.0 [-0.8, +0.8] | +0.0 [-0.3, +0.4] | +1.3 [+0.0, +2.2] | +0.1 [-0.6, +0.7] | +1.1 [-0.2, +2.5] |
| without surprised | +1.4 [+0.4, +2.9] | +0.0 [-0.3, +0.4] | -0.1 [-0.7, +0.3] | +0.3 [-0.5, +1.2] | -0.1 [-1.0, +0.4] |
| without broken | -0.2 [-0.7, +0.0] | +0.1 [-0.1, +0.2] | +0.1 [-0.3, +0.5] | +0.1 [-0.4, +0.5] | +0.2 [-0.3, +0.9] |
| without where | -2.6 [-5.3, +0.0] | +0.8 [-0.8, +2.2] | +2.2 [-1.1, +5.9] | -1.6 [-4.8, +1.3] | +4.7 [-0.3, +9.6] |
| without stood | +4.8 [+2.0, +8.3] | +0.5 [-0.7, +1.7] | +6.6 [+1.6, +11.5] | +0.8 [-2.2, +3.4] | +4.6 [+2.5, +8.0] |

**The thing in view, by how long it has been, after two fifths** (seen after the readings). How often it does what is best, in %, as it is and with nothing to recall

|  | moments | as it is | with nothing to recall |
|---|---:|---:|---:|
| for 1 or 2 steps | 151 | 71.5 [63.6, 79.7] | 88.7 [83.6, 93.6] |
| for 3 to 6 steps | 209 | 82.3 [75.8, 88.6] | 92.8 [87.7, 96.9] |
| for 7 steps or more | 135 | 92.6 [87.1, 97.3] | 92.6 [86.8, 96.9] |

**The motor, from one checkpoint to the next.** How often it does what is best, in %; and what another maze's memories cost it, in points

|  | a tenth | a fifth | three tenths | two fifths |
|---|---:|---:|---:|---:|
| an old memory is needed (the mark): right | 41.4 [38.9, 43.7] | 44.3 [41.3, 47.2] | 44.0 [40.5, 47.5] | 48.7 [45.1, 52.0] |
| an old memory is needed (the mark): another maze's memories cost | +1.0 [-0.2, +2.1] | +1.9 [-0.2, +4.1] | +2.7 [-0.1, +5.4] | +5.5 [+1.8, +8.9] |
| the thing asked for is in view: right | 67.7 [63.1, 72.5] | 82.8 [77.9, 87.5] | 84.2 [80.3, 87.9] | 81.8 [76.8, 86.9] |
| the thing asked for is in view: another maze's memories cost | +9.3 [+4.5, +13.4] | +14.1 [+9.3, +18.7] | +22.6 [+15.4, +30.1] | +22.0 [+13.9, +30.1] |
| unseen, never paid: right | 49.0 [47.0, 51.3] | 50.5 [47.9, 53.4] | 50.4 [47.7, 53.4] | 55.1 [52.1, 58.0] |
| unseen, never paid: another maze's memories cost | +1.5 [+0.4, +2.6] | +0.7 [-1.0, +2.4] | +2.0 [-0.8, +4.6] | +4.9 [+0.7, +8.9] |
| unseen, has paid before: right | 48.1 [39.9, 54.4] | 57.0 [48.5, 64.5] | 66.9 [56.1, 74.7] | 69.4 [58.8, 76.5] |
| unseen, has paid before: another maze's memories cost | +1.8 [-2.2, +4.8] | +14.1 [+8.9, +20.6] | +23.7 [+18.8, +30.0] | +24.7 [+17.9, +32.4] |

**What it gained, from a fifth to two fifths,** in points, on the same moments: as it is, and with what it recalls taken away. If it gains nothing without its own memories, it gained by recalling

|  | as it is | with another maze's memories | with nothing to recall | what another maze's memories cost | that cost grew in |
|---|---:|---:|---:|---:|---:|
| all its lessons (21,429) | +5.4 [+3.4, +7.4] | +0.8 [-1.3, +2.8] | +1.6 [+0.5, +2.6] | +4.6 [+2.3, +6.8] | 37 of 48 mazes |
| an old memory is needed (the mark) (9,591) | +4.4 [+1.7, +7.1] | +0.8 [-1.6, +3.2] | -1.4 [-2.9, -0.1] | +3.6 [+0.5, +6.4] | 30 of 48 mazes |
| in view (495) | -1.0 [-6.1, +4.4] | -8.9 [-18.3, +0.2] | +4.6 [+0.7, +8.1] | +7.9 [-1.2, +17.7] | 18 of 36 mazes |
| unseen, never paid (10,088) | +4.6 [+1.7, +7.5] | +0.4 [-2.3, +3.1] | +0.0 [-1.2, +1.3] | +4.2 [+0.9, +7.3] | 28 of 42 mazes |
| unseen, has paid before (1,597) | +12.4 [+5.9, +17.9] | +1.8 [-5.2, +8.6] | -1.3 [-4.2, +1.6] | +10.6 [+3.2, +16.8] | 7 of 10 mazes |

**The same walk under two instructions that call for different commands** (pairs.py; whole mazes drawn again)

|  | a fifth | three tenths | two fifths |
|---|---:|---:|---:|
| both hidden (2,617 pairs, 34 mazes): both commands right, in % | 5.0 [3.1, 6.9] | 11.0 [6.0, 16.5] | 15.3 [10.1, 20.6] |
| both hidden (2,617 pairs, 34 mazes): the command changes, in % | 19.7 [15.7, 23.8] | 27.9 [21.8, 34.3] | 34.5 [29.0, 40.2] |
| both hidden (2,617 pairs, 34 mazes): goes to what is asked rather than to the other, in points | +0.6 [-2.3, +3.5] | +6.8 [-1.1, +14.6] | +11.9 [+4.1, +19.4] |
| both hidden (2,617 pairs, 34 mazes): its odds move by, in nats | +0.014 [-0.025, +0.052] | +0.178 [+0.016, +0.345] | +0.238 [+0.050, +0.440] |
| both hidden, neither has paid (1,834 pairs, 27 mazes): both commands right, in % | 4.1 [2.0, 6.6] | 4.5 [2.4, 6.9] | 9.4 [6.2, 12.8] |
| both hidden, neither has paid (1,834 pairs, 27 mazes): the command changes, in % | 18.8 [13.8, 24.0] | 19.4 [16.1, 22.8] | 28.9 [24.4, 34.1] |
| both hidden, neither has paid (1,834 pairs, 27 mazes): goes to what is asked rather than to the other, in points | -0.9 [-3.9, +1.8] | -1.7 [-6.5, +2.7] | +4.2 [-2.2, +10.3] |
| both hidden, neither has paid (1,834 pairs, 27 mazes): its odds move by, in nats | -0.001 [-0.042, +0.037] | +0.015 [-0.049, +0.080] | +0.071 [-0.041, +0.183] |
| both hidden, one has paid (639 pairs, 11 mazes): both commands right, in % | 6.3 [3.1, 9.0] | 21.6 [10.9, 31.7] | 22.1 [11.0, 31.3] |
| both hidden, one has paid (639 pairs, 11 mazes): the command changes, in % | 20.8 [15.9, 25.4] | 43.3 [32.5, 53.3] | 41.0 [30.8, 50.6] |
| both hidden, one has paid (639 pairs, 11 mazes): goes to what is asked rather than to the other, in points | +2.8 [-3.8, +9.4] | +20.4 [+2.3, +35.3] | +21.4 [+4.4, +34.8] |
| both hidden, one has paid (639 pairs, 11 mazes): its odds move by, in nats | +0.027 [-0.049, +0.102] | +0.423 [+0.007, +0.774] | +0.371 [-0.114, +0.724] |
| both hidden, both have paid (144 pairs, 3 mazes): both commands right, in % | 10.4 [0.0, 18.9] | 47.9 [23.5, 59.5] | 61.1 [56.6, 64.9] |
| both hidden, both have paid (144 pairs, 3 mazes): the command changes, in % | 26.4 [5.7, 40.5] | 68.1 [45.3, 89.2] | 76.4 [62.3, 87.8] |
| both hidden, both have paid (144 pairs, 3 mazes): goes to what is asked rather than to the other, in points | +10.1 [-14.7, +23.6] | +53.8 [+23.5, +70.9] | +67.0 [+57.5, +75.7] |
| both hidden, both have paid (144 pairs, 3 mazes): its odds move by, in nats | +0.136 [-0.223, +0.279] | +1.161 [+0.508, +1.722] | +1.781 [+1.182, +2.298] |
| one in view, the other hidden (402 pairs, 30 mazes): both commands right, in % | 17.2 [10.4, 24.0] | 22.6 [16.4, 29.1] | 30.8 [22.7, 38.8] |
| one in view, the other hidden (402 pairs, 30 mazes): the command changes, in % | 33.6 [24.9, 42.2] | 44.0 [38.0, 51.1] | 54.0 [44.1, 63.4] |
| one in view, the other hidden (402 pairs, 30 mazes): goes to what is asked rather than to the other, in points | +19.3 [+11.0, +27.7] | +27.9 [+20.3, +35.5] | +39.8 [+31.1, +48.4] |
| one in view, the other hidden (402 pairs, 30 mazes): its odds move by, in nats | +0.655 [+0.479, +0.837] | +1.015 [+0.778, +1.282] | +1.540 [+1.244, +1.871] |

**What changed from one checkpoint to the next,** on the same pairs, in points

|  | a fifth to three tenths | three tenths to two fifths |
|---|---:|---:|
| both hidden: both commands right | +6.0 [+1.5, +10.6] | +4.3 [+1.7, +7.0] |
| both hidden: goes to what is asked rather than to the other | +6.1 [-0.3, +12.0] | +5.1 [+0.9, +9.6] |
| both hidden, neither has paid: both commands right | +0.3 [-2.0, +2.3] | +4.9 [+2.0, +8.2] |
| both hidden, neither has paid: goes to what is asked rather than to the other | -0.8 [-5.5, +3.4] | +5.9 [+0.8, +11.5] |
| both hidden, one has paid: both commands right | +15.3 [+6.8, +23.5] | +0.5 [-9.3, +8.3] |
| both hidden, one has paid: goes to what is asked rather than to the other | +17.6 [+4.4, +27.8] | +1.0 [-11.7, +11.0] |
| both hidden, both have paid: both commands right | +37.5 [+23.5, +40.5] | +13.2 [+5.4, +35.3] |
| both hidden, both have paid: goes to what is asked rather than to the other | +43.8 [+38.2, +47.3] | +13.2 [+4.7, +35.3] |
| one in view, the other hidden: both commands right | +5.5 [-2.0, +13.7] | +8.2 [+1.7, +13.8] |
| one in view, the other hidden: goes to what is asked rather than to the other | +8.6 [-1.1, +18.7] | +11.9 [+2.7, +20.1] |

**The same, on Codex's 386 pairs in 10 mazes** (codex_pairs.py; December's motor as Codex measured it, `historical_motor.json`)

|  | a tenth | a fifth | three tenths | two fifths | December's motor |
|---|---:|---:|---:|---:|---:|
| both commands right | 5: 1.3 [0.0, 2.5] % | 17: 4.4 [1.9, 7.7] % | 21: 5.4 [0.5, 11.5] % | 35: 9.1 [3.6, 14.4] % | 157: 40.7 [29.0, 53.9] % |
| the command changes | 24 | 62 | 89 | 90 | 250 |
| goes to what is asked rather than to the other, in points | -0.4 [-1.5, +1.2] | +1.4 [-4.2, +7.6] | +1.9 [-10.1, +11.7] | +3.8 [-4.8, +11.1] | +49.2 [+34.8, +63.0] |
| one question's attention follows what is asked, in points | -0.6 [-1.3, +0.1] | +14.8 [+3.5, +26.7] | +4.5 [+1.7, +7.9] | +20.5 [+9.2, +32.4] | +75.6 [+48.6, +92.8] |

**The mazes it learned from, beside those that it never met, after a fifth.** The same exam on both, under instructions drawn afresh. How often it does what is best, in %, and what another maze's memories cost it, in points; and how far apart the two are

|  | right: learned from | right: never met | right: apart | another maze's memories cost: learned from | another maze's memories cost: never met | another maze's memories cost: apart |
|---|---:|---:|---:|---:|---:|---:|
| all its lessons (21,504 and 21,429 moments; 48 and 48 mazes) | 47.5 [45.8, 49.3] | 47.8 [45.6, 49.9] | -0.3 [-2.9, +2.3] | +1.3 [-0.2, +2.9] | +0.2 [-1.5, +1.8] | +1.1 [-1.1, +3.5] |
| the thing in view (705 and 732 moments; 38 and 37 mazes) | 79.3 [73.9, 84.2] | 74.7 [69.3, 79.4] | +4.6 [-2.6, +11.5] | +9.6 [+5.0, +13.8] | +14.8 [+9.3, +20.7] | -5.1 [-12.9, +2.0] |
| unseen, never paid (10,548 and 10,408 moments; 39 and 41 mazes) | 50.0 [47.8, 52.4] | 50.9 [48.5, 53.3] | -0.9 [-4.2, +2.6] | +1.0 [-1.2, +3.3] | -1.1 [-2.8, +0.7] | +2.1 [-0.8, +5.0] |
| unseen, has paid before (823 and 868 moments; 8 and 9 mazes) | 55.4 [46.5, 63.5] | 58.2 [48.3, 67.6] | -2.8 [-16.8, +10.1] | +4.7 [-0.1, +10.3] | +8.4 [+4.6, +16.0] | -3.7 [-12.5, +3.3] |

**The mazes it learned from, beside those that it never met, after two fifths.** The same exam on both, under instructions drawn afresh. How often it does what is best, in %, and what another maze's memories cost it, in points; and how far apart the two are

|  | right: learned from | right: never met | right: apart | another maze's memories cost: learned from | another maze's memories cost: never met | another maze's memories cost: apart |
|---|---:|---:|---:|---:|---:|---:|
| all its lessons (21,504 and 21,429 moments; 48 and 48 mazes) | 55.2 [52.3, 58.0] | 54.4 [51.3, 57.2] | +0.8 [-3.3, +4.7] | +6.5 [+3.5, +9.8] | +5.6 [+2.7, +8.4] | +1.0 [-3.3, +5.2] |
| the thing in view (705 and 732 moments; 38 and 37 mazes) | 83.4 [79.5, 87.1] | 80.9 [75.5, 85.4] | +2.5 [-3.6, +9.1] | +19.6 [+12.1, +26.9] | +22.7 [+16.1, +30.2] | -3.1 [-13.6, +6.8] |
| unseen, never paid (10,548 and 10,408 moments; 39 and 41 mazes) | 57.7 [54.4, 61.1] | 57.2 [54.1, 60.2] | +0.5 [-4.1, +5.3] | +6.7 [+2.5, +11.1] | +2.7 [+0.1, +5.5] | +4.0 [-1.1, +9.0] |
| unseen, has paid before (823 and 868 moments; 8 and 9 mazes) | 66.8 [61.0, 71.9] | 73.4 [63.9, 82.6] | -6.6 [-17.4, +4.3] | +22.7 [+8.1, +32.2] | +29.5 [+19.1, +36.7] | -6.8 [-22.5, +7.1] |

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

**The motor's habit, after three tenths** (seen after the readings). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (2,509) | old memory: right, best is another (7,082) | recent will do: it repeats | recent will do: right, best is to repeat (3,370) | recent will do: right, best is another (8,468) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 26.2 |  |  | 28.5 |  |  |
| as it is | 30.3 [28.7, 32.0] | 51.8 [48.0, 55.4] | 41.2 [37.6, 45.0] | 33.4 [31.9, 34.8] | 70.5 [67.5, 73.6] | 52.7 [49.9, 55.8] |
| another world's | 29.2 [27.9, 30.6] | 47.5 [44.1, 51.0] | 39.1 [36.2, 42.3] | 31.6 [30.0, 33.2] | 61.4 [57.9, 64.9] | 48.4 [45.6, 51.3] |
| none | 31.1 [29.6, 32.7] | 45.6 [42.5, 48.9] | 32.1 [30.0, 34.1] | 33.5 [31.9, 35.1] | 66.5 [63.1, 69.6] | 48.8 [46.2, 51.8] |
| last 64 steps | 30.2 [28.9, 31.8] | 43.1 [39.9, 46.4] | 32.0 [29.9, 34.1] | 32.6 [31.2, 34.0] | 67.2 [63.4, 70.8] | 51.0 [48.2, 53.8] |

**The motor's habit, after two fifths** (seen after the readings). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (2,509) | old memory: right, best is another (7,082) | recent will do: it repeats | recent will do: right, best is to repeat (3,370) | recent will do: right, best is another (8,468) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 26.2 |  |  | 28.5 |  |  |
| as it is | 27.0 [25.7, 28.3] | 51.9 [47.9, 55.7] | 47.5 [43.7, 51.1] | 30.5 [29.2, 31.8] | 66.0 [62.2, 69.9] | 54.6 [51.6, 57.6] |
| another world's | 26.9 [25.7, 28.2] | 46.8 [43.4, 50.2] | 41.9 [38.8, 45.0] | 29.8 [28.3, 31.3] | 57.9 [53.7, 61.9] | 48.9 [46.2, 51.6] |
| none | 30.0 [28.4, 31.7] | 44.0 [41.4, 46.8] | 32.2 [30.5, 34.0] | 32.7 [31.1, 34.2] | 64.9 [61.5, 68.1] | 49.3 [46.9, 51.9] |
| last 64 steps | 28.7 [27.4, 30.1] | 43.5 [40.3, 46.8] | 34.6 [32.5, 36.6] | 31.3 [29.9, 32.7] | 66.1 [63.1, 69.2] | 53.0 [50.5, 55.7] |

**What each asker's questions lean on,** in % of a question: at the start, after a tenth, after a fifth, after three tenths, after two fifths

| Asker | look | sharp | light | moved | command | told | belief | came | surprised | broken | where | stood | sharpness | recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the denoiser: start | 12 | 10 | 11 | 6 | 4 | 8 | 7 | 11 | 16 | 15 |  |  |  |  |
| the denoiser: after a tenth | 31 | 18 | 15 | 11 | 9 | 11 | 5 |  |  |  |  |  | 14.5 | 0.33 |
| the denoiser: after a fifth | 24 | 11 | 9 | 7 | 7 | 6 | 3 | 12 | 15 | 6 |  |  | 15.8 | 0.19 |
| the denoiser: after three tenths | 25 | 10 | 8 | 7 | 7 | 5 | 3 | 14 | 15 | 6 |  |  | 16.2 | 0.17 |
| the denoiser: after two fifths | 27 | 10 | 8 | 7 | 7 | 5 | 2 | 15 | 15 | 5 |  |  | 16.7 | 0.16 |
| Mamba: start |  |  | 7 | 16 | 10 | 9 | 12 | 5 | 19 | 23 |  |  |  |  |
| Mamba: after a tenth |  |  | 11 | 19 | 16 | 37 | 18 |  |  |  |  |  | 21.2 | 0.10 |
| Mamba: after a fifth |  |  | 5 | 12 | 6 | 41 | 10 | 2 | 10 | 14 |  |  | 31.0 | 0.06 |
| Mamba: after three tenths |  |  | 5 | 10 | 7 | 47 | 9 | 2 | 8 | 12 |  |  | 28.7 | 0.06 |
| Mamba: after two fifths |  |  | 5 | 13 | 7 | 41 | 10 | 2 | 9 | 13 |  |  | 21.7 | 0.07 |
| the motor: start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | 8 | 9 | 10 |  |  |
| the motor: after a tenth | 8 | 6 | 6 | 5 | 7 | 7 | 7 |  |  |  | 28 | 25 | 20.8 | 0.58 |
| the motor: after a fifth | 6 | 6 | 4 | 5 | 5 | 9 | 6 | 6 | 4 | 4 | 22 | 23 | 19.2 | 0.17 |
| the motor: after three tenths | 6 | 4 | 4 | 4 | 7 | 8 | 6 | 6 | 4 | 3 | 22 | 25 | 17.8 | 0.19 |
| the motor: after two fifths | 7 | 5 | 4 | 4 | 6 | 8 | 5 | 6 | 3 | 2 | 22 | 26 | 19.9 | 0.21 |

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

**Focus, depth and the key, after a fifth.** The same costs. Best only: each question takes the memory it likes best; sharper, softer: its choice four times; first key: the shared views as they were before any training; seen, felt only: its questions may use only what is seen (looks and light), or only the rest; without a round: its answers withheld; chain cut: every question formed before any answer is heard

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

**How a question spreads, after a fifth.** How many memories it blends (the exponential of its entropy), the weight of the best one, of "nothing"; and how many different ones are the best of some question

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

**What training made of the shared key, after a fifth.** For each field, how the likenesses between 1,000 stored codes under today's key go with those under the untrained one (1: the same): light 1.00, moved 1.00, command 1.00, told 1.00, belief 0.91, came 1.00, surprised 1.00, broken 1.00, look 1.00, sharp 1.00

**Each asker, field by field, after two fifths.** What its questions lean on, in %; and what it costs when that field counts for nothing in them: the denoiser, % more error on remembered places; Mamba, thousandths of a nat per step of its forecast of the next reward, late in a world; the motor, points in how often it does what is best

| Field | denoiser leans | without it | Mamba leans | without it | motor leans | without it |
|---|---:|---:|---:|---:|---:|---:|
| look | 27 | +19.3 [+14.0, +26.0] |  |  | 7 | +0.6 [+0.2, +0.9] |
| sharp | 10 | +0.8 [-0.3, +2.0] |  |  | 5 | -0.0 [-0.1, +0.1] |
| light | 8 | -0.2 [-1.1, +0.6] | 5 | -0.0 [-0.0, +0.0] | 4 | +0.1 [-0.2, +0.5] |
| moved | 7 | +0.6 [+0.1, +1.3] | 13 | +0.0 [-0.0, +0.0] | 4 | +0.3 [-0.2, +0.7] |
| command | 7 | +1.3 [+0.6, +2.2] | 7 | -0.0 [-0.0, +0.0] | 6 | +0.0 [-0.2, +0.3] |
| told | 5 | -0.0 [-0.2, +0.2] | 41 | +0.1 [+0.0, +0.3] | 8 | +4.2 [+1.8, +6.7] |
| belief | 2 | -0.2 [-0.5, +0.1] | 10 | -0.0 [-0.1, +0.1] | 5 | +0.6 [-1.1, +2.3] |
| came | 15 | +4.1 [+2.4, +6.2] | 2 | +0.0 [-0.0, +0.0] | 6 | +0.2 [-0.1, +0.4] |
| surprised | 15 | +3.2 [+1.0, +6.1] | 9 | +0.0 [+0.0, +0.0] | 3 | +0.3 [-0.1, +0.7] |
| broken | 5 | +0.1 [+0.0, +0.2] | 13 | -0.0 [-0.0, +0.0] | 2 | +0.0 [-0.1, +0.1] |
| where |  |  |  |  | 22 | +1.3 [+0.3, +2.2] |
| stood |  |  |  |  | 26 | +1.7 [+0.8, +2.7] |

**Focus, depth and the key, after two fifths.** The same costs. Best only: each question takes the memory it likes best; sharper, softer: its choice four times; first key: the shared views as they were before any training; seen, felt only: its questions may use only what is seen (looks and light), or only the rest; without a round: its answers withheld; chain cut: every question formed before any answer is heard

|  | denoiser: out of view | denoiser: other angle | Mamba | motor: old memory | motor: recent will do |
|---|---:|---:|---:|---:|---:|
| no recency | -0.4 [-0.9, +0.1] | -0.1 [-0.3, +0.2] | -0.1 [-0.1, -0.0] | -0.1 [-0.6, +0.5] | +1.4 [+0.8, +2.1] |
| best only | +21.9 [+16.4, +28.1] | +15.5 [+9.9, +23.5] | +0.0 [-0.0, +0.1] | +0.9 [-0.3, +2.2] | +3.7 [+2.7, +4.7] |
| sharper | +14.0 [+9.6, +18.6] | +10.4 [+5.2, +17.0] | +0.0 [-0.0, +0.1] | -0.4 [-1.6, +0.8] | +2.3 [+1.4, +3.1] |
| softer | +55.5 [+40.6, +73.8] | +47.4 [+27.4, +76.4] | -0.0 [-0.1, +0.0] | +4.2 [+2.0, +6.4] | -0.3 [-2.1, +1.5] |
| first key | -0.8 [-1.5, -0.2] | -0.7 [-2.1, +0.3] | +0.0 [-0.0, +0.1] | +1.8 [+0.3, +3.3] | -0.1 [-1.5, +1.5] |
| seen only | +38.6 [+27.8, +50.8] | +26.2 [+15.6, +40.6] |  |  |  |
| felt only | +57.5 [+40.8, +79.0] | +37.8 [+23.2, +58.3] |  |  |  |
| without round 1 | +37.4 [+25.0, +52.2] | +18.0 [+11.0, +27.5] |  | +1.5 [+0.1, +2.8] | +0.8 [-0.4, +1.9] |
| without round 2 | +81.9 [+62.3, +108.0] | +46.5 [+26.0, +78.1] |  | +2.5 [+1.4, +3.5] | -0.3 [-1.5, +0.8] |
| without round 3 | +209.4 [+165.2, +270.3] | +102.5 [+67.3, +149.5] |  | +2.4 [+0.8, +4.0] | +0.2 [-1.4, +1.8] |
| without round 4 | +99.3 [+74.8, +126.7] | +44.0 [+26.3, +68.1] |  | +1.9 [+1.0, +2.8] | -0.7 [-1.8, +0.4] |
| chain cut | +33.8 [+23.2, +48.0] | +20.8 [+11.5, +34.3] |  | -0.6 [-1.3, +0.1] | +0.7 [-0.1, +1.5] |

**How a question spreads, after two fifths.** How many memories it blends (the exponential of its entropy), the weight of the best one, of "nothing"; and how many different ones are the best of some question

| Asker | memories within reach | blended by a question | the best one's weight | nothing | different ones brought back, of how many questions |
|---|---:|---:|---:|---:|---:|
| the denoiser, a spot | 198 sightings | 8 | 40% | 37% | 7.5 of 16 |
| Mamba, question 1 | 744 moments | 197 | 5% | 2% | 3.9 of 4 |
| Mamba, question 2 | 744 moments | 177 | 6% | 4% |  |
| Mamba, question 3 | 744 moments | 74 | 10% | 2% |  |
| Mamba, question 4 | 744 moments | 12 | 35% | 11% |  |
| the motor, round 1 | 5901 drawn | 183, from 23 moments | 10% | 5% | 79 of 128 |
| the motor, round 2 | 5901 drawn | 125, from 19 moments | 13% | 23% |  |
| the motor, round 3 | 5901 drawn | 220, from 26 moments | 8% | 7% |  |
| the motor, round 4 | 5901 drawn | 61, from 13 moments | 25% | 14% |  |

**What training made of the shared key, after two fifths.** For each field, how the likenesses between 1,000 stored codes under today's key go with those under the untrained one (1: the same): light 1.00, moved 1.00, command 1.00, told 1.00, belief 0.88, came 1.00, surprised 0.99, broken 1.00, look 1.00, sharp 1.00

**Claim 4, updates 1 to 10000.** Of what an asker's own steps on the shared key gain it, how much another's steps undo, in % (less than nothing: they help)

| Whose gain | undone by the denoiser | undone by Mamba | undone by the motor | how hard it pulls (root of its own gain) |
|---|---:|---:|---:|---:|
| the denoiser |  | -0.1 [-0.3, 0.1] | -3.8 [-19.5, 10.5] | 0.51 |
| Mamba | -0.1 [-0.3, 0.1] |  | -52.0 [-1854.6, 783.3] | 0.58 |
| the motor | -0.0 [-0.0, 0.0] | -0.0 [-0.4, 0.3] |  | 38 |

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
