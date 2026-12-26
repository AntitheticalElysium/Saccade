# Craftax: the readings

Made by `results.py` from what the judges saved; 95% intervals, whole worlds drawn again.

**Claim 1, after a tenth of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 308,745 | 1.207 [1.190, 1.223] |  | 1.197 [1.183, 1.213] | 1.15 [1.12, 1.18]× | 1.16 [1.13, 1.20]× | 1.237 [1.218, 1.257] |
| out of view | 25,541 | 1.260 [1.187, 1.342] | 1.306 [1.172, 1.471] | 0.994 [0.986, 1.002] | 15.45 [14.20, 16.81]× | 19.58 [17.83, 21.61]× | 1.482 [1.366, 1.623] |
| earlier life | 17,023 | 1.018 [0.918, 1.126] | 0.982 [0.867, 1.109] | 1.005 [0.993, 1.017] | 6.40 [5.49, 7.69]× | 6.48 [5.41, 7.98]× | 1.115 [0.987, 1.249] |
| revised | 6,335 | 1.217 [1.126, 1.310] | 1.219 [1.112, 1.331] | 1.076 [1.063, 1.089] | 8.00 [7.38, 8.69]× | 9.05 [8.20, 10.00]× | 1.398 [1.270, 1.535] |
| never seen | 1,437 | 1.000 [0.963, 1.033] | 0.993 [0.955, 1.028] | 1.004 [0.971, 1.037] | 1.00 [0.97, 1.04]× | 1.00 [0.96, 1.04]× | 0.978 [0.950, 1.006] |

**Claim 1, after a fifth of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | what being hidden adds: new / today's | New / today's, without memory | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| in view | 308,745 | 0.918 [0.909, 0.928] |  | 0.872 [0.861, 0.883] | 1.22 [1.19, 1.26]× | 1.29 [1.25, 1.32]× | 0.883 [0.871, 0.896] |
| out of view | 25,541 | 0.875 [0.832, 0.918] | 0.810 [0.712, 0.916] | 0.896 [0.882, 0.910] | 30.81 [28.39, 33.36]× | 30.09 [27.62, 32.86]× | 0.846 [0.790, 0.906] |
| earlier life | 17,023 | 1.083 [0.937, 1.240] | 1.114 [0.940, 1.308] | 0.919 [0.905, 0.932] | 6.92 [5.63, 8.86]× | 8.15 [6.79, 10.09]× | 1.099 [0.986, 1.211] |
| revised | 6,335 | 0.892 [0.802, 0.984] | 0.885 [0.774, 1.001] | 1.059 [1.044, 1.074] | 15.90 [13.91, 18.35]× | 13.39 [11.94, 15.16]× | 1.018 [0.911, 1.126] |
| never seen | 1,437 | 0.903 [0.842, 0.966] | 0.903 [0.840, 0.967] | 0.970 [0.923, 1.016] | 1.01 [0.96, 1.07]× | 0.94 [0.88, 0.99]× | 0.879 [0.813, 0.945] |

**Claims 2 and 3, the motor, after a tenth.** How often it does what is best, in %, and the points it loses when something is taken from it (96 held-out worlds)

|  | old memory (2,400 moments) | recent will do (6,895 moments) | old memory, in nats | recent will do, in nats |
|---|---:|---:|---:|---:|
| as it is | 25.5 [23.0, 28.2] | 53.6 [51.8, 55.5] | 2.319 | 1.460 |
| another world's | +1.4 [-0.5, +3.3] | +4.1 [+3.2, +5.0] | +0.113 [+0.077, +0.153] | +0.129 [+0.109, +0.150] |
| none | +5.3 [+3.4, +7.4] | +8.1 [+7.0, +9.2] | +0.168 [+0.129, +0.209] | +0.217 [+0.191, +0.241] |
| last 64 steps | -0.0 [-0.8, +0.7] | +0.3 [-0.1, +0.8] | +0.001 [-0.006, +0.008] | +0.025 [+0.020, +0.030] |
| without look | -0.0 [-0.4, +0.3] | +0.1 [-0.1, +0.3] | +0.003 [+0.001, +0.004] | -0.001 [-0.002, +0.000] |
| without sharp | +0.1 [-0.1, +0.3] | +0.0 [-0.1, +0.2] | +0.001 [+0.000, +0.001] | -0.000 [-0.001, +0.000] |
| without light | -0.2 [-0.5, +0.1] | +0.1 [-0.1, +0.3] | -0.000 [-0.002, +0.001] | +0.003 [+0.002, +0.004] |
| without moved | +1.2 [+0.4, +1.9] | +2.8 [+2.1, +3.5] | +0.023 [+0.011, +0.036] | +0.082 [+0.074, +0.091] |
| without command | +0.7 [-0.1, +1.6] | +1.6 [+1.0, +2.2] | +0.018 [+0.007, +0.028] | +0.049 [+0.041, +0.057] |
| without told | -0.1 [-0.4, +0.2] | +0.1 [-0.1, +0.3] | +0.000 [-0.001, +0.002] | +0.000 [-0.001, +0.001] |
| without belief | -0.0 [-0.4, +0.3] | -0.1 [-0.3, +0.1] | -0.001 [-0.004, +0.000] | -0.000 [-0.001, +0.001] |
| without where | +0.1 [-0.3, +0.6] | -0.1 [-0.4, +0.2] | -0.000 [-0.003, +0.002] | +0.001 [-0.001, +0.002] |
| without stood | +0.4 [-0.2, +0.9] | +0.2 [-0.1, +0.6] | -0.001 [-0.006, +0.005] | +0.018 [+0.014, +0.021] |

**Claims 2 and 3, the motor, after a tenth.** Awake only: the game ignores what a sleeper commands, so what is best there means nothing (seen after the readings). How often it does what is best, in %, and the points it loses when something is taken from it (96 held-out worlds)

|  | old memory (1,452 moments) | recent will do (5,762 moments) | old memory, in nats | recent will do, in nats |
|---|---:|---:|---:|---:|
| as it is | 32.7 [30.0, 35.6] | 59.7 [58.2, 61.1] | 2.051 | 1.239 |
| another world's | +2.1 [+0.0, +4.2] | +4.3 [+3.3, +5.2] | +0.179 [+0.126, +0.241] | +0.143 [+0.122, +0.164] |
| none | +5.8 [+3.9, +7.7] | +8.5 [+7.3, +9.6] | +0.275 [+0.216, +0.339] | +0.246 [+0.218, +0.271] |
| last 64 steps | +0.3 [-0.7, +1.4] | +0.5 [+0.0, +1.1] | +0.003 [-0.009, +0.014] | +0.029 [+0.023, +0.035] |
| without look | -0.2 [-0.7, +0.2] | +0.1 [-0.1, +0.4] | +0.004 [+0.002, +0.006] | -0.001 [-0.003, +0.000] |
| without sharp | +0.1 [-0.2, +0.5] | +0.1 [-0.1, +0.2] | +0.001 [+0.000, +0.002] | -0.000 [-0.001, +0.001] |
| without light | -0.3 [-0.8, +0.1] | +0.1 [-0.1, +0.3] | +0.000 [-0.002, +0.003] | +0.004 [+0.002, +0.005] |
| without moved | +1.9 [+0.7, +3.2] | +3.4 [+2.6, +4.1] | +0.038 [+0.019, +0.059] | +0.099 [+0.089, +0.108] |
| without command | +1.1 [-0.1, +2.2] | +1.9 [+1.3, +2.5] | +0.023 [+0.007, +0.040] | +0.053 [+0.044, +0.063] |
| without told | -0.1 [-0.6, +0.4] | +0.1 [-0.1, +0.3] | +0.000 [-0.002, +0.003] | +0.001 [-0.001, +0.002] |
| without belief | +0.0 [-0.4, +0.4] | -0.0 [-0.2, +0.2] | -0.001 [-0.003, +0.001] | +0.000 [-0.001, +0.002] |
| without where | -0.1 [-0.7, +0.5] | -0.1 [-0.4, +0.2] | -0.001 [-0.004, +0.003] | +0.001 [-0.001, +0.003] |
| without stood | +0.3 [-0.5, +1.2] | +0.3 [-0.1, +0.7] | -0.002 [-0.010, +0.006] | +0.020 [+0.016, +0.024] |

**Claims 2 and 3, the motor, after a fifth.** How often it does what is best, in %, and the points it loses when something is taken from it (96 held-out worlds)

|  | old memory (2,400 moments) | recent will do (6,895 moments) | old memory, in nats | recent will do, in nats |
|---|---:|---:|---:|---:|
| as it is | 24.8 [22.3, 27.5] | 57.0 [55.1, 58.9] | 2.280 | 1.345 |
| another world's | +1.8 [+0.0, +3.7] | +4.2 [+3.4, +5.1] | +0.113 [+0.081, +0.148] | +0.142 [+0.119, +0.163] |
| none | +2.4 [+0.6, +4.2] | +5.6 [+4.6, +6.5] | +0.101 [+0.066, +0.136] | +0.132 [+0.109, +0.153] |
| last 64 steps | +0.5 [-0.3, +1.3] | -0.1 [-0.5, +0.3] | +0.004 [-0.003, +0.011] | +0.015 [+0.011, +0.020] |
| without look | -0.0 [-0.4, +0.4] | -0.0 [-0.3, +0.2] | +0.001 [-0.001, +0.003] | -0.003 [-0.004, -0.001] |
| without sharp | -0.0 [-0.3, +0.2] | -0.1 [-0.3, +0.1] | -0.001 [-0.003, +0.000] | -0.000 [-0.001, +0.000] |
| without light | +0.2 [-0.4, +0.8] | -0.1 [-0.3, +0.1] | -0.002 [-0.004, +0.000] | +0.003 [+0.001, +0.004] |
| without moved | -0.3 [-0.9, +0.3] | +0.0 [-0.4, +0.4] | +0.009 [+0.002, +0.016] | +0.029 [+0.024, +0.035] |
| without command | +0.3 [-0.4, +1.1] | +1.2 [+0.5, +1.9] | +0.016 [+0.008, +0.025] | +0.032 [+0.026, +0.038] |
| without told | +0.2 [-0.1, +0.5] | -0.3 [-0.5, -0.1] | -0.001 [-0.002, +0.000] | -0.001 [-0.001, +0.000] |
| without belief | +0.3 [-0.1, +0.8] | -0.0 [-0.3, +0.2] | -0.001 [-0.002, +0.000] | +0.002 [+0.001, +0.002] |
| without came | -0.3 [-0.6, +0.0] | -0.2 [-0.5, -0.0] | -0.001 [-0.003, -0.000] | +0.001 [+0.000, +0.002] |
| without surprised | +0.0 [-0.1, +0.2] | -0.1 [-0.2, +0.1] | -0.000 [-0.001, +0.001] | +0.001 [+0.000, +0.001] |
| without broken | +0.0 [-0.2, +0.3] | -0.1 [-0.2, +0.1] | -0.000 [-0.001, +0.000] | +0.000 [-0.000, +0.001] |
| without where | -0.5 [-0.9, -0.0] | -0.2 [-0.5, -0.0] | +0.000 [-0.002, +0.003] | +0.002 [+0.000, +0.003] |
| without stood | +0.5 [-0.1, +1.1] | +0.3 [+0.0, +0.7] | +0.008 [+0.003, +0.013] | +0.013 [+0.009, +0.016] |

**Claims 2 and 3, the motor, after a fifth.** Awake only: the game ignores what a sleeper commands, so what is best there means nothing (seen after the readings). How often it does what is best, in %, and the points it loses when something is taken from it (96 held-out worlds)

|  | old memory (1,452 moments) | recent will do (5,762 moments) | old memory, in nats | recent will do, in nats |
|---|---:|---:|---:|---:|
| as it is | 34.8 [32.1, 38.0] | 64.3 [62.7, 65.8] | 1.971 | 1.105 |
| another world's | +3.6 [+1.9, +5.6] | +4.4 [+3.5, +5.2] | +0.168 [+0.124, +0.213] | +0.155 [+0.131, +0.177] |
| none | +2.8 [+0.7, +5.1] | +5.8 [+4.8, +6.8] | +0.164 [+0.116, +0.216] | +0.143 [+0.118, +0.166] |
| last 64 steps | +0.3 [-0.8, +1.4] | -0.2 [-0.6, +0.3] | +0.008 [-0.003, +0.019] | +0.020 [+0.015, +0.025] |
| without look | -0.3 [-0.7, +0.1] | -0.1 [-0.4, +0.1] | -0.001 [-0.003, +0.002] | -0.004 [-0.006, -0.003] |
| without sharp | -0.2 [-0.7, +0.2] | -0.1 [-0.3, +0.1] | -0.002 [-0.004, +0.001] | -0.000 [-0.001, +0.001] |
| without light | +0.1 [-0.6, +0.8] | -0.2 [-0.4, +0.1] | -0.002 [-0.005, +0.001] | +0.004 [+0.002, +0.005] |
| without moved | -0.5 [-1.4, +0.5] | +0.1 [-0.4, +0.5] | +0.017 [+0.005, +0.028] | +0.036 [+0.029, +0.042] |
| without command | -0.1 [-1.1, +0.9] | +0.7 [+0.2, +1.3] | +0.020 [+0.008, +0.032] | +0.029 [+0.023, +0.036] |
| without told | +0.2 [-0.2, +0.6] | -0.4 [-0.6, -0.2] | -0.001 [-0.003, +0.001] | -0.001 [-0.002, +0.000] |
| without belief | +0.1 [-0.5, +0.6] | -0.0 [-0.2, +0.2] | -0.001 [-0.003, +0.000] | +0.002 [+0.002, +0.003] |
| without came | -0.3 [-0.8, +0.1] | -0.1 [-0.3, +0.1] | -0.000 [-0.002, +0.001] | +0.002 [+0.001, +0.003] |
| without surprised | +0.1 [-0.1, +0.3] | -0.1 [-0.3, +0.1] | +0.000 [-0.001, +0.002] | +0.001 [+0.001, +0.002] |
| without broken | +0.1 [-0.2, +0.4] | -0.1 [-0.2, +0.1] | +0.000 [-0.001, +0.001] | +0.000 [-0.000, +0.001] |
| without where | -0.4 [-1.0, +0.1] | -0.3 [-0.5, -0.1] | +0.000 [-0.003, +0.003] | +0.001 [-0.000, +0.003] |
| without stood | -0.1 [-0.7, +0.6] | +0.3 [-0.1, +0.7] | +0.009 [+0.002, +0.016] | +0.011 [+0.007, +0.014] |

**The motor's habit, after a tenth** (seen after the readings; awake only). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (301) | old memory: right, best is another (1,151) | recent will do: it repeats | recent will do: right, best is to repeat (1,634) | recent will do: right, best is another (4,128) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 20.7 |  |  | 28.4 |  |  |
| as it is | 34.5 [31.6, 37.7] | 71.1 [65.1, 77.1] | 22.7 [19.9, 25.5] | 42.2 [39.7, 44.5] | 89.4 [87.6, 90.9] | 48.0 [46.1, 49.9] |
| another world's | 35.1 [32.2, 38.4] | 69.1 [63.3, 74.9] | 20.6 [18.3, 22.8] | 43.4 [41.0, 45.6] | 87.9 [85.9, 89.7] | 42.6 [40.9, 44.3] |
| none | 30.6 [27.7, 33.7] | 57.5 [51.1, 63.9] | 18.9 [16.6, 21.3] | 37.8 [35.7, 39.8] | 75.0 [72.6, 77.4] | 41.8 [40.0, 43.6] |
| last 64 steps | 34.1 [31.1, 37.4] | 69.8 [63.9, 75.8] | 22.6 [20.0, 25.3] | 40.7 [38.2, 43.1] | 87.0 [84.9, 88.9] | 48.2 [46.2, 50.1] |

**The motor's habit, after a fifth** (seen after the readings; awake only). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (301) | old memory: right, best is another (1,151) | recent will do: it repeats | recent will do: right, best is to repeat (1,634) | recent will do: right, best is another (4,128) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 20.7 |  |  | 28.4 |  |  |
| as it is | 33.8 [30.6, 37.3] | 72.4 [66.4, 78.6] | 25.0 [22.3, 27.8] | 40.1 [37.7, 42.3] | 90.1 [88.5, 91.7] | 54.0 [52.1, 56.1] |
| another world's | 34.0 [31.2, 37.2] | 70.4 [64.9, 76.5] | 21.0 [18.3, 23.7] | 41.2 [38.8, 43.4] | 89.1 [87.5, 90.7] | 48.3 [46.4, 50.2] |
| none | 28.9 [26.2, 32.1] | 62.5 [56.5, 68.7] | 24.1 [20.9, 27.2] | 35.6 [33.4, 37.7] | 79.3 [77.3, 81.2] | 50.2 [48.2, 52.2] |
| last 64 steps | 32.2 [29.1, 35.7] | 70.4 [64.0, 77.1] | 25.2 [22.4, 27.9] | 38.9 [36.6, 41.1] | 88.7 [87.1, 90.2] | 54.8 [52.8, 56.8] |

**What each asker's questions lean on,** in % of a question: at the start, after a tenth, after a fifth

| Asker | look | sharp | light | moved | command | told | belief | came | surprised | broken | where | stood | sharpness | recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the denoiser: start | 11 | 9 | 12 | 9 | 7 | 7 | 7 | 11 | 12 | 16 |  |  |  |  |
| the denoiser: after a tenth | 45 | 20 | 14 | 8 | 5 | 4 | 5 |  |  |  |  |  | 28.0 | 1.46 |
| the denoiser: after a fifth | 40 | 17 | 10 | 6 | 5 | 3 | 4 | 7 | 5 | 3 |  |  | 30.9 | 2.31 |
| Mamba: start |  |  | 7 | 16 | 10 | 9 | 12 | 5 | 19 | 23 |  |  |  |  |
| Mamba: after a tenth |  |  | 9 | 27 | 13 | 20 | 31 |  |  |  |  |  | 17.2 | 0.30 |
| Mamba: after a fifth |  |  | 6 | 17 | 8 | 12 | 21 | 6 | 21 | 10 |  |  | 22.0 | 0.41 |
| the motor: start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | 8 | 9 | 10 |  |  |
| the motor: after a tenth | 10 | 10 | 6 | 11 | 19 | 8 | 8 |  |  |  | 13 | 15 | 15.8 | 0.53 |
| the motor: after a fifth | 8 | 10 | 5 | 8 | 16 | 6 | 7 | 6 | 4 | 3 | 12 | 14 | 15.6 | 0.53 |

**Each asker, field by field, after a fifth.** What its questions lean on, in %; and what it costs when that field counts for nothing in them: the denoiser, % more error on remembered places; Mamba, thousandths of a nat per step of its forecast of the next reward, late in a world; the motor, points in how often it does what is best

| Field | denoiser leans | without it | Mamba leans | without it | motor leans | without it |
|---|---:|---:|---:|---:|---:|---:|
| look | 40 | +513.5 [+416.7, +674.3] |  |  | 8 | -0.2 [-0.4, +0.1] |
| sharp | 17 | +2.7 [+0.9, +4.6] |  |  | 10 | -0.1 [-0.3, +0.1] |
| light | 10 | +11.0 [+5.9, +16.6] | 6 | +0.1 [-0.1, +0.3] | 5 | -0.1 [-0.3, +0.1] |
| moved | 6 | +2.2 [+1.2, +3.3] | 17 | +0.0 [-0.1, +0.1] | 8 | -0.0 [-0.5, +0.4] |
| command | 5 | -0.2 [-0.9, +0.3] | 8 | -0.1 [-0.3, +0.1] | 16 | +0.6 [+0.1, +1.1] |
| told | 3 | +1.0 [+0.2, +1.7] | 12 | +0.2 [-0.1, +0.4] | 6 | -0.3 [-0.4, -0.1] |
| belief | 4 | +1.8 [+0.3, +3.6] | 21 | +0.2 [-0.1, +0.6] | 7 | +0.0 [-0.2, +0.2] |
| came | 7 | +2.5 [+0.8, +4.3] | 6 | -0.1 [-0.4, +0.2] | 6 | -0.1 [-0.4, +0.1] |
| surprised | 5 | +0.3 [-0.1, +0.8] | 21 | +0.8 [+0.3, +1.4] | 4 | -0.1 [-0.2, +0.1] |
| broken | 3 | -0.4 [-0.7, -0.1] | 10 | -0.0 [-0.1, +0.0] | 3 | -0.0 [-0.2, +0.1] |
| where |  |  |  |  | 12 | -0.3 [-0.6, -0.1] |
| stood |  |  |  |  | 14 | +0.2 [-0.1, +0.5] |

**Focus, depth and the key, after a fifth.** The same costs. Best only: each question takes the memory it likes best; sharper, softer: its choice four times; first key: the shared views as they were before any training; seen, felt only: its questions may use only what is seen (looks and light), or only the rest; without a round: its answers withheld; chain cut: every question formed before any answer is heard

|  | denoiser: out of view | denoiser: earlier life | denoiser: revised | Mamba | motor: old memory | motor: recent will do |
|---|---:|---:|---:|---:|---:|---:|
| no recency | +27.3 [+16.0, +41.6] | +12.3 [+4.9, +19.0] | +26.5 [+15.2, +42.8] | -0.3 [-0.6, -0.0] | +0.4 [-1.1, +1.9] | +1.5 [+0.8, +2.2] |
| best only | +27.4 [+9.1, +53.0] | -1.2 [-4.8, +1.9] | +14.5 [+2.4, +40.7] | +0.3 [-0.3, +0.8] | +0.0 [-1.3, +1.3] | -0.5 [-1.1, +0.2] |
| sharper | +15.7 [+1.1, +33.6] | -2.2 [-5.3, +0.6] | +7.2 [+1.1, +17.5] | +0.1 [-0.5, +0.6] | +0.4 [-0.8, +1.7] | -0.3 [-0.8, +0.2] |
| softer | +1135.0 [+763.9, +1678.0] | +156.6 [+114.9, +218.7] | +201.0 [+142.0, +290.3] | +1.2 [+0.2, +2.5] | +0.5 [-0.8, +2.2] | +0.7 [+0.0, +1.4] |
| first key | +0.7 [-2.8, +4.1] | +0.0 [-0.9, +0.6] | +3.3 [+0.8, +7.6] | -0.1 [-0.2, -0.0] | -0.1 [-0.8, +0.5] | -0.1 [-0.4, +0.2] |
| seen only | +50.9 [+21.1, +97.7] | +4.1 [+1.1, +8.1] | +5.0 [-0.2, +11.8] |  |  |  |
| felt only | +2658.7 [+2028.9, +3493.3] | +314.8 [+236.3, +469.4] | +436.1 [+308.3, +684.5] |  |  |  |
| without round 1 | +2116.2 [+1519.6, +2874.6] | +93.4 [+49.6, +186.3] | +734.8 [+436.6, +1338.2] |  | +1.2 [-0.6, +2.9] | +2.1 [+1.0, +3.2] |
| without round 2 | +1526.4 [+1158.3, +2054.8] | +82.2 [+43.3, +162.8] | +267.6 [+160.6, +474.6] |  | -0.5 [-1.8, +0.7] | +1.0 [+0.4, +1.6] |
| without round 3 | +431.8 [+293.9, +610.4] | +17.1 [+5.8, +42.7] | +270.3 [+155.1, +492.5] |  | +0.1 [-0.7, +1.1] | +0.0 [-0.4, +0.5] |
| without round 4 | +3.8 [-0.9, +9.4] | -0.9 [-1.6, +0.2] | +8.5 [+4.0, +17.2] |  | +1.5 [+0.4, +2.8] | +0.0 [-0.5, +0.6] |
| chain cut | +113.2 [+68.8, +169.6] | +3.5 [-1.1, +9.9] | +25.8 [+8.0, +62.6] |  | -0.5 [-1.6, +0.6] | +0.2 [-0.3, +0.7] |

**How a question spreads, after a fifth.** How many memories it blends (the exponential of its entropy), the weight of the best one, of "nothing"; and how many different ones are the best of some question

| Asker | memories within reach | blended by a question | the best one's weight | nothing | different ones brought back, of how many questions |
|---|---:|---:|---:|---:|---:|
| the denoiser, a spot | 69 sightings | 12 | 27% | 35% | 7.6 of 16 |
| Mamba, question 1 | 1896 moments | 321 | 10% | 0% | 3.9 of 4 |
| Mamba, question 2 | 1896 moments | 333 | 8% | 0% |  |
| Mamba, question 3 | 1896 moments | 27 | 25% | 0% |  |
| Mamba, question 4 | 1896 moments | 5 | 54% | 0% |  |
| the motor, round 1 | 8192 drawn | 66, from 12 moments | 16% | 19% | 69 of 128 |
| the motor, round 2 | 8192 drawn | 117, from 19 moments | 14% | 21% |  |
| the motor, round 3 | 8192 drawn | 151, from 26 moments | 13% | 7% |  |
| the motor, round 4 | 8192 drawn | 89, from 20 moments | 23% | 4% |  |

**What training made of the shared key, after a fifth.** For each field, how the likenesses between 1,000 stored codes under today's key go with those under the untrained one (1: the same): light 1.00, moved 1.00, command 0.99, told 0.92, belief 0.97, came 1.00, surprised 0.98, broken 1.00, look 1.00, sharp 1.00

**Claim 3, Mamba, after a fifth.** What it costs its forecasts to have fields of its past left blank, in thousandths of a nat per step (72 held-out worlds)

|  | next reward, early | next reward, late | life's end, early | life's end, late |
|---|---:|---:|---:|---:|
| without what came | -0.2 [-0.6, +0.1] | +0.3 [+0.0, +0.6] | +0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| without what surprised | +0.7 [+0.2, +1.4] | +1.0 [+0.3, +1.8] | -0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] |
| without either | +0.3 [-0.3, +0.8] | +1.2 [+0.4, +2.1] | +0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| without the broken one | -0.0 [-0.1, +0.0] | +0.0 [-0.0, +0.1] | -0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| without its belief | +2.8 [+1.4, +4.5] | +2.5 [+0.7, +4.7] | +0.0 [-0.0, +0.1] | -0.1 [-0.1, -0.0] |
| without all of these | +2.5 [+1.2, +4.1] | +2.4 [+0.6, +4.6] | +0.0 [-0.0, +0.1] | -0.1 [-0.1, -0.0] |

**Claim 4, updates 1 to 5000.** Of what an asker's own steps on the shared key gain it, how much another's steps undo, in % (less than nothing: they help)

| Whose gain | undone by the denoiser | undone by Mamba | undone by the motor | how hard it pulls (root of its own gain) |
|---|---:|---:|---:|---:|
| the denoiser |  | -0.0 [-0.5, 0.4] | -5.8 [-14.5, 1.7] | 1.8 |
| Mamba | -0.0 [-0.1, 0.2] |  | -6.9 [-30.2, 20.5] | 3.8 |
| the motor | -0.0 [-0.1, 0.0] | -0.1 [-0.6, 0.2] |  | 31 |

**Claim 5, after a tenth.** Mamba's loss, in thousandths of a nat per step (144 held-out worlds); above zero: worse than today's agent, or a cost

|  | new | today's | new − today's | asking another world's past | asking nothing |
|---|---:|---:|---:|---:|---:|
| next reward, early | 215.1 | 216.1 | -1.0 [-2.1, -0.0] | +0.1 [-0.1, +0.2] | -0.0 [-0.3, +0.3] |
| next reward, late | 211.1 | 212.3 | -1.1 [-2.2, -0.0] | +0.4 [+0.1, +0.7] | +1.2 [+0.9, +1.6] |
| life's end, early | 11.5 | 11.4 | +0.0 [-0.1, +0.1] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] |
| life's end, late | 13.6 | 13.6 | +0.1 [-0.0, +0.2] | +0.0 [-0.0, +0.0] | -0.0 [-0.0, -0.0] |
| next reward, step 0 to 64 | 205.3 | 209.6 | -4.3 [-8.4, -0.2] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| next reward, step 64 to 256 | 262.2 | 264.0 | -1.9 [-3.9, +0.1] | -0.2 [-0.7, +0.4] | -0.9 [-1.8, -0.1] |
| next reward, step 256 to 512 | 205.0 | 205.6 | -0.6 [-2.0, +0.7] | +0.1 [-0.4, +0.6] | -0.6 [-1.3, -0.0] |
| next reward, step 512 to 1024 | 201.8 | 202.2 | -0.4 [-1.6, +0.8] | +0.2 [-0.0, +0.3] | +0.6 [+0.1, +1.0] |
| next reward, step 1024 to 1536 | 212.7 | 214.2 | -1.5 [-3.0, +0.0] | +0.2 [-0.1, +0.6] | +0.7 [+0.3, +1.2] |
| next reward, step 1536 to 2048 | 210.6 | 211.5 | -1.0 [-2.5, +0.4] | +0.2 [-0.1, +0.5] | +0.9 [+0.4, +1.4] |
| next reward, step 2048 on | 214.1 | 215.1 | -1.0 [-2.5, +0.4] | +0.6 [+0.2, +1.0] | +1.6 [+1.2, +2.1] |

**Claim 5, after a fifth.** Mamba's loss, in thousandths of a nat per step (144 held-out worlds); above zero: worse than today's agent, or a cost

|  | new | today's | new − today's | asking another world's past | asking nothing |
|---|---:|---:|---:|---:|---:|
| next reward, early | 176.8 | 181.2 | -4.4 [-5.5, -3.3] | +1.3 [+0.7, +2.0] | +1.5 [+0.8, +2.3] |
| next reward, late | 170.9 | 173.9 | -3.0 [-4.1, -1.9] | +2.0 [+1.0, +3.2] | +2.3 [+1.1, +3.7] |
| life's end, early | 8.5 | 8.4 | +0.0 [-0.1, +0.2] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.0] |
| life's end, late | 10.4 | 10.2 | +0.2 [+0.0, +0.4] | -0.0 [-0.0, +0.0] | -0.1 [-0.1, -0.0] |
| next reward, step 0 to 64 | 166.5 | 172.2 | -5.8 [-9.4, -2.2] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| next reward, step 64 to 256 | 219.5 | 225.9 | -6.3 [-8.9, -3.6] | +2.1 [+0.2, +3.7] | +1.3 [+0.4, +2.5] |
| next reward, step 256 to 512 | 169.7 | 174.0 | -4.3 [-6.6, -2.1] | +1.6 [+0.8, +2.6] | +1.1 [+0.3, +2.0] |
| next reward, step 512 to 1024 | 164.6 | 167.9 | -3.4 [-4.8, -1.9] | +0.9 [+0.3, +1.6] | +1.5 [+0.7, +2.5] |
| next reward, step 1024 to 1536 | 172.5 | 176.6 | -4.1 [-5.9, -2.3] | +1.7 [+0.6, +3.2] | +2.5 [+1.2, +4.0] |
| next reward, step 1536 to 2048 | 170.4 | 173.2 | -2.8 [-4.4, -1.3] | +1.9 [+0.7, +3.3] | +2.4 [+1.1, +4.0] |
| next reward, step 2048 on | 173.7 | 176.6 | -2.9 [-4.5, -1.5] | +2.3 [+1.2, +3.7] | +2.2 [+0.9, +3.7] |

**Claim 5 taken apart, after a tenth** (seen after the readings). What it costs the forecast of the next reward to ask something else, or with fields left blank

| Thousandths of a nat per such step | steps | another world's past | asking nothing |
|---|---:|---:|---:|
| asleep, late in a world | 35,289 | +1.4 [+0.4, +2.7] | -0.6 [-1.8, +0.5] |
| something that hits within 2 steps | 50,500 | +0.1 [-0.1, +0.3] | +2.0 [+1.6, +2.5] |
| doing, placing or making | 37,272 | +0.4 [+0.1, +0.7] | +4.1 [+2.8, +5.5] |
| walking or waiting | 58,163 | +0.0 [-0.0, +0.0] | -0.1 [-0.2, -0.1] |
| a life's first sleep, where one tires every 10 steps: all | 5,747 in 14 worlds | +5.5 [+0.7, +11.7] | -8.4 [-13.6, -4.5] |
| a life's first sleep, where one tires every 10 steps: no earlier life has woken there | 1,539 in 14 worlds | +3.1 [+0.1, +19.5] | +0.2 [-2.8, +6.1] |
| a life's first sleep, where one tires every 10 steps: 1 or 2 have | 1,541 in 11 worlds | -0.7 [-12.1, +15.8] | -10.8 [-25.0, +1.7] |
| a life's first sleep, where one tires every 10 steps: 3 or more have | 2,667 in 10 worlds | +10.5 [+4.2, +17.4] | -12.1 [-18.1, -6.5] |
| a life's first sleep, where one tires every 20 steps: all | 3,401 in 23 worlds | -8.8 [-13.5, -4.9] | -20.7 [-27.8, -14.6] |
| a life's first sleep, where one tires every 20 steps: no earlier life has woken there | 868 in 23 worlds | -14.4 [-40.7, +0.9] | -25.4 [-57.2, -8.8] |
| a life's first sleep, where one tires every 20 steps: 1 or 2 have | 913 in 17 worlds | -12.6 [-26.2, -2.2] | -24.4 [-38.1, -12.5] |
| a life's first sleep, where one tires every 20 steps: 3 or more have | 1,620 in 11 worlds | -3.7 [-7.4, +0.6] | -16.2 [-25.0, -8.4] |
| a life's first sleep, where one tires every 30 steps (as usual): all | 8,643 in 80 worlds | -0.9 [-2.7, +0.7] | +0.6 [-2.6, +3.4] |
| a life's first sleep, where one tires every 30 steps (as usual): no earlier life has woken there | 1,959 in 80 worlds | -1.2 [-5.2, +2.6] | +2.4 [-2.4, +7.5] |
| a life's first sleep, where one tires every 30 steps (as usual): 1 or 2 have | 3,956 in 62 worlds | +0.4 [-1.8, +2.7] | +3.3 [+0.3, +6.5] |
| a life's first sleep, where one tires every 30 steps (as usual): 3 or more have | 2,728 in 33 worlds | -2.6 [-6.6, +0.3] | -4.7 [-13.3, +2.0] |
| a life's first sleep, where one tires every 45 steps: all | 1,619 in 15 worlds | +4.6 [+1.2, +9.4] | +20.6 [+9.4, +35.9] |
| a life's first sleep, where one tires every 45 steps: no earlier life has woken there | 205 in 15 worlds | -0.0 [-9.6, +11.4] | +26.2 [+8.2, +48.6] |
| a life's first sleep, where one tires every 45 steps: 1 or 2 have | 1,016 in 12 worlds | +5.2 [+1.1, +15.1] | +12.4 [+5.6, +29.2] |
| a life's first sleep, where one tires every 45 steps: 3 or more have | 398 in 9 worlds | +5.5 [-2.2, +17.0] | +38.9 [+17.8, +53.2] |
| a life's first sleep, where one tires every 60 steps: all | 1,080 in 12 worlds | +22.5 [+12.0, +37.0] | +46.1 [+31.3, +64.6] |
| a life's first sleep, where one tires every 60 steps: no earlier life has woken there | 232 in 12 worlds | +23.2 [+9.8, +47.9] | +44.6 [+24.9, +76.2] |
| a life's first sleep, where one tires every 60 steps: 1 or 2 have | 392 in 11 worlds | +21.9 [+4.7, +52.2] | +41.5 [+20.7, +79.7] |
| a life's first sleep, where one tires every 60 steps: 3 or more have | 456 in 8 worlds | +22.8 [+11.6, +43.3] | +50.8 [+33.1, +69.2] |

| Nats, at a waking that pays (once in a life) | times | another world's past | asking nothing |
|---|---:|---:|---:|
| all | 590 | +0.12 [+0.08, +0.16] | +0.35 [+0.29, +0.41] |
| the borrowed world's player has already been paid in its present life | 308 | +0.22 [+0.17, +0.28] | +0.39 [+0.32, +0.46] |
| it hasn't | 282 | -0.00 [-0.04, +0.04] | +0.30 [+0.23, +0.37] |

**Claim 5 taken apart, after a fifth** (seen after the readings). What it costs the forecast of the next reward to ask something else, or with fields left blank

| Thousandths of a nat per such step | steps | another world's past | asking nothing |
|---|---:|---:|---:|
| asleep, late in a world | 35,289 | +9.4 [+4.3, +15.5] | +10.6 [+4.6, +17.9] |
| something that hits within 2 steps | 50,500 | +0.4 [+0.1, +0.7] | -0.2 [-1.0, +0.6] |
| doing, placing or making | 37,272 | +0.2 [-0.0, +0.4] | +1.0 [+0.6, +1.5] |
| walking or waiting | 58,163 | +0.1 [-0.1, +0.2] | +0.3 [+0.1, +0.5] |
| a life's first sleep, where one tires every 10 steps: all | 5,747 in 14 worlds | +47.2 [+12.6, +92.8] | +77.7 [+39.1, +127.4] |
| a life's first sleep, where one tires every 10 steps: no earlier life has woken there | 1,539 in 14 worlds | -13.1 [-79.3, +1.6] | +7.7 [+2.9, +28.5] |
| a life's first sleep, where one tires every 10 steps: 1 or 2 have | 1,541 in 11 worlds | +24.8 [-1.9, +81.0] | +65.5 [+28.3, +134.5] |
| a life's first sleep, where one tires every 10 steps: 3 or more have | 2,667 in 10 worlds | +94.9 [+39.8, +153.4] | +125.1 [+70.5, +179.7] |
| a life's first sleep, where one tires every 20 steps: all | 3,401 in 23 worlds | +0.8 [-4.1, +7.5] | +14.3 [+7.0, +22.7] |
| a life's first sleep, where one tires every 20 steps: no earlier life has woken there | 868 in 23 worlds | +6.2 [-11.3, +38.4] | +6.6 [+0.0, +14.4] |
| a life's first sleep, where one tires every 20 steps: 1 or 2 have | 913 in 17 worlds | -5.9 [-19.5, +7.7] | +16.1 [+1.9, +32.9] |
| a life's first sleep, where one tires every 20 steps: 3 or more have | 1,620 in 11 worlds | +1.6 [-4.2, +10.7] | +17.3 [+5.9, +32.5] |
| a life's first sleep, where one tires every 30 steps (as usual): all | 8,643 in 80 worlds | +11.8 [+6.6, +17.7] | -1.0 [-3.2, +1.1] |
| a life's first sleep, where one tires every 30 steps (as usual): no earlier life has woken there | 1,959 in 80 worlds | +21.4 [+10.2, +33.7] | -1.1 [-4.3, +1.4] |
| a life's first sleep, where one tires every 30 steps (as usual): 1 or 2 have | 3,956 in 62 worlds | +7.7 [+1.9, +14.7] | -0.5 [-3.7, +2.8] |
| a life's first sleep, where one tires every 30 steps (as usual): 3 or more have | 2,728 in 33 worlds | +10.9 [+3.5, +19.4] | -1.6 [-6.7, +2.7] |
| a life's first sleep, where one tires every 45 steps: all | 1,619 in 15 worlds | +26.3 [+2.3, +61.1] | +2.9 [-2.5, +9.5] |
| a life's first sleep, where one tires every 45 steps: no earlier life has woken there | 205 in 15 worlds | +93.9 [+23.2, +167.5] | -2.3 [-8.1, +4.5] |
| a life's first sleep, where one tires every 45 steps: 1 or 2 have | 1,016 in 12 worlds | +4.5 [-9.4, +27.6] | -0.3 [-7.8, +9.0] |
| a life's first sleep, where one tires every 45 steps: 3 or more have | 398 in 9 worlds | +47.2 [+11.8, +91.1] | +13.9 [+3.6, +20.6] |
| a life's first sleep, where one tires every 60 steps: all | 1,080 in 12 worlds | +93.4 [+56.0, +141.1] | +18.3 [+7.4, +30.9] |
| a life's first sleep, where one tires every 60 steps: no earlier life has woken there | 232 in 12 worlds | +151.5 [+78.8, +265.7] | +18.7 [+7.5, +37.7] |
| a life's first sleep, where one tires every 60 steps: 1 or 2 have | 392 in 11 worlds | +113.6 [+39.8, +239.6] | +14.4 [-5.3, +37.6] |
| a life's first sleep, where one tires every 60 steps: 3 or more have | 456 in 8 worlds | +46.5 [+23.9, +75.2] | +21.4 [+8.5, +33.7] |

| Nats, at a waking that pays (once in a life) | times | another world's past | asking nothing |
|---|---:|---:|---:|
| all | 590 | +0.60 [+0.44, +0.78] | -0.11 [-0.18, -0.04] |
| the borrowed world's player has already been paid in its present life | 308 | +1.03 [+0.80, +1.30] | -0.11 [-0.20, -0.02] |
| it hasn't | 282 | +0.13 [-0.00, +0.27] | -0.11 [-0.19, -0.02] |

**Claim 5 taken apart, after a fifth** (seen after the readings). What it costs the forecast of the next reward to ask something else, or with fields left blank

| Thousandths of a nat per such step | steps | without what came | without what surprised | without either | without the broken one | without its belief | without all of these |
|---|---:|---:|---:|---:|---:|---:|---:|
| asleep, late in a world | 18,286 | +1.2 [-0.1, +2.9] | +4.5 [+1.4, +8.2] | +5.3 [+1.7, +9.9] | +0.0 [-0.2, +0.3] | +12.6 [+4.1, +23.1] | +12.0 [+3.5, +22.6] |
| something that hits within 2 steps | 24,689 | -0.0 [-0.1, +0.1] | +0.2 [+0.0, +0.3] | +0.2 [+0.1, +0.3] | +0.0 [-0.0, +0.1] | -0.7 [-1.4, -0.1] | -0.7 [-1.4, -0.1] |
| doing, placing or making | 18,628 | +0.1 [+0.0, +0.2] | +0.1 [-0.0, +0.3] | +0.2 [+0.0, +0.3] | +0.0 [-0.0, +0.1] | +0.5 [+0.2, +0.9] | +0.5 [+0.2, +1.0] |
| walking or waiting | 29,009 | +0.0 [-0.0, +0.1] | -0.0 [-0.1, +0.1] | -0.0 [-0.1, +0.1] | -0.0 [-0.0, +0.0] | +0.1 [-0.0, +0.3] | +0.1 [-0.0, +0.3] |
| a life's first sleep, where one tires every 10 steps: all | 4,093 in 10 worlds | -1.2 [-13.2, +8.9] | +32.1 [+13.2, +57.5] | +21.5 [+1.8, +46.7] | -0.3 [-1.2, +0.3] | +80.0 [+33.7, +140.9] | +76.0 [+30.5, +137.2] |
| a life's first sleep, where one tires every 10 steps: no earlier life has woken there | 1,447 in 10 worlds | -16.8 [-102.4, -2.8] | -1.2 [-6.7, +6.0] | -18.6 [-113.8, -3.0] | -0.3 [-2.1, +0.8] | +14.3 [+4.4, +65.8] | +7.5 [+1.6, +38.1] |
| a life's first sleep, where one tires every 10 steps: 1 or 2 have | 952 in 7 worlds | -5.2 [-17.9, +7.9] | +48.7 [+25.2, +98.5] | +18.7 [+3.7, +59.9] | -0.6 [-2.5, +0.4] | +112.6 [+45.5, +211.0] | +106.4 [+40.3, +201.0] |
| a life's first sleep, where one tires every 10 steps: 3 or more have | 1,694 in 7 worlds | +14.4 [+3.9, +23.3] | +51.2 [+31.2, +73.9] | +57.3 [+34.8, +79.5] | -0.2 [-1.7, +1.0] | +117.8 [+59.3, +178.8] | +117.5 [+56.3, +181.4] |
| a life's first sleep, where one tires every 20 steps: all | 1,816 in 12 worlds | +0.6 [-4.7, +6.8] | +8.3 [+1.9, +17.0] | +7.4 [-0.9, +18.9] | -0.0 [-0.5, +0.5] | +25.0 [+12.7, +45.6] | +22.5 [+9.8, +43.4] |
| a life's first sleep, where one tires every 20 steps: no earlier life has woken there | 644 in 12 worlds | -3.0 [-8.9, +5.9] | +3.7 [-0.0, +11.0] | +0.3 [-5.6, +16.3] | -0.3 [-0.7, +0.9] | +22.8 [+7.4, +63.3] | +19.7 [+4.8, +60.1] |
| a life's first sleep, where one tires every 20 steps: 1 or 2 have | 525 in 9 worlds | -6.6 [-11.0, -1.6] | +9.1 [-4.5, +28.0] | +0.9 [-8.5, +12.0] | +0.0 [-0.8, +1.0] | +19.7 [+4.6, +38.6] | +15.4 [+0.4, +34.8] |
| a life's first sleep, where one tires every 20 steps: 3 or more have | 647 in 5 worlds | +10.0 [-0.4, +27.7] | +12.3 [+2.7, +29.1] | +19.7 [+2.4, +51.8] | +0.2 [-1.1, +1.5] | +31.6 [+16.2, +62.9] | +31.2 [+14.7, +63.0] |
| a life's first sleep, where one tires every 30 steps (as usual): all | 3,658 in 36 worlds | +0.4 [-2.1, +3.0] | -0.2 [-3.0, +2.1] | +0.7 [-2.8, +4.0] | +0.3 [-0.4, +1.0] | +1.2 [-2.5, +4.8] | +0.6 [-2.9, +4.0] |
| a life's first sleep, where one tires every 30 steps (as usual): no earlier life has woken there | 870 in 36 worlds | +4.0 [-0.3, +7.9] | -0.2 [-1.1, +0.8] | +3.6 [-0.4, +7.4] | +0.1 [-0.6, +0.7] | -1.2 [-4.0, +1.3] | +0.2 [-2.8, +1.9] |
| a life's first sleep, where one tires every 30 steps (as usual): 1 or 2 have | 1,607 in 26 worlds | -0.2 [-3.0, +2.4] | +0.3 [-3.6, +3.8] | +1.3 [-3.7, +6.3] | -0.3 [-1.3, +0.6] | +2.6 [-2.0, +8.1] | +0.9 [-3.5, +6.2] |
| a life's first sleep, where one tires every 30 steps (as usual): 3 or more have | 1,181 in 13 worlds | -1.4 [-8.0, +5.5] | -1.0 [-7.8, +4.4] | -2.2 [-11.2, +6.4] | +1.3 [-0.8, +3.6] | +0.9 [-12.0, +10.4] | +0.4 [-12.1, +9.5] |
| a life's first sleep, where one tires every 45 steps: all | 676 in 8 worlds | +4.7 [-4.0, +14.0] | -2.7 [-7.3, +0.9] | +5.1 [-5.4, +16.5] | +0.0 [-0.6, +0.6] | -9.1 [-20.9, -0.8] | -7.7 [-18.7, +0.2] |
| a life's first sleep, where one tires every 45 steps: no earlier life has woken there | 122 in 8 worlds | +16.0 [-1.4, +29.6] | +0.7 [-6.8, +7.1] | +17.0 [-7.1, +35.1] | -0.6 [-1.4, -0.0] | -22.7 [-38.1, -7.1] | -16.1 [-31.6, -2.1] |
| a life's first sleep, where one tires every 45 steps: 1 or 2 have | 216 in 6 worlds | +1.0 [-3.0, +6.4] | -4.8 [-9.0, -1.9] | -0.6 [-6.6, +6.9] | +1.0 [-0.6, +3.6] | -6.2 [-23.8, +3.5] | -5.7 [-23.0, +4.3] |
| a life's first sleep, where one tires every 45 steps: 3 or more have | 338 in 5 worlds | +3.0 [-9.7, +18.0] | -2.6 [-10.1, +1.6] | +4.4 [-11.1, +22.8] | -0.4 [-1.2, +1.1] | -6.0 [-15.3, +1.8] | -5.9 [-13.8, +1.2] |
| a life's first sleep, where one tires every 60 steps: all | 544 in 6 worlds | -5.3 [-10.4, +0.3] | -2.2 [-7.1, +0.7] | -4.0 [-11.6, +1.6] | -1.5 [-2.1, -0.8] | -6.8 [-19.0, +2.1] | -4.4 [-18.0, +5.7] |
| a life's first sleep, where one tires every 60 steps: no earlier life has woken there | 128 in 6 worlds | -1.5 [-5.6, +4.1] | +0.0 [-2.2, +3.1] | -0.3 [-3.6, +3.7] | -0.9 [-2.4, +0.4] | -16.8 [-50.0, -3.1] | -14.3 [-47.7, +0.2] |
| a life's first sleep, where one tires every 60 steps: 1 or 2 have | 210 in 6 worlds | -3.4 [-13.9, +2.4] | +0.2 [-9.0, +8.9] | -1.6 [-14.0, +5.1] | -3.1 [-6.5, -1.3] | -0.5 [-28.4, +15.1] | +3.2 [-25.8, +18.6] |
| a life's first sleep, where one tires every 60 steps: 3 or more have | 206 in 3 worlds | -9.6 [-26.9, -4.0] | -6.1 [-26.0, +1.4] | -8.8 [-38.8, -3.6] | -0.2 [-1.7, +1.0] | -6.9 [-28.6, -4.0] | -5.9 [-29.6, -2.5] |

| Nats, at a waking that pays (once in a life) | times | without what came | without what surprised | without either | without the broken one | without its belief | without all of these |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 294 | +0.03 [-0.02, +0.07] | -0.12 [-0.17, -0.08] | -0.06 [-0.11, +0.00] | +0.00 [-0.00, +0.01] | -0.29 [-0.37, -0.22] | -0.26 [-0.34, -0.19] |

**Claim 2, the search for better weights,** after a fifth (as printed by `exam.py`)

```
the motor: misses, in %: chosen on half of the worlds (64.3 there), read on the others: 72.5 -> 74.5; turned {'look': 3.0, 'sharp': 1.5, 'moved': 1.5}
the motor: misses, in %: chosen on half of the worlds (68.6 there), read on the others: 67.9 -> 69.0; turned {'light': -3.0, 'fresh': -1.5}
the motor: misses, in %: with its own weights 70.2, with the best found 71.8; 200 s
the world: error, in % of what it is: chosen on half of the worlds (94.4 there), read on the others: 100.0 -> 99.4; turned {'light': -1.5, 'command': -3.0, 'told': -1.5, 'belief': -1.5, 'broken': -3.0, 'fresh': 1.5}; {'out of view': 105.7, 'earlier life': 95.6, 'revised': 96.9}
the world: error, in % of what it is: chosen on half of the worlds (95.8 there), read on the others: 100.0 -> 100.2; turned {'moved': 1.5, 'command': -3.0, 'broken': -3.0, 'fresh': 1.5}; {'out of view': 96.1, 'earlier life': 100.0, 'revised': 104.5}
the world: error, in % of what it is: with its own weights 100.0, with the best found 99.8; 208 s
```
