# Craftax: the readings

Made by `results.py` from what the judges saved; 95% intervals, whole worlds drawn again.

**Claim 1, after a fifth of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory

| Cells | How many | New / today's, with memory | the same, without | Without memory: new | today's | New / today's, drawn from pure noise |
|---|---:|---:|---:|---:|---:|---:|
| in view | 308,745 | 0.918 [0.909, 0.928] | 0.872 [0.861, 0.883] | 1.22 [1.19, 1.26]× | 1.29 [1.25, 1.32]× | 0.883 [0.871, 0.896] |
| out of view | 25,541 | 0.875 [0.832, 0.918] | 0.896 [0.882, 0.910] | 30.81 [28.39, 33.36]× | 30.09 [27.62, 32.86]× | 0.846 [0.790, 0.906] |
| earlier life | 17,023 | 1.083 [0.937, 1.240] | 0.919 [0.905, 0.932] | 6.92 [5.63, 8.86]× | 8.15 [6.79, 10.09]× | 1.099 [0.986, 1.211] |
| revised | 6,335 | 0.892 [0.802, 0.984] | 1.059 [1.044, 1.074] | 15.90 [13.91, 18.35]× | 13.39 [11.94, 15.16]× | 1.018 [0.911, 1.126] |
| never seen | 1,437 | 0.903 [0.842, 0.966] | 0.970 [0.923, 1.016] | 1.01 [0.96, 1.07]× | 0.94 [0.88, 0.99]× | 0.879 [0.813, 0.945] |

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

**The motor's habit, after a fifth** (seen after the readings; awake only). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else

|  | old memory: it repeats | old memory: right, best is to repeat (301) | old memory: right, best is another (1,151) | recent will do: it repeats | recent will do: right, best is to repeat (1,634) | recent will do: right, best is another (4,128) |
|---|---:|---:|---:|---:|---:|---:|
| what is best | 20.7 |  |  | 28.4 |  |  |
| as it is | 33.8 [30.6, 37.3] | 72.4 [66.4, 78.6] | 25.0 [22.3, 27.8] | 40.1 [37.7, 42.3] | 90.1 [88.5, 91.7] | 54.0 [52.1, 56.1] |
| another world's | 34.0 [31.2, 37.2] | 70.4 [64.9, 76.5] | 21.0 [18.3, 23.7] | 41.2 [38.8, 43.4] | 89.1 [87.5, 90.7] | 48.3 [46.4, 50.2] |
| none | 28.9 [26.2, 32.1] | 62.5 [56.5, 68.7] | 24.1 [20.9, 27.2] | 35.6 [33.4, 37.7] | 79.3 [77.3, 81.2] | 50.2 [48.2, 52.2] |
| last 64 steps | 32.2 [29.1, 35.7] | 70.4 [64.0, 77.1] | 25.2 [22.4, 27.9] | 38.9 [36.6, 41.1] | 88.7 [87.1, 90.2] | 54.8 [52.8, 56.8] |

**What each asker's questions lean on,** in % of a question: at the start, after a fifth

| Asker | look | sharp | light | moved | command | told | belief | came | surprised | broken | where | stood | sharpness | recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the denoiser: start | 11 | 9 | 12 | 9 | 7 | 7 | 7 | 11 | 12 | 16 |  |  |  |  |
| the denoiser: after a fifth | 40 | 17 | 10 | 6 | 5 | 3 | 4 | 7 | 5 | 3 |  |  | 30.9 | 2.31 |
| Mamba: start |  |  | 7 | 16 | 10 | 9 | 12 | 5 | 19 | 23 |  |  |  |  |
| Mamba: after a fifth |  |  | 6 | 17 | 8 | 12 | 21 | 6 | 21 | 10 |  |  | 22.0 | 0.41 |
| the motor: start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | 8 | 9 | 10 |  |  |
| the motor: after a fifth | 8 | 10 | 5 | 8 | 16 | 6 | 7 | 6 | 4 | 3 | 12 | 14 | 15.6 | 0.53 |

**Claim 4, updates 1 to 5000.** Of what an asker's own steps on the shared key gain it, how much another's steps undo, in % (less than nothing: they help)

| Whose gain | undone by the denoiser | undone by Mamba | undone by the motor | how hard it pulls (root of its own gain) |
|---|---:|---:|---:|---:|
| the denoiser |  | -0.0 [-0.5, 0.4] | -5.8 [-14.5, 1.7] | 1.8 |
| Mamba | -0.0 [-0.1, 0.2] |  | -6.9 [-30.2, 20.5] | 3.8 |
| the motor | -0.0 [-0.1, 0.0] | -0.1 [-0.6, 0.2] |  | 31 |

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
