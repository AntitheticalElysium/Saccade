# Frozen-world measurements

Rows refer to physical archived cells on the 16 high-load games, except for the separately labelled 32-game camera test. The primary pixel comparison scores 341 target cell occurrences with shared images, fixations and diffusion draws. Subgroup counts are given separately. Intervals resample episodes. The two training seeds share a starting world.

## Correcting the lookup or the write address

| Writer | Training seed | Both clean | Clean donor, corrupt binding | Corrupt donor, clean binding | Both corrupt |
| --- | --- | --- | --- | --- | --- |
| ridge | 73034 | 0.01215 | 0.01304 | 0.02362 | 0.02499 |
| ridge | 94673 | 0.01124 | 0.01260 | 0.02244 | 0.02342 |
| mub_min | 73034 | 0.00877 | 0.01075 | 0.02568 | 0.02948 |
| mub_min | 94673 | 0.00934 | 0.01188 | 0.02506 | 0.02931 |


| Writer | Training seed | Restore donor selection alone, vs both corrupt | Restore binding alone, vs both corrupt |
| --- | --- | --- | --- |
| ridge | 73034 | -47.8% [-70.0, -11.0] | -5.5% [-30.4, +23.1] |
| ridge | 94673 | -46.2% [-68.8, -6.0] | -4.2% [-26.8, +23.2] |
| mub_min | 73034 | -63.5% [-78.5, -36.3] | -12.9% [-40.4, +21.8] |
| mub_min | 94673 | -59.5% [-77.1, -29.6] | -14.5% [-44.8, +20.3] |


## Swapping the bank on the same slow model

| Fixed slow weights | Training seed | Compact vs ridge, clean | Compact vs ridge, corrupt |
| --- | --- | --- | --- |
| ridge | 73034 | -23.4% [-38.8, -11.8] | +15.8% [+1.2, +35.6] |
| mub_min | 73034 | -23.1% [-40.1, -10.5] | +17.7% [+3.0, +37.7] |
| ridge | 94673 | -18.0% [-36.0, -5.0] | +15.0% [-4.2, +40.4] |
| mub_min | 94673 | -18.6% [-36.1, -6.0] | +19.6% [+4.3, +43.2] |


## Read-dose intervention

| Bank, slow weights, seed and input condition | Cells | Count | Mean squared injected feature norm | Empty | Quarter | Half | Intact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mub_min-mub_min-73034-0-0 | archive | 341 | 530.91 | 0.01335 | 0.01047 | 0.00920 | 0.00877 |
| mub_min-mub_min-73034-0-0 | donor_right | 341 | 530.91 | 0.01335 | 0.01047 | 0.00920 | 0.00877 |
| mub_min-mub_min-73034-1-1 | archive | 341 | 436.55 | 0.01336 | 0.01329 | 0.01447 | 0.02953 |
| mub_min-mub_min-73034-1-1 | donor_right | 32 | 528.30 | 0.01450 | 0.00984 | 0.00764 | 0.00425 |
| mub_min-mub_min-73034-1-1 | donor_wrong | 285 | 463.01 | 0.01378 | 0.01423 | 0.01588 | 0.03429 |
| mub_min-mub_min-73034-1-1 | wrong_different | 139 | 492.14 | 0.01915 | 0.02201 | 0.02667 | 0.06520 |
| mub_min-ridge-73034-0-0 | archive | 341 | 530.74 | 0.01341 | 0.01089 | 0.00976 | 0.00935 |
| mub_min-ridge-73034-0-0 | donor_right | 341 | 530.74 | 0.01341 | 0.01089 | 0.00976 | 0.00935 |
| mub_min-ridge-73034-1-1 | archive | 341 | 436.01 | 0.01341 | 0.01341 | 0.01467 | 0.02894 |
| mub_min-ridge-73034-1-1 | donor_right | 32 | 524.97 | 0.01522 | 0.01068 | 0.00840 | 0.00596 |
| mub_min-ridge-73034-1-1 | donor_wrong | 285 | 462.74 | 0.01372 | 0.01422 | 0.01599 | 0.03334 |
| mub_min-ridge-73034-1-1 | wrong_different | 139 | 493.78 | 0.01886 | 0.02196 | 0.02685 | 0.06321 |
| ridge-ridge-73034-0-0 | archive | 341 | 470.54 | 0.01341 | 0.01156 | 0.01115 | 0.01214 |
| ridge-ridge-73034-0-0 | donor_right | 341 | 470.54 | 0.01341 | 0.01156 | 0.01115 | 0.01214 |
| ridge-ridge-73034-1-1 | archive | 341 | 373.33 | 0.01342 | 0.01348 | 0.01450 | 0.02499 |
| ridge-ridge-73034-1-1 | donor_right | 32 | 431.25 | 0.01523 | 0.01293 | 0.01049 | 0.00663 |
| ridge-ridge-73034-1-1 | donor_wrong | 285 | 398.26 | 0.01373 | 0.01406 | 0.01555 | 0.02854 |
| ridge-ridge-73034-1-1 | wrong_different | 139 | 406.55 | 0.01888 | 0.02136 | 0.02559 | 0.05311 |


## Causal repair on the actual pixel test

| Writer, seed and recovery policy | Pixel MSE | vs silent dropout | vs clean motion |
| --- | --- | --- | --- |
| mub_min-73034-observed | 0.00897 | -69.6% [-84.0, -42.7] | +2.3% [+0.2, +7.1] |
| mub_min-73034-prior | 0.02142 | -27.3% [-74.8, +28.4] | +144.3% [+0.3, +391.7] |
| mub_min-94673-observed | 0.00955 | -67.4% [-82.9, -40.3] | +2.2% [-0.8, +6.4] |
| mub_min-94673-prior | 0.02309 | -21.2% [-73.8, +41.0] | +147.1% [+1.1, +388.6] |
| ridge-73034-observed | 0.01231 | -50.8% [-72.2, -13.5] | +1.3% [-1.1, +4.6] |
| ridge-73034-prior | 0.01844 | -26.2% [-61.9, +14.7] | +51.8% [-0.4, +139.6] |
| ridge-94673-observed | 0.01136 | -51.5% [-71.3, -16.6] | +1.1% [-1.5, +4.9] |
| ridge-94673-prior | 0.01866 | -20.3% [-58.5, +18.0] | +66.1% [-0.3, +166.4] |


## Frame-to-frame visual camera registration

All matches in this table are to recorded motion, including the deliberate held-pose intervention. The separate camera-stats receipt also compares to the actual supplied constant pose in that intervention.

| Writer/seed | Condition | Readout | Scored | Matches recorded motion | Moved correctly | Stayed on blocked commands |
| --- | --- | --- | --- | --- | --- | --- |
| mub_min_73034 | real | token | 1024/1024 | 1019/1024 | 446/446 | 88/89 |
| mub_min_73034 | real | terrain | 1024/1024 | 1024/1024 | 446/446 | 89/89 |
| mub_min_73034 | real | both_confident | 1005/1024 | 1005/1005 | 446/446 | 85/85 |
| mub_min_73034 | supplied | token | 2048/2048 | 1885/2048 | 781/892 | 134/178 |
| mub_min_73034 | supplied | terrain | 2048/2048 | 1890/2048 | 780/892 | 134/178 |
| mub_min_73034 | supplied | both_confident | 2009/2048 | 1862/2009 | 778/880 | 133/177 |
| mub_min_73034 | held_pose | token | 2048/2048 | 1764/2048 | 677/892 | 124/178 |
| mub_min_73034 | held_pose | terrain | 2048/2048 | 1771/2048 | 677/892 | 124/178 |
| mub_min_73034 | held_pose | both_confident | 1976/2048 | 1725/1976 | 663/853 | 123/177 |
| ridge_73034 | real | token | 1024/1024 | 1019/1024 | 446/446 | 88/89 |
| ridge_73034 | real | terrain | 1024/1024 | 1024/1024 | 446/446 | 89/89 |
| ridge_73034 | real | both_confident | 1005/1024 | 1005/1005 | 446/446 | 85/85 |
| ridge_73034 | supplied | token | 2048/2048 | 1873/2048 | 764/892 | 137/178 |
| ridge_73034 | supplied | terrain | 2048/2048 | 1876/2048 | 765/892 | 138/178 |
| ridge_73034 | supplied | both_confident | 1992/2048 | 1841/1992 | 757/867 | 135/175 |
| ridge_73034 | held_pose | token | 2048/2048 | 1759/2048 | 680/892 | 125/178 |
| ridge_73034 | held_pose | terrain | 2048/2048 | 1767/2048 | 678/892 | 125/178 |
| ridge_73034 | held_pose | both_confident | 1946/2048 | 1711/1946 | 662/838 | 121/173 |
