# Evaluation dependency check, before any new reader fit or score

The fixed virtual environment has no scikit-learn. The unrun corrected scoring
script therefore reuses the repository's existing tie-aware `auc_tie` and
threshold-grouped `grouped_ap` functions by AST extraction, without importing or
executing other campaign code. Their exact source hashes enter the score result.
Checks cover equal-score permutations, a pairwise AUROC identity, and a known
mixed-tie AP value. This changes no endpoint, reader, threshold, qualification,
training source or model. Native counter AUROC/AP remains a secondary ranking
diagnostic, not calibrated event probability. No package installation is needed.

All four corrected continuation arms have completed their fixed 1000 updates.
The original failed reference gate and invalid uncentered attempt remain
preserved. The new extraction and common readers use the already fixed
FOLLOWTHROUGH_EVAL_DETAILS.md; no result-based endpoint selection occurs.
