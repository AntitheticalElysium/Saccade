#!/usr/bin/env bash
# The processor tests, politely and under 4 GB: bash run_tests.sh [WORDS]    (pytest's -k; without: all of them). Their files go to the disk, and away afterwards: /tmp is memory here
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES= MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze OMP_NUM_THREADS=5 JAX_PLATFORMS=cpu MALLOC_ARENA_MAX=2
files=$(mktemp -d ~/.cache/aw16-test-XXXXXX)
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 19 ../../../.venv/bin/python -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider --basetemp "$files/t" test_aw16.py --durations=5 -rP -k "${1:-test}" 2>&1 \
    | /usr/bin/grep -v -E '^\{"update"|warn|Docs|^$|===== warnings|determinism|torch.autocast\("cuda"|^test_aw16.py::'
rm -r "$files"
