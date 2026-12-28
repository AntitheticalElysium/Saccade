#!/usr/bin/env bash
# bash run_tests.sh [WORDS]         on the processor, politely and under 4 GB (WORDS: pytest's -k; without, all of them)
# bash run_tests.sh card [WORDS]    on the card, if nothing else is there (Codex's guard)
# Their files go to the disk, and away afterwards: /tmp is memory here
cd "$(dirname "$0")"
where=cpu; [ "${1:-}" = card ] && { where=gpu; shift; }
files=$(mktemp -d ~/.cache/aw16-test-XXXXXX)
args=(-q -c /dev/null --rootdir "$PWD" -p no:cacheprovider --basetemp "$files/t" "$PWD/test_aw16.py" --durations=5 -rP -k "${1:-test}")
printf 'import sys, pytest\nsys.exit(pytest.main(sys.argv[1:]))\n' > "$files/go.py"
export CUDA_VISIBLE_DEVICES= MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze OMP_NUM_THREADS=5 JAX_PLATFORMS=cpu MALLOC_ARENA_MAX=2
if [ $where = cpu ]; then run=(systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 19 ../../../.venv/bin/python "$files/go.py")
else unset CUDA_VISIBLE_DEVICES; run=(systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 bash ../20261226_query_speed/run.sh gpu maze "../../../../../../../../$files/go.py"); fi
"${run[@]}" "${args[@]}" 2>&1 | grep -v -E '^\{"update"|warn|Docs|^$|===== warnings|determinism|torch.autocast\("cuda"|^test_aw16.py::'
rm -r "$files"
