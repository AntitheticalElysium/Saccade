#!/usr/bin/env bash
# bash run_tests.sh [WORDS]         on the processor, on two threads and under 4 GB (WORDS: pytest's -k)
# bash run_tests.sh card [WORDS]    on the card, if nothing else is there (Codex's guard)
# Their files go to the disk, and away afterwards: /tmp is memory here
cd "$(dirname "$0")"
where=cpu; [ "${1:-}" = card ] && { where=gpu; shift; }
export CUDA_VISIBLE_DEVICES= MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu MALLOC_ARENA_MAX=2
files=$(mktemp -d ~/.cache/dream-test-XXXXXX)
printf 'import sys, pytest\nsys.exit(pytest.main(sys.argv[1:]))\n' > "$files/go.py"
if [ $where = cpu ]; then go=(-p MemoryMax=4G -p MemorySwapMax=0 nice -n 19 ../../../.venv/bin/python "$files/go.py")
else unset CUDA_VISIBLE_DEVICES; go=(-p MemoryMax=10G -p MemorySwapMax=0 bash ../20261226_query_speed/run.sh gpu maze "../../../../../../../../$files/go.py"); fi
bad=0
systemd-run --user --scope -q "${go[@]}" -q -c /dev/null --rootdir "$PWD" -p no:cacheprovider --basetemp "$files/t" "$PWD/test_dream.py" --durations=4 -rP -k "${1:-test}" > "$files/told" 2>&1 || bad=1
grep -v -E 'warn|Docs|^$|===== warnings|determinism|torch.autocast\("cuda"|^test_dream.py::' "$files/told"
rm -r "$files"
exit $bad
