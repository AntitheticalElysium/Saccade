#!/usr/bin/env bash
# bash run_tests.sh [WORDS]         on the processor, politely and under 4 GB (WORDS: pytest's -k; without, all of them, in four parts one after the other: what one has used is then given back)
# bash run_tests.sh card [WORDS]    on the card, if nothing else is there (Codex's guard)
# Their files go to the disk, and away afterwards: /tmp is memory here. It ends with an error if any test failed or didn't finish
cd "$(dirname "$0")"
where=cpu; [ "${1:-}" = card ] && { where=gpu; shift; }
export CUDA_VISIBLE_DEVICES= MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze OMP_NUM_THREADS=5 JAX_PLATFORMS=cpu MALLOC_ARENA_MAX=2
live="living or watching_leaves" train="nobody_watched or own_games" play="plays or exam or instruction_alone"
[ $# -gt 0 ] && parts=("$1") || parts=("not ($live or $train or $play)" "$live" "$train" "$play")
bad=0
for part in "${parts[@]}"; do
    files=$(mktemp -d ~/.cache/aw16-test-XXXXXX)
    printf 'import sys, pytest\nsys.exit(pytest.main(sys.argv[1:]))\n' > "$files/go.py"
    if [ $where = cpu ]; then go=(-p MemoryMax=4G -p MemorySwapMax=0 nice -n 19 ../../../.venv/bin/python "$files/go.py")
    else unset CUDA_VISIBLE_DEVICES; go=(-p MemoryMax=10G -p MemorySwapMax=0 bash ../20261226_query_speed/run.sh gpu maze "../../../../../../../../$files/go.py"); fi
    systemd-run --user --scope -q "${go[@]}" -q -c /dev/null --rootdir "$PWD" -p no:cacheprovider --basetemp "$files/t" "$PWD/test_aw16.py" --durations=3 -rP -k "$part" > "$files/told" 2>&1 || { bad=1; echo "FAILED OR CUT SHORT: $part"; }
    grep -v -E '^\{"update"|warn|Docs|^$|===== warnings|determinism|torch.autocast\("cuda"|^test_aw16.py::' "$files/told"
    grep -E "[0-9]+ (passed|failed)" "$files/told"
    rm -r "$files"
done
exit $bad
