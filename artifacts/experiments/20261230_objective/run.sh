#!/usr/bin/env bash
# One foreground invocation. No auto-restart, no full-training option.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
mkdir -p "$here/run"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MALLOC_ARENA_MAX=2 TRITON_CACHE_AUTOTUNING=1
kind=$1
name=$2
shift 2
[[ $name == *.py && $name != */* && -f "$here/$name" ]] || exit 96
if [[ $kind = gpu ]]; then
    exec 9>"$here/run/device.lock"
    flock -n 9 || exit 93
fi
exec bash "$here/../20261226_query_speed/run.sh" "$kind" maze "../20261230_objective/$name" "$@"
