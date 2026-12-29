#!/usr/bin/env bash
# No queueing. Check before each bounded test. Use the same idle-card guard as the AP1.6 runs.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
exec 9>"$here/../20261229_spatial_learning/run/device.lock"
flock -n 9 || exit 93
# A separate recent marker can be set by another task, so include the service check too.
jobs=$(systemctl --user --no-pager list-units --state=running --no-legend --plain | awk '{print $1}')
if grep -E '^saccade-.*(ap16|aw16|watch-only|eight|motor|dream|plan|maze)' <<< "$jobs";then
  echo 'The other maze experiments are still active'
  exit 91
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8 SACCADE_SPACE_DEV=isolated TRITON_CACHE_AUTOTUNING=1 MALLOC_ARENA_MAX=2
entry=$1
shift
case "$entry" in
  *.py) ;;
  *) exit 96;;
esac
[[ $entry != */* && -f "$here/$entry" ]] || exit 97
exec bash "$here/../20261226_query_speed/run.sh" gpu maze "../20261230_mamba_space/$entry" "$@"
