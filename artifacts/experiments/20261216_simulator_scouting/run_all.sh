#!/usr/bin/env bash
# Every GPU measurement of the scouting arm, one after another so none disturbs another. Logs: run/log_<part>.txt
set -u
cd "$(dirname "$0")"
S=~/.cache/sims
mkdir -p run
step() {  # name, timeout seconds, command...
  local name=$1 t=$2; shift 2
  echo "== $name $(date +%T)"
  timeout "$t" "$@" > "run/log_$name.txt" 2>&1
  echo "   exit $? $(date +%T)"
}
export MUJOCO_GL=egl OMNI_KIT_ACCEPT_EULA=YES PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step mujoco_cpu      600 $S/mujoco-venv/bin/python bench_mujoco.py cpu
step mujoco_procs    900 $S/mujoco-venv/bin/python bench_mujoco.py procs
step mujoco_warp     900 $S/mujoco-venv/bin/python bench_mujoco.py warp
step mujoco_shadow   600 $S/mujoco-venv/bin/python bench_mujoco.py warp_shadow
step lekiwi_warp     600 $S/mujoco-venv/bin/python bench_lekiwi.py warp
step newton          900 $S/IsaacLab/.venv/bin/python bench_newton.py
for r in newton_lbvh_lbvh ovrtx_constant_diffuse_newpipe ovrtx_full_mdl_newpipe; do
  for n in 16 64; do
    step "isaaclab_${r}_${n}" 900 $S/IsaacLab/.venv/bin/python $S/IsaacLab/scripts/benchmarks/benchmark_renderer.py \
      --num_envs $n --resolution 128 --num_frames 20 --json -s $r
  done
done
step isaacsim_128   1500 $S/IsaacLab/.venv-isaacsim/bin/python bench_isaacsim.py
step genesis        1200 $S/genesis-venv/bin/python bench_genesis.py
echo "== done $(date +%T)"
