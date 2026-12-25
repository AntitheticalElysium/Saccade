#!/usr/bin/env bash
# Second pass after run_all.sh: the runs whose first attempt failed for a scripting reason (Newton camera visibility
# and graph capture, the Isaac Sim 6.2 camera API, the heightfield range for seeds > 0), and OV RTX launched without
# the benchmark's CUDA_VISIBLE_DEVICES (OV RTX warns that it can crash with it set; it did, 3 s after start).
set -u
cd "$(dirname "$0")"
S=~/.cache/sims
L=$S/IsaacLab
step() {
  local name=$1 t=$2; shift 2
  echo "== $name $(date +%T)"
  timeout "$t" "$@" > "run/log_$name.txt" 2>&1
  echo "   exit $? $(date +%T)"
}
export MUJOCO_GL=egl OMNI_KIT_ACCEPT_EULA=YES PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step newton2        900 $S/IsaacLab/.venv/bin/python bench_newton.py
step isaacsim2_128 1500 $S/IsaacLab/.venv-isaacsim/bin/python bench_isaacsim.py
step mujoco_procs2  900 $S/mujoco-venv/bin/python bench_mujoco.py procs
for n in 16 64; do
  step "ovrtx_constant_diffuse_$n" 900 env -u CUDA_VISIBLE_DEVICES \
    LD_PRELOAD=$L/.venv/lib/python3.12/site-packages/ovrtx/bin/plugins/omni.client.lib/libomniclient.so \
    OVRTX_rtx_post_tonemap_op=0 OVRTX_rtx_minimal_useMinimalPipeline=1 \
    $L/.venv/bin/python $L/scripts/benchmarks/runtime.py --task Isaac-RenderBenchmark-Franka-Cabinet --num_envs $n \
    --warmup_steps 0 --num_steps 30 --output_path $PWD/run/ovrtx_$n presets=ovrtx_renderer,simple_shading_constant_diffuse
done
echo "== done $(date +%T)"
