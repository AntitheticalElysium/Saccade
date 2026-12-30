#!/bin/bash
cd "$(dirname "$0")/../../.." && exec env MAMBA_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 SPEED_WORLD=maze nice -n 10 .venv/bin/python "artifacts/experiments/20261231_path_from_movement/$1" "${@:2}"
