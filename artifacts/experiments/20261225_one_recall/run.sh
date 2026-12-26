#!/bin/bash
# run.sh craftax|maze fit | read SPLIT      (the pasts come from ../20261225_recall_panel/gather.py)
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/../20261225_recall_panel:$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec ../../../.venv/bin/python -P askers.py "$@"
