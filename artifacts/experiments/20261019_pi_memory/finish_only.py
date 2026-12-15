"""Finish the existing memory measurements; never start stochastic training."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'artifacts/eda/pi_memory_v1'
CONTRACT = ROOT / 'artifacts/experiments/20261019_pi_stochastic/QUEUE_CONTRACT.json'


def stamp(**items):
    print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(), **items)), flush=True)


def check_contract():
    contract = json.loads(CONTRACT.read_text())
    for name, expected in contract['source_sha256'].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Source identity changed: {name}')
    return len(contract['source_sha256'])


def gpu_python_processes():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid',
                             '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, check=True)
    busy = []
    for row in result.stdout.splitlines():
        try:
            pid = int(row.strip())
            command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (ValueError, FileNotFoundError, PermissionError):
            continue
        if any(term in command for term in ('python', 'torchrun', 'train_')):
            busy.append(dict(pid=pid, command=command[:300]))
    return busy


def run(script):
    check_contract()
    stamp(stage='starting_frozen_measurement', script=script)
    with (HERE / f'{script.removesuffix(".py")}.completion.log').open('a') as output:
        subprocess.run([str(ROOT / '.venv/bin/python'), str(HERE / script)],
                       cwd=ROOT, check=True, stdout=output, stderr=subprocess.STDOUT,
                       env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '4'})


def main():
    stamp(stage='waiting_for_memory_schedule', verified_sources=check_contract())
    while not (OUT / 'schedule.json').exists():
        state = subprocess.run(['systemctl', '--user', 'show',
                                'codex-pi-memory-20261019.service',
                                '--property=ActiveState', '--value'],
                               text=True, capture_output=True, check=True).stdout.strip()
        if state not in ('active', 'activating'):
            raise RuntimeError('Memory service stopped without a completed schedule; inspect preserved logs.')
        time.sleep(45)
    assert json.loads((OUT / 'schedule.json').read_text())['complete']
    busy = gpu_python_processes()
    if busy:
        stamp(stage='waiting_for_other_GPU_processes', processes=busy)
    while busy:
        time.sleep(45)
        busy = gpu_python_processes()
    if not (OUT / 'finished.json').exists():
        run('finish_gpu.py')
    assert json.loads((OUT / 'finished.json').read_text())['native_and_belief_measurements_complete']
    run('secondary_cpu.py')
    stamp(stage='memory_measurements_complete_generator_study_held')


if __name__ == '__main__':
    main()
