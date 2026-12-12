"""Detached Conv-Adapter, FreqFiT, LKA queue. Wait for five idle GPUs, then run the saved plan."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

JOB = Path(__file__).resolve().parent
child = None


def now():
    return datetime.now(timezone.utc).isoformat()


def status(state, **details):
    record = {"state": state, "updated_at": now(), "queue_pid": os.getpid(), **details}
    temporary = JOB / 'status.tmp'
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(JOB / 'status.json')
    print(json.dumps(record), flush=True)


def stop(signum, frame):
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    status('stopped', signal=signum)
    raise SystemExit(128 + signum)


def idle_gpus():
    listing = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, timeout=30)
    active = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True, timeout=30)
    occupied = set(active.splitlines())
    result = []
    for row in csv.reader(listing.splitlines()):
        index, uuid, memory, utilization = (value.strip() for value in row)
        if uuid not in occupied and int(memory) < 512 and int(utilization) < 10:
            result.append({'index': int(index), 'uuid': uuid})
    return sorted(result, key=lambda gpu: gpu['index'])


def main():
    global child
    if (JOB / 'CANCELLED.json').exists():
        print('This queue was cancelled; see CANCELLED.json.', flush=True)
        return 0
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    config = json.loads((JOB / 'launch.json').read_text())
    if not (JOB / 'preflight.json').exists():
        raise RuntimeError('Successful preflight is required before queue launch')
    while True:
        free = idle_gpus()
        if len(free) >= 5:
            selected = free[:5]
            break
        status('waiting_for_gpus', required_gpus=5, idle_gpu_indices=[gpu['index'] for gpu in free],
               poll_seconds=60, methods=config['methods'])
        time.sleep(60)
    env = os.environ.copy()
    env.update(config['environment'])
    env['CUDA_VISIBLE_DEVICES'] = ','.join(gpu['uuid'] for gpu in selected)
    (JOB / 'gpu_assignment.json').write_text(json.dumps(selected, indent=2))
    command = [*config['benchmark_command'], '--run']
    with (JOB / 'logs' / 'training.log').open('a', buffering=1) as log:
        child = subprocess.Popen(command, cwd=config['repository'], env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        status('running', benchmark_pid=child.pid, physical_gpu_indices=[gpu['index'] for gpu in selected],
               logical_gpu_ids=[0, 1, 2, 3, 4], seeds=[0, 1, 2, 3, 4], methods=config['methods'])
        code = child.wait()
    # Collect whatever completed even if a later method failed.
    with (JOB / 'logs' / 'training.log').open('a') as log:
        subprocess.run([config['benchmark_command'][0], config['benchmark_command'][1],
                        '--output-dir', str(JOB / 'experiments'), '--collect'],
                       cwd=config['repository'], env=env, stdout=log, stderr=subprocess.STDOUT)
    status('completed' if code == 0 else 'failed', returncode=code,
           physical_gpu_indices=[gpu['index'] for gpu in selected])
    return code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        status('failed', error=str(error))
        raise
