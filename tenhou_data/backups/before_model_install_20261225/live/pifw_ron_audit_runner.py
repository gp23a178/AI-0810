"""Bound only this offline audit child; never terminate unrelated processes."""
import os
from pathlib import Path
import subprocess
import sys
import time

env = os.environ.copy()
env.update(MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='131072',
           OPENBLAS_NUM_THREADS='1', TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1')
child = subprocess.Popen([sys.executable, '-B', 'pifw_ron_arrow_audit.py', *sys.argv[1:]], env=env)
try:
    while child.poll() is None:
        info = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
        if info['MemTotal']-info['MemAvailable'] > 4*1024*1024:
            child.terminate()
            print('Stopped audit child: 4 GiB non-reclaimable guest-memory guard', flush=True)
            sys.exit(75)
        time.sleep(2)
finally:
    if child.poll() is None:
        child.terminate()
sys.exit(child.returncode)
