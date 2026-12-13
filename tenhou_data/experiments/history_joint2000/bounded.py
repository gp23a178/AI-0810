"""Resource guard for this experiment's child process only."""
import os
from pathlib import Path
import subprocess
import signal
import sys
import time

directory = Path(__file__).resolve().parent
env = os.environ.copy()
env.update(MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='131072', OPENBLAS_NUM_THREADS='1',
           TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1')
child = subprocess.Popen([sys.executable, '-B', str(directory/sys.argv[1]), *sys.argv[2:]], env=env, start_new_session=True)
try:
    while child.poll() is None:
        info = {l.split(':')[0]: int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()}
        if info['MemTotal']-info['MemAvailable'] > 4*1024*1024:
            os.killpg(child.pid, signal.SIGTERM); child.wait(timeout=30)
            print('Experiment child stopped by 4 GiB memory guard; durable checkpoints retained', flush=True)
            sys.exit(75)
        time.sleep(2)
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
sys.exit(child.returncode)
