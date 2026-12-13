"""Durable pipeline: resume only missing/unfinished authorized research stages."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from common import OUT, VARIANTS, read, save


def call(script, *args):
    label = '_'.join([script.removesuffix('.py'), *args]).replace('/', '_')
    directory = OUT/'logs'; directory.mkdir(exist_ok=True)
    save(OUT/'pipeline_status.json', dict(status='running', stage=label, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat()))
    with (directory/(label+'.log')).open('a', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable, '-B', str(OUT/'bounded.py'), script, *args],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in child.stdout:
            log.write(line); log.flush(); print(line, end='', flush=True)
        code = child.wait()
        if code:
            save(OUT/'pipeline_status.json', dict(status='failed', stage=label, exit_code=code,
                                                 utc=datetime.now(timezone.utc).isoformat()))
            raise SystemExit(code)


def prepared(role):
    p = OUT/'data'/role/'complete.json'
    return p.exists() and read(p).get('label_version') == 4


def run(prepare_only=False):
    if prepare_only:
        for role in ('development', 'calibration', 'threshold'):
            if not prepared(role): call('data.py', role)
        return
    for role in ('train', 'development', 'calibration', 'threshold'):
        if not prepared(role): call('data.py', role)
    # Release read-only archive pages before TensorFlow training. No file is
    # deleted and no system-wide cache or OS setting is changed.
    if hasattr(os, 'posix_fadvise'):
        from common import ROOT
        for archive in (ROOT/'tenhou_data/archives').glob('*.zip'):
            descriptor = os.open(archive, os.O_RDONLY)
            try: os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            finally: os.close(descriptor)
    call('data.py', 'statistics')
    if not (OUT/'protocol.json').exists():
        call('tests.py')
        call('smoke_inference.py')
    call('evaluate.py', 'freeze')
    for name in VARIANTS:
        if not (OUT/'models'/name/'complete.json').exists(): call('train.py', name)
    from evaluate import MODELS
    for role in ('calibration', 'threshold'):
        for name in MODELS:
            if not (OUT/'predictions'/role/name/'complete.json').exists():
                call('evaluate.py', 'predict', '--role', role, '--model', name)
        if role == 'calibration': call('evaluate.py', 'calibrate')
    if not (OUT/'model_selection.json').exists(): call('evaluate.py', 'select')
    if not prepared('final'): call('data.py', 'final')
    for name in MODELS:
        if not (OUT/'predictions/final'/name/'complete.json').exists():
            call('evaluate.py', 'predict', '--role', 'final', '--model', name)
    call('evaluate.py', 'analysis')
    call('report.py')
    save(OUT/'pipeline_status.json', dict(status='complete', utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    import fcntl
    with (OUT/'pipeline.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.prepare_only)
