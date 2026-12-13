"""Detach only this research's existing pipeline; never change its protocol."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIRECTORY))
from common import OUT, ROOT, read, save, sha, code_hashes, require_baseline


def active(script, argument=None):
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = [a.decode() for a in path.read_bytes().split(b'\0') if a]
        except (FileNotFoundError, ProcessLookupError):
            continue
        if any(a.endswith('/history_joint2000/'+script) for a in args):
            if argument is None or argument in args:
                found.append(int(path.parent.name))
    return found


def start(args, logfile):
    with logfile.open('ab', buffering=0) as stream:
        child = subprocess.Popen([sys.executable, '-B', *args], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    return child.pid


def main():
    require_baseline()
    assert read(OUT/'protocol.json')['sources'] == code_hashes()
    if (OUT/'completion.json').exists():
        complete = read(OUT/'completion.json')
        assert complete['complete']
        assert complete['report_sha256'] == sha(OUT/'比較結果.txt')
        assert complete['summary_sha256'] == sha(OUT/'final_summary.json')
        print(dict(already_complete=True, report=str(OUT/'比較結果.txt')))
        return
    with (OUT/'launch.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pipeline = active('run.py')
        assert not pipeline, f'Pipeline already running: {pipeline}'
        jobs = []
        # Same independent training as before, with the existing training.lock.
        # Do not duplicate an already active auxiliary-model trainer.
        if not (OUT/'models/history_joint_aux/complete.json').exists():
            trainers = active('train.py', 'history_joint_aux')
            if trainers:
                jobs.append(dict(role='existing_auxiliary_training', pids=trainers))
            else:
                pid = start([str(OUT/'bounded.py'), 'train.py', 'history_joint_aux'],
                            OUT/'logs/train_history_joint_aux_detached.log')
                jobs.append(dict(role='auxiliary_training', pid=pid))
        pid = start([str(OUT/'run.py')], OUT/'logs/pipeline_detached.log')
        jobs.append(dict(role='pipeline', pid=pid))
        state = dict(utc=datetime.now(timezone.utc).isoformat(), jobs=jobs,
            terminal_independent=True, protocol_unchanged=True,
            note='No automatic OS restart. If WSL stops, inspect /proc and resume with this launcher only when run.py is absent.')
        save(OUT/'runtime_resume.json', state)
        print(state)


if __name__ == '__main__':
    main()
