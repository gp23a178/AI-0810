"""Pause this suite only after epoch 2 is durable, then benchmark disposable copies."""
import json,os,signal,subprocess,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
def main():
    while True:
        state=json.loads((OUT/'base_checkpoints/state.json').read_text())
        if state['completed_epochs']>=2:break
        time.sleep(1)
    child=2981
    command=Path(f'/proc/{child}/cmdline').read_bytes().replace(b'\0',b' ')
    assert str(OUT/'train.py').encode() in command and b'base' in command
    os.kill(child,signal.SIGTERM)
    while Path(f'/proc/{child}').exists():time.sleep(.2)
    for mode in ['normal','xla','parity','threads']:
        with (OUT/('execution_benchmark_'+mode+'.log')).open('ab',buffering=0) as log:
            result=subprocess.Popen(['/home/p-user/WSL/venv/bin/python','-B','-u',str(OUT/'benchmark_execution.py'),mode],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            while result.poll() is None:
                values={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemFree:'))}
                if values['MemTotal']-values['MemFree']>4*1024**3:
                    result.terminate();result.wait(timeout=10)
                    log.write(b'Execution benchmark stopped at guest memory guard\n');break
                time.sleep(.1)
            os.fsync(log.fileno())
        if result.returncode:break
if __name__=='__main__':main()
