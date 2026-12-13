"""Bounded, resumable audit launcher. Only this experiment child may be stopped."""
import json,os,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
from pifw_research_audit import save

def main():
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='2',CUDA_VISIBLE_DEVICES='-1',
        MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072',OPENBLAS_NUM_THREADS='1')
    jobs=[('tests',['test_audit.py']),('prepare',['evaluate.py','--prepare']),
        ('development',['evaluate.py','--role','development']),('freeze_display',['freeze_development.py']),
        ('final',['evaluate.py','--role','final']),('summary',['summarize.py'])]
    finished=[]
    for stage,args in jobs:
        save(OUT/'pipeline_status.json',dict(complete=False,current=stage,finished=finished,pid=os.getpid()))
        with (OUT/(stage+'.log')).open('ab',buffering=0) as log:
            log.write(b'\n--- audit attempt ---\n');os.fsync(log.fileno())
            p=subprocess.Popen([sys.executable,'-B','-u',str(OUT/args[0])]+args[1:],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)
            start=time.monotonic();peak=0;last=0
            while p.poll() is None:
                values={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemTotal:','MemFree:'))}
                touched=values['MemTotal']-values['MemFree'];peak=max(peak,touched)
                if touched>4*1024**3:
                    p.terminate()
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    save(OUT/'memory_limit_stop.json',dict(stage=stage,bytes=touched,pid=p.pid))
                    break
                if time.monotonic()-last>2:
                    save(OUT/'memory_monitor.json',dict(stage=stage,pid=p.pid,bytes=touched,peak=peak));os.fsync(log.fileno());last=time.monotonic()
                time.sleep(.2)
            code=p.wait();os.fsync(log.fileno())
        finished.append(dict(stage=stage,returncode=code,seconds=time.monotonic()-start,peak_guest_bytes=peak))
        if code:
            save(OUT/'pipeline_status.json',dict(complete=False,failed=stage,finished=finished,pid=os.getpid()));return code
    save(OUT/'pipeline_status.json',dict(complete=True,finished=finished,pid=os.getpid()));return 0

if __name__=='__main__':sys.exit(main())
