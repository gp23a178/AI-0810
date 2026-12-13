"""Stop only this experiment child before exhausting the Windows host's commit budget."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];sys.path.insert(0,str(ROOT))
from pifw_research_audit import save

def main():
    stage=sys.argv[1];log=OUT/(stage+'_bounded.log')
    with log.open('ab',buffering=0) as f:
        f.write(b'\n--- memory bounded run ---\n');os.fsync(f.fileno())
        if stage in ['development','final']:
            args=[str(OUT/'evaluate.py'),'--role',stage]
        elif stage=='verification':args=[str(OUT/'verify.py')]
        else:args=[str(OUT/'train.py'),stage]
        environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='2',
            MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072')
        save(OUT/(stage+'_process_environment.json'),dict(stage=stage,
            MALLOC_ARENA_MAX=environment['MALLOC_ARENA_MAX'],MALLOC_TRIM_THRESHOLD_=environment['MALLOC_TRIM_THRESHOLD_'],
            scope='this experiment child only; no system configuration change'))
        p=subprocess.Popen([sys.executable,'-B','-u']+args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,env=environment)
        peak=0;last=0
        while p.poll() is None:
            values={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemFree:'))}
            used=values['MemTotal']-values['MemFree'];peak=max(peak,used)
            process_memory={}
            try:
                status=Path(f'/proc/{p.pid}/status').read_text()
                process_memory={line.split(':')[0]:line.split(':')[1].strip() for line in status.splitlines() if line.startswith(('VmRSS:','VmSize:','VmData:'))}
            except FileNotFoundError:pass
            if used>4*1024**3:
                phase=json.loads((OUT/'training_phase.json').read_text()) if (OUT/'training_phase.json').exists() else None
                save(OUT/'memory_limit_stop.json',dict(stage=stage,guest_touched_bytes=used,phase=phase,pid=p.pid,process_memory=process_memory))
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                os.fsync(f.fileno());return 75
            if time.monotonic()-last>1:
                save(OUT/'memory_monitor.json',dict(stage=stage,peak_guest_touched_bytes=peak,guest_touched_bytes=used,pid=p.pid,process_memory=process_memory))
                last=time.monotonic();os.fsync(f.fileno())
            time.sleep(.1)
        os.fsync(f.fileno());return p.returncode

if __name__=='__main__':sys.exit(main())
