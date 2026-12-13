"""Resume the complete fixed candidate suite; never deploy any model."""
import json,os,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
from pifw_research_audit import save

def main():
    jobs=[('base',['train.py','base']),('prune_base',['cleanup.py','--base']),
          ('fixed',['train.py','fixed']),('calibration',['train.py','calibration']),
          ('ensemble',['ensemble.py']),('candidate_tests',['test_candidates.py']),('development',['evaluate.py','--role','development']),
          ('final',['evaluate.py','--role','final']),('summary',['summarize.py']),
          ('core_tests',None),('verification',['verify.py'])]
    progress=[]
    while not (OUT/'cache_completed.json').exists():
        save(OUT/'pipeline_status.json',dict(complete=False,current='waiting_for_shared_cache',finished=progress,pid=os.getpid()))
        time.sleep(5)
    for label,args in jobs:
        save(OUT/'pipeline_status.json',dict(complete=False,current=label,finished=progress,pid=os.getpid()))
        if label=='fixed' and not (OUT/'fixed_complete.json').exists():
            count=json.loads((OUT/'cache_completed.json').read_text())['calibration_rows']
            required=count*7*34*5*4+2*1024**3+1024**2
            for _ in range(360):
                stat=os.statvfs('/mnt/d');available=stat.f_bavail*stat.f_frsize
                if available>=required:break
                save(OUT/'pipeline_status.json',dict(complete=False,current='waiting_for_host_trim',required_bytes=required,
                    available_bytes=available,finished=progress,pid=os.getpid()))
                time.sleep(5)
            else:raise OSError('Host D volume needs free-space reclamation before fixed probabilities')
        command=[sys.executable,'-B','-u']+([str(OUT/args[0])]+args[1:] if args else ['-m','unittest','discover','-p','test_pifw_*.py'])
        if label in ['base','fixed','calibration','development','final','verification']:
            command=[sys.executable,'-B','-u',str(OUT/'bounded.py'),label]
        started=time.monotonic();environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='2')
        with (OUT/(label+'.log')).open('ab',buffering=0) as log:
            log.write(('\n--- resume '+time.strftime('%Y-%m-%d %H:%M:%S')+' ---\n').encode())
            os.fsync(log.fileno())
            result=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=environment)
            code=result.returncode
            os.fsync(log.fileno())
        progress.append(dict(stage=label,returncode=code,seconds=time.monotonic()-started))
        print(label,code,round(time.monotonic()-started,1),flush=True)
        if code:
            save(OUT/'pipeline_status.json',dict(complete=False,failed=label,finished=progress,pid=os.getpid()));return code
    save(OUT/'pipeline_status.json',dict(complete=True,finished=progress,pid=os.getpid()));return 0

if __name__=='__main__':sys.exit(main())
