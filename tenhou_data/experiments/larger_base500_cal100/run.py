"""Resume the fixed experiment through training, paired evaluation, and verification."""
import json,os,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
from pifw_research_audit import save

def main():
    jobs=[('base_train',['train.py','base']),('calibration_train',['train.py','calibration']),
        ('eval_development',['evaluate.py','--role','development']),('eval_final',['evaluate.py','--role','final']),
        ('summary',['summarize.py']),('core_tests',None),('verification',['verify.py'])]
    progress=[]
    for label,args in jobs:
        start=time.monotonic()
        command=[sys.executable,'-B','-u']+([str(OUT/args[0])]+args[1:] if args else ['-m','unittest','discover','-p','test_pifw_*.py'])
        save(OUT/'pipeline_status.json',dict(complete=False,current=label,finished=progress,pid=os.getpid()))
        with (OUT/(label+'.log')).open('ab',buffering=0) as f:
            f.write(('\n--- resume '+time.strftime('%Y-%m-%d %H:%M:%S')+' ---\n').encode())
            environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='2')
            if label.startswith('eval_'):
                workers=[];logs=[];role=args[-1]
                try:
                    for lo,hi in [(0,50),(50,100)]:
                        log=(OUT/(label+f'_{lo}_{hi}.log')).open('ab',buffering=0);logs.append(log)
                        worker=subprocess.Popen(command+['--start',str(lo),'--end',str(hi)],cwd=ROOT,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,env=environment);workers.append(worker)
                        if lo==0:
                            # Establish the single shared configuration before starting a disjoint worker.
                            config=OUT/role/'evaluation_config.json'
                            for _ in range(200):
                                if config.exists() or worker.poll() is not None:break
                                time.sleep(.1)
                            if not config.exists():raise RuntimeError('Evaluation configuration was not created')
                    codes=[worker.wait() for worker in workers]
                    result=subprocess.CompletedProcess(command,0 if all(c==0 for c in codes) else 1)
                    f.write(('Disjoint evaluation worker exit codes: '+str(codes)+'\n').encode())
                finally:
                    for log in logs:os.fsync(log.fileno());log.close()
            else:
                result=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=environment)
            os.fsync(f.fileno())
        progress.append(dict(stage=label,returncode=result.returncode,seconds=time.monotonic()-start))
        print(label,result.returncode,round(time.monotonic()-start,1),flush=True)
        if result.returncode:
            save(OUT/'pipeline_status.json',dict(complete=False,failed=label,finished=progress,pid=os.getpid()))
            return result.returncode
    save(OUT/'pipeline_status.json',dict(complete=True,finished=progress,pid=os.getpid()))
    return 0

if __name__=='__main__':sys.exit(main())
