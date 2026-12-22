from joint_common import *
import signal,subprocess,fcntl
def main():
 targets={4549:'pipeline.py',4337:'train.py'}
 for pid,name in targets.items():
  command=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
  assert any('history_cnn_joint1000_20261222/'+name in v for v in command),(pid,'Unexpected process')
  if name=='train.py':assert 'joint' in command
 os.kill(4549,signal.SIGTERM)
 statepath=OUT/'models/joint/2026121301/state.json';before=read(statepath)
 status('parallel_switch_wait_checkpoint',epoch=before['epoch'])
 # Wait for an atomic completed-epoch record; preserve all completed optimizer updates.
 deadline=time.monotonic()+180
 while read(statepath)['epoch']==before['epoch']:
  assert time.monotonic()<deadline,'Checkpoint wait exceeded'
  time.sleep(.5)
 checkpoint=read(statepath)
 os.kill(4337,signal.SIGINT)
 deadline=time.monotonic()+30
 while True:
  with (OUT/'train_joint.lock').open('a+') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:pass
  assert time.monotonic()<deadline,'Old trainer did not stop'
  time.sleep(.5)
 info=dict(timestamp=time.time(),reason='Parallelize independent seed runs after frozen branch completed; same scientific conditions',
  old_pipeline_pid=4549,old_joint_pid=4337,last_completed_epoch=checkpoint['epoch'],checkpoint=checkpoint['checkpoint'],
  optimizer_and_model_restored=True,global_batch=128,microbatch=16,threads_per_worker=4,max_workers=3,
  changed_training_data=False,changed_objective=False,changed_optimizer=False,changed_update_count=False,
  note='Intentional SIGINT between completed epochs; a partial following epoch, if any, is replayed from checkpoint. Training time sums completed epochs; total elapsed includes switch.')
 save(OUT/'parallel_execution.json',info)
 f=(OUT/'parallel_runner.log').open('ab',buffering=0)
 p=subprocess.Popen([sys.executable,'-u','-B',str(OUT/'parallel_pipeline.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 status('parallel_switch_started',pid=p.pid,resume_epoch=checkpoint['epoch'])
if __name__=='__main__':main()
