from joint_common import *
import fcntl
def main():
 seed=int(sys.argv[1]);assert seed in SEEDS
 with (OUT/f'worker_joint_{seed}.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  trainer=module('joint_single_seed_training',OUT/'train.py')
  trainer.fit('joint',seed)
if __name__=='__main__':main()
