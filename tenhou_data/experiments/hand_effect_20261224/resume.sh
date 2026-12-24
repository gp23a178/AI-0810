set -eo pipefail; P=/home/p-user/WSL/venv/bin/python
$P -B verify.py --move; rm -f done_extract; nice -n 10 $P -B final.py extract; $P -B verify.py; sync; touch done_extract
bash final.sh; sync
