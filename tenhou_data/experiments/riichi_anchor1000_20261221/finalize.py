"""Recover the terminal logging collision without editing frozen evaluation sources.
The report is recomputed from unchanged cached scores with identical bootstrap seed.
Only the final status function is replaced; no training or evaluation rule changes.
"""
from study_common import *
import copy,importlib.util
def safe_status(stage,**kw):
 obj=dict(stage=stage,timestamp=time.time(),elapsed_seconds=time.time()-START,pid=os.getpid())
 obj.update(kw)
 save(OUT/f'status_{os.getpid()}.json',obj);print(stage,kw,flush=True)
def main():
 before=read(OUT/'results.json')
 original_completion=read(OUT/'completion.json')
 hashes={p:sha(OUT/p) for p in read(OUT/'models_frozen.json')['sources']}
 s=importlib.util.spec_from_file_location('frozen_anchor_report',OUT/'report.py')
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 m.status=safe_status
 m.main()
 after=read(OUT/'results.json')
 for key in before:
  if key!='elapsed_seconds':assert before[key]==after[key],('Unexpected results change',key)
 for path,h in hashes.items():assert sha(OUT/path)==h
 save(OUT/'finalization_repair.json',dict(
  timestamp=time.time(),resolved=True,
  cause="Completion status received timestamp twice: status('complete', **done). Completion artifact itself was already saved.",
  fix='Non-colliding final logger in this wrapper; frozen report/evaluation sources preserved byte-for-byte.',
  reentry='Use finalize.py to regenerate the report; normal pipeline.py sees completion and exits successfully.',
  score_selection_model_metric_changes=False,unchanged_result_keys=[k for k in before if k!='elapsed_seconds'],
  original_completion=original_completion,all_frozen_sources_unchanged=True,
  result_sha256=sha(OUT/'results.json'),report_sha256=sha(OUT/'比較結果.md')))
 safe_status('finalization_repaired',complete=True,metrics_unchanged=True)
if __name__=='__main__':main()
