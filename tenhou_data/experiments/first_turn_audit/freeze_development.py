"""Freeze display choices using development records only, before final analysis."""
import json,importlib.util
import evaluate as e
spec=importlib.util.spec_from_file_location('first_turn_summary',e.OUT/'summarize.py')
summary=importlib.util.module_from_spec(spec);spec.loader.exec_module(summary)
summarize_role=summary.summarize_role;select_thresholds=summary.select_thresholds

def main():
    protocol=json.loads((e.OUT/'protocol.json').read_text())
    dev=summarize_role('development',protocol)
    # This entry point never opens final records. The duplicate argument is removed below.
    chosen=select_thresholds(dev,dev,protocol)
    for methods in chosen.values():
        for model in methods.values():
            for row in model['targets']:row.pop('final',None)
    value=dict(complete=True,config_hash=protocol['hash'],development_comparison_sha256=e.sha(e.OUT/'development/comparison.json'),
        cutoffs=chosen,final_records_read=False,selector_source_sha256=e.sha(e.OUT/'summarize.py'))
    p=e.OUT/'development_display_cutoffs.json'
    if p.exists():
        old=json.loads(p.read_text());assert old['cutoffs']==chosen and old['config_hash']==protocol['hash']
    else:e.write(p,value)
    print('Development-only display thresholds frozen',flush=True)

if __name__=='__main__':main()
