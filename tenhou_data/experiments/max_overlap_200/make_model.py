"""Package frozen probability weights with the expected-overlap allocation policy."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from pifw_tehai_yosoku import model_path
SOURCE='pifw_count_distribution_0to4_200'
NAME='pifw_count_distribution_max_overlap_200'
source=model_path(SOURCE)
target=ROOT/'tenhou_data/models/200_games'/NAME
manifest=json.loads((source/'model.json').read_text())
assert manifest['model_type']=='categorical_count_0to4'
manifest.update(model_name=NAME,parent_model=SOURCE,allocation_strategy='max_expected_overlap',
    allocation_objective='maximize sum over opponents and tiles of E[min(assigned_count,true_count)]',
    allocation_marginal_gain='P(true_count >= kth_copy)',allocation_cost_scale=1000000000,
    distribution_used_for_allocation='raw_before_linear_discard_correction',
    source_discard_pattern=manifest.pop('discard_pattern',None),retrained_for_allocation=False)
if target.exists():
    existing=json.loads((target/'model.json').read_text())
    if existing!=manifest: raise ValueError('Existing model manifest differs')
else:
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.max-overlap-export-',dir=target.parent) as temp:
        staging=Path(temp)/NAME;staging.mkdir()
        shutil.copytree(source/'saved_model',staging/'saved_model')
        for name in ('tehai_yosoku.keras','history.json'):shutil.copy2(source/name,staging/name)
        (staging/'model.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        staging.rename(target)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
files=['tehai_yosoku.keras']+[str(p.relative_to(source)) for p in (source/'saved_model').rglob('*') if p.is_file()]
assert all(digest(source/p)==digest(target/p) for p in files)
audit={'source_model':SOURCE,'new_model':NAME,'retrained':False,
       'identical_inference_files':{p:digest(target/p) for p in files}}
(Path(__file__).parent/'weight_identity.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Packaged frozen-weight model:',target)
