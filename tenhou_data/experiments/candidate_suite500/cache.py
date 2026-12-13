"""Build one shared compact training cache, not one cache per candidate."""
import json
from features import OUT,ROOT,cache,train_statistics,rare_pools,save
import numpy as np

def main():
    x,y=cache('base')
    mean,variance=train_statistics(x,y)
    previous=json.loads((ROOT/'tenhou_data/experiments/larger_base500_cal100/normalization.json').read_text())
    np.testing.assert_allclose(mean[:390],previous['mean'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(variance[:390],previous['variance'],atol=1e-12,rtol=0)
    if not (OUT/'arrays/rare_pools.npz').exists():rare_pools(x,y)
    a,b=cache('calibration')
    save(OUT/'cache_completed.json',dict(base_rows=len(x)*3,calibration_rows=len(a)*3,
        original_counts_normalization_reproduced=True))
    print('Shared caches ready',flush=True)

if __name__=='__main__':main()
