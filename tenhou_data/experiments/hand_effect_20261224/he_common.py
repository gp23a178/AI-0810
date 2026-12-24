"""手牌予測あり・なしの危険牌の比較。過去の実験フォルダは読むだけ。
あり＝今のモデル（state_danger_20261224）。なし＝同じコード・データ・初期値・周で、手牌予測をすべて0にして学習したもの。
手牌予測は危険牌モデルの入力12個と、テンパイ確率を出す相手情報モデルの入力170個の両方から抜く。"""
import sys, os; from pathlib import Path
ME = Path(__file__).resolve().parent; EXPS = Path(os.environ.get('HE_EXPS', ME.parent)); A = EXPS / 'all_models20_20261224'; NOW = EXPS / 'state_danger_20261224'; WITH = ME / 'with_view'
sys.path.insert(0, str(A)); import core; from core import *
def link(a, b):
    b.parent.mkdir(parents=True, exist_ok=True)
    if not b.exists(): os.symlink(a, b)
def zero(role):
    d = ME / 'cache' / role; n = len(np.load(d / 'x.npy', mmap_mode='r')); z = d / 'hand_zero.npy'
    if not z.exists(): write(z, np.zeros((n, 3, 34, 5), np.float16))
    for s in SEEDS: link('hand_zero.npy', d / f'hand_research_{s}.npy')
