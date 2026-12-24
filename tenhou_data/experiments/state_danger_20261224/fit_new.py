"""午前（all_models20）と同じ学習コード・条件で、手牌予測だけを今の本研究モデルに替える。
相手情報＝点数差・一発・ダブルリーチあり。危険牌＝それらなし、テンパイ確率は新しい相手情報モデル。"""
import sys, os; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'all_models20_20261224'))
kind, seed = sys.argv[1], int(sys.argv[2])
if kind == 'state':
    import state as M; M.HERE = HERE
    M.run('score', seed)
    for h in ('half0', 'half1'): M.run('score', seed, h)
    for r in ('train', 'development'): M.tenpai('score', seed, r); t = HERE / f'cache/{r}/tenpai_research_{seed}.npy'; t.exists() or os.symlink(f'tenpai_score_{seed}.npy', t)
else:
    import danger as M; M.HERE = HERE; M.tf.config.threading.set_intra_op_parallelism_threads(8); M.tf.config.threading.set_inter_op_parallelism_threads(1)
    M.fit('research', seed)
