from common import *
kind = sys.argv[1]
if kind == 'prepare':
    for r in ('train', 'development'):
        for f in (A / 'cache' / r).glob('*.npy'):
            if not f.name.startswith(('hand_', 'tenpai_')): link(f, ME / 'cache' / r / f.name)
        zero(r)
    link(A / 'cache/cut_columns.json', ME / 'cache/cut_columns.json')
    save(ME / 'protocol.json', dict(date='2026-12-24', question='手牌予測を含めると危険牌の精度がどれだけ変わるか', primary='AP（3人の誰かにロンされる牌）、あり−なし、3初期値の平均、対局単位の再抽出2000回の95%区間', final='未使用1000対局。学習と確率補正の固定後に正解を作る', secondary='10%以上で表示した場合の的中率・発見率', epochs=EPOCHS, seeds=SEEDS))
elif kind == 'state':
    import state as M; M.HERE = ME; s = int(sys.argv[2])
    for h in ('half0', 'half1'): M.run('score', s, h)
    for r in ('train', 'development'): M.tenpai('score', s, r); link(f'tenpai_score_{s}.npy', ME / f'cache/{r}/tenpai_research_{s}.npy')
else:
    import danger as M; M.HERE = ME; M.tf.config.threading.set_intra_op_parallelism_threads(8); M.tf.config.threading.set_inter_op_parallelism_threads(1); M.fit('research', int(sys.argv[2]))
