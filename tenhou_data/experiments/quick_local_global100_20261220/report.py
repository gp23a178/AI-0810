"""Non-training checks and Japanese report; never change a fitted model."""
import csv,os,time
from common_new import *

def audit():
    old=legacy();d=load_public_role('train');f=load_features('train')
    sample={k:v[:8].copy() for k,v in d.items()};sample['base']=f['base'][:8].copy()
    a=old.features(sample);sample['y']=np.zeros_like(sample['y']);b=old.features(sample)
    assert all(np.array_equal(a[k],b[k]) for k in a),'Teacher labels affected input'
    assert all(np.allclose(a[k],f[k][:8],atol=1e-7) for k in a)
    dataset=read(OUT/'datasets.json');history=read(OUT/'history_evidence.json')
    old_ids=set(history['excluded_ids']);old_hash=set(history['possible_xml_hashes'])
    assert not old_ids&{g['game_id'] for g in dataset['final']}
    assert not old_hash&{g['xml_sha256'] for g in dataset['final']}
    for x,y in [('train','development'),('train','final'),('development','final')]:
        assert not {g['game_id'] for g in dataset[x]}&{g['game_id'] for g in dataset[y]}
        assert not {g['xml_sha256'] for g in dataset[x]}&{g['xml_sha256'] for g in dataset[y]}
    assert baseline_hashes()==dataset['baseline_hashes']
    save(OUT/'input_audit.json',dict(label_perturbation_leaves_input_unchanged=True,cached_features_reproduce=True,final_id_and_xml_historical_overlap=0,split_overlap=0,production_hashes_unchanged=True,checked_timestamp=time.time()))
    return True

def report():
    audit()
    r=read(OUT/'results.json');frozen=read(OUT/'models_frozen.json')
    def fmt(x,d=5):
        if x['value'] is None:return '対象なし'
        return f"{x['value']:.{d}f} [{x['ci95'][0]:.{d}f}, {x['ci95'][1]:.{d}f}]"
    rank=r['final_rank_by_point_estimate'];best=rank[0]
    both_local=r['primary_contrasts']['both_minus_local'];both_none=r['primary_contrasts']['both_minus_none']
    def positive(m):return m['simultaneous95'][0]>0
    if positive(both_local) and positive(both_none):
        verdict='両方を組み合わせる追加効果を、事前に定めた2比較の同時95%区間でも確認した。'
    elif positive(both_none):
        verdict='両方は追加連携なしより改善した。ただし、近隣だけに広域を加える効果は確認できなかった。'
    else:
        verdict='近隣と広域を組み合わせることによる改善は、事前に定めた主比較では確認できなかった。'
    lines=['# 近隣・広域の牌連携：4構成の比較','',
      f"結果：{verdict}",'',
      f"4構成の平均一致枚数の点推定が最も高いのは「{NAMES[best]}」。最終結果からモデルを選び直しておらず、差の確かさは以下の対応付き区間で判断する。",'',
      '| 構成 | 内部で関連付ける牌 | 平均一致枚数 [95%区間] | 一致割合 | 完全一致率 |',
      '|---|---|---:|---:|---:|']
    explain={'none':'追加経路なし','local':'同じ色の±1・±2','global':'同じ色で3以上離れた牌／別色の同じ数字','both':'近隣と広域の両方'}
    for c,m in r['models'].items():
        lines.append(f"| {m['name']} | {explain[c]} | {fmt(m['matches'])} | {100*m['match_fraction']['value']:.3f}% | {100*m['complete_hand_accuracy']['value']:.3f}% |")
    lines+=['','## 事前に決めた主比較','',
      '同じ50対局を対応付けた対局単位ブートストラップ10,000回。2比較をまとめた95%信頼区間（Bonferroni補正）。局面やseedを独立対局に数えない。区間は実行した3seedに条件付けたもので、学習乱数全体の不確実性は表さない。','',
      '| 比較（左−右） | 一致枚数の差 | 2比較同時95%区間 |','|---|---:|---:|']
    for key,m in r['primary_contrasts'].items():
        a,b=key.split('_minus_')
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {m['value']:+.5f}枚 | [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}] |")
    lines+=['','## 条件とデータ分離','',
      '- 追加学習100対局・3,200局面、開発100対局・3,200局面。以前と同じ共通データを使用し、学習量は増やしていない。',
      f"- 新規の最終50対局・{r['positions']:,}局面・{r['opponent_hands']:,}相手手牌。各対局最大32局面、自分が打牌可能な局面で相手3人を評価。",
      '- 過去の記録からIDとXML内容のハッシュを除外し、分割間も両方で重複0。記録に残っている過去利用を確認したもので、記録外の利用まで証明するものではない。',
      '- 全構成で過去2,000対局学習済みの履歴モデルを固定。今回の100対局では小型の補正部分のみ更新。「100対局だけでゼロから学習した標準」とは異なる。',
      '- 入力140枠（有効136）、隠れ幅24、名目4,301パラメータ。3つの共通seed、固定25周、batch128、AdamW、学習率0.0005、weight decay0.0001、枚数の交差エントロピー＋基礎確率からのKL0.05、勾配上限1。',
      '- seedごとに初期重みと学習順序を4構成で一致させた。接続を無効にした構成は有効な自由度が少ない。名目パラメータが同じでも、表現力は同じではない。',
      '- 基礎モデルは既に盤面全体の履歴を扱う。ここで比較したのは補正部分に明示した牌間経路の追加効果。「全体情報を初めて使う」実験ではない。',
      '- 広域は全34牌種の自由な注意機構ではなく、同色の遠い牌と別色の同じ数字の2種類の固定関係を正規化して集約し、重みを学習する軽量な実装。',
      '- 相手の実手牌は教師・採点のみ。入力を作る処理で教師を変更しても入力が変わらないこと、相手の非公開ツモ牌を履歴に入れていないことを検査。',
      '- 学習済み重み・構成選択・評価コードを固定した後に新規最終対局を展開。最終の結果で重み・周数・閾値を調整していない。',
      '- 全方式とも同じ最大期待一致枚数配分を使用し、公開された伏せ牌枚数と等しい一組を生成。0〜4枚、3人の共有残枚数制約を順守。枚数超過・不足・共有枚数違反0。これは前提条件であり新規性ではない。','',
      '## 指標の意味','',
      '- 一致枚数：34牌種について min(予測枚数, 実際の枚数) を足した数。牌の並び順は問わず、0枚の的中を加点しない。',
      '- 一致割合：一致枚数の総和÷実際の伏せ牌枚数の総和。副露で枚数が減るため単純に13で割らない。',
      '- 完全一致率：一組の全牌種の枚数がすべて一致した相手手牌の割合。',
      '- 枚数確率のNLL：実際の0〜4枚に付けた確率の負の対数平均。小さいほど良い。',
      '- 期待枚数のMAE：確率から計算した各牌種の平均枚数と実枚数との差の絶対値平均。小さいほど良い。表示した一組の誤差とは別。','',
      '## 確率の成績・乱数別の一致枚数','',
      '| 構成 | NLL [95%区間] | 期待枚数MAE [95%区間] | 3seedの一致枚数 |','|---|---:|---:|---|']
    for c,m in r['models'].items():
        seedvalues=', '.join(f'{v:.5f}' for v in m['per_seed_matches'])
        lines.append(f"| {m['name']} | {fmt(m['count_nll'])} | {fmt(m['expected_count_mae'])} | {seedvalues} |")
    lines+=['','## 過去モデルを今回の同じ最終対局で採点した参考','',
      '| 固定した参照 | 平均一致枚数 [95%区間] | 条件の違い |','|---|---:|---|']
    for key,m in r['references'].items():
        name='従来の同色牌連携CNN（3seed平均）' if key=='previous_cnn' else '固定した履歴2,000対局モデル'
        difference='同じ更新100対局・開発100対局だが、従来は開発値による途中の重み選択と学習率変更あり。今回の4構成とは学習手順が異なる。' if key=='previous_cnn' else '今回の補正学習なし。'
        lines.append(f"| {name} | {fmt(m['matches'])} | {difference} |")
    lines+=['','従来CNNと今回の4構成の差は参考比較。接続だけの効果として解釈しない。以前の別テスト対局で出た絶対値とは直接順位付けしない。','',
      '## 巡目・副露別（相手手牌あたり一致枚数）','',
      '| 条件 | 対象手牌 | 追加なし | 近隣のみ | 広域のみ | 両方 |','|---|---:|---:|---:|---:|---:|']
    for key in ['no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi']:
        s=[r['models'][c]['strata'][key] for c in NAMES]
        names=dict(no_discards='相手の捨て牌0枚',early1_5='相手の打牌1〜5枚',middle6_10='6〜10枚',late11_plus='11枚以降',closed='副露なし',open='副露あり',riichi='立直済み',not_riichi='立直なし')
        vals=' | '.join('対象なし' if a['matches']['value'] is None else f"{a['matches']['value']:.5f}" for a in s)
        lines.append(f"| {names[key]} | {s[0]['hands']:,} | {vals} |")
    lines+=['','巡目別は異なる局面群の集計であり、同じ相手を追うと必ず収束するという証拠ではない。副露後は伏せ牌枚数も減る。各群の信頼区間はresults.jsonに保存。','',
      '## 実際の枚数0〜4別：表示した枚数が正しかった割合','',
      '| 実枚数 | 対象牌種セル数 | 追加なし | 近隣のみ | 広域のみ | 両方 |','|---|---:|---:|---:|---:|---:|']
    for k in range(5):
        ms=[r['models'][c]['counts'][str(k)] for c in NAMES]
        vals=' | '.join('対象なし' if m['exact_recall']['value'] is None else f"{100*m['exact_recall']['value']:.3f}%" for m in ms)
        lines.append(f"| {k}枚 | {ms[0]['true_cells']:,} | {vals} |")
    lines+=['','0枚が多いため、これを主指標の正答率として扱わない。3・4枚の希少例は件数と区間を併記して評価する（詳細はresults.json）。','',
      '## 採用判断と限界','',verdict,
      '- 成功した体裁に合わせて主張を変えない。広域が上積みにならなければ、研究の売りとして組合せを採用しない。',
      '- 今回は手牌一致の検証。放銃の減少、合法ロン牌の検出、未来のテンパイ時刻の改善は評価しておらず、主張できない。',
      '- 今回の新規最終は結果を確認済みとなったため、今後この結果で工夫を選ぶなら次の最終確認には別対局を使用する。','',
      f"開発NLLだけで事前に選んだ実体：{NAMES[frozen['selected']['config']]} / seed {frozen['selected']['seed']}。3seedの平均値は確率平均によるアンサンブルではない。",
      f"12本の学習・保存確認の合計：{sum(x['training_seconds'] for x in r['fits'].values()):.2f}秒。",
      f"データ準備・コード作成・学習・最終評価・本報告の生成まで：{(time.time()-START)/60:.2f}分（開始UTC 2026-12-20 11:00:11）。",
      'GUI／engine・現行モデルのハッシュは変更なし。モデル・予測・対局ごとの集計・固定条件・使用履歴照合結果をこのフォルダに保存。']
    path=OUT/'比較結果.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(path)
    with (OUT/'比較一覧.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out);writer.writerow(['構成','平均一致枚数','95%下限','95%上限','一致割合','完全一致率','NLL','期待枚数MAE'])
        for c,m in r['models'].items():writer.writerow([m['name'],m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['complete_hand_accuracy']['value'],m['count_nll']['value'],m['expected_count_mae']['value']])
        out.flush();os.fsync(out.fileno())
    elapsed=time.time()-START
    assert elapsed<3600
    complete=dict(status='complete',start_timestamp=START,completed_timestamp=time.time(),elapsed_seconds=elapsed,within_one_hour=True,models=12,configurations=4,seeds=3,train_games=100,development_games=100,final_games=50,verdict=verdict,production_unchanged=True,results_sha256=sha(OUT/'results.json'),report_sha256=sha(path),artifacts={str(p.relative_to(OUT)):sha(p) for p in [OUT/'protocol.json',OUT/'models_frozen.json',OUT/'evaluation_frozen.json',OUT/'input_audit.json']})
    save(OUT/'completion.json',complete);status('complete',minutes=elapsed/60)
    print(verdict,flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='audit':audit()
    else:report()
