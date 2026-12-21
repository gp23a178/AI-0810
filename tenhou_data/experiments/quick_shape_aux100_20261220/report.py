"""Plain Japanese comparison and permanent numerical record."""
import csv,os,time
from common_new import *
def main():
    r=read(OUT/'results.json');frozen=read(OUT/'models_frozen.json')
    def fmt(m):
        if m['value'] is None:return '対象なし'
        return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    confirmed=[c for c in ('progress','shape','both') if r['primary_contrasts'][c+'_minus_hand']['simultaneous95'][0]>0]
    declined=[c for c in ('progress','shape','both') if r['primary_contrasts'][c+'_minus_hand']['simultaneous95'][1]<0]
    verdict=('今回の条件で改善を確認できた構成：'+'、'.join(NAMES[c] for c in confirmed)+'。') if confirmed else '今回の条件では、全体の形を追加で教えることによる手牌一致枚数の改善は確認できなかった。'
    if declined:verdict+=' 対照より低下を確認した構成：'+'、'.join(NAMES[c] for c in declined)+'。'
    definitions={'hand':'牌ごとの0〜4枚だけ','progress':'手牌＋現在の向聴数','shape':'手牌＋2枚以上・3枚以上・4枚ある牌種数','both':'手牌＋向聴数＋同じ牌のまとまり'}
    lines=['# 手牌全体の形を教える学習：4構成比較','',verdict,'',
      '| 構成 | 学習で正解を教える内容 | 平均一致枚数 [95%区間] | 一致割合 | 全手牌完全一致率 |','|---|---|---:|---:|---:|']
    for c,m in r['models'].items():lines.append(f"| {NAMES[c]} | {definitions[c]} | {fmt(m['matches'])} | {100*m['match_fraction']['value']:.3f}% | {100*m['complete_hand_accuracy']['value']:.3f}% |")
    lines+=['','## 対照との差（事前に定めた主比較）','',
      '同じ50対局の対応を保つ対局単位ブートストラップ10,000回。3比較をまとめた95%区間（Bonferroni補正）。同じ対局の局面を独立と数えず、3seedも対局数に足さない。区間は実行した3seedに条件付けたもので、学習乱数全体の不確実性は含まない。','',
      '| 比較 | 平均一致枚数の差 | 3比較同時95%区間 |','|---|---:|---:|']
    for key,m in r['primary_contrasts'].items():
        c=key.split('_minus_')[0];lines.append(f"| {NAMES[c]} − 手牌だけ | {m['value']:+.5f}枚 | [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}] |")
    lines+=['','## 何を変えたか','',
      '今回の対照は、前回の強い「近隣だけ」のCNNと同じ手牌予測部分。広域経路は加えない。4構成すべてに同じ補助の出力層を用意し、それぞれの答えを教える学習の有無だけを切り替えた。公開入力を増やす工夫ではない。',
      '',
      '- 近さ：現在の向聴数。0はテンパイ、1は一向聴、6は6以上をまとめたクラス。実際に何巡後にテンパイするかという未来の時刻ではない。',
      '- まとまり：伏せ牌の中で、同じ牌を2枚以上持つ牌種数、3枚以上持つ牌種数、4枚持つ牌種数。それぞれ0〜6、0〜4、0〜3のクラスで学習する。四枚持ちは各集計に1牌種ずつ数え、二枚組を二組と数える方式ではない。',
      '- 補助層は牌ごとの内部表現の平均と最大値から答える。予測時に正解の向聴数やまとまり数を渡さない。推定した補助回答で表示手牌を絞り込む処理も今回は入れない。',
      '- 相手の実手牌は学習用の正解と採点だけに使う。教師を変更しても入力が変わらないこと、相手の非公開ツモをイベント入力に含めていないことを確認。',
      '- 教師の向聴数は再計算し、同じ選択局面について保存済みの別計算結果と全件一致。七対子と副露後の例も検査。','',
      '## 学習・評価条件','',
      '- 共通の履歴2,000対局学習済みモデルを固定し、補正部分を追加100独立対局・3,200局面で学習。100対局だけでゼロから作ったモデルではない。',
      '- 開発100対局・3,200局面は前回と同じ。今回の4構成で同じ対局・局面・入力・初期重み・学習順序を使用。',
      f"- 最終は過去記録からID・XML内容の重複を除いた新規50対局・{r['positions']:,}局面・{r['opponent_hands']:,}相手手牌。前回の最終50対局も除外。既知の記録内の重複0を確認したもので、記録外の利用まで証明するものではない。",
      '- 4構成×3seed、固定25周、batch128、AdamW、学習率0.0005、weight decay0.0001、入力140枠（有効136）、幅24。全構成5,428パラメータ（補助層1,127を含む）。無効の補助層は学習に寄与しない。',
      '- 全構成とも手牌の交差エントロピーの重み1、基礎確率からのKLの重み0.05。手牌の配点を下げて補助を足す比較にしない。',
      '- 追加課題はCEをlog(クラス数)で割って正規化。近さの重み0.1、まとまりは3課題の平均に重み0.1。両方はそれぞれ0.1を追加。この重みは最終を見る前に固定し、今回探索していない。',
      '- 全勾配を共通でノルム1に制限。補助を加えると共有部分への勾配は変わるため、同じ手牌配点でも同じ更新になるという意味ではない。',
      '- すべて25周目を採用。開発の手牌NLLだけで構成・seedを選び、全重みと評価コードを固定してから最終対局の正解を展開。',
      '- 同じ最大期待一致枚数配分で一組を決定。全方式で相手の伏せ牌と同じ枚数、同牌種0〜4枚、3人の共有残枚数を順守。枚数・供給制約違反0。これは手牌予測の前提条件。',
      '- 開発100対局は過去にも利用しており、その条件への適応は限界として残る。最終50対局は今回初めて使用。','',
      '## 指標','',
      '平均一致枚数 = 34牌種について min(予測枚数, 実枚数) を足し、相手手牌数で割る。0枚同士を正解数として水増ししない。',
      '一致割合 = 一致枚数の総和 ÷ 実際の伏せ牌枚数の総和。副露で枚数が減るので13で固定して割らない。',
      '完全一致率 = 一組の全牌種の枚数が正しかった相手手牌の割合。',
      'NLLは実際の0〜4枚に付けた確率の負の対数平均、期待枚数MAEは確率から求めた平均枚数と実枚数との差の絶対値平均。どちらも小さいほど良い。','',
      '| 構成 | NLL [95%区間] | 期待枚数MAE [95%区間] | 3回の一致枚数 |','|---|---:|---:|---|']
    for c,m in r['models'].items():
        vals=', '.join(f'{v:.5f}' for v in m['per_seed_matches'])
        lines.append(f"| {NAMES[c]} | {fmt(m['count_nll'])} | {fmt(m['expected_count_mae'])} | {vals} |")
    lines+=['','## 今回の同じ最終対局での既存モデルの参考値','',
      '| 固定参照 | 平均一致枚数 [95%区間] | 条件 |','|---|---:|---|']
    for key,m in r['references'].items():
        title='従来の同色牌連携CNN（3回平均）' if key=='previous_cnn' else '固定した履歴2,000対局モデル'
        condition='更新100・開発100は同じ。従来は開発値で重みを選ぶ手順だが、保存記録上は3回すべて25周目を採用。' if key=='previous_cnn' else '今回の100対局の補正なし。'
        lines.append(f"| {title} | {fmt(m['matches'])} | {condition} |")
    lines+=['','前回とは最終対局が異なるため、前回の5.96枚等と今回の絶対値を直接比べない。上の参照は今回の同じ対局を採点した値。','',
      '## 巡目と副露別：平均一致枚数','',
      '| 条件 | 相手手牌数 | 手牌だけ | 近さ追加 | まとまり追加 | 両方追加 |','|---|---:|---:|---:|---:|---:|']
    groups=dict(no_discards='相手の捨て牌0枚',early1_5='相手の打牌1〜5枚',middle6_10='6〜10枚',late11_plus='11枚以降',closed='副露なし',open='副露あり',riichi='立直済み',not_riichi='立直なし')
    for group,name in groups.items():
        ss=[r['models'][c]['strata'][group] for c in NAMES]
        vals=' | '.join('対象なし' if m['matches']['value'] is None else f"{m['matches']['value']:.5f}" for m in ss)
        lines.append(f"| {name} | {ss[0]['hands']:,} | {vals} |")
    lines+=['','巡目ごとの別集団の集計。同じ相手の手牌が必ず収束していく証拠ではない。副露後は伏せ牌の枚数も減る。各区間はresults.jsonに保存。','',
      '## 実際の枚数0〜4別：表示の枚数も正しかった割合','',
      '| 実枚数 | 対象牌種セル数 | 手牌だけ | 近さ追加 | まとまり追加 | 両方追加 |','|---|---:|---:|---:|---:|---:|']
    for k in range(5):
        ms=[r['models'][c]['counts'][str(k)] for c in NAMES]
        vals=' | '.join('対象なし' if m['exact_recall']['value'] is None else f"{100*m['exact_recall']['value']:.3f}%" for m in ms)
        lines.append(f"| {k}枚 | {ms[0]['true_cells']:,} | {vals} |")
    lines+=['','0枚が多いため、この表の全体正答率を主成績に使わない。3・4枚を出力できる設計と、その枚数を実際に当てられることは区別する。',
      '全0件の指標は標本ブートストラップで区間も[0,0]になり得るが、未知対局で真の確率が厳密に0だと証明したものではない。希少事例の率の推定には限界がある。','',
      '## 補助課題そのものの成績（手牌一致とは別）','',
      '補助出力を直接学習した構成だけを示す。無効にした出力層は未学習なので成績比較の相手にしない。4枚持ち等はほぼ0なので正答率が高くても、それだけで有効とはしない。学習データの頻度だけから決める定数予測も参考として併記。','',
      '| 構成 | 教えた課題 | 分類正答率 [95%区間] |','|---|---|---:|']
    labels=dict(current_shanten='現在の向聴数',kinds_at_least2='2枚以上の牌種数',kinds_at_least3='3枚以上の牌種数',kinds_equal4='4枚の牌種数')
    for c,tasks in r['auxiliary_prediction_metrics'].items():
        for key,m in tasks.items():
            if m['trained']:lines.append(f"| {NAMES[c]} | {labels[key]} | {fmt(m['accuracy'])} |")
    if 'teacher_frequency_baselines' in r:
        for key,m in r['teacher_frequency_baselines'].items():lines.append(f"| 学習頻度による定数予測 | {labels[key]}（常に{m['majority_class']}） | {fmt(m['accuracy'])} |")
    lines+=['','補助出力が当たっても、その情報が一組の手牌一致に役立ったとは限らない。手牌の採用判断は主比較を使う。','',
      '## 判断と限界','',verdict,
      'これは補助を足す場所・課題の定義・重み0.1・更新100対局という条件の結果。手全体を教える全方式が無効と一般化しない。一方、この結果だけから精度向上を確認した売りとは説明しない。',
      '合法ロン・放銃減少・未来のテンパイ時刻は今回評価しておらず、改善を主張しない。',
      '今回の最終は確認済みとなった。今回の結果を使って重みや構造を変えるなら、次の最終確認には別対局が必要。','',
      f"開発だけで選んだ構成：{NAMES[frozen['selected']['config']]}、seed {frozen['selected']['seed']}。最終結果を見て選び直していない。",
      f"12本の学習・保存確認の合計：{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。",
      f"データ準備・コード作成・学習・評価・本報告まで：{(time.time()-START)/60:.2f}分。",
      'GUI／engine・現行モデルは変更なし。3回の平均は評価値の平均で、確率を混ぜたアンサンブルではない。']
    p=OUT/'比較結果.md';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)
    with (OUT/'比較一覧.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['構成','平均一致枚数','95%下限','95%上限','一致割合','完全一致率','NLL','期待枚数MAE'])
        for c,m in r['models'].items():w.writerow([NAMES[c],m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['complete_hand_accuracy']['value'],m['count_nll']['value'],m['expected_count_mae']['value']])
        out.flush();os.fsync(out.fileno())
    short=OUT/'結果の要点.txt';short.write_text(verdict+'\n'+'\n'.join(NAMES[c]+': '+fmt(m['matches']) for c,m in r['models'].items())+'\n',encoding='utf-8');fsync(short)
    assert baseline_hashes()==read(OUT/'datasets.json')['baseline_hashes']
    elapsed=time.time()-START;assert elapsed<3600
    save(OUT/'completion.json',dict(status='complete',start_timestamp=START,completed_timestamp=time.time(),elapsed_seconds=elapsed,within_one_hour=True,models=12,configurations=4,seeds=3,train_games=100,development_games=100,final_games=50,verdict=verdict,production_unchanged=True,results_sha256=sha(OUT/'results.json'),report_sha256=sha(p),artifacts={str(q.relative_to(OUT)):sha(q) for q in [OUT/'protocol.json',OUT/'models_frozen.json',OUT/'evaluation_frozen.json',OUT/'input_audit.json',OUT/'teacher_checks.json']}))
    status('complete',minutes=elapsed/60);print(verdict)
if __name__=='__main__':main()
