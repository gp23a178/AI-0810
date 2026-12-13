精度改善候補6種類＋履歴/累積確率の組合せ（研究専用）

完了状態:
基本7モデル・各12epoch、独立補正7モデル・各12epoch、既存2モデルの確率平均を保存済み。
前回100対局と新規100対局について、既存4方式を含む計12方式の比較が完了した。
テスト9＋22件、保存/再開・確率/配分・対局分割・元モデルの保持・キャッシュ削除後の再検証に合格。
completion.json / verification.json / comparison_report.txtを確認する。
再確認はrun.pyで実行でき、完了済みの学習と評価個票は再利用する。cache.pyを再実行する必要はない。
再生成可能な一時配列は約12.8GB削除済み。仮想ディスク内で再利用できる容量であり、Dの空き増加量ではない。
Dの実空きは約10.3GB。ext4.vhdxは非sparseのため、ファイル削除とtrim後もWindows側の実空きは増えていない。
仮想ディスクのオフライン縮小は実施していない。

GUI/engine・本番推論コード・既定モデルへの導入は行わない。
保存モデルは435次元の研究用入力を受け付ける。現在の本番予測器へモデル名だけで切り替える形式ではない。

候補:
control: 対照（64/32、Dropout0.15、L2=0.001）
history: 対象者の公開履歴要約（最後の手出し牌34one-hot＋公開経過11値）
tail: 5クラスCE＋0.2×累積確率4閾値の平均BCE
wide: 128/64、Dropout0.10、L2=0.0003
rare: 毎batch最大16件を、基本500だけから作った異なる手牌文脈プールへ置換
suit: 萬/筒/索6通りのオンライン入替。入力と正解を一貫変換
history_tail: 履歴要約＋累積確率補助
ensemble: 既存の基本200/500＋各補正100の確率を固定0.5/0.5で平均。追加学習なし

基本500対局・独立補正100対局は全学習候補で共通。
前回の最終100は今回の開発比較、新規の未使用100は最終比較。
全候補のレシピと主比較（history_tail−control）は学習前にselection.jsonへ固定した。
他の候補の順位は探索的であり、そこから選んだモデルの確認にはさらに別の最終対局が必要になる。

学習はTensorFlow/Keras。seed42、12epoch、batch128、Adam0.001を維持。
各候補は独立した学習変数を持つ。共通データから損失をまとめて計算しても、対照の勾配が単独学習と一致することをテスト。
補正も同じ独立100・196パラメータ・12epoch。全方式で0〜4枚の確率、期待枚数、一致枚数最大化配分を一貫使用。
比較に追加するMSEの2参照モデルは確率分布を持たないため、従来のjoint配分を使い、分布NLLは算出しない。
評価局面・物理枚数制約・表示閾値・保有判定閾値は共通にする。
希少事例の教師はサンプリング時にのみ使い、モデル入力や評価時の推論には混入させない。

実行（プロジェクトルートから）:
python tenhou_data/experiments/candidate_suite500/prepare.py
python tenhou_data/experiments/candidate_suite500/cache.py
python tenhou_data/experiments/candidate_suite500/order_cache_streaming.py
python tenhou_data/experiments/candidate_suite500/test_candidates.py
python tenhou_data/experiments/candidate_suite500/run.py

中断からの復旧:
1epoch目の7モデルとoptimizer状態を保存済みだったため、それを起点に再開。
未完了epoch2の途中更新は採用しない。
メモリ不足とランダムIOの負担を避けるため、同じseed42のケース順と同じ希少事例の抽選列を逐次読込用の配列へ保存した。
ordered_cache_verification.jsonで実データ512＋512件を照合。単体テストでも変更前後の学習入力・教師・色入替結果が全て一致することを確認する。
ordered_io_migration.jsonは、特徴量・モデル・損失・学習条件が不変で、変更が読込処理だけであることを記録する。
checkpointの元学習ソースと、変更後の実行ソースはsources/とexecution_sourcesにSHA256で対応させて保存する。
中断再開でshuffleやDropoutの乱数列まで連続実行と完全一致することは保証しない。
2epoch完了後、CPU実行スレッドをintra-op2/inter-op4から1/7へ変更した。
同じチェックポイントの予測値・損失・勾配は変更前後で完全一致した（thread_execution_verified.json）。
計測用コピーの512更新は約10.7秒から6.5秒へ短縮。計測で更新した重みは採用しない。
実モデルはepoch2のoptimizer込み保存状態から再開。execution_threading_migration.jsonとソース別SHAで経緯を記録する。
XLAも測定したが遅かったため採用しなかった。学習条件・更新回数・レシピは変更しない。
補正開始時は入力配列のファイルキャッシュ残留を監視が検知して停止した。
補正用の各chunkをRAMへコピーした後、確率配列とともに入力・教師の元ファイルページも解放するよう修正した。
calibration_memory_recovery.jsonに変更前後の学習ソースSHAと、変更がキャッシュ解放の引数だけであることを記録する。
この停止では補正の完了epochは0であり、基本12epochの保存済みモデルはそのまま使用する。
補正1epoch完了後の切替時にも一時的なメモリ増加があったため、実験子プロセスの環境を
MALLOC_ARENA_MAX=2、MALLOC_TRIM_THRESHOLD_=131072として補正1epochの保存状態から再開した。
設定はbounded.pyと各stageのprocess_environment.jsonに保存し、OSの設定やモデルの数値計算は変更しない。
補正の中断再開もshuffle乱数列が連続実行と完全一致する保証はないが、7候補は同じ再開条件で比較する。

資源:
プロセスの監視でWSL全体がホストを圧迫する前に実験だけを停止する。
読み終えた実験用ファイルのキャッシュを解放し、OS全体の設定や他アプリは変更しない。
一時的な順序変更ファイルは2GiB以上の空きを確認して作成し、基本学習完了後に元配列とともに削除する。
補正用の固定確率はfloat32を維持し、特徴量や信号配列を候補ごとに複製しない。
本番モデル・元ZIP・変換CSV・学習設定・最終チェックポイント・比較の個票は保持する。

成果物:
models/raw/<候補>: 基本500で学習した分布モデル
models/calibrated/<候補>: 独立100で補正したモデル（ensembleもここ）
comparison_report.txt / final/comparison.json / development/comparison.json
verification.json / pipeline_status.json / base_checkpoints/ / calibration_checkpoints/
全体の一致枚数と2〜4枚の精度は別に評価し、負の結果も記録する。
