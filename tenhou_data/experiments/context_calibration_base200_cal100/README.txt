局面条件付き全5クラス確率補正（基本NN200対局＋独立補正100対局）

結果: comparison_report.txt
最終評価の数値: final/comparison.json
前回100対局の共通観測比較: development/comparison.json
モデル・分割・推論・学習完了の検証: verification.json

基本NNはpifw_count_distribution_0to4_200の重みを固定する。
新しい補正100対局と新しい最終評価100対局は、過去に使用した308対局とは重複しない。
前回評価100対局は開発用比較に使い、補正学習には入れない。
今回の新モデルと対照モデルは同じ独立100対局・同じバッチで補正を学習する。
新モデルは48信号・196パラメータ、対照は従来6信号・28パラメータ。
基本NNの学習対局200と補正100を合わせ、モデルは300_gamesに保存する。
0〜4枚の確率分布、期待枚数、配分は一貫した補正後分布を使う。
GUI/engineおよび既定モデルは変更しない。

2026-12-04 容量整理後の状態:
学習・最終評価・開発用比較はすべて完了済み。数値は上記の結果ファイルを参照する。
再生成可能な学習・評価配列キャッシュは削除済みだが、元牌譜、変換CSV、モデル、学習状態、評価結果は保持している。
train.pyは完了済みモデルを確認して終了する。verify.pyは保存したキャッシュの分割情報を参照し、配列を再生成せず検証する。
確認だけの場合はtrain.pyとverify.pyを実行する。以下のcache_*.pyは再学習・再構築が必要な場合のみ実行する。
キャッシュ再生成前にはDドライブの実空き容量を確認し、最低2GiBの余裕を確保する。容量不足の場合は作成前にエラーにする。
容量整理の詳細: ../../maintenance/2026-12-04/maintenance_report.txt

最初から構築し直す場合の実行順（すべてリポジトリのルートから）:
python tenhou_data/experiments/context_calibration_base200_cal100/prepare.py
python tenhou_data/experiments/context_calibration_base200_cal100/cache_inputs.py
python tenhou_data/experiments/context_calibration_base200_cal100/cache_final.py
python tenhou_data/experiments/context_calibration_base200_cal100/cache_development.py
python tenhou_data/experiments/context_calibration_base200_cal100/train.py
python tenhou_data/experiments/context_calibration_base200_cal100/baseline_final.py
python tenhou_data/experiments/context_calibration_base200_cal100/evaluate.py --role final
python tenhou_data/experiments/context_calibration_base200_cal100/evaluate.py --role development
python tenhou_data/experiments/context_calibration_base200_cal100/summarize.py
python tenhou_data/experiments/context_calibration_base200_cal100/verify.py

baseline_final.pyは候補の固定12epoch学習と並行実行できる。既存モデルの結果で学習設定や採用epochは変更しない。
並列範囲の例: --start 0 --end 34、--start 34 --end 67、--start 67 --end 100。
同じ役割の設定JSONが作成された後、重ならない範囲を実行する。
各対局の結果は原子的に保存し、再実行で設定ハッシュを検証して再利用する。
前回100対局の既存方式は保存済み結果を再利用し、観測・正解枚数の一致を検証する。

この実験で最終評価の結果を確認した後、さらに方式を選ぶ場合は今回の最終評価100対局も開発用に扱う。
選手を完全に分離した評価ではなく、高段位アーカイブ条件での対局単位の検証である。

中断からの復旧記録:
学習は12epochまで終了しており、追加学習は行わず保存モデルを使用した。
モデル情報の評価局面数に残っていた旧8対局の値を修正した（metadata_repair.json）。重みは不変。
WSL再起動で空になった19件の評価JSONはwsl_restart_recoveryの.invalidに保存し、正式結果として再計算した。
正式な評価はfinal/per_gameとdevelopment/per_gameの各100件。途中停止したログや.invalidは正式な集計に含めない。
現在のatomic_jsonは、ファイル書き込みとrename後のディレクトリをfsyncしてから完了とする。
eval_final_detached.logとeval_development_detached.logに、100対局完了とモデル不変の確認を記録している。
