archive未使用100対局の評価実験

比較レポート: comparison_report.txt
課題と改善案: findings_and_next_steps.txt
数値結果・群別の参考区間: comparison.json
抽出対局・除外208対局・モデルのSHA256: selection.json
完了状態: completed.json
最終検証: verification.json

実行順:
python tenhou_data/experiments/archive_holdout_100/prepare.py
python tenhou_data/experiments/archive_holdout_100/compare.py
python tenhou_data/experiments/archive_holdout_100/summarize.py
python tenhou_data/experiments/archive_holdout_100/analyze.py

全100対局の予測前に抽出とモデルを固定。学習・補正再推定・閾値調整は行っていない。
compare.pyは対局ごとの完了JSONを検証して再開する。完了後の再実行で100件の保存結果を再利用できることも確認済み。
一部範囲はevaluate_tail.pyで並行評価した。主処理と同じ評価関数・モデル・設定ハッシュを使い、完了ファイルのみを公開した。
per_gameが正式な100件の結果。range_*_worker_resultsとtail_worker_resultsは並行処理の控え。
preflight_before_resume_format_fixは、設定JSONの再読み込み形式を修正する前の事前確認記録。正式集計には使用していない。
旧8対局の結果は上書きせず、GUI/engineと既定モデルも変更していない。

今回の100対局は、今後の改善案を考える材料として使用したため、次のモデル開発では開発用評価として扱う。
別の最終判定用対局を温存し、選手・年代・実運用局面への汎化は別の検証で確認する。
