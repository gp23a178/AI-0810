# H/D/P・短時間比較研究

ユーザーの実行指示に従い、計画を実行した研究専用フォルダ。GUI／engine・導入モデルは変更しない。

## 先に読むファイル

- `比較結果.md`：条件、全体指標と95%区間、警告のTP/FP/FN、処理時間、結論。
- `研究結果台帳.json`、`比較一覧.csv`：対話履歴に依存せず数値を引き継ぐための記録。
- `completion.json`：完了状態と全体時間。`status.json`：最新の処理区切り。
- `verification.json`：重複・公開入力・枚数制約・既存モデル不変性の確認。
- `datasets.json`：更新100・開発100・最終50対局。開始時点の不変な抽出記録。
- `selection_frozen.json`：最終評価を開く前に固定した重み・補正・閾値。
- `pre_final_checks.json`：最終正解未展開時点の照合記録。
- `results.json`：3seed平均と代表seedの警告件数、全seedの警告結果。
- `strata.json`：事前に計画した巡目・副露・立直別の探索的補足。
- `cleanup.json`：削除した再生成可能キャッシュと一時PDF抽出の一覧。研究結果は削除しない。

## モデルの使い分け

Hは手牌分布だけ、Dは向聴・ロンだけ、Pは全てを学習した。名目パラメータ数を揃えるため同じ出力層を持つが、**Hの向聴／ロン層、Dの手牌層は未学習なので使用しない。** 各`models/{H,D,P}/model_card.json`を参照。

Hの進行度・ロン推定は128組の仮手牌から別に求めた。128組中の割合は真の警告的中率ではない。全モデルの実際の正誤は、独立した未使用50対局で評価した。

## 中断・再開時

まず実行中プロセスと完了記録を読む。`completion.json`がcompleteなら追加学習や最終評価を重複起動しない。既に開いた今回の最終50対局は今後の選択・調整には使えても、新しい最終確認には再利用しない。

実行順の記録（完了済みのものを再起動する指示ではない）：

```text
prepare.py train development
train.py
predict.py development
predict.py final
report.py
verify.py
strata.py
cleanup.py
render_results.py
```

全てリポジトリ直下からWSLの既存venvのPythonで実行した。スクリプトの固定期限は2026-12-20 08:09:51日本時間で、データ準備・コード作成・報告まで含めるために最初の確認時刻から計測した。

開発の4局面診断は速度確認後に全局面へ拡張した。最終正解を開く前の変更で、変更記録は`pre_final_coverage_amendment.json`、初期診断は`diagnostics/`に残している。

以前の`datasets.json`や`protocol.json`にある`final_labels_opened:false`は、そのファイルを固定した時点の記録である。現在の評価完了状態は`final_predictions_complete.json`と`completion.json`で判断する。
