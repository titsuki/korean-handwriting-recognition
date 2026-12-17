<!-- speckit-memory:start -->
# 実装アーキテクチャ

画像と期待する完成音節を1つのMobileNetV3-smallで照合するPythonパッケージ。画像特徴128次元と3成分Embedding各16次元を連結し、176→128→1のlogitを出す。復元はImageNet重みを取得せずweights=None。E00022 (hangul_verifier/model.py)

CLIはprepare/train/evaluate/benchmarkの4操作。入出力不良は終了1、引数不良は2、品質・件数未達は3を返す。E00015 (hangul_verifier/__main__.py)

FastAPIはlifespanで認識モデルと照合モデルを独立に読み込む。/checkは従来の認識、/verifyは期待文字をモデルにも入力する照合で、どちらもmultipartのfileとexpected_charを受け付ける。/verifyではNFC後の音節と対応集合を確認し、有限スコアと共通thresholdを比較する。/metadataはreadyとquality_statusを別に返す。本文6MiB・画像5MiB、PNG/JPEG、各辺2048まで。エラー時に合否を返さない。E00016 (hangul_verifier/api.py)

判定bundleはstate_dictと基本型metadataをまとめ、構造・成分順・対応文字・前処理・threshold・由来digestを検査する。評価情報は合否の集計と照合し、statusだけの合格宣言を受け付けない。weights-only/strictでCPU復元する。E00017 (hangul_verifier/artifacts.py)

最終評価はモデル・データ・コード・環境・固定ケースを事前凍結し、新旧を同じ組で比較する。評価ledgerは同じ最終資料に対する別freezeの採点を拒否する。HTTP benchmarkはwarmup後の逐次要求とサーバruntimeを保存する。E00023 (hangul_verifier/reporting.py)

README記載の正式結果は520音節、正例受理99.21%、近傍誤受理3.05%、通常誤受理0.20%。固定30画像の1件誤受理により総合品質はfailed。全音節・実アプリ入力の品質をこの結果から推定しない。E00002 (README.md)

未確定事項: 原資料の筆者独立性、実アプリで描いた文字への汎化、未対応音節。合格に向けた改善には独立した評価資料が必要。現在のコードが品質目標を達成済みという意味ではない。

元画像の取込は1枚ずつ復号し、正規化画素を一時ファイルへ順次保存する。metadataのみの監査では配列を保持しない。prepareは成功・失敗いずれでも一時ファイルを解放し、分割cacheをmemmapへ保存する。E00018 (hangul_verifier/data.py)

### Evidence references

- E00002: `README.md`
- E00015: `hangul_verifier/__main__.py`
- E00016: `hangul_verifier/api.py`
- E00017: `hangul_verifier/artifacts.py`
- E00018: `hangul_verifier/data.py`
- E00022: `hangul_verifier/model.py`
- E00023: `hangul_verifier/reporting.py`
<!-- speckit-memory:end -->
