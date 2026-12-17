<!-- speckit-memory:start -->
# 観測可能な要件と現状

利用者は切り出した手書き1文字と期待文字を渡し、その文字として一致するかを確認する。全対応音節に共通の1モデルへ画像と期待文字を直接入力する。何の文字かの自由認識、筆順や美しさの採点は提供範囲外。E00002 (README.md)、E00022 (hangul_verifier/model.py)

/verifyの成功応答はexpected_char/correct/score/threshold/model_version。scoreは有限の0〜1で、correctはscore>=thresholdと一致する。NFC同値の合成済み・分解表現は同じ音節となる。従来の/checkは画像のみで認識してから期待文字と比較し、partsとcorrectを返す。E00016 (hangul_verifier/api.py)、E00002 (README.md)

/verifyの入力不備・未対応・機能利用不可は通常の不一致と区別し、errorのcode/message/fieldだけを返す。破損400、上限413、形式415、文字やフィールド不備422、モデル利用不可503。対応一覧・入力上限・共通threshold・version・quality_status・report_idを/metadataで確認できる。E00016 (hangul_verifier/api.py)

保存した判定一式に必要な設定や重みが不足・不整合なら利用不可。診断用や未調整モデル、旧認識器をAPIの代替として読み込まない。評価情報のない調整済みモデルはnot_evaluatedであり、readyと合格は同義でない。E00017 (hangul_verifier/artifacts.py)

実装は最終の区分別・文字別指標、近傍相違部位、30画像の切替、白紙100画像、固定1,000組の復元、既存方式との比較を報告し、未達ならfailedとする。目標未達を隠さず、同じ最終集合で別候補を選び直さない。E00023 (hangul_verifier/reporting.py)

品質の現状: 対応520音節、率の目標を満たしたが固定30画像の1件が未達で総合failed。全11,172音節や実利用手書きへの品質は未確認。学習・機能の実装完了と品質の合格を区別する。E00002 (README.md)

データ監査は全対応文字のsplit別実手書き・合成正例数、近傍/通常の候補文字数と候補画像数、既知筆者数・筆者不明画像数、合成割合、領域をまたぐ群数を保存する。全筆者が判明しない場合のwriter_countはnull。同じ筆者・派生元の固定testへの混入は拒否する。E00018 (hangul_verifier/data.py)

### Evidence references

- E00002: `README.md`
- E00016: `hangul_verifier/api.py`
- E00017: `hangul_verifier/artifacts.py`
- E00018: `hangul_verifier/data.py`
- E00022: `hangul_verifier/model.py`
- E00023: `hangul_verifier/reporting.py`
<!-- speckit-memory:end -->
