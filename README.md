# 2026_yoshida-main
2026年度の卒業研究での使用コード

# CSC-LISTA と SNN・ReLU 近似の比較

```text
.venv/                Python仮想環境
models/               CSC-LISTA と予測器の学習済み重み
datasets/             CIFAR-10とデータセット情報
teacher_training/     元のCSC-LISTAの学習コード
  json/               教師学習の設定
snn_approximation/    SNN・ReLU 予測器の学習・評価コード
  predictors.py         SNN・ReLU の予測器
  json/               教師と予測器の指定、予測器の学習、評価の設定
result/               Matplotlibの描画コードと生成したPNG
  json/               比較の測定値
README.md
requirements.txt      すべてのPythonコードの依存パッケージ
```

以下はプロジェクト直下から実行します。

## 準備

このPCの `.venv` は、すでにインストール済みの親フォルダーの環境へのジャンクションです。この場所で引き続き利用できます。

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

別のPCでは、プロジェクトのファイルをコピーしてから Python 3.14 で新しい `.venv` を作り、同じコマンドで依存パッケージを入れてください。

## 1. 元のCSC-LISTAを学習

`teacher_training/json/config.json` で学習条件を設定します。既定はCIFAR-10、30エポックです。

```powershell
& '.\.venv\Scripts\python.exe' .\teacher_training\train_ML_CSC_Image_Classifier.py
```

重み、設定、学習ログ、精度と損失のグラフは `models/<実行日時>/` に保存されます。

## 2. SNN・ReLU 予測器の学習と比較

`snn_approximation/json/model_config.json` の `"predictor_type": "snn"` を `"predictor_type": "relu"` に変更すると、ReLU 予測器に切り替わります。現在の設定は第3層の末尾から2番目の符号を予測して2回分の反復を置き換え、最後の1回は通常の LISTA 更新を実行します。

両予測器は、現在の符号と直前の更新量を入力とし、同じ幅の `1×1` 畳み込みと残差補正を使います。中間層の活性化には、SNN で2ステップの LIF 発火の平均を、ReLU で連続値の ReLU 出力を使います。教師、近似する層、更新回数、乱数シード、学習・評価条件をそろえ、`predictor_type` だけを変えて各予測器を学習します。

SNN の発火閾値は予測器が入る層ごとに1つ持ちます。新規学習時は学習データの先頭バッチから初期値を求め、他の重みと一緒に最適化します。学習した閾値は重みファイルに含まれ、評価 JSON では `snn_firing_thresholds` に記録されます。閾値を持たない旧チェックポイントは当時の固定値 `1.0` で評価できます。

膜電位の保持率も層ごとに学習します。初期値は `0.75` で、値が小さいほど漏れが大きくなります。評価 JSON の `snn_membrane_decay` に学習値を記録し、保持率の記録がない旧モデルは `0.75` で評価します。

```bash
.venv/bin/python snn_approximation/snn_lista_accelerator.py
```

```powershell
& '.\.venv\Scripts\python.exe' .\snn_approximation\snn_lista_accelerator.py
```

重みを再利用するときは `--checkpoint <重みファイル>` を指定します。JSON で重みと同じ予測器の種類、教師、置き換える更新回数を選びます。対象層はチェックポイントから読み込みます。従来のチェックポイントは SNN として読み込めます。

結果は `result/json/metrics.json`、`metrics2.json` のように連番で保存され、`predictor_type` で種類を確認できます。新しく学習した重みの保存先は SNN が `models/SNN/snn_update*.pth`、ReLU が `models/ReLU/relu_update*.pth` です。`--output <フォルダー>` で結果と新しく学習した重みを指定先に保存できます。

比較には `accuracy.fast` の分類精度、`forward_seconds.fast` の推論時間、`relative_code_l2_error.fast` の元モデルに対する最終符号の相対誤差を使います。符号誤差を比較する場合は `skip_ablation` を `false` にします。推論時間は同じ端末・デバイス・バッチサイズで比較します。

## 3. 比較グラフの保存と再描画

評価が完了したら、保存された JSON からグラフを作成します。凡例は記録された予測器の種類に応じて表示します。

```powershell
& '.\.venv\Scripts\python.exe' .\result\plot_csc_lista_vs_snn.py
```

引数なしでは `result/json/metrics.json` を読み込みます。別の測定結果を描くときは、`--metrics` で使うJSONを指定します。PNGの保存先は `--output` で指定できます。同名のPNGがある場合は、`csc_lista_vs_snn2.png`、`csc_lista_vs_snn3.png` のように連番で保存します。指定した名前が数字で終わる場合は、`csc_lista_vs_snn2_2.png` のように連番を追加します。

```powershell
& '.\.venv\Scripts\python.exe' .\result\plot_csc_lista_vs_snn.py --metrics .\result\json\metrics2.json --output .\result\csc_lista_vs_snn2.png
```

## 設定 JSON の項目

### `snn_approximation/json/model_config.json`

| 項目 | 内容 |
| --- | --- |
| `predictor_type` | `"snn"` は LIF 発火を使う予測器、`"relu"` は ReLU を使う予測器。省略時は `"snn"`。 |
| `target_dataset` | 評価対象のデータセット。予測器の学習・評価は現在 `"CIFAR10"` に対応。 |
| `teacher_directory` | 教師の `model.pth` と `config.json` が入ったフォルダー。相対パスはプロジェクト直下を基準とする。 |
| `seed` | 重みの初期化、学習・評価画像の抽出、学習バッチの並べ替えに使う乱数シード。 |
| `threads` | PyTorch の CPU スレッド数。`--threads` で上書きできる。 |
| `skipped_updates` | 対象層ごとに近似で置き換える LISTA 更新回数。指定できる値は `1` または `2`。`--skipped-updates` で上書きできる。 |
| `approximate_layers` | 近似を使う層の番号の一覧。最初の層は `1`。`--approximate-layers` で上書きでき、チェックポイント評価時は保存された層が使われる。 |

### `snn_approximation/json/snn_training_config.json`

SNN と ReLU の予測器で共用します。

| 項目 | 内容 |
| --- | --- |
| `fit_images` | 教師の反復履歴を集める学習用画像の枚数。`--fit-images` で上書きできる。 |
| `epochs` | 予測器の学習エポック数。`--epochs` で上書きできる。 |
| `learning_rate` | 予測器を学習する AdamW の学習率。 |
| `batch_size` | 教師の反復履歴を集め、予測器を学習する際の1バッチあたりの画像枚数。 |

### `snn_approximation/json/evaluation_config.json`

| 項目 | 内容 |
| --- | --- |
| `test_images` | テスト用画像の枚数。`--test-images 10000` で CIFAR-10 のテストセット全件を評価できる。 |
| `batch_size` | 推論時間と精度を測る際の1バッチあたりの画像枚数。 |
| `skip_ablation` | `true` で単純な更新省略・外挿との追加比較と最終符号誤差の測定を省略。`--skip-ablation` または `--no-skip-ablation` で上書きできる。 |

### `teacher_training/json/config.json`

| 項目 | 内容 |
| --- | --- |
| `target_dataset` | 教師モデルを学習するデータセット名。 |
| `batch_size` | 教師の学習・評価時の1バッチあたりの画像枚数。 |
| `num_epochs` | 教師の学習エポック数。 |
| `learning_rate` | 辞書フィルタなど、しきい値以外のパラメータの学習率。 |
| `learning_rate_lambdas` | LISTA の学習可能なしきい値パラメータの学習率。 |
| `lambda_recon` | 再構成損失の重み。 |
| `lambda_sparse` | 符号に対する L1 正則化の重み。 |
| `lambda_dict` | 辞書に適用する近接演算のしきい値。 |
| `lambda_group` | 符号のチャネル単位のグループ正則化の重み。 |
| `lambda_class` | 分類器の重みに適用するソフトしきい値。 |
| `method` | LISTA の符号化方式。`"group"` はチャネル単位の縮小を有効にする。 |
| `layer_specs` | LISTA 層ごとの設定。`dim` は出力チャネル数、`kernel` はカーネルサイズ、`stride` はストライド、`T` は反復回数、`prox` は辞書に使う近接演算。 |
| `base_model` | 設定の保存時に、初期重みの読み込み元を記録する項目。通常の学習コマンドでは `"None"`。 |
