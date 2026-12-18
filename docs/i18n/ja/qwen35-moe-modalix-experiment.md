# Qwen3.5-35B-A3B で画像トークンのマージをテストする

この統合は実験段階です。Modalix では通常のデコードを使用してください。35B モデル全体のエンドツーエンド検証はまだ必要です。エキスパートのストリーミングでは DFlash はサポートされません。

対応するエキスパートの ELF と学習済みエキスパートのレコードを含むコンパイル済みバンドルを `MODEL_DIR` に指定します。レコードの既定のディレクトリは `expert_files` です。外部バンクの場合は、そのルートを `SIMA_LLIMA_EXPERT_DIR` に指定します。テンプレートのエキスパートしか含まないバンドルではモデルを実行できません。

各コマンドを新しいセッションで実行し、同じ画像とプロンプトを使用してください。

```bash
unset COUPANG_VISUAL_GRID
llima run "$MODEL_DIR" --image_token_merge 0
llima run "$MODEL_DIR" --image_token_merge 0.25
llima run "$MODEL_DIR" --image_token_merge 0.5
```

448 × 448 の画像では、各設定でそれぞれ 196、147、98 個のトークンが残ります。回答と最初のトークンが出るまでの時間を確認してください。ビジョンエンコーダーは引き続き画像全体を処理します。プロンプトの短縮によってグループの境界を越えた場合にのみ、プリフィルのグループ数が減ります。元のモデルの準備とキャッシュ設定については `tests/runtime/qwen35-moe-modalix-experiment.md` を参照してください。

## エキスパートのグループ化（オプション）

統合 INT4 バンク、n1/n128 グラフ、ホスト側の上位 8 エキスパートの選択、8 エキスパートを融合したデコードカーネルが必要です。基本テンプレートのコンパイル後、同じ SDK 環境で次のコマンドを実行します。

- `EXPERT_DIR` に 1 エキスパート分のリトルエンディアン BF16 ファイル `gate_up_proj.bin`（1024 × 2048）と `down_proj.bin`（2048 × 512）があるディレクトリを指定します。
- `REFERENCE_RELOC` にバンクの単一エキスパート用 INT4 `*_mla_reloc.json` を指定します。ゲートと上方射影は入力 1024 チャネル、下方射影は 512 チャネルを 1 ブロックとします。
- `KERNEL_DIR` にチェックアウト先の外にある出力ディレクトリを指定します。

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
```

コンパイラは各スロットの再配置マップを検証してから `prefill8x16.elf`、`decode2.elf`、`decode4.elf` を出力します。ディレクトリを Modalix にコピーし、`KERNEL_DIR` にボード上のパスを指定します。次の設定では 16 GiB の共有キャッシュを確保し、10,240 件のレコードを事前に読み込みます。進捗は標準エラー出力で確認し、起動時間は別に測定してください。

```bash
unset COUPANG_VISUAL_GRID
unset SIMA_LLIMA_EXPERT_MIN_WEIGHT
export SIMA_LLIMA_EXPERT_GROUPED_DIR="$KERNEL_DIR"
export SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16
export SIMA_LLIMA_EXPERT_PREFILL_SLOTS=128
export SIMA_LLIMA_EXPERT_SLOTS=8
export SIMA_LLIMA_EXPERT_FUSED=1
export SIMA_LLIMA_EXPERT_FUSED_GROUP=8
export SIMA_LLIMA_BATCHED_DISPATCH=0
export SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES=17179869184
export SIMA_LLIMA_EXPERT_PRELOAD_ALL=1
export SIMA_LLIMA_EXPERT_BUFFERED_IO=1
export SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1
export SIMA_LLIMA_EXPERT_DECODE_POLICY=full
llima run "$MODEL_DIR" --image_token_merge 0.25
```

プリフィルでは 16 行のジョブを 8 件ずつ送信します。選択した全エキスパートが寄与しますが、BF16 の加算順序が変わる場合があります。同じマージ率とプロンプトで出力を比較してください。

デコードの既定値（`full`）では 8 エキスパートすべてを使います。近似デコードを試すには `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4` を設定してモデルを再起動します。層 0–3 と 32–39 では上位 4 個、層 4–31 では上位 2 個を残します。残した各重みを、それらの合計の 0.65 乗で割るため、回答が変わることがあります。元の実行方法に戻すには `SIMA_LLIMA_EXPERT_GROUPED_DIR` と `SIMA_LLIMA_EXPERT_DECODE_POLICY` の設定を解除します。

スロットあたり 8 行で比較するには、コンパイル時に `--packed-rows 8` を追加し、`prefill8x8.elf` をボードにコピーしてから、モデルの起動前に `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=8` を設定します。プロンプトのグループは引き続き 128 トークンです。

## エキスパートバンクの事前パック

繰り返し起動する場合は、モデルを保存したマシンで共有の v2 INT8 バンクを一度変換します。C++20 と nlohmann/json ヘッダーを用意し、チェックアウトしたリポジトリから実行してください。出力先には新しいディレクトリを指定し、15.12 GiB と予備の 6 GiB の空き容量を確保します。

```bash
g++ -std=c++20 -O3 -pthread -Iruntime/src tools/pack_qwen35_experts.cpp -o /tmp/pack_qwen35_experts
bank="$MODEL_DIR/expert_files-int4"
/tmp/pack_qwen35_experts "$MODEL_DIR/expert_files" "$bank" &&
    export SIMA_LLIMA_EXPERT_DIR="$bank"
export SIMA_LLIMA_EXPERT_SLAB_BYTES=50724864
```

n1 と n128 のインデックスは同じ INT4 レコードを共有します。16 GiB のキャッシュと対応するカーネルを使います。バンクを Modalix に転送した場合は `SIMA_LLIMA_EXPERT_DIR` に転送先のパスを設定します。元のバンクに戻すにはこの設定を解除します。

## 画像処理の実験（オプション）

ToMe と投機的デコードを無効にし、128px または 448px のエンコーダーで `COUPANG_VISUAL_GRID=4x3` を設定すると、画像を 4 列 3 行に集約します。27 層の 128px エンコーダーに 6 枚の画像を直接渡す場合、`SIMA_LLIMA_QWEN_FAST=1` で単一の順序付きキューを使います。キャッシュ済みの画像やトークンをマージする画像は通常どおり処理します。この設定では単語の途中で ASCII 文字列を出力することもあるため、通常のサービスでは設定しないでください。
