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
