# LFM3 Audio コントリビューター向け手順

この実験的な手順では `LiquidAI/LFM3-Audio-2B` を Modalix 向けにコンパイルし、`<sima_lmm/AudioModel.hpp>` を通じて音声入力、文字起こし、テキスト読み上げ、テキストと音声の交互生成を実行します。標準の `llima-compile`、`llima run`、Neat GenAIServer は、この音声アーキテクチャを登録していません。

## チェックポイントとアーキテクチャ

リビジョン `58b8831d765fdb2e68e67595b0ff638616c7f8ce` の浮動小数点 safetensors チェックポイントを使用します。コンパイルに必要なのは `config.json`、`generation_config.json`、`model.safetensors`、トークナイザー JSON、および `audio_tokenizer/{config.json,model.safetensors}` です。数値参照テストには固定チェックポイントのカスタム Python ファイルも必要です。コンパイラはこれらを実行せず、設定とテンソルヘッダーを調べてロードします。参照テストでは、レビュー済みの固定ソースを意図的に実行します。

LFM2.5 Audio と比べ、24 層の言語バックボーンはヘッドごとのスカラー sigmoid ゲート、sandwich 正規化、カーネル幅 7 の畳み込み、異なるグローバル・ローカル回転幅を追加します。入力エンコーダーは因果的な 32 トークン窓の LFM2 ブロックを使用します。深度デコーダーは双方向マスク付きの 3 パスで 12 コードブックを予測し、各パスで 4 スロットを確定します。LiquidCodec は有限スカラー量子化と LFM3 デコーダーを使用します。このため新しいグラフとランタイム処理が必要です。

計算用重みは INT8、活性値と KV は BF16（`A_BF16_W_INT8`）を使用します。ホストの埋め込みテーブルはチェックポイントのデータ型を維持します。CPU の信号処理は log-mel 抽出と逆 FFT・重ね合わせを担当します。BF16 は IEEE FP16 ではありません。

ネイティブエンコーダーのプロファイルには `--audio-frames >= 9` が必要です。パッケージングはトークナイザーのフィンガープリントを確認し、ランタイムは形状 `[2016, 4]` の `fsq_codes` を含むルックアップテーブルの形状を検証します。バックエンドはモデルのメタデータ、プロンプト、タスク設定、生成規則を提供します。モデル全体のテストは入力時間とともに最初の表示テキストと最初の PCM までの時間を出力し、タイマーはエンコード前に `AudioModel::generate` 内で開始します。ランタイム変更後は、実機で新しい時間測定と音声検証を行う必要があります。

## 15 秒モデルをコンパイルして準備する

現在の LLiMa ブランチで選択されたコンパイラとランタイムの依存関係を使用します。チャネル置換に対応していない古い Model SDK ビルドでは、現在の回転位置埋め込みグラフをコンパイルできません。

Model Compiler 環境で、リポジトリのルートから実行します。

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm3_audio.py /path/to/snapshot \
  -o /path/to/lfm3-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm3_audio_runtime \
  /path/to/snapshot /path/to/lfm3-build
```

これらは LFM3 の既定値で、言語コンテキストは 1,024 トークンです。計画は **120 ユニット**で、バックボーン 76、エンコーダー 27、深度デコーダー 2、音声デトークナイザー 15 ユニットです。ビルドは SDK グラフ、MPK アーカイブ、`audio_compile_manifest.json` を出力します。パッケージ化により、120 個の MLA ELF、ホスト側テーブル、トークナイザー資産、音声プロセッサーの BOS 付き ChatML テンプレート、`audio_runtime.json` を含む `runtime/` を作成します。ルートのテキストテンプレートは format-version-1 の音声プロンプトではありません。

パッケージ化は、チェックポイントハッシュ、グラフ署名とパラメーター、ネイティブ設定、コンパイル済みインターフェース、アーカイブハッシュを検証します。各アーカイブには MLA セグメントが 1 つ必要で、A65 へのニューラル計算フォールバックは許可されません。ネイティブのフロントエンド、回転位置埋め込み、深度スケジュール、サンプリングの契約は、非対応の派生設定を拒否します。コンパイルだけでは数値的一致や音声品質を確認できません。

`--list`、`--component encoder`、`--unit 'backbone_n1_layer*'` でユニットを確認または選択します。部分ビルドを完成モデルとしてパッケージ化することはできません。`--resume` は一致する完成済みユニットを再利用します。入力、オプション、バージョンを変更するときは新しいビルドディレクトリが必要で、グラフソースを変更した場合は再コンパイルが必要です。

16 kHz では最大 240,400 サンプル（15.025 秒）を受け付けます。ブラウザの録音上限表示は 15 秒に切り下げます。短いクリップでも、エンコーダーはコンパイル済み入力枠全体を実行します。実際の音声が長くなると、言語プリフィル処理も増えます。深度デコーダーや波形デコーダーの形状は変わりません。

## サーバーをビルドして起動する

Palette SDK とリポジトリで固定された Runner 依存関係を使用します。

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

Modalix に対応する候補版 core と Runner ライブラリをインストールするか、専用ディレクトリに配置します。core ライブラリの隣に Runner の `neat/runtime/` 構成を維持してください。コンパイラ用 Python やチェックポイントのカスタムコードはデバイスの依存関係ではありません。

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_audio_server \
  /path/to/lfm3-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/audio 8096 127.0.0.1
```

以前の `sima_lmm_lfm2_audio_server` という名前と Web 資産の場所も引き続き使用できます。ページは health からモデル名と録音上限を取得します。ノート PC で次のトンネルを起動したままにして、**http://localhost:8096** を開きます。

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

ブラウザのマイクへのアクセスを許可し、ノート PC のマイクとスピーカー、またはヘッドセットを使用します。Modalix に USB オーディオデバイスは不要です。localhost はマイク録音に必要なセキュアブラウザコンテキストを提供します。同時に処理できるリクエストは 1 つで、サーバーに認証や TLS はありません。

HTTP 契約、キャンセル、インストール済み C++ API は [LFM2.5 Audio の手順](lfm2_audio_development.md)と共通です。LFM3 のテキストは貪欲法を使用し、音声は固定された生成設定である temperature 1.0、top-k 128、過去 4,096 フレームに対する反復ペナルティ 1.1 を使用します。各リクエストで状態とサンプリングシードをリセットし、ロード済み重みは維持します。

録音済みリクエストの到着後に入力をエンコードします。出力 PCM は各コーデックフレームの復号時にストリーミングされ、最初のコールバックは 60 ms、以降のフレームは 80 ms、終了処理で残りの 20 ms を出力します。これは再生時間であり、計算時間を保証するものではありません。マイク入力の逐次プリフィルと全二重会話はこの API の対象外です。

## 検証する

準備済みモデルキャッシュ内の固定チェックポイントを使用します。

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm3_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

グラフ検証は、バックボーンの畳み込み、ゲート付き attention・回転経路、融合深度デコーダー、サブサンプリング、コーデック投影を固定参照と比較します。プロンプト検証は音声プロセッサーのテンプレートを確認します。

Modalix で候補版パッケージと実行中のサーバーをテストします。

```bash
sima_lmm_audio_model_test /path/to/lfm3-build/runtime /path/to/question-16k.f32
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/lfm3-check --max-silence-seconds 2
```

非公開の `sima_lmm_lfm2_audio_prefill_test BUNDLE OUTPUT_F32 --long-window` は LFM3 にも対応します。256 トークンのローカル attention 境界をまたぎ、1,024 トークンのコンテキスト端まで、プレフィックス状態と継続状態を取得します。`--serial` を追加すると 1 トークンずつ評価し、`--check-serial` を追加するとグループ処理と逐次処理の隠れ状態が完全に一致することを要求します。

LFM3 のバックボーンプリフィルは、LFM2.5 と同じ対策を使用し、64 トークン全体の投影を維持しながら MLP 活性値を 32 トークン領域で評価します。分割していない 64 トークンの MLA 順伝播経路は、量子化 SDK 参照および逐次実行と異なる結果になりました。畳み込み、ゲート付き attention 後段、最終 FFN のコンポーネント検証は、この差を再現し、書き換えを検証します。エンコーダー、深度デコーダー、コーデックのグラフ方針は維持します。

独立した行が 1 つのバックボーン RMS 正規化は、同一の 2 行を評価して最初の行を返します。マルチヘッドの query/key 正規化は元の形状を維持します。単一行の MLA 正規化は、長いプレフィックスから取り出した入力で量子化 SDK と異なる丸め結果になりました。2 行形式は SDK の計算、重み、epsilon、公開形状を保ち、一貫したバッチ用カーネルを選択します。

最初の可視テキスト、最初の音声コード、最初の PCM、完了を別々に測定します。サーバーの時間は録音、アップロード、ネットワーク、再生を除外します。最初の PCM は低音量の場合があるため、実音声で聞こえ始める時点、全文の発話、自然な EOS、長い低音量区間、持続出力速度も確認してください。コンポーネント時間と合成データ比較だけではリアルタイム性能を確認できません。

DevKit CI はコンパイルされた全120個の ELF で必須の `runtime.lfm_audio.lfm3` ケースを実行します。インストール済みの公開 API で ASR、TTS、音声対話、自然な EOS と復旧を検査します。固定フィクスチャと準備方法は[テストガイド](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)を参照してください。
