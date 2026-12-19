# LFM2.5 Audio コントリビューター向け手順

この実験的な手順では、音声入出力を備えた `LiquidAI/LFM2.5-Audio-1.5B` をコンパイルして実行します。専用のコンポーネントコンパイラ、ネイティブ音声 API、オプションのブラウザ用マイク・スピーカーサーバーを提供します。通常の `llima-compile`、`llima run`、Neat GenAIServer は、この音声アーキテクチャを登録していません。

## モデルと精度

リビジョン `95d7e5a0ca706151aa7b7989275a902007a04cbe` の未量子化チェックポイントを使用します。必要なファイルは、ルートの `config.json`、`model.safetensors`、トークナイザーの JSON ファイル、`chat_template.jinja`、および `audio_detokenizer/{config.json,model.safetensors}` です。分割チェックポイント、事前量子化済み音声チェックポイント、GGUF、オプションの旧 Mimi デコーダーは、この手順の対象外です。参照実装は[固定コミットの liquid-audio](https://github.com/Liquid4All/liquid-audio/tree/19e65845923a7f136442c95137884ec61eb386aa)です。

MLA の計算には BF16 活性値と INT8 の量子化可能な重み（`A_BF16_W_INT8`）を使用し、KV 状態は BF16 です。CPU の埋め込みテーブルはチェックポイントのデータ型を維持し、CPU の信号処理は文書に記載された浮動小数点精度を維持します。保存されたすべてのテンソルが INT8、または活性値が IEEE FP16 であるという意味ではありません。

トークナイザーファイルはコンパイルマニフェストのフィンガープリントに含まれます。パッケージングは変更されたトークナイザー、またはこれらのフィンガープリントがないマニフェストを拒否するため、固定したチェックポイントから再ビルドしてください。ランタイムの環境フラグはプロセスごとに一度だけ初期化されるため、最初のモデルをロードする前に設定してください。バックエンドはルックアップテーブルの形状を検証し、プロンプト、タスク設定、保存されたインターリーブのスケジュールを提供します。

## 15 秒入力のストリーミングプロファイルをコンパイルする

現在の LLiMa ブランチで選択されたコンパイラとランタイムの依存関係を使用します。チャネル置換に対応していない古い Model SDK ビルドでは、現在の回転位置埋め込みグラフをコンパイルできません。

Python 3.12 の Model Compiler 環境で実行します。

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm2_audio.py /path/to/snapshot \
  -o /path/to/audio-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm2_audio_runtime \
  /path/to/snapshot /path/to/audio-build
```

全体の計画は **104 ユニット**で、バックボーン 49、エンコーダー 19、深度デコーダー 22、音声デトークナイザー 14 ユニットです。ビルドは SDK グラフ、MPK アーカイブ、`audio_compile_manifest.json` を出力します。パッケージ化により、抽出した MLA ELF、ホスト側テーブル、トークナイザー資産、`audio_runtime.json` を含む `runtime/` が作成されます。

パッケージ化では、チェックポイントの同一性、ソース署名、グラフパラメーター、記録済みテンソルインターフェース、ネイティブ設定、アーカイブハッシュを検証します。各ユニットには MLA セグメントが 1 つ必要で、A65 へのニューラル計算フォールバックは許可されません。記録済みインターフェースの変更や欠落は拒否されるため、パッケージ化や再開の前に該当ユニットを再ビルドしてください。コンパイルだけでは数値的一致や音声品質を確認できません。

形状を変更するときは新しい出力ディレクトリを使用します。`--resume` は検証後に一致する完成済みアーカイブを再利用します。`--keep-fp32` は浮動小数点 SDK 中間ファイルを保持し、指定しなければコンパイル成功後に削除します。診断用に `--component encoder`、`--unit 'encoder_n188_layer*'`、`--list`、`--stage export|quantize|compile|all` を使用できます。部分ビルドは完成モデルとしてパッケージ化できません。

既定値は引き続き 256 mel フレーム（約 2.55 秒）、16 トークンのプリフィル、1,024 トークンの言語コンテキスト、デコーダーチャンクあたり 12 出力フレームです。正確に 15 秒の入力には 1,501 mel フレームが必要です。1 フレームのデコーダーは各コードフレームの後に PCM を出力します。既定の 12 フレームのデコーダーは、波形復号前に最大 960 ms の音声を蓄積します。

短いクリップでも、エンコーダーはコンパイル済み入力枠全体を実行します。そのため入力枠を拡大すると短いクリップのエンコード時間も増える可能性があります。実際の音声が長くなると、プロンプトトークンとプリフィル処理も増えますが、深度デコーダーや音声デトークナイザーの形状は変わりません。双方向の入力エンコーダーを独立したチャンクに分割しても同等の処理にはなりません。入力時間と言語コンテキストは別の制限です。

最適化された 64 トークンのプリフィルは、デバイスの丸め動作を保つために MLP 活性値を 32 トークン単位で評価します。部分グループでは実トークン分だけ KV・畳み込み状態を進め、最後の実トークン行から返却する隠れ状態を取得します。コンテキスト上限付近で物理グループが収まらない場合は、1 トークンずつ呼び出します。デコーダー状態と逆 FFT の重なり状態はフレーム間で維持されます。

## ランタイムとテストをビルドする

Palette SDK とリポジトリのビルド手順を使用します。

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
```

ビルドは[リポジトリの README](https://github.com/sima-neat/llima/blob/develop/README.md#build-llima)の依存関係契約に従って Runner を解決し固定します。ランタイムテストにも同じ Runner ビルドを使用する必要があります。

インストール済みの `<sima_lmm/AudioModel.hpp>` API が、プロンプト準備、エンコード、生成、PCM 復号を担当します。`AudioModel::get_info()` でコンパイル済み入力上限とサンプルレートを確認し、`AudioRequest` と同期的なテキスト・PCM コールバックを指定して `generate()` を呼び出します。入力 PCM は 16 kHz のモノラル float32 で、有限のサンプル値は [-1, 1] の範囲内です。出力は 24 kHz のモノラル float32 です。テキストコールバックには累積テキストが含まれます。PCM の範囲は各コールバック中だけ有効です。コールバックが false を返すと生成を終了します。リクエストの `std::stop_token` でも別スレッドやコールバックからキャンセルできます。同じモデルへの並行呼び出しは拒否されます。リクエストごとにセッション状態とサンプリングシードをリセットし、ロード済み重みは維持します。

ファサードは `runtime/src/vlm/`、非公開の計算バックエンドは `runtime/src/language/` にあります。HTTP サーバーはインストール済み音声 API だけを使用します。Neat GenAI タスクや標準の `llima run` 対応を追加するものではありません。core にはネイティブ実装、dev には公開ヘッダー、extras にはテスト実行ファイルとオプションのサーバー・Web 資産が含まれます。

たとえば、ビルドツリーから extras を配置します。

```bash
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

候補版 core/dev パッケージでは、extras の `sima_lmm_audio_model_test BUNDLE INPUT_16K_F32` でも公開 API をテストできます。実モデルを使用するこの検証では、自然な EOS、PCM の再現性、キャンセル、コールバックの失敗、および同じロード済みモデルでの復旧を確認します。

対応する候補版 core ライブラリと、解決済み Runner 依存パッケージを Modalix にインストールするか分離配置します。分離する場合は同じプレフィックスに展開し、core ライブラリの隣に Runner の `neat/runtime/` サブディレクトリを維持してください。DevKit でコンパイラ用 Python を実行したり、コンパイラ依存パッケージをインストールしたりしないでください。ライブラリを `/path/to/candidate-lib` に配置して実行します。

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/lib/sima-lmm/tests/sima_lmm_lfm2_audio_smoke \
  /path/to/audio-build/runtime "Say hello." /tmp/reply.f32 128
```

出力は 24 kHz の生モノラル float32 PCM です。生成上限の後には、16 kHz の生モノラル float32 入力ファイル（または `-`）、タスク `interleaved|asr|tts`、反復回数を任意に指定できます。ASR はテキストだけを書き出し、PCM は出力しません。TTS は参照実装の英国男性音声を使用します。生成上限は音声の秒数ではなくモデルのステップ数です。

テキストと音声の交互生成では音声 temperature 1.0・top-k 4、TTS では 0.8・64 を使用します。テキストと ASR は貪欲法です。独立したリクエストごとに状態とサンプリングシード 0 をリセットします。時間方向、フレーム内の深度、波形デコーダーの状態は別々に維持します。

## ブラウザのマイク・スピーカー用サーバー

Modalix でオプションのサーバーを起動します。

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_lfm2_audio_server \
  /path/to/audio-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/lfm2_audio 8096 127.0.0.1
```

マイクとスピーカーを備えたノート PC で、次の SSH トンネルを起動したままにします。

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

**http://localhost:8096** を開き、マイクへのアクセスを許可して質問を録音し、送信します。ブラウザはマイク入力をモノラル 16 kHz にリサンプリングし、応答を 24 kHz で再生します。ヘッドセットやノート PC 内蔵デバイスを使用でき、Modalix に USB オーディオは不要です。ブラウザのマイク利用には[セキュアコンテキスト](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)が必要で、localhost はこの条件を満たします。DevKit の LAN アドレスへの通常の HTTP は条件を満たしません。

ページは `/api/health` から録音上限を取得するため、15 秒プロファイルでは既定の 2.5 秒上限ではなく 15 秒まで録音できます。重みはロード済みのまま維持し、会話状態はリクエストごとにリセットします。同時に実行できるリクエストは 1 つです。**応答を停止**で生成と再生をキャンセルします。このサーバーは認証や TLS のない単一ユーザー向けの実験用です。

HTTP エンドポイント:

- `GET /api/health`: モデル識別情報、入力上限、サンプルレート、実行中状態。
- `POST /api/speech?id=ID`: `Content-Type: application/octet-stream` のリトルエンディアン float32・モノラル 16 kHz 生 PCM。任意の `task=asr` で文字起こしします。
- `POST /api/text?id=ID`: JSON の `text`、任意の `task`（`interleaved` または `tts`）、`max_steps`（1–512、既定値 320）。
- `POST /api/stop?id=ID`: 一致するリクエストをキャンセルします。

生成結果は改行区切り JSON の `start`、累積 `text`、`audio`（base64 PCM16、24 kHz モノラル）、`done` イベントとしてストリーミングします。`done.stop_reason` は `eos`、`max_steps`、`cancelled`、`callback_stopped` を区別します。`max_steps` に達した応答は未完として表示します。同時リクエストには 409 を返し、不正または大きすぎる音声は切り詰めずに拒否します。

## 候補版を検証する

コンパイラの検証には、準備済みモデルキャッシュ内の固定チェックポイントが必要です。

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm2_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

Modalix では、パッケージ化されたサンプリング・フロントエンド・波形回帰テストとサーバープロトコル検証を候補版ライブラリに対して実行します。

```bash
ctest --test-dir /tmp/lfm-audio-extras/lib/sima-lmm/tests \
  -L devkit -R '^runtime.audio_generation$' --output-on-failure
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/audio-check --max-silence-seconds 2
```

検証ツールは、不正入力、競合、キャンセル、切断後の解放、再現性、自然な EOS、生成上限の状態、および任意の低音量区間検証を対象とします。無音は 10 ms の窓で -50 dBFS 未満として測定します。特定のフィクスチャでの無音時間上限は、音声とテキストの単語単位の一致を証明しません。

プリフィル検証ヘルパーは、決定的なプレフィックス状態と継続状態を比較します。

```bash
sima_lmm_lfm2_audio_prefill_test BUNDLE /tmp/hidden.f32
```

`metrics_json` とサーバーの `done` は、最初の可視テキスト、最初の音声コード、最初の PCM、完了、フロントエンド・エンコーダー、プリフィル、深度デコーダー、波形デコーダー、CPU 逆 FFT・重ね合わせの時間を報告します。録音、入力ファイルの読み取り、アップロード・ネットワーク、再生はサーバー側のリクエスト時間に含みません。最初の PCM には低音量のチャンクも含まれ、最初に聞こえる単語を意味しません。初回リクエストには遅延ロードも含まれます。smoke ランナーは波形復号前に全音声コードを蓄積するため、ストリーミング時の最初の PCM 遅延は HTTP サーバーで測定してください。

## 音声の修正と現在の制限

以前の貪欲な交互音声生成では、テキストが正しく見えても長い低音量の末尾、発話されない文、音声終端が生成されない問題が再現しました。取得したコードを FP32 の参照波形デコーダーで復号しても無音が再現しました。固定された参照サンプリング手法で、選定した短い入力と 15 秒入力のフィクスチャが改善しました。自然な終了と無音の検証を組み込んでおり、無音の切り取りや生成上限の引き上げが修正ではありません。

最適化済み 15 秒プロファイルの以前の SDK 3.0.0 ウォーム測定では、1.58 秒の質問で最初のテキストが約 101 ms、最初の PCM が約 366 ms、15 秒入力で約 268/534 ms でした。これらの選定された測定は録音、ネットワーク、再生を除外し、最新 develop のランタイム移行より前の結果です。p99、最初に聞こえる単語の時間、リアルタイム動作の保証ではありません。

最初の音声を 200 ms 未満にする目標、80 ms 以内の生成期限、幅広い音声品質、単語の完全一致、長時間セッションとリソース動作は未検証です。30 秒の開発プロファイルには全長 ASR と数値動作の未解決事項があり、検証済みの顧客向け設定ではありません。利用可能なビルド・デバイスの証拠は SDK 3.0.0 に基づきますが、ブランチは 3.0.1 を要求するため、同じリリースでの検証は未完了です。既存のテキスト・VLM インターフェースと成果物形式は維持され、音声バンドルは実験的なものです。

DevKit CI はモデル全体で ASR、TTS、音声対話を実行します。固定されたフィクスチャは CTest の前に準備され、不足や破損があればジョブは失敗します。準備方法、出典、必須の `runtime.lfm_audio.lfm25` ケースについては[テストガイド](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)を参照してください。
