# LLiMa コマンドラインインターフェース

`llima` CLIをModalixで使用して、事前にコンパイルされたモデルを管理し、簡単なランタイムテストを実行します。モデルがロードされ、プロンプトを受け入れ、Neat Frameworkの直接APIまたはNeat GenAIサーバーエンドポイントに統合する前に、出力が生成されるかどうかを確認するのに役立ちます。

## モデルマネージャー

LLiMa は、`llima` CLI を通じてモデルマネージャーを提供します。これにより、コマンドラインから直接、事前にコンパイルされたモデルを検索、ダウンロード、一覧表示、削除、実行できます。モデルはデフォルトでは `/media/nvme/llima/models` に保存されます。別のモデルディレクトリを使用する場合は、`LLIMA_MODELS_PATH` を設定してください。

利用可能なモデルを参照してください。

``` console
modalix:~$ llima search
modalix:~$ llima search qwen
```

名前でモデルをダウンロードします。この際、`simaai/` の組織プレフィックスは使用しません。

``` console
modalix:~$ llima pull Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

モデルのアーティファクトを並行してダウンロードし、最もサイズの大きいアーティファクトから順にダウンロードします。一時的なHTTPエラーは自動的に再試行されます。同じモデルのダウンロードは逐次的に行われ、ダウンロードをキャンセルしても、すでにダウンロードおよび検証済みのすべてのアーティファクトは保持されます。

ローカルにインストールされているモデルのリストを表示し、削除します。

``` console
modalix:~$ llima list
modalix:~$ llima rm Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## LLiMa を実行中

`llima run` を、Modalix 上で初期モデルの検証を行うためのシンプルなランタイムとして使用してください。

CLIモードでは、チャット履歴がデフォルトで有効になっています。各プロンプトと応答は、`clear history` を使用して履歴をクリアするまで、次のターンで使用するためのコンテキストとして保持されます。プロンプトとともに送信された画像も、その履歴の一部として保持されます。`clear history` は送信済みのプロンプト、応答、およびすべての画像を削除します。設定済みのシステムプロンプトは、`clear system` で削除するか `set system` で置き換えるまで有効なままです。

``` console
modalix:~$ llima run <model> [options]
```

| 議論 | 説明 |
|----|----|
| `model` | モデルIDまたはパス（例：`Qwen3-VL-8B-Instruct-a16w4`）。 |
| `--stt_model_path` | 音声認識モデルで使用するELFファイルのパス（オプション）。 |

利用可能なすべてのオプションについては、`llima run -h` を実行してください。

デフォルト設定（`auto`）では、未加工の `.bin` ファイルがモデルの `devkit/` ディレクトリにある場合に
埋め込みテーブルがオフロードされます。ファイルがなければテーブルは DRAM に保持されます。
NVMe 以外のストレージでは、読み取り速度の低下が性能に影響する可能性があるため、警告が表示されます。
テーブルを DRAM に保持するには `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off llima run <model>` を実行します。
オフロードを必須にするには `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=on llima run <model>` を実行します。
この場合、未加工のファイルが存在しないか無効であれば、コマンドは失敗します。

**例**

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## インタラクティブなコマンド

CLIモードで`llima run`が起動したら、プロンプトで次のコマンドを使用してください。

| コマンド | 説明 |
|----|----|
| `add image <file>` | 現在のプロンプトのコンテキストに画像を追加します。 |
| `set system <prompt>` | システムプロンプトを設定します。 |
| `clear system` | システムプロンプト、チャット履歴、画像をすべて削除します。 |
| `clear history` | システムプロンプトを保持したまま、送信済みのプロンプト、応答、およびすべての画像を削除します。 |
| `print history` | チャットの履歴を印刷します。 |
| `set audio <file>` | 文字起こしする音声ファイルをクエリとして設定します。 |
| `set language <lang>` | 文字起こしに使用する言語を設定します。 |
| `set lora <name>` | `npy_files` フォルダにある LoRA の重みを使用してください。 |
| `unset lora` | LoRAモデルをベースラインモデルに戻します。 |
| `enable-thinking` | 思考モードを有効にし、チャット履歴をクリアします。 |
| `disable-thinking` | 思考モードをオフにし、チャット履歴をクリアします。 |
| `quit` | やめる。 |
| `help` | 利用可能なコマンドを表示します。 |


## Neat を使ってアプリケーションを構築しましょう。

`llima run` を使用してモデルを検証した後、[、GenAI モデル ](/develop-apps/development-workflow/genai-model/) を、一般的な API エンドポイントを通じて提供するか、C++ または Python アプリケーションから直接使用してください。

## LLiMa 0.7 以降の C++ API の名前

LLiMa 0.7 の C++ API は、[LLiMa への貢献](contributing.md)の命名規約に従います。
ヘッダー、型、列挙値は `PascalCase`、関数とフィールドは `snake_case` です。
例えば `model.generate(chat, options)` や `ModelOptions::max_cache_slots` です。
`<sima_lmm/VisionLanguageModel.hpp>` をインクルードし、終了理由には `FinishReason` を使用します。
CLI、Python API、コンパイル済みモデルの形式は変更されていません。

## 独立したプロンプトコンテキストの再利用

スタンドアロンの LLiMa CLI、Web モード、ZMQ サーバーは、名前なしのコンテキストを使用します。

C++ アプリケーションは `ModelOptions.max_cache_slots`（既定値は 1）で上限付きプールを読み込み、`GenerationOptions.cache_id` でコンテキストを選択できます。

```cpp
#include <sima_lmm/VisionLanguageModel.hpp>

simaai::llima::VisionLanguageModel model(model_dir, {.max_cache_slots = 4});
auto chat = model.create_chat();
chat.add_query("Hello");
simaai::llima::GenerationOptions options;
options.cache_id = "assistant";
auto result = model.generate(chat, options);
model.remove_cache("assistant");
```

毎回、完全なプロンプトまたは履歴を送信してください。ID は再利用するプレフィックス状態を選択し、アプリケーションのメッセージは保存しません。ID を省略した従来のコンテキストも 1 スロットを使用します。デバイスのキャッシュ領域はスロットの初回使用時に確保され、重みと実行ワークスペースは共有されます。`get_cache_bytes_per_slot()` はスロットごとのデバイスバイト数、`get_cache_count()` は従来のコンテキストを含む割り当て数を返します。`remove_cache()` は指定した関連付けを、`clear_caches()` はすべての関連付けを解除しますが、物理領域は保持します。上限で新しい ID を要求すると `CacheCapacityError` が発生し、自動削除はありません。`get_cache_count()` は生成中にも使用できます。キャッシュの削除やクリアはモデルがアイドル状態のときに行います。キャンセルは選択した状態を、LoRA の変更はすべての状態を無効化します。投機的デコードではターゲットにだけスロット上限を設定します。ドラフトは対応するスロットを必要に応じて割り当て、上限が異なるターゲット間で共有される場合も再利用のために保持します。ドラフトに割り当てたスロットは、ターゲットのキャッシュメモリ使用量に加算されます。オプションとメトリクスの追加により値型のレイアウトが変わるため、対応する LLiMa ヘッダーとライブラリで利用側を再ビルドしてください。

チャットとトークン ID からの生成ではキャッシュ ID を指定できます。スコアリングと計測は名前なしコンテキストを使い、再利用可能な状態を破棄します。このコンテキストに割り当て可能なスロットが必要です。
チャットと Whisper はキャンセルを `FinishReason::Cancelled` で返します。トークン ID からの生成、スコアリング、計測は `RequestCancelledError` を送出します。チャット出力と性能サマリーは明示的に有効にします。新しい画像とエンコード済み画像は、プレースホルダーの順に `GenerationOptions.images` で渡します。

最後のコールバックで停止を要求した場合も、リクエストはキャンセルされます。キャンセルされたチャット結果では、テキストとトークン ID は空になります。コールバックにすでに渡されたテキストはそのまま残ります。Whisper は、その時点までの文字起こしを返すことがあります。

## ZONOS3-Mini の音声合成

デプロイ済みの ZONOS モデルディレクトリ（`devkit/zonos_parts.json` と `elf_files/` を含む）を指定し、Modalix devkit で音声サーバーを起動します。

```bash
llima run /path/to/zonos --mode web
```

音声とチャットを同じプロセスで提供する場合は、`llima run /path/to/chat --mode web --tts-model-path /path/to/zonos` を使用します。別のシェルからリクエストを送信します。リモートクライアントを使用する場合は、`localhost` を devkit のホスト名に置き換えてください。

```bash
curl --fail-with-body http://localhost:9998/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Good morning. Shall I open the blinds?","voice":"Liesel","response_format":"wav","seed":42,"zonos":{"speaking_rate":14,"loudness":-20,"fmax":16000}}' \
  -o morning.wav
```

各リクエストでは `devkit/voices.json` にあるプリセット音声を選択します。省略可能な `zonos` オブジェクトには `speaking_rate`（1 秒あたりの UTF-8 バイト数）、`loudness`（LUFS）、`fmax`（Hz）を指定できます。省略した項目には、モデルの未指定値用バケットが使用されます。`language` と `seed` は省略可能で、既定値はそれぞれ `en_us` と `0` です。これらのフィールドと `zonos` は LLiMa の拡張機能です。既定の応答は 44.1 kHz のモノラル PCM16 WAV ファイル全体です。すぐに再生するには `"response_format":"pcm"` を選択します。サーバーはヘッダーなしの 24 kHz モノラル符号付きリトルエンディアン PCM16 を HTTP チャンクで送信します。`POST /stop` は実行中の合成を中断します。不正なリクエストは HTTP 400 を返します。音声がモデルのコンテキストを超えると、WAV の場合は HTTP 400 を返し、PCM ストリームの場合は途中で終了します。長いテキストは短いリクエストに分けてください。音声モデルがないサーバーは音声リクエストに対して HTTP 503 を返します。

C++ アプリケーションでは、複数のリクエストで同じ `ZonosModel` を保持し、合成コールバックからネイティブの 44.1 kHz チャンクを受け取れます。既定では各コールバックが終了してからデコードを続けます。波形再構成とデコードを並行して実行するには `synthesize_with_mode(ZonosWaveformMode::Pipelined, ...)` を使用します。コールバックは引き続き呼び出し元スレッドで順番に実行されます。最初のリクエストでは、各プログラムを初めて使用するときに読み込みます。発話ごとに音声、アテンション、コーデックの状態を初期化します。

`backbone_abi=2` のパッケージでは、CPU が各ルーターのスコアを読み取り、有効な行ごとに 2 つのエキスパートを選択します。N128 プリフィルでは、ブロック内のいずれかの行で選択されたエキスパートをそれぞれ 1 回実行します。N1 デコードでは選択した 2 つのエキスパートをコンパクトなスロットに割り当てます。エキスパート出力、Full AttnRes バンク、GDN 状態、アテンションの KV キャッシュはデバイスメモリに保持されます。ランタイムは重み付き結合、続くミキサー、次のルーターをキューに入れ、ルーターのスコアを読み取る際にキューをフラッシュします。プリフィルの最後のルーターと音声ヘッドは最後の有効行だけを使用します。音声ヘッドはサンプリング時にキューをフラッシュします。ボコーダーは最初のチャンクから完全なコーデックフレームが 4 つ揃うまで待ちます。発話の最後に端数があればパディングし、PCM を生成する前にパディングに対応するスペクトルを破棄します。新しいパッケージは 1 つの統合 N4 ELF を使用します。以前のパッケージは分割された N4 デコーダーステージを使用します。

以前の WP8 パッケージでは、ホスト側でエキスパート出力の重み付けを行い、従来のコンパクトな KV 更新を使用します。Runner は `SIMA_LLIMA_RUN_DISABLE_QUEUE=1` による即時実行に対応しています。

devkit でキューモードを比較するには、`SIMA_TEST_ZONOS_MODEL` にデプロイ済みのモデルディレクトリを指定し、対応するランタイムと CLI をインストールした環境で `python -m pytest -s tests/runtime/test_zonos_queue.py` を実行します。このテストはキューモード間で全出力サンプルを比較し、各モードで同じモデルオブジェクトに対する 1 回目と 2 回目のリクエストについて、最初の音声が届くまでの時間を報告します。
