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

ストリーミング MoE パッケージでは、ホストで PCIe エキスパートサーバーを実行するか、カードの NVMe にレコードファイルを配置します。
`expert_streaming` はパッケージの `devkit/vlm_config.json` で設定します（[ストリーミング MoE](streamed_moe.md)）。

## LLiMa を実行中

`llima run` を、Modalix 上で初期モデルの検証を行うためのシンプルなランタイムとして使用してください。

CLIモードでは、チャット履歴がデフォルトで有効になっています。各プロンプトと応答は、`clear history` を使用して履歴をクリアするまで、次のターンで使用するためのコンテキストとして保持されます。プロンプトとともに送信された画像と音声も、その履歴の一部として保持されます。`clear history` は送信済みのプロンプト、応答、および添付ファイルを削除します。設定済みのシステムプロンプトは、`clear system` で削除するか `set system` で置き換えるまで有効なままです。

``` console
modalix:~$ llima run <model> [options]
```

| 議論 | 説明 |
|----|----|
| `model` | モデルIDまたはパス（例：`Qwen3-VL-8B-Instruct-a16w4`）。 |
| `--stt_model_path` | 音声認識モデルで使用するELFファイルのパス（オプション）。 |
| `--image_token_merge` | ビジョンエンコーダーの後に、各画像のトークンのうち指定した割合（最大 0.5）をマージします。後述のトークンマージの節を参照してください。 |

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

## トークンマージで画像プロンプトを短くする

`--image_token_merge FRACTION`（C++ では `VisionLanguageModel::set_image_token_merge(fraction)`）は、ビジョンエンコーダーの後に各画像のトークンのうち指定した割合をマージします。
これは ToMe（Bolya et al., 2023）です。
画像のトークンを交互に 2 つの集合に分け、集合間で最も類似したペアを平均して 1 つのトークンにします。
プロンプトが短くなり、残ったトークンは画像グリッド内の位置を保持します。

- マージをサポートするモデルは Qwen2.5-VL、Qwen3-VL、マルチモーダルの Qwen3.5 です。
  その他のモデルは拒否されます。
- ストリーミング Qwen3.5 MoE で ToMe を使用する場合は `COUPANG_VISUAL_GRID` の設定を解除してください。
  空間プーリングには画像グリッド全体が必要です。画像を縮小するグリッドと正のマージ割合は併用できません。
  どちらの方式でも `SIMA_LLIMA_QWEN_FAST=1` で複数画像の並列前処理を利用できます。
- **割合:** 最大 0.5。
  既定値の 0 ではマージを行いません。
- **速度:** プリフィルは固定のトークングループ単位（公開されている Qwen モデルでは 128）で実行されるため、マージによってグループが丸ごと 1 つ減る場合にのみ時間が短縮されます。
  また、マージ自体に画像 1 枚あたり 10～20 ms かかります。
  Modalix で 0.25 を指定すると、画像 1 枚の質問は Qwen2.5-VL-3B で約 18 % 速くなり、画像が 196 トークンの Qwen3-VL-2B では約 7 % 遅くなりました。
  複数の画像を含むプロンプトと、ターンごとに画像を再度プリフィルするマルチターンのチャットで最も効果があります。
- 投機的デコーディングとマージを併用できるのは Qwen3.5 DFlash のみです。
  `llima run` にはバンドルのディレクトリを指定します。C++ ではターゲットにマージの割合を設定します。ドラフトは短縮されたシーケンスを使用します。
- **精度:** マージによってモデルへの入力が変わるため、回答が変わることがあります。
  選んだ割合でタスクを確認してください。
  0.25 が一般的な出発点です。
- **再利用する画像:** `encode_images()` が返す `EncodedImage` は、エンコード時の割合を保持します。
  別の割合で使用すると `std::invalid_argument` が発生します。

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-DFlash-a16w4 --image_token_merge 0.25
```

## インタラクティブなコマンド

CLIモードで`llima run`が起動したら、プロンプトで次のコマンドを使用してください。

| コマンド | 説明 |
|----|----|
| `add image <file>` | 現在のプロンプトのコンテキストに画像を追加します。 |
| `add audio <file>` | 音声対応のチャットモデルに音声を添付します。 |
| `set system <prompt>` | システムプロンプトを設定します。 |
| `clear system` | システムプロンプト、チャット履歴、添付ファイルを削除します。 |
| `clear history` | システムプロンプトを保持したまま、送信済みのプロンプト、応答、および添付ファイルを削除します。 |
| `print history` | チャットの履歴を印刷します。 |
| `set audio <file>` | 文字起こしする音声ファイルをクエリとして設定します。 |
| `set language <lang>` | 文字起こしに使用する言語を設定します。 |
| `set lora <name>` | `npy_files` フォルダにある LoRA の重みを使用してください。 |
| `unset lora` | LoRAモデルをベースラインモデルに戻します。 |
| `enable-thinking` | 思考モードを有効にし、チャット履歴をクリアします。 |
| `disable-thinking` | 思考モードをオフにし、チャット履歴をクリアします。 |
| `quit` | やめる。 |
| `help` | 利用可能なコマンドを表示します。 |

音声対応のチャットモデルでは、`add audio <file>` の後に質問や文字起こしの依頼を入力できます。`clear history` は添付ファイルを削除します。クリップは、コンパイル時に設定した音声長（`--max_audio_duration`）とコンテキスト長の上限内に収まる必要があります。`set audio` は、代わりに別途設定された音声認識モデルを使用します。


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

応答ストリームを開始する前にチャットのメディアを検証して前処理するには、`auto prepared = model.prepare_chat(chat, images)` を呼び出します。メディアがチャットに含まれている場合は `images` を省略します。同じモデルで `model.generate(*prepared, options)` を一度だけ呼び出し、コールバックは `options` に指定します。

最後のコールバックで停止を要求した場合も、リクエストはキャンセルされます。キャンセルされたチャット結果では、テキストとトークン ID は空になります。コールバックにすでに渡されたテキストはそのまま残ります。Whisper は、その時点までの文字起こしを返すことがあります。
