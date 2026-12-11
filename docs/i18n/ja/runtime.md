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

CLIモードでは、チャット履歴がデフォルトで有効になっています。各プロンプトと応答は、`clear history` を使用して履歴をクリアするまで、次のターンで使用するためのコンテキストとして保持されます。プロンプトとともに送信された画像と音声も、その履歴の一部として保持されます。`clear history` は送信済みのプロンプト、応答、および添付ファイルを削除します。設定済みのシステムプロンプトは、`clear system` で削除するか `set system` で置き換えるまで有効なままです。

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


## DevKit でロボットポリシーを確認する

ロボットポリシー（`llima-compile --data` でコンパイルしたアクションモデル）に対しては、`llima run` はチャットを
開く代わりにビルドを確認します。コンパイル時に記録されたすべてのリクエストを DevKit で実行し、浮動小数点の
ポリシーのアクションと比較して、リクエストの時間を測定します。

``` console
modalix:~$ llima run <model> [--repeat N]
```

| 引数 | 説明 |
|----|----|
| `model` | デプロイしたポリシーのモデル ID またはパス（`fixtures/` ディレクトリを含む）。 |
| `--repeat` | レイテンシーとして測定するリクエスト数（デフォルト 20）。1 回のウォームアップの後に測定します。 |

記録されたリクエストの平均が、コンパイルがポリシーと一緒に保存した精度の基準（`fixtures/fixtures.json`、
ビルドの精度で決まります）を満たすと、確認は合格します。アクションは正規化されたアクション単位で比較されます。
ロボット単位の行は、ロボットが送るとおりの指示テキストと状態で同じ比較を行った結果です。

``` console
modalix:~$ llima run pi05_out
Loading the policy
DevKit actions against the floating-point policy on 8 recorded requests
Precision A_BF16_W_INT8, compared in normalized action units
request       cosine   mean error
s00          0.99981      0.01071
s01          0.99992      0.01249
s02          0.99989      0.01128
s03          0.99990      0.01670
s04          0.98095      0.02396
s05          0.99515      0.02914
s06          0.99992      0.00835
s07          0.99998      0.01303
mean         0.99694      0.01571
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.00517
Latency p50 310.7 ms, p90 310.8 ms (20 requests after 1 warm-up)
PASS
```

基準を満たさないビルドは次のように終わります。

``` console
FAIL: mean cosine 0.98950 is below the bar 0.995
Raise the precision of a part of the policy and compile again (see "Quantizing a VLA for LLiMa").
```

[LLiMa 向けの VLA の量子化](quantizing_vla.md) を参照してください。精度に基準がないポリシーは、
代わりに `REPORT ONLY` で終わります。

| 終了ステータス | 意味 |
|----|----|
| `0` | 平均が基準内である、またはポリシーに基準がない。 |
| `1` | 平均が基準外である。 |
| `2` | 確認を実行できなかった（記録されたリクエストがない、アクションモデルが受け付けないオプション、または読み込みエラー）。 |

`llima run` は最初に、実行中の `llima run` セッションを停止します。ポリシーに対しては `--mode web` と
チャットのオプションは拒否されます。`fixtures/` がない場合は、`--data` を付けてポリシーをコンパイルし、
もう一度デプロイしてください。時間の内訳を見るには `SIMA_LLIMA_RUN_PROFILE=1 llima run <model>` を実行します。
エンジンはリクエストごとに 1 行の `action-timing` を現在のディレクトリの `run.cpp.log` に書き込みます。

## Neat でアプリケーションを構築する

`llima run` でモデルを検証した後、一般的な API エンドポイントを通じてモデルを提供する方法や、C++ または Python アプリケーションから直接使用する方法については、[GenAI モデル](/develop-apps/development-workflow/genai-model/) を参照してください。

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

## アクションモデルを実行する

Vision-Language-Action パッケージ（`devkit/vla_config.json` を含むモデルディレクトリ）は
`simaai::llima::ActionModel` で実行します。1 回のリクエストで、コンパイル時の順序のカメラ画像、
ロボットの状態、指示を受け取り、コンパイル時のホライズン分のアクションチャンクを返します。

```cpp
#include <sima_lmm/ActionModel.hpp>

simaai::llima::ActionModel model(model_dir);
std::vector<cv::Mat> images = {base_rgb, wrist_rgb};  // uint8 RGB, compiled camera order
simaai::llima::ActionRequest request;
request.images = images;
request.state = state;                               // state keys concatenated
request.instruction = "pick up the cube";
auto result = model.run(request);                    // result.actions: [horizon, action_dim]
```

エンジンは状態を正規化し、プロンプトを組み立ててトークン化し、画像をエンコードし、
プレフィックス言語モデルを 1 回実行します。その後、コンパイル時のステップ数だけ FP32 の Euler 更新で
アクションヘッドを積分し、最後にアクションを非正規化します。
`model_coordinates = true` の場合、`state` は正規化済みで、`tokens` にプロンプトのトークン ID を
渡すことができ、アクションは正規化されたまま返されます。`noise` はフローマッチングのサンプル
`[horizon, action_lanes]` を固定します。空の場合はエンジンが生成します。

ステップ数とホライズンはモデルのコンパイル時に決まります。別の LLiMa またはプラットフォームの
リリース向けにコンパイルされたパッケージは、読み込み時に拒否されます。画像、状態、トークン、
ノイズがコンパイル済みモデルと一致しないリクエストは `std::invalid_argument` を送出し、
有限でない速度やアクションは `NonFiniteActionError` を送出するため、そのようなアクションがロボットに
届くことはありません。VLA パッケージは `ActionModel` で読み込みます。`VisionLanguageModel` は
これを拒否します。

小文字化や、英字・数字・空白・アンダースコアのみを残す指示文のクリーニングは ASCII の指示文のみに
対応します。それ以外の文字は契約フィールド名を含む `std::invalid_argument` を送出します。マルチモーダル
RoPE（Qwen-VL バックボーン）では、すべてのカメラ画像が必須です。
コンパイル済みの指示文長より長いプロンプトは、BOS トークンを残して契約が指定する側で切り詰められます。
`truncation: "none"` でコンパイルしたモデルは、切り詰めずに `std::invalid_argument` で拒否します。

### エピソードの記憶を持つポリシー

エピソードを記憶するポリシーがあります。エピソード内の最初の判断以降、各判断はエピソード開始から
ロボットが実行した内容も読み取ります。この内容はイベントに区切られ、以前のリクエストのカメラフレームに
結び付けられます。このようなポリシーでは、前回のリクエスト以降に実行した各ステップのアクションを、順に
`[executed steps, action_dim]` として `ActionRequest::history` に渡します。単位はロボット単位です
（`model_coordinates = true` の場合は正規化済み）。

```cpp
std::vector<float> executed;                         // the steps executed since the last request
// ... append each executed action (action_dim values) ...
request.history = executed;
auto result = model.run(request);
```

`history` が空の場合、エンジンは前回の回答のアクションをすべて実行済みとみなします。これが実際の記憶と
一致するのは、次のリクエストまでにロボットがチャンク全体を実行した場合だけです。数ステップごとに計画し
直す、または早めに停止するなどで実行するアクションが少ないループは、実行したアクションを渡す必要があります。

新しいエピソードの最初のリクエストの前に `clear_caches()` を呼び出します。各リクエストは前のリクエストの
エピソードを続けます。リクエストの欠落、重複、順序の入れ替わりは記憶と以降のすべての回答を変えます。
失敗またはキャンセルされたリクエストは記憶を変更しないため、再送できます。記憶を持たないポリシーは、
空でない `history` を `std::invalid_argument` で拒否します。

### 準備済みのカメラ入力

カメラのエンコーダ入力を自分で準備する呼び出し側（たとえばアクセラレータで準備する場合）は、フレームの
代わりに `ActionRequest::prepared` で渡します。カメラごとに 1 つの `PreparedCamera` で、BF16 の
エンコーダ入力を保持する dma-buf の領域（`dmabuf_fd`、`offset`、`bytes`）を指定します。
`dmabuf_fd = -1` のカメラは `images` を使います。どちらの形にするかは呼び出し側がカメラごとに選び、
エンジンが一方から他方へフォールバックすることはありません。

エンジンはリクエストごとに次を確認します。カメラごとに画像と準備済み入力のどちらか一方まで、必須の
カメラにはどちらか 1 つ、`bytes` が `get_info().camera_inputs[k].bytes` と等しいこと、`offset` が
16 バイト（MLA の DMA アラインメント）の倍数であること。準備済みの値そのものは読みません。dma-buf を
MLA ランタイムにインポートし、カメラごとに最大 8 個のインポートを保持するため、後のリクエストで
再利用されるバッファのインポートは 1 回だけです。これらのインポートは、追い出されるかモデルが破棄される
まで dma-buf への参照を保持します。準備済みバッファは `run()` が戻るまで変更しないでください。

`camera_recipe(camera, height, width)` は、そのサイズのフレームから入力を準備する方法を示します。
1～3 個のステップ（サンプラー、入力元と出力先の矩形、パディング、リスケールの除数、平均と除数、出力型、
パッチの順序）で、その結果はエンジン自身のカメラ変換とバイト単位で一致します。

`get_info().camera_inputs[k]` は、カメラ `k` が受け付けるフレームサイズ `source_height` x `source_width`
（0 x 0: 任意のサイズ）も示します。`camera_recipe` はそのサイズに対して、任意のサイズを受け付ける場合は
エンコーダー入力のサイズに対して、常に定義されています。

`SIMA_LLIMA_RUN_PROFILE=1` を設定すると、エンジンはリクエストごとに固定キーの `action-timing` 行を
1 行ログに出力します。内容は、ホスト側の準備時間、ビジョン・プレフィックス・リクエストユニット・
ステップそれぞれのウォール時間、MLA キュー時間、MLA 稼働（タイル）時間、ジョブ数、さらにステップの
ホスト時間、後処理、合計です。このモードでは各フェーズが自身のキューの完了を待つため、画像・
プレフィックス・最初のステップを 1 つのキューで実行する既定の経路よりも合計がわずかに大きくなります。
