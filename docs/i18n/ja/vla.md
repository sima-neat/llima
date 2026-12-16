# ロボットポリシー（VLA）

LLiMa は、vision-language-action（VLA）ロボットポリシーを Modalix 向けにコンパイルします。
ポリシーは、カメラ画像、ロボットの状態、「キューブを拾って」のような指示を受け取り、
ロボットが実行するアクションのチャンクを返します。

1. チェックポイントから[ポリシーをコンパイル](#compile-a-policy)します。
2. 他の LLiMa モデルと同様に、出力ディレクトリを DevKit に[デプロイ](deployment.md)します。
3. Neat を使って C++ または Python アプリケーションから[実行](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)
   します。[ロボットポリシーを実行する](/tutorials/run-a-robot-policy)チュートリアルでは、
   1 回のリクエストを順に説明しています。

## サポートされているポリシー

| ポリシー | チェックポイント | カメラ | デノイジングのステップ数 | リクエストあたりのアクション数 | 重み | リクエストあたりの時間 | 精度（コサイン / 平均誤差） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | LeRobot `type: smolvla`、LIBERO でファインチューニング | 2 × 256 × 256 | 10 | 50 × 7 | INT8（[レイヤー設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)、最初の例） | 134.9 ms | 0.9995 / 0.0213 |
| π0.5 | LeRobot `type: pi05`、LIBERO でファインチューニング | 2 × 256 × 256 | 10 | 50 × 7 | INT8（[レイヤー設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)、最初の例） | 約 309 ms | 0.9969 / 0.0157 |
| GR00T N1.6 | Isaac-GR00T `Gr00tN1d6`、RoboCasa | 3 × 256 × 256 | 4 | 16 × 12 | INT8、DiT ブロックは INT4（[レイヤー設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)、GR00T の例） | 227.8 ms | 0.9986 / 0.0124 |
| GR00T N1.7 | Isaac-GR00T `Gr00tN1d7`、SO-101 でファインチューニング | 2 × 480 × 640 | 4 | 16 × 6 | INT8、DiT ブロックは INT4（[レイヤー設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)、GR00T の例） | 188.1 ms | 0.9980 / 0.0095 |
| OpenFly | OpenFlyV2、1 環境 | 1 × カメラの高さ × 幅（コンパイル時のサイズ、例: 1080 × 1920） | 1 | 12 × 4 | INT8 の重み、BF16 のアクティベーション | —[^openfly] | —[^openfly] |

Modalix DevKit、プラットフォームリリース 3.0.0 で測定しました。「カメラ」は、各リクエストで送る
カメラの数とフレームサイズ（高さ × 幅）です。「リクエストあたりの時間」は、カメラフレームの入力から
アクションの出力までの時間の中央値で、カメラの前処理を含みます。

「精度」は、ポリシーのデータセットから記録した 8 個のリクエストについて、DevKit のアクションを
浮動小数点のポリシーと比較したものです。平均コサイン類似度（1 は同一）と平均絶対誤差で、どちらも
ポリシーの正規化されたアクション単位です。OpenFly は、`--data` 付きでコンパイルしたビルドでは
その記録済みリクエストで、それ以外ではリファレンス実装と比較します。いずれかのグラフに INT8 または
INT4 の重みがあるビルドは、コサイン 0.995 以上、誤差 0.03 以下で合格します。すべてのグラフが BF16 の
ままのビルドには 0.999 と 0.01 が適用されます。

[^openfly]: 内部のハードウェアでリファレンス実装と照合して検証しました。

## ポリシーをコンパイルする

ローカルのチェックポイントディレクトリからコンパイルします。LLiMa はチェックポイントの
`config.json` からポリシーのファミリーを判別するため、コマンドはどのファミリーでも同じです。

``` console
llima-compile -c layers.py -o pi05_out ./pi05_checkpoint --data ./libero_dataset
```

- `-c layers.py` は、ポリシーの各パーツの精度を選びます。
  [LLiMa 向けの VLA の量子化](quantizing_vla.md)を参照してください。指定しない場合、すべてのグラフが BF16 になります。
- `--data` は、ポリシーの学習に使った LeRobot データセットを指定します。LLiMa は、ビルドの確認に使う
  8 個の記録済みリクエスト（フィクスチャ）を、期待されるアクションとともに書き出します。
  `--num_fixtures` で個数を変更できます。
- `--tokenizer` は、LLiMa がポリシーのバックボーンの Hugging Face リポジトリから読み込むファイル
  （`config.json`、`preprocessor_config.json`（GR00T）、トークナイザーのファイル。π0.5 はトークナイザーのみ）を
  置いたフォルダーを指定します。指定すると LLiMa はそのフォルダーからのみ読み込み、指定しない場合は
  ローカルの Hugging Face キャッシュから読み込みます。再開するビルドには、同じファイルを持つフォルダーを指定してください。
  OpenFly のチェックポイントは自身のトークナイザーファイルを持つため、OpenFly はこのフラグを拒否します。

SmolVLA には、さらに 2 つ必要なものがあります。

- LeRobot のプロセッサファイルに `observation.state` と `action` の統計情報を持つ、
  ファインチューニング済みのポリシー。事前学習チェックポイント `lerobot/smolvla_base` には
  統計情報がないため、拒否されます。
- チェックポイントの `vlm_model_name` が示す SmolVLM バックボーンの設定とトークナイザー。
  ローカルの Hugging Face キャッシュに、またはフォルダー（`--local-dir smolvlm2`）に一度だけダウンロードし、
  フォルダーの場合は `--tokenizer smolvlm2` で指定してください。

``` console
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt
```

GR00T チェックポイント（Isaac-GR00T）も同じコマンドでコンパイルします。違いは 2 つあります。

- 画像変換はカメラのアスペクト比を保つため、コンパイルされる画像サイズはカメラのサイズに
  依存します。`--data` を渡すか、`--camera_size HxW`（高さ x 幅）を指定してください。
- 複数のエンボディメントで学習したチェックポイントは、記録されているエンボディメントでコンパイルされます。
  別のものを選ぶには `--embodiment <tag>` を指定してください。
- 相対アクションを使うチェックポイントでは `--data` を渡してください。データセットのアクション名が
  ポリシーのプロセッサファイルに書き込まれます。これは LeRobot のロールアウトに必要です。

DiT ブロックには INT4 の重みを推奨します。
[LLiMa 向けの VLA の量子化](quantizing_vla.md#choosing-precisions-with-a-configuration-file)の GR00T の例を参照してください。

OpenFly チェックポイントも同じコマンドでコンパイルします。環境とカメラサイズが必要です。
[ドローンナビゲーション（OpenFly）](#drone-navigation-openfly)を参照してください。

`--embodiment`、`--camera_size`、`--max_instruction_tokens` はポリシーにのみ適用され、
`--embodiment` と `--camera_size` はそれらを使うファミリー（GR00T と OpenFly）にのみ適用されます。
それ以外の使い方は拒否されます。

プレフィックスの幅、コンテキスト、K/V キャッシュはチェックポイントから決まるため、
`--max_num_tokens`、`--language_group_size`、`--future_token_mask_size`、
`--quantize_kv_cache` は適用されません。トークン埋め込みテーブルは、
`--quantize_embeddings` を指定しない限り BF16 のままです。SmolVLA は
`--quantize_embeddings` を拒否します。プレフィックスの状態行に INT8 スケールがないため、
このオプションなしでコンパイルしてください。

出力ディレクトリには、コンパイル済みのグラフ、ポリシーの LeRobot 設定とプロセッサファイル、
フィクスチャが含まれます。

ポリシーは、学習時と同じ長さの指示を受け付けます。すべてのリクエストを高速化するには、
`max_instruction_tokens` で指示のトークン数を減らしてコンパイルします。コンパイルガイドの
[アクションモデル（VLA）](compilation_genai.md#action-models-vla)を参照してください。

## ドローンナビゲーション（OpenFly）

OpenFly は、ドローン向けの視覚言語ナビゲーションポリシーです。ドローンの前方カメラ、位置と方位、
そして「赤い建物まで飛んで、その屋上に着陸して」のような指示から、次のウェイポイントを返します:
x、y、z と停止値です。停止値がポリシーのしきい値を上回ると飛行が終了します（その場合、ウェイポイントの
x、y、z は 0 になります）。言語モデルは Gated DeltaNet レイヤーとアテンションレイヤーを組み合わせています。
アクションエキスパートは言語モデルのキーとバリューを読み取り、環境ごとに学習されたモーション事前分布が
飛行テンプレートを選び、それをエキスパートが洗練します。ポリシーは飛行を記憶します:
[エピソードメモリ](#episode-memory)を参照してください。

### 1 つの環境と 1 つのカメラサイズ向けにコンパイルする

``` console
llima-compile -o openfly_out ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920
```

- `--embodiment` は、ポリシーが飛行する環境を指定します。チェックポイントの学習に使われた環境の
  いずれかです。モーション事前分布と、位置およびアクションの正規化は、その環境のものになります。
  チェックポイントにはデフォルトがありません。`--embodiment` なしのコンパイルは、その環境の一覧とともに
  拒否されます。
- `--camera_size HxW` は、カメラが送るフレームのサイズ（高さ x 幅）です。コンパイルされる画像サイズは
  これに従います。`--data` を指定した場合は、代わりにデータセットからサイズを読み取ります。
- `--max_instruction_tokens N` は、指示用に予約する行数を設定します。下記を参照してください。

パッケージは 1 つの環境と 1 つのカメラサイズ向けにコンパイルされます。別の環境で飛行する場合や
別のカメラを使う場合は、再度コンパイルしてください。別の環境に対するリクエストは検出されず、
別のサイズのフレームは拒否されます。

### 短い指示と長い指示

デフォルトでは、ポリシーは前後のテキストを含めて最大 349 トークンの指示を保持します。その場合すべてのリクエストでプレフィックス全体が実行されます。指示が短い場合は、指示の行数を
減らしてコンパイルしてください。すべてのリクエストが速くなり、それより長い指示は拒否され、切り詰められる
ことはありません。

``` console
llima-compile -o openfly_short ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920 \
    --max_instruction_tokens 64
```

`--max_instruction_tokens` は、指示のトークンとその前後の固定テキスト（約 8 トークン）を数えます。
そのため、最も長い指示に 8 を足した値を保持できる値を選んでください。

1920 × 1080 のカメラでは、2 つのビルドは次のプレフィックスでコンパイルされます。各リクエストの時間は
プレフィックスの行数とともに増えるため、短い指示のビルドのほうが高速です:

| ビルド | プレフィックスの行数 | 指示の上限 |
| --- | --- | --- |
| デフォルト | 512 | 349 トークン |
| `--max_instruction_tokens 64` | 224 | 約 56 トークン |

### エピソードメモリ

飛行の最初のリクエスト以降、各リクエストは飛行開始からドローンが行ったことも読み取ります。実行済みの
ウェイポイントはイベントに区切られ、それぞれ前後のリクエストのカメラフレームに結び付けられます。そして、
ポリシーと一緒にコンパイルされたエンコーダーがそれらをプロンプトの行に変換します。前回のリクエスト以降に
実行したウェイポイントを `history` に渡し、新しい飛行の最初のリクエストの前に `clear_caches()` を
呼び出してください。[エピソードの記憶を持つポリシー](runtime.md#policies-with-a-memory-of-the-episode)を
参照してください。

イベントを区切る規則はポリシー自身のものです（`devkit/policy_contract.json` の `memory`）。直近
`window` 個の実行済みステップを調べ、ステップが前のステップと `tau_action` を超えて異なり、かつ最後の
区切りから `min_gap` ステップ以上経過している場合、または最後の区切りから `max_segment` ステップ経過した
場合にイベントを閉じます。`live_tail` の場合は、最後に実行したステップもイベントを閉じます。最新の
`max_events` 個のイベントが保持されます。

### 記録されたエピソードとデバイス上での確認

`--data` を指定すると、コンパイルはエピソードを記録します。各エピソードは、1 つの飛行の最初のフレームから
始まる 4 つの連続したリクエストで、リクエストの間隔は実行済みウェイポイント 12 個（1 アクションチャンク）
です。各リクエストには、前回のリクエスト以降に実行したウェイポイントと、浮動小数点のポリシーのアクションが
含まれます。`--num_fixtures N` はリクエスト数を数えるため、`--num_fixtures 8` では 2 つの飛行が記録されます。
4 つのリクエストに満たない短い飛行はスキップされ、コンパイルはその数を表示します。飛行の指示は
データセットの `caption` です。別の指示を記録するには、`-c` で渡す設定ファイルの
`get_layer_configuration` の隣に `get_episode_instruction(model_properties, episode)` を定義します。
`episode` は飛行の `index`、`environment`、`dataset`、`instruction`（データセットのもの）、`length` を持ち、
関数は記録する指示を返すか、データセットの指示を使う場合は `None` を返します。

``` console
llima-compile -c layers.py -o openfly_out ./openfly_checkpoint --embodiment <environment> \
    --data ./flights_dataset --num_fixtures 8
```

データセットは LeRobot データセットです（v3、またはエピソードごとに 1 ファイルの v2.1）。コンパイル済みの
指示の行数に収まらない指示は、何かを記録する前に、その飛行を示して拒否されます。より大きな
`--max_instruction_tokens` でコンパイルするか、`get_episode_instruction` からその飛行に短い指示を返してください。
エピソードが記録されたパッケージでは、`llima run`
（[DevKit でロボットポリシーを確認する](runtime.md#check-a-robot-policy-on-your-devkit)）が
各エピソードをクリアされたメモリから順に再生し、エピソードごとに 1 行を出力します: そのステップ数、
アクションの平均コサインと平均誤差、最も悪いステップ、そして `events`（メモリイベントがコンパイル時に
記録されたものと一致するステップの割合）です。

記録された各リクエストには、ポリシーの判断も含まれます: モーション事前分布が選んだ飛行テンプレート、
各ウェイポイントの停止値としきい値の比較、最後のウェイポイントの位置です。これらはビルドを浮動小数点の
ポリシーと比較するために記録され、PASS や FAIL は決めません。記録された各リクエストには、浮動小数点の
ポリシーのテンプレートマージン（上位 2 つのテンプレートスコアの差）も含まれ、デバイス上での確認では
テンプレートの不一致の横にこれが表示されます。

### 精度

レイヤー設定における OpenFly パッケージのパーツは、ビジョンタワー（`VISION`）、言語モデルの
Gated DeltaNet レイヤー（`LINEAR`）とアテンションレイヤー（`PRE`、`CACHE`、`POST`）、
アクションエキスパート（`ACTION_EXPERT`）、モーション事前分布（`SOURCE_PRIOR`）、メモリ
エンコーダー（`MEMORY_ENCODER`）です。`node_precision` を使うと、レイヤーの個々のプロジェクションを
より高い精度に保てます。[LLiMa 向けの VLA の量子化](quantizing_vla.md#choosing-precisions-with-a-configuration-file)を参照してください。

## コンパイル済みポリシーが想定する入力

モデルディレクトリの `devkit/policy_contract.json` は、リクエストの内容を記述します。
必要なのは以下のフィールドで、ファイルの残りはランタイム用です。

``` json
{
  "cameras": [
    {"key": "observation.images.image", "order": 0, "source_height": 256, "source_width": 256, "optional": true},
    {"key": "observation.images.image2", "order": 1, "source_height": 256, "source_width": 256, "optional": true}
  ],
  "state": {"key": "observation.state", "size": 8},
  "actions": {"key": "action", "size": 7, "horizon": 50},
  "robot": {"fps": 10.0}
}
```

- `cameras`: カメラごとに 1 フレームを `order` の順に送ります。`key` は学習データセットでの
  カメラの名前です。`optional` のカメラはリクエストから省略できます。
- `state.size`: 状態の値の数です。データセットの `observation.state` の順に連結します。
- `actions.horizon` × `actions.size`: リクエストが返すアクションチャンクの形状です。
- `robot.fps`: ポリシーの学習時の制御レートです。

OpenFly のコントラクトには、さらに次のフィールドがあります:

- `environment`: パッケージのコンパイル対象の環境です。
- `actions.stop`: 停止規則 `{"lane", "threshold", "zero_lanes"}` です。`lane` の値がロボット単位で
  `threshold` を上回るウェイポイントは、`zero_lanes` が 0 に設定されます。
- `memory`: エピソードメモリ `{"mode", "window", "tau_action", "min_gap", "max_segment",
  "live_tail", "max_events", "tokens_per_event", "max_age", "prompt"}` です。`mode` は常に
  記載され、規則は `"causal"` のみです。

## カメラ

各カメラフレームは、カメラから得たまま `uint8` RGB で送ります。ポリシーは学習時とまったく同じように
リサイズ、パディング、クロップ、正規化を行うため、フレームを自分でリサイズしたり正規化したりしないでください。

- π0.5 と SmolVLA は任意のサイズのフレームを受け付けます。パディング付きでリサイズします。
- GR00T と OpenFly は、ポリシーのコンパイル時に設定される 1 つのフレームサイズ（コントラクトの
  `source_height` × `source_width`）に合わせてクロップとリサイズを行います。別のサイズのフレームは
  `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>` で拒否されます。

## 発生しうるエラー

| メッセージ | 原因 | 対処 |
| --- | --- | --- |
| `<checkpoint> has no config.json` | ディレクトリが保存済みのポリシーではありません。 | LeRobot がポリシーを保存したディレクトリを `llima-compile` に指定してください。 |
| `<checkpoint> has no <file>; LeRobot saves it with the policy` | プロセッサまたは統計情報のファイルがありません。 | 重みだけでなく、ポリシーのディレクトリ全体をコピーしてください。 |
| `Unknown action-model family '<name>'; known: ...` | チェックポイントのポリシーの種類がサポートされていません。 | 上記のポリシーのいずれかを使用してください。 |
| `The SmolVLA backbone <repository> is not in the local Hugging Face cache; ...` | SmolVLM バックボーンのファイルがダウンロードされていません。 | メッセージに表示される `hf download` コマンドを実行するか、ファイルを置いたフォルダーを `--tokenizer` で指定してください。 |
| `<family>: the --tokenizer folder <dir> has no <files>; ...` | `--tokenizer` で指定したフォルダーに、ポリシーが読み込むファイルがありません。 | 示されたファイルをバックボーンの Hugging Face リポジトリからそのフォルダーにダウンロードしてください。 |
| `<dir> is not a LeRobot dataset (no meta/info.json)` | `--data` が LeRobot データセットを指していません。 | データセットのルートディレクトリを渡してください。 |
| `<option> does not apply to <family> checkpoints (llima-compile --<option>)` | `--embodiment`、`--camera_size` または `--tokenizer` が、それを使わないファミリーに指定されました。 | そのオプションを外してください。 |
| `--<option> applies to action-model checkpoints only` | ポリシーではないモデルにポリシー用のオプションが指定されました。 | そのオプションを外してください。 |
| `memory.mode ... only the causal rule is supported`、または `... has no mode (memory.mode)` | ポリシーのコントラクトのメモリブロックが別のイベント規則を記載しているか、規則を記載していません。 | この LLiMa でパッケージを再度コンパイルしてください。 |
| `episode <n> (environment <name>): its instruction needs about <k> prompt tokens; the model is compiled for <m> ...` | 記録された飛行の指示が、コンパイル済みの指示の行数より長くなっています。 | より大きな `--max_instruction_tokens` でコンパイルするか、`-c` ファイルの `get_episode_instruction` からその飛行に短い指示を返してください。 |
| `resume would change the package written from other inputs: ...` | 元のビルドと異なるオプション、チェックポイントファイル、またはツールバージョンで `--resume` が指定されました。 | 同じものを渡すか、`--resume` なしで再ビルドしてください。 |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 保持されたフィクスチャの記録元とサンプルが異なるデータセットで `--resume` が指定されました。 | フィクスチャの記録元のデータセットを渡すか、`--resume` なしで再ビルドしてください。 |
| `resume would rewrite <file> with another <key>: ...` | `--resume` によって、エンジンの契約ファイル（`policy_contract.json`、`vla_config.json`）が再開元のビルドと異なる内容で書き込まれようとしました。たとえば、保持されたフィクスチャが記録していないデータセットのエピソードによってロボットのレストポーズが変わった場合です。 | 同じチェックポイント、オプション、データセットを渡すか、`--resume` なしで再ビルドしてください。 |
| `... the group size must divide the input channels` | 事前量子化されたチェックポイントが、LLiMa が読めないグループサイズを使っています。 | 128 または 256 入力チャネルのグループで量子化してください。 |

## 次のステップ

- [LLiMa 向けの VLA の量子化](quantizing_vla.md): パーツごとの精度と
  事前量子化済みチェックポイント。
- Neat を使って C++ または Python アプリケーションから[ロボットポリシーを実行する](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)。
- [サンプル](https://developer.sima.ai/examples): ポリシーで SO-101 アームを動かします。
