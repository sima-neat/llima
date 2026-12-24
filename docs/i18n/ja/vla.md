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

Modalix DevKit、プラットフォームリリース 3.0.0 で測定しました。「カメラ」は、各リクエストで送る
カメラの数とフレームサイズ（高さ × 幅）です。「リクエストあたりの時間」は、カメラフレームの入力から
アクションの出力までの時間の中央値で、カメラの前処理を含みます。

「精度」は、ポリシーのデータセットから記録した 8 個のリクエストについて、DevKit のアクションを
浮動小数点のポリシーと比較したものです。平均コサイン類似度（1 は同一）と平均絶対誤差で、どちらも
ポリシーの正規化されたアクション単位です。いずれかのグラフに INT8 または INT4 の重みがあるビルドは、
コサイン 0.995 以上、誤差 0.03 以下で合格します。すべてのグラフが BF16 のままのビルドには
0.999 と 0.01 が適用されます。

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
  依存します。`--data` を渡すか、`ActionCompileOptions` で `camera_size=(height, width)` を設定してください。
- 相対アクションを使うチェックポイントでは `--data` を渡してください。データセットのアクション名が
  ポリシーのプロセッサファイルに書き込まれます。これは LeRobot のロールアウトに必要です。

DiT ブロックには INT4 の重みを推奨します。
[LLiMa 向けの VLA の量子化](quantizing_vla.md#choosing-precisions-with-a-configuration-file)の GR00T の例を参照してください。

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

## カメラ

各カメラフレームは、カメラから得たまま `uint8` RGB で送ります。ポリシーは学習時とまったく同じように
リサイズ、パディング、クロップ、正規化を行うため、フレームを自分でリサイズしたり正規化したりしないでください。

- π0.5 と SmolVLA は任意のサイズのフレームを受け付けます。パディング付きでリサイズします。
- GR00T は、ポリシーのコンパイル時に設定される 1 つのフレームサイズ（コントラクトの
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
| `resume would change the package written from other inputs: ...` | 元のビルドと異なるオプション、チェックポイントファイル、またはツールバージョンで `--resume` が指定されました。 | 同じものを渡すか、`--resume` なしで再ビルドしてください。 |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 保持されたフィクスチャの記録元とサンプルが異なるデータセットで `--resume` が指定されました。 | フィクスチャの記録元のデータセットを渡すか、`--resume` なしで再ビルドしてください。 |
| `resume would rewrite <file> with another <key>: ...` | `--resume` によって、エンジンの契約ファイル（`policy_contract.json`、`vla_config.json`）が再開元のビルドと異なる内容で書き込まれようとしました。たとえば、保持されたフィクスチャが記録していないデータセットのエピソードによってロボットのレストポーズが変わった場合です。 | 同じチェックポイント、オプション、データセットを渡すか、`--resume` なしで再ビルドしてください。 |
| `... the group size must divide the input channels` | 事前量子化されたチェックポイントが、LLiMa が読めないグループサイズを使っています。 | 128 または 256 入力チャネルのグループで量子化してください。 |

## 次のステップ

- [LLiMa 向けの VLA の量子化](quantizing_vla.md): パーツごとの精度と
  事前量子化済みチェックポイント。
- Neat を使って C++ または Python アプリケーションから[ロボットポリシーを実行する](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)。
- [サンプル](https://developer.sima.ai/examples): ポリシーで SO-101 アームを動かします。
