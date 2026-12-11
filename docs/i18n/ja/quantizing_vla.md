# LLiMa 向けの VLA の量子化

LLiMa は、vision-language-action（VLA）ポリシーを LLM や VLM と同じ精度でコンパイルします。
このページでは、グラフごとの精度の選び方と、すでに量子化された
チェックポイントの持ち込み方を説明します。

## 精度

各グラフの精度は 1 つです。3 つとも活性化は BF16 です。INT8 または INT4 の重みを持つ
レイヤーは、BF16 の入力をレイヤー内でトークンごとに量子化します。

| 精度 | 重み | 注記 |
| --- | --- | --- |
| `BF16` | BF16 | 基準となる品質です。レイヤー設定を指定しないと、すべてのグラフが BF16 になります。 |
| `A_BF16_W_INT8` | INT8、出力チャネルごとに 1 つのスケール | VLA グラフに推奨します。 |
| `A_BF16_W_INT4` | INT4、出力チャネルと 256 入力チャネルのグループごとに 1 つのスケール | 重みの転送量は INT8 の半分です。INT8 と同じ基準が適用されます。GR00T の DiT ブロックに推奨します。 |

LLiMa は重みを最も近いコードに丸めて量子化します。キャリブレーションは行いません。

ビルドは、`--data` で書き出したフィクスチャ上で浮動小数点モデルと比較して確認されます。
ビルドの種類ごとの基準は [サポートされているポリシー](vla.md#supported-policies) に記載しています。

INT4 の重みが効くのは、GR00T の DiT ブロックのように、ヘッドの重みがボトルネックになるほど大きい場合です
（下の例を参照）。π0.5 のアクションエキスパートでは、リクエストあたり 282 ms、0.9962 / 0.0296 と測定され、
かろうじて基準内に収まるだけなので、そこでは INT8 が引き続きサポートされる選択です。SmolVLA の小さな
アクションエキスパートでは、INT4 は基準を外れ、速くもなりません。

## 設定ファイルで精度を選ぶ

`-c` で設定ファイルを渡します。LLiMa はグラフごとに 1 回
`get_layer_configuration(model_properties, layer)` を呼び出します:

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "CACHE":
        return {"precision": "BF16"}
    if layer["part"] == "ACTION_EXPERT":
        # layer["index"] is the first expert layer inside the graph.
        return {"precision": "A_BF16_W_INT8"}
    return {"precision": "A_BF16_W_INT8"}
```

GR00T では、DiT ブロックに INT4 の重み、ビジョンタワー、バックボーンのレイヤー、コンテキストグラフ、K/V プロデューサーに INT8、
状態エンコーダー、アクションエンコーダー、アクションデコーダーに BF16 を使います:

``` python
INT8 = {"PRE", "POST", "VISION", "CONTEXT_LAYER", "KV_PRODUCER"}


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "DIT_BLOCK":
        return {"precision": "A_BF16_W_INT4"}
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8 else "BF16"}
```

Modalix DevKit 上で、ある SO-101 チェックポイントについて、INT4 の DiT ブロックは基準を満たし、INT8 の DiT ブロックに比べて
アクションフェーズを約 18% 速くしました（256 入力チャネルのグループ）。

- DiT ブロックを INT8 にするには文字列を一つ変えるだけです: `DIT_BLOCK` に `A_BF16_W_INT8` を返します。
- 512 入力チャネルのグループはレイヤー設定では選べません。そのコードでエクスポートした compressed-tensors
  チェックポイントから得られます（下記参照）。

VLA の場合、`model_properties` には次が含まれます:

- `"model_type"`: 例えば `"vla-pi05"`。
- `"num_hidden_layers"`: プレフィックスが実行するバックボーンのレイヤー数。
- `"layer_types"`: それらの各レイヤーのアテンションの種類。
- `"part_layers"`: アクションヘッドの各パーツについて、各グラフの `[first, end)` レイヤー。
  例えば `{"ACTION_EXPERT": [[0, 18]]}`。

`layer["part"]` の値は次のとおりです:

- バックボーンの `"VISION"`、`"PRE"`、`"CACHE"`、`"POST"`、および Gated DeltaNet レイヤーでは
  `"LINEAR"`（プレフィックスのグラフ、`is_group` は `True`）;
- アクションヘッドのパーツ `"ACTION_EXPERT"`、`"CONTEXT_LAYER"`、`"KV_PRODUCER"`、`"STATE_ENCODER"`、
  `"MEMORY_ENCODER"`、`"SOURCE_PRIOR"`、`"ACTION_ENCODER"`、`"DIT_BLOCK"`、`"ACTION_DECODER"`。

ヘッドパーツの `index` はグラフ内の最初のレイヤーまたはブロックなので、グラフあたりの
レイヤー数が変わっても設定はそのまま使えます。

`node_precision`（ロール名から精度への対応。精度は `"BF16"` のみ）を使うと、レイヤーの個々の
重みプロジェクションをグラフの他の部分より高い精度に保てます。たとえば、アクションエキスパートの重みを
MLP のダウンプロジェクションを除いて INT8 にするには次のようにします:

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "ACTION_EXPERT":
        return {"precision": "A_BF16_W_INT8", "node_precision": {"down_proj": "BF16"}}
    return {"precision": "A_BF16_W_INT8"}
```

グラフにないロールを指定すると、グラフが持つロールを示してコンパイルが停止します。再開したコンパイルでは
同じ `node_precision` を使う必要があります。
[設定ファイルのリファレンス](compilation_genai.md#configuration-file)を参照してください。

## 事前量子化済みチェックポイント

LLiMa は、線形レイヤーが別のツールで量子化されたチェックポイントもコンパイルします。
ただし、チェックポイントが compressed-tensors を使っている必要があります:

- チェックポイントの `config.json` 内の `quantization_config` で、`quant_method` が
  `compressed-tensors`、`format` が `pack-quantized` であること;
- 重みは INT32 にパックされた対称の 4 ビットまたは 8 ビットのコードであること（`weight_packed`、
  `weight_scale`、`weight_shape`、`weight_zero_point` なし）;
- スケールは出力チャネルごと、または 128 か 256 の入力チャネルのグループごとであること;
- テンソル名はポリシー自身のもので、浮動小数点チェックポイントと同じ名前であること。

各グラフは、保存された重みが持つ精度になります。グラフに別の精度を要求する
設定ファイルはエラーになります。1 つのグラフにコンパイルされる線形レイヤーは同じ形式で
保存されている必要があります: すべて INT8、すべて INT4、またはすべて浮動小数点です。

事前量子化されたアクションチェックポイントは、DevKit 上ではまだ検証されていません。
LLiMa は正しく読めないものを拒否します: 列をパディングするパッキング、入力チャネル数を
割り切らないグループサイズ、どのコンパイル済みグラフも使わない量子化済み線形レイヤー
（下に一覧される層だけを量子化してください）。

LLiMa がグラフにコンパイルする線形レイヤーは
`ActionModel.compiled_linears()` で一覧できます。それ以外の線形レイヤーはコンパイルされません。
例えば、π0.5 の時間 MLP と適応ノルムの射影は、コンパイル時に FP32 でステップごとの
テーブルに畳み込まれます。量子化されて保存されている場合は、先に逆量子化されます。

SmolVLA のアクション埋め込み（`action_in_proj`）と、時間 MLP の入力レイヤー
（`action_time_mlp_in`）のアクション側の半分は、コンパイル時にエキスパートの最初のグラフの
1 つの線形レイヤーとステップごとのテーブルへ畳み込み直されます。LLiMa はそのレイヤーを
逆量子化したチェックポイントの重みから FP32 で計算し、グラフの精度で量子化するため、
これら 2 つのレイヤーの保存済みコードは保持されません。

``` python
from sima_lmm.model.action.action_model import ActionModel

model = ActionModel.from_checkpoint("pi05_checkpoint", "out/sima_files")
targets = model.compiled_linears()
```

### llm-compressor で compressed-tensors チェックポイントを作る

GPTQ、AWQ、AutoRound は、ポリシーの PyTorch モジュールに対して [llm-compressor](https://github.com/vllm-project/llm-compressor)
で実行します。一覧にある線形レイヤーだけを対称に量子化し、
`save_compressed=True` で保存してください。重みのみの最小レシピ:

``` python
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    targets=targets,            # from ActionModel.compiled_linears()
    scheme="W4A16",            # symmetric INT4, groups of 128
)
```

ポリシーの `config.json`、プロセッサファイル、統計情報を保存した重みの隣にコピーし、
llm-compressor が書き出す `quantization_config` を追加してください。

### 量子化を考慮した学習

これらの精度に向けてポリシーを学習するには、
[sima-neat/qat](https://github.com/sima-neat/qat) を使います。ファインチューニング中に LLiMa の
`A_BF16_W_INT8` と `A_BF16_W_INT4` をシミュレートし、`llima-compile` がそのまま受け付ける
compressed-tensors チェックポイントを保存します。
