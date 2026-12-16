# LLiMa への貢献

LLiMa はホスト側の GenAI コンパイラと Modalix 用の C++ ランタイムで構成されます。
ランタイムパッケージは CLI、HTTP、ZMQ のエントリーポイントを提供し、Python が CLI の処理を制御します。
コンパイラとランタイムの環境および依存関係は分離してください。

## コーディングエージェントのスキル

LLiMa のチェックアウトでコントリビュータースキルを使います。`AGENTS.md` は各作業に対応する `agents/skills/` のスキルを示します。Codex は `.agents/skills/` のリンクを、Claude Code は `.claude/skills/` のリンクを使います。

リポジトリのガイダンスを探すときは `llima-contribute` を、アーキテクチャやチェックポイントを扱うときは `llima-add-model-support` を使います。対応済みのチェックポイントのコンパイルと実行には `sima-llima-compile-run` プレイブックを使います。

`sima-contribute-to-llima` または `sima-add-llima-model-support` を以前にインストールした場合は、
プレイブックを更新する前に、インストール済みの旧 ID ごとに `sima-cli playbooks remove <id>` を実行します。

## リポジトリマップ

| 面積 | パス | 責任 |
| --- | --- | --- |
| 設定 | `sima_lmm/config/` | LLM、VLM、およびASR の設定契約 |
| 摂取 | `sima_lmm/hf/`, `sima_lmm/gguf/` | Hugging Face および GGUF の読み込みと変換 |
| コンパイル | `sima_lmm/model/`, `sima_lmm/preproc/` | モデルの構成要素、量子化、グラフ、および前処理 |
| ホストツール | `sima_lmm/host/` | コンパイル、デプロイ、LoRA、およびエントリポイントのベンチマークを実施します。 |
| 評価 | `sima_lmm/mole/` | MoLE ワークフロー |
| ランタイム CLI | `runtime/devkit/` | Python CLIによるオーケストレーションとモデル管理 |
| C++ ランタイム | `runtime/src/`, `runtime/include/sima_lmm/`, `runtime/devkit/Binding.cpp` | モデル、トークナイザー、MLA、CLI/HTTP/ZMQの実装、および内部CLIバインディング。 |
| テスト | `tests/` | コンパイラとModalixのランタイムテスト |
| パッケージ | `CMakeLists.txt`, `cmake/`, `build*.sh`, `tools/install_*.sh` | Debian、wheel、およびアーティファクトの組み立て |
| CI/キャッシュ | `.github/workflows/`, `tools/ci/`, `tools/hf-safetensors/` | ビルド、テスト、およびモデルキャッシュの作成 |
| ドキュメント/スキル | `README.md`, `docs/`, `agents/skills/`, `skills/` | ユーザー、コントリビューター、およびプレイブックに関するガイダンス |

コンパイラのみに依存するパッケージは、`runtime/` または Modalix のランタイムパッケージに含めてはなりません。

## ランタイムのアーキテクチャ

`model` は読み込み済みの `VisionLanguageModel` で、キャッシュスロットに空きがあるとします。このリクエストでは最大 16 個の新しいトークンを要求し、`geography` コンテキストを選択します。

```cpp
auto chat = model.create_chat();
chat.add_query("Where is Paris?");
auto result = model.generate(chat, {
    .max_new_tokens = 16,
    .cache_id = "geography",
});
```

1. **`Chat` と `VisionLanguageModel` がリクエストを開始します。** `Chat` は会話を保持します。`generate()` では `ModelLock` がターゲットモデルと、接続されているドラフトモデルを保持し、この呼び出し中にほかのリクエストがそれらを使えないようにします。
2. **`VlmHelper` と `Tokenizer` がプロンプトを準備します。** ヘルパーがモデルのチャットテンプレートを適用し、トークナイザーが整形済みテキストをトークン ID に変換します。ファサードはキャッシュスロットを確保する前に、準備したプロンプトを検証します。
3. **`RequestScope` が `SequenceCache` を選択します。** この呼び出しは `geography` のスロットを有効にします。後続のリクエストで ID とプロンプトの先頭部分が一致すれば、保存済みの計算結果を再利用できます。別の ID には別の保存状態が対応します。
4. **`LanguageModel` がトークンを生成します。** プリフィルでは、状態を再利用できないプロンプトのトークンを処理します。デコードでは回答を生成します。ドラフトモデルが接続されている場合は、モデルの投機的デコード方式を選択します。
5. **`LayerExecutor` と `MlaModelWithBuffer` がコンパイル済みプログラムを実行します。** エグゼキューターが各ステージに入出力を結び付けます。`MlaModelWithBuffer` は Runner の MLA バックエンドを通じてプログラムをキューに入れ、バックエンドが Modalix アクセラレーターで実行します。
6. **`TextStreamer` がコールバックを呼び出し、`ChatResult` が最終結果を返します。** テキストコールバックを指定すると、呼び出し元は生成途中にテキストの断片を受け取れます。`generate()` がデコード済みテキスト、トークン ID、メトリクス、終了理由を返す前に、リクエストはコールバックの処理を完了します。

| 所有者 | 保持するデータ | 保持期間 |
| --- | --- | --- |
| `LanguageAssets` | 埋め込みや位置テーブルなど、読み込み済みのモデルデータ | 互換性のある読み込み済みモデル間で共有 |
| `SequenceCache` | 保存済みプロンプトトークン、アテンションの KV データ、リカレント状態 | 割り当て済みキャッシュスロットごとに 1 つ |
| `LanguageWorkspace` | 作業用バッファーとコンパイル済みプログラムのバインディング | 1 つのモデルでリクエスト間に再利用 |
| `RequestScope` | 実行中のリクエストの状態、キャンセル確認、コールバックの完了 | 1 回の呼び出し |

入力トークンに問題がある場合はプロンプトの準備、ID を切り替えると問題が起きる場合はキャッシュの選択、コンパイル済みプログラムが失敗する場合はレイヤーの実行から調べます。

## 開発環境

### ランタイムとパッケージング

Palette SDK でランタイムパッケージと同梱テストをすべてビルドします。

```bash
./build.sh --all --clean
```

通常のビルドでは、サブモジュールを含む必要なセットアップがすべて行われます。標準のワークフローでは、別途依存関係のブートストラップ手順を実行する必要はありません。

便利な、より限定的なビルド：

```bash
./build.sh --clean --core
./build.sh --clean --core --dev
./build.sh --clean --cli
./build.sh --no-dist
```

`v1.0.0_B3120` のようなビルド単位のタグでは、Git タグとアーティファクトの識別子をそのまま保持します。Debian および Python パッケージのバージョンには `1.0.0+b3120` を使用し、CMake には数値のリリースバージョン `1.0.0` を渡します。`v1.0.0` のような通常のリリースタグでは、バージョンは `1.0.0` のままです。

出力は`build-deb/`の下に生成され、`dist/`の下に配置されます。MLAの実行と、実際の`llima run`の検証には、Modalixが必要です。

### コンパイラ開発

Model CompilerによってインストールされたPython 3.12環境を使用してください。以下の順序で検索します。

1. `/sdk-extensions/model-compiler`
2. `/sdk-add-on/model-compiler`
3. `$HOME/sdk-extensions/model-compiler`

```bash
source <model-compiler-venv>/bin/activate
python -m pip install -e '.[sdk_ext,tests]'
llima-compile --help
```

インストール済みのコンパイラパッケージと競合するような、別の環境を作成しないでください。以下の方法で、公開用のビルドプロファイルを作成してください。

```bash
./build_compiler_wheel.sh
./build_mole_package.sh
```

彼らは、`build/` の下でホイールツールを使用し、`dist/compiler/` と `dist/mole/` の下で出力結果をステージングします。

### WhisperとASRの開発

公開されている`llima-compile`ワークフローは、LLMとVLMを対象としています。既存のWhisperのコンパイルには、代わりにコントリビューターが提供するユーティリティである`scripts/gen_models--openai--whisper.py`が使用されます。

```bash
python scripts/gen_models--openai--whisper.py \
  --model_path /path/to/openai/whisper-small \
  --output /path/to/whisper-output \
  --part all
```

明示的なモデルパスを指定して、Model Compiler 環境で実行してください。

`--part` は、`all`、`encoder`、`language_detect`、`init`、`single_pre`、`single_post`、および `single_cache` を受け入れます。ログプローブを有効にしたデコーダーの出力をコンパイルするには、`--enable_log_probe` を追加します。完全なログプローブビルドを行うには、`--part all --enable_log_probe` を使用します。

Whisper モデルリポジトリには、エンコーダーのレイヤーごとに 1 つの ELF が含まれます。ランタイムは、エンコーダー ELF が単一にまとめられた従来のリポジトリをサポートしていません。レイヤー化されたモデルをダウンロードするか、現在の LLiMa バージョンでチェックポイントを再コンパイルしてください。

コンパイラの変更は通常、`sima_lmm/config/whisper_config.py`、`sima_lmm/model/whisper_*.py`、およびスクリプトに影響します。ランタイムの変更は、`runtime/src/whisper/` に影響します。`tests/README.md` に記載されているパッケージ化された C++ ASR ランタイムテストと、Modalix の代表的なオーディオを使用して検証します。これは、一般的な ASR アーキテクチャフレームワークではなく、Whisper に固有のパスです。

### ネイティブグラフコンポーネント

`sima_lmm/model/model_graph.py` の `ModelGraph` を使用します。コンポーネントのソース重み、精度、出力パスを一度設定します。グラフノードの構築はクラス内で行い、独立した配列レイアウトや命名のユーティリティはモジュール関数として残します。モデルコンポーネントはグラフのメソッドを使用するため、実装ではトポロジーに集中できます：

```python
from sima_lmm.model.model_graph import ModelGraph

def generate_graph(self, layer_cfg, quantizable):
    graph = ModelGraph(self, {"hidden": (1, 1, self.num_tokens, self.cfg.d_model)}, quantizable)
    hidden = graph.layer_norm("model.norm", graph.inputs["hidden"])
    output = graph.mlp("model.mlp", hidden, "gelu", residual=graph.inputs["hidden"])
    graph.save([output])
```

独立したコンポーネントの入力、トップレベルのトポロジー、`graph.save()` は `generate_graph()` 内で定義します。Whisper の統合デコーダーグラフで使用する pre/cache/post 部分など、共有するグラフ構築には `_build_nodes(graph, inputs)` を残します。

ログの範囲は `BaseModel.gen_files()` で設定されるため、グラフ構築に別のログ引数は不要です。

形状から推論される入力型は、`quantizable=True` の場合は FP32（後で量子化する浮動小数点グラフ）、`False` の場合は BF16（ソース重みの精度を使用する直接グラフ）です。キャッシュなどの整数入力には `input_dtypes={"cache": np.int8}` を使用し、名前を入力仕様に一致させます。低レベルの呼び出しでは、既存の明示的な AFE テンソル仕様も使用できます。入力と出力の順序は指定した仕様に従い、形状と出力型は AFE が推論します。`constant()` は浮動小数点データをアクティベーションの精度に変換します。特定のビット幅の整数定数が必要な場合は、例えば `dtype=np.int32` を指定します。ノード名は AFE の決定的な作成カウンターに従います。

グラフノードの型注釈には `model_graph.py` から `Node` をインポートします。ヘルパーには、別の `quantizable` フラグではなくグラフを渡します。`graph.constant()` は浮動小数点の精度を自動選択します。ホスト側の配列計算で同じ精度が必要な場合は、NumPy の `graph.dtype` を使用します。段階を示すフラグは `generate_graph()` とグラフの構築時にだけ使用します。

`save()` は MLA サブネットを終了し、外側のグラフの出力タプルを作成します。整数出力を保持し、EV 上で BF16 出力を FP32 に変換し、標準のアーティファクト名で保存します（浮動小数点グラフには `.fp32`）。完成したネットワークを取得するには `finish()` を使用します。どちらも `transform_subnet` を受け取り、外側の出力を取り出す前にモデル固有の書き換えを行えます。コンポーネントのヘルパーにはグラフ自体を渡し、入力、精度、ソース重みを同じオブジェクトに保持します。

名前付きの NumPy 入力で、完成したグラフを実行します：

```python
graph.finish([output])
outputs = graph.run(hidden=x)
outputs_jax = graph.run(hidden=x, use_jax=True)
graph.save()
```

入力の名前、形状、データ型は宣言した入力に一致する必要があり、暗黙的な型変換は行いません。出力は `finish()` に渡した順序に従います。NumPy 実行は AFE の fast mode を使用し、MLA の参照演算と結果が異なる場合があります。`use_jax=True` は JAX の参照実行を選択し、fast mode は効果を持ちません。JAX の演算は設定されたバックエンドを使用し、対応する JAX 環境では GPU を使用できます。この API は量子化、コンパイル、Modalix 上での実行を行いません。一度だけ終了処理を行い、その後は `run()` と `save()` を繰り返し使用します。`save(outputs)` で終了と保存を一度に行うこともできます。

一般的な操作には `add`, `sub`, `mul`, `matmul`, `concat`, `slice`, `transpose`, `reshape`, `softmax`, `topk`, `sum_channels`, `argmax`, `linear`, `conv`, `layer_norm`, `rms_norm`, `activation`, `softcap`, `mlp`, `rope`, `rope2d`, `split_heads`, `merge_heads`, `split_concat`, `clip`, `avgpool2d`, `space_to_depth`, `quant`, `dequant` があります。ゲート付き MLP には `projections=("gate_proj", "up_proj", "down_proj")` を使用し、既定値は `("fc1", "fc2")` です。`rms_norm("model.norm", input)` は言語モデル設定の epsilon と重みオフセットを使用します。vision や GDN の正規化で `epsilon` を明示すると、`weight_offset` も指定しない限り重みオフセットはゼロです。`rms_norm(None, input, epsilon=...)` は重みのないチャネルを推論します。RoPE は全体、部分、比率指定の split-half 回転をサポートします。`rope2d(input, cos_x, sin_x, cos_y, sin_y)` はチャネルの各四分の一を `[x-real, x-imag, y-real, y-imag]` の順で回転します。`split_heads(input, heads, repeat=...)` は grouped-query パターン向けに各ヘッドを繰り返します。`split_concat()` は、reshape だけでは表せない空間やトークンのレイアウトに AFE の再グループ化操作を提供します。`space_to_depth(input, blocksize)` は完全な空間ブロックをチャネルに統合します。`quant(input)` は `(int8_values, scale)` を返し、`dequant(int8_values, scale)` はグラフのアクティベーション精度を復元します。`argmax(input)` は INT32 のチャネルインデックスを返します。`slice(input, begin, end, stride, axis)` は、ランク 4 の FP32/BF16 テンソルに対する非整列の連続した単一軸チャネルスライスで、セレクター畳み込みを自動使用します。その他のスライスは AFE のネイティブ動作を維持します。

`linear("model.proj", input)` は `model.proj.weight` と任意のバイアスを解決し、OI のソース重みを SiMa のレイアウトに変換します。パックされた重み、スケール、整列していないグループサイズ、リロケーションのメタデータを保持します。`conv()` は OIW または OIHW のソースレイアウトを推論します。明示的な変換で、Qwen の 5 次元パッチ重みなど他のレイアウトも変換できます。`WeightOptions` はソース名、レイアウト、重み・スケール・バイアスの変換、リロケーションの上書き設定を説明します。グループ化された重みをスライスする場合は、対応する `scale_process_func` を指定し、チェックポイントの実際のグループサイズを保持します。LoRA のランクと統合アダプターの動作は、`linear()` と `mlp()` の明示的な引数です。

射影とヘッドのレイアウト操作で attention を構築します。既存の射影の丸めを保つため、クエリのスケーリングを `linear()` に組み込みます：

```python
queries = graph.split_heads(graph.linear("attn.q_proj", hidden, scale=head_dim ** -0.5), heads)
keys = graph.split_heads(graph.linear("attn.k_proj", hidden), heads)
values = graph.split_heads(graph.linear("attn.v_proj", hidden), heads)
context = graph.attention(queries, keys, values)
output = graph.linear("attn.out_proj", graph.merge_heads(context))
```

`split_heads()` は整列していないヘッドのチャネルをセレクター畳み込みで処理します。標準の vision attention は、これらの畳み込みを避けるため非整列ヘッドの射影重みをパディングします。グループ化された出力重みは元のレイアウトを保持します。`attention()` はクエリとキーの長さから、cross-attention を含む大きな attention テンソルでヘッド別の分岐を選択します。加算用の `mask` を受け取り、`score_scale` を指定しない限りクエリはスケーリング済みとみなします。このスケールは Q×K の後、マスクの前に適用し、Qwen vision などの BF16 演算順序を保持します。マスクはランク 4、ベクトル、スカラーのいずれかで、`[N,H,T_query,T_key]` にブロードキャストできる必要があります。未対応の形状では `ValueError` が発生します。

`graph.matmul(lhs, rhs)` は MLA のバッチ行列積を作成します。転置フラグの既定値はどちらも `False` です。Kᵀ×V には `transpose_a=True`、Q×Kᵀ には `transpose_b=True` を使用します。入力はランク 4 の FP32/BF16 テンソルで、バッチと縮約次元が一致する必要があります。ヘッド数が割り切れる場合、grouped-query attention では暗黙的な繰り返しを使用します。不正な形状や型では `ValueError` が発生します。

`graph.softmax(x)` の既定の軸は最後の軸です。`axis` の明示的な指定も可能です。連続した単一軸のスライスには `graph.slice(x, start=0, stop=128, axis=-1)` を使用し、複数軸には既存の `begin`/`end`/`stride`/`axis` リストを使用します。単一軸形式の開始位置は既定でゼロです。軸の明示と、範囲内の空でない境界が必要で、非整列チャネルの処理も維持します。二つの形式を混在させないでください。

`ModelGraph` は AFE の `SimaBuilder` を拡張するため、共通ヘルパーとネイティブ操作を同じオブジェクトで使用できます：

```python
projected = graph.linear("model.proj", graph.inputs["hidden"])
output = graph.add(projected, graph.inputs["hidden"])
graph.save([output])
```

簡潔なプリミティブ操作は AFE メソッドの直接の別名であり、シグネチャ、型推論、決定的な命名を保持します。一般的でない操作には、継承された `create_*` メソッドを同じグラフで使用できます。独自の複数サブネットのライフサイクルが必要なグラフでは、AFE の `SimaBuilder` と低レベルの操作ヘルパーを直接使用できます。

テセレーションは `sima_analysis.get_tessellate_parameters()` で一元的に推論します。HWC16 レイアウト、自動タイルサイズ、決定的な永続バッファ名を使用します。通常のコンポーネントは `BaseModel` から空の上書き設定を継承します。ストライド付き KV キャッシュなどの特殊なレイアウトでは、既存の `get_mla_input_tessellate_params()` / `get_mla_output_tessellate_params()` メソッドを上書きします。キーはテンソルのインデックスで、負のインデックスは末尾から数えます。

Whisper コンポーネント、すべてのネイティブ言語グラフ部分、標準の vision tower でこの API を使用しています。attention、MLP、回転のヘルパーは同じ実装を共有します。
DFlash のコンテキスト融合、K/V 射影、状態リゾルバーのコンポーネントも `generate_graph()` と `ModelGraph` を使用します。最終ドラフトグラフは、対応するターゲットのパック済み出力ヘッドの重みとスケールを保持します。検証グラフは、ランタイムの状態リゾルバーが必要とする S1 と求解済みの中間値の出力を保持します。

## テスト

[テストガイド](https://github.com/sima-neat/llima/blob/develop/tests/README.md)を参照し、変更した動作に合ったテストを選びます。
既存のテストを再利用し、必要に応じて変更箇所に絞ったテストを追加します。
必須のテストが実行され、合格したことを確認します。

### 気密試験

純粋な設定、マッピング、シリアライズ、検証、および数値演算のロジックを、モデルのダウンロードとは独立して維持します。

```bash
pytest -q <targeted-test-path>
```

### モデルを活用したコンパイラテスト

[コンパイラテストのコマンド](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-compiler-tests-locally)から
変更の影響を受けるグループを選び、必要なモデル入力を用意します。
ネイティブ SDK グラフと数値比較用のアーティファクトは、テストの実行中に生成します。

### ランタイムでの検証

検証対象のランタイムパッケージとテスト用 extras アーカイブをビルドします。
モデルの読み込み、推論、トークン化、マルチモーダルの前処理、投機的デコード、CLI/HTTP/ZMQ、
またはリソースのライフサイクルに変更がある場合は、Modalix で
[DevKit テストのコマンド](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-runtime-tests-on-a-devkit)を実行します。
必要に応じて代表的なスモークテストを追加します。

```bash
llima run <model_dir> --mode cli
```

VLM の変更では、画像の内容に基づいて回答するプロンプトを含めます。

インストールされる C++ API、ランタイムパッケージ、または Neat Core の GenAI API を通じて提供する動作を
変更した場合は、検証対象の `sima-lmm-core` と `sima-lmm-dev` を使用して Core をビルドします。
影響を受ける Core GenAI の C++ テストを Modalix で実行します。

### パッケージの妥当性確認

開発環境のセクションにあるコマンドで、変更の影響を受けるプロファイルをビルドします。
パッケージ名、ファイルの所有権、インストールマニフェスト、依存関係、チェックサム、メタデータを確認します。

## コーディング規約

### C++ スタイル

ファーストパーティの C++ コード（`runtime/`、`tests/`）は、一つのスタイルに従います。`.clang-format` がレイアウトを定義し、
`.clang-tidy` が以下の命名規則を検査します。どちらも Code Hygiene CI ジョブで、バージョン 18 の clang-format と
clang-tidy によって実行されます。`third_party/` はアップストリームのスタイルを維持します。

| 対象 | 規則 | 例 |
| --- | --- | --- |
| 型（class、struct、enum class、エイリアス） | `PascalCase` | `VisionLanguageModel`, `MlaBuffer` |
| メソッドと自由関数 | `snake_case`、通常は動詞で始まる | `generate()`, `get_tool_call_format()` |
| パブリックなデータフィールド | `snake_case` | `ChatResult::token_ids` |
| プライベートメンバーとプロテクテッドメンバー | 末尾にアンダースコアを付けた `snake_case` | `workspace_` |
| 静的メンバー、その他の静的変数とグローバル変数 | `s_snake_case` | `s_instances` |
| `static const` / `constexpr` の設定値 | `PascalCase` | `SampleRate` |
| 引数とローカル変数 | `snake_case` | `input_token_ids` |
| テンプレートパラメーター | `T_PascalCase` | `T_Value` |
| 列挙値 | `PascalCase` | `FinishReason::Stop` |
| ファイル | `PascalCase.cpp` / `PascalCase.hpp` | `LanguageModel.cpp` |
| マクロ | `UPPER_CASE` | |
| 名前空間とフォルダー | 小文字 | `simaai::llima`, `runtime/src/language/` |

略語は単語として表記します：`MlaBuffer`、`KvCache`、`RopeConfig`、`VlmConfig`。

関数名は通常、動詞で始めるか、真偽値を返す場合は問いとして読める名前にします。
次の表は読みやすい名前の目安であり、規則ではありません。より明確な名前を優先します（`ends_with_chinese_char`、
`supports_image`）。

| 接頭辞 | 意味 |
| --- | --- |
| `Get` / `Set` | プロパティの読み取りまたは書き込み。値が存在しない場合があるときは、`Get` が `std::optional` を返すことがあります |
| `Is` / `Has` / `Contains` / `Should` | 副作用のない真偽値の問い合わせ |
| 動詞 / 過去分詞 | 動詞はオブジェクトをその場で変更します。過去分詞は変更したコピーを返し、`const` です |
| `Create` / `Destroy` | リソース（バッファー、プログラム、コンテキスト）を所有するオブジェクトの作成または解放 |
| `Make` | 解放するものを持たない単純な値型の静的ファクトリー |
| `Allocate` / `Free` | プールまたはアロケーターからのスロットやメモリの確保または返却 |
| `From` / `To` / `As` | 別の表現からの構築、別の表現への変換、または別の表現としての再解釈 |
| `Find` | 何も見つからない可能性がある検索。`std::optional` または `std::expected` を返します |
| `Try` | 実行されない可能性がある試行。失敗は通常の結果であり、どちらになったかを結果が示します |
| `Compute` | 低コストな `Get` とは異なり、実際の処理を要する結果の導出 |
| `Queue` | 後で実行する処理の記録 |
| `Begin` / `End` | 対にする必要があるスコープの開始と終了 |
| `On` | ランタイムが呼び出すコールバック。直接は呼び出しません |
| `Load` | ファイルやその他のソースからのデータの読み込み |

言語に関する規約：

- ヘッダーは `#pragma once` で始めます。ネストした名前空間は `namespace simaai::llima` と記述します。
- ソースファイル内でのみ使うヘルパーは、`static` ではなく無名名前空間に置きます。
- オーバーライドするメソッドには `override` を付け、単一引数のコンストラクターは `explicit` にします。ゲッターには
  `[[nodiscard]]` を付けます。
- `if`、`else`、`for`、`while`、`do` の本体は、単一の文であっても必ず波かっこで囲みます。
- 条件式は、対応する `if (`、`while (`、`for (`、`switch (` と同じ行で書き始めます。継続行は演算子で始め、
  clang-format がそれらを最初のオペランドの下にそろえます。
- 冗長にならずに型を記述できる場合は、`auto` よりも明示的な型を優先します。例えば、
  `const float scale = static_cast<float>(value);` のように記述します。イテレーター、ラムダ、構造化束縛、
  長いテンプレート型には、引き続き `auto` を使って構いません。
- 制御ブロック（`if`/`else`、`for`、`while`、`switch`）の前後と、ひとまとまりの文のグループの間には、
  空行を入れるようにします。そうすることで、関数を段階ごとに読めるようになります。これは推奨事項であり、
  ツールではチェックしません。

例外：

- シリアライズされる構造体のデータメンバーは、キーをそのまま名前にします。JSON 構成（`VlmConfig.hpp`、
  `WhisperConfig.hpp`）では `// NOLINT(readability-identifier-naming): JSON key` を、
  ZMQ メタデータ（`ZmqServer.hpp`）では `// NOLINT(readability-identifier-naming): MessagePack key` を付けます。
- C++ やライブラリが要求する名前は、その綴りを維持します：`to_json` と `from_json`（nlohmann）、
  `sink_it_` と `flush_`（spdlog のシンク）、`main`、
  nanobind の `NB_MODULE` と msgpack の `MSGPACK_DEFINE` が生成する名前です。範囲型であれば `begin`/`end` を維持しますが、現在の llima に範囲型はありません。
- `runtime/devkit/Binding.cpp` で Python 向けに登録する名前は、Python の規約に従います。

SDK コンテナー内で、変更をローカルで確認できます。`--changed-only` は `origin/develop` とのマージベース以降に変更されたファイルを、
`--all` はすべてのファイルを検査します（別のベースには `--base <ref>` を指定します）。SDK イメージには clang ツールが含まれず、
clang-tidy は SDK の構成処理で生成されるコンパイルデータベースを読み込むため、次のコマンドを実行します：

```bash
sudo apt-get install clang-format-18 clang-tidy-18 libomp-18-dev
./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
tools/ci/run_code_hygiene.sh --changed-only
```

### 互換性と範囲

インストールされたC++ヘッダー、CLIコマンド、シリアライズされた構成、パッケージメタデータ、および生成されたアーティファクトのレイアウトを、互換性のためのインターフェースとして扱います。可能な限り、変更を段階的に追加していくことを推奨します。互換性を損なう変更を行う場合は、影響を受けるコンシューマー、移行方法、およびリリース意図をドキュメントに明記し、呼び出し元、テスト、サンプル、およびユーザー向けドキュメントを更新してください。

コンパイラ、ランタイム、およびMoLEの依存関係は分離して管理します。ランタイムの状態は、ホストのコンパイルへの入力として使用しないでください。ランタイムパッケージの境界を変更する場合は、`sima-lmm-core`、`sima-lmm-dev`、および`sima-lmm-cli`の役割を維持し、適切なAPI/ABIの検証を含める必要があります。

### 実装の品質

- `pyproject.toml` に宣言されている、対象の C++ 20 および Python のバージョン。
- 周囲の書式、命名規則、およびグループ化に従い、広範な表現は避けてください。
  機械的な再フォーマット。
- インストールされているインターフェースの数を最小限に抑え、実装の詳細を非公開にしてください。
- 可能な限り、Python 型アノテーションを追加してください。
- コードのコメントは短くし、所有権、数値計算上の前提、ハードウェア要件などの制約を説明します。
  設計の根拠はプルリクエストに記載します。
- 既存のヘルパーを再利用し、到達し得る失敗に対応するガードやフォールバックを設けます。
- 決定的なモデル選択、グラフ構造、シリアライズ、および
  アーティファクト名。シード値を記録し、ファイルシステムやプロセスの順序による影響を避けてください。
- サポートされていない、または無効な入力があった場合は、その理由を明示して拒否し、元の原因を保持する。
  複数のレイヤーを横断し、決して静かに別の実行パスを選択することはありません。
- バウンドされたワーカーの連携と分解を行います。バッファー、ハンドル、スレッドを作成します。
  一時ファイルの所有権を明示的に設定し、部分的な作業を安全にクリーンアップする。
- 頻繁に実行される処理において、不要なメモリ割り当て、コピー、および同期処理は避けてください。

### モデル、アーティファクト、依存関係、および機密情報

試験で使用できる資料（再利用可能）：

- JSON 構成契約をレビューしました。
- バージョン管理された事例、初期データ、許容範囲、および比較ポリシー。
- 承認された不変の Hugging Face/ GGUF リビジョンのマニフェスト。

ダウンロードした重み、顧客データ、または生成されたONNX、NumPy、量子化されたデータ、MPK、ELF、またはランタイムモデルツリーをリポジトリにコミットしないでください。生成された出力は、無視されるディレクトリまたは一時ディレクトリに保存してください。

パッケージ/プラットフォームのバージョンには、`deps/manifest.json`を使用してください。`third_party/`は、サードパーティのコードとして扱い、意図的なサブモジュールの更新を分離し、ドキュメント化してください。ランタイムDebianパッケージにコンパイラ依存関係を追加しないでください。

トークン、SSH認証情報、プライベートリポジトリ、署名されたURL、または個人パスをリポジトリにコミットしたり、ログに記録したりしないでください。アクセス制御されたモデルの認証は、ソース管理の外部に置き、レポートでは公開モデルID、不変のバージョン、および編集されたログを使用してください。

## ドキュメント、スキル、プルリクエスト

読者に新しい手順が必要な場合は、[セットアップ](setup.md)、[コンパイル](compilation_genai.md)、
[デプロイ](deployment.md)、[ランタイム](runtime.md)、[MoLE](mole.md) のうち該当するガイドを更新します。
翻訳ページは[ローカライズガイド](https://github.com/sima-neat/llima/blob/develop/docs/i18n/README.md)に従います。

クリーンなチェックアウトでスキルのメタデータと検出を確認します。
プレイブックのインストールを検証するには、一時的な Palette SDK 環境のリポジトリルートで
次のコマンドを実行します。3 つ目のコマンドは SDK にインストール済みのコンパイル・実行用プレイブックを置き換えます。

```bash
sima-cli playbooks install ./agents/skills/llima-contribute
sima-cli playbooks install ./agents/skills/llima-add-model-support
sima-cli playbooks install --force ./skills/sima-llima-compile-run
```

各インストールで `detected: 1`、`valid: 1`、`discarded: 0` が表示されることを確認します。
`sima-cli` のバージョンは、各 `playbook.yml` の `min_cli_version` を満たす必要があります。

Issue とプルリクエストの準備は [CONTRIBUTING.md](https://github.com/sima-neat/llima/blob/develop/CONTRIBUTING.md) に従います。

## SDK パッケージのロック処理

CI の SDK ホストパッケージ操作では、`sima-neat/.github@main` の共有ヘルパーを使用します。
このヘルパーは、認識された dpkg/APT のロック競合に限り、操作ごとに最大 120 秒間再試行し、
競合時にロック所有者とプロセスの診断情報を出力します。
無関係なエラーは即座に失敗として扱い、ロックファイルとロックを保持するプロセスは変更しません。
このヘルパーは、ターゲットの sysroot や DevKit のパッケージデータベースを管理しません。
ローカルの CI セットアップスクリプトでは、レビュー済みの共有チェックアウト内にある
`scripts/sdk-package.sh` の絶対パスを `SDK_PACKAGE_HELPER` に設定してください。
[共有ヘルパーの契約](https://github.com/sima-neat/.github/tree/main/actions/setup-sdk-package-helper)を参照してください。
