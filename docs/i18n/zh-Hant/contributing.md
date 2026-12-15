# 為 LLiMa 做出貢獻

LLiMa 包含主機端的 GenAI 編譯器，以及適用於 Modalix 的 C++ 執行階段。
執行階段套件提供 CLI、HTTP 和 ZMQ 進入點，並由 Python 協調 CLI 的執行。
請將編譯器和執行階段的環境與相依性分開。

## 程式設計代理人的技能

請在 LLiMa 的本機儲存庫中使用貢獻者技能。`AGENTS.md` 說明各項工作對應到 `agents/skills/` 中的哪個技能。Codex 透過 `.agents/skills/` 中的連結找到技能，Claude Code 則使用 `.claude/skills/`。

使用 `llima-contribute` 查找儲存庫的指引，並使用 `llima-add-model-support` 處理架構或檢查點支援。`sima-llima-compile-run` 腳本涵蓋已支援檢查點的編譯及執行。

如果曾安裝 `sima-contribute-to-llima` 或 `sima-add-llima-model-support`，
請在更新 Playbook 前，針對曾安裝的每個舊 ID 執行 `sima-cli playbooks remove <id>`。

## 儲存庫地圖

| 區域 | 路徑 | 責任 |
| --- | --- | --- |
| 設定 | `sima_lmm/config/` | LLM、VLM 和 ASR 的設定合約。 |
| 攝取 | `sima_lmm/hf/`, `sima_lmm/gguf/` | Hugging Face 和 GGUF 的載入和轉換。 |
| 編譯 | `sima_lmm/model/`, `sima_lmm/preproc/` | 模型組件、量化、圖表和預處理。 |
| 主機工具 | `sima_lmm/host/` | 編譯、部署、LoRA，以及進行基準測試，以評估程式的進入點。 |
| 評估 | `sima_lmm/mole/` | MoLE 工作流程 |
| 執行階段 CLI | `runtime/devkit/` | Python CLI 流程協調與模型管理 |
| C++ 執行階段 | `runtime/src/`, `runtime/include/sima_lmm/`, `runtime/devkit/Binding.cpp` | 模型、權杖化器、MLA、CLI/HTTP/ZMQ 的實作，以及內部 CLI 繫結。 |
| 測試 | `tests/` | 編譯器和 Modalix 執行階段測試 |
| 包裝 | `CMakeLists.txt`, `cmake/`, `build*.sh`, `tools/install_*.sh` | Debian、wheel 格式，以及成品組裝。 |
| 持續整合/快取 | `.github/workflows/`, `tools/ci/`, `tools/hf-safetensors/` | 建立、測試和快取模型。 |
| 檔案/技能 | `README.md`, `docs/`, `agents/skills/`, `skills/` | 使用者、貢獻者和《Playbooks》指南 |

僅編譯時所需的相依性不應納入 `runtime/` 或 Modalix 執行階段套件。

## 執行階段架構

假設 `model` 是已載入的 `VisionLanguageModel`，而且有可用的快取槽位。這個請求最多產生 16 個新權杖，並選擇 `geography` 上下文。

```cpp
auto chat = model.create_chat();
chat.add_query("Where is Paris?");
auto result = model.generate(chat, {
    .max_new_tokens = 16,
    .cache_id = "geography",
});
```

1. **`Chat` 和 `VisionLanguageModel` 啟動請求。** `Chat` 保存對話。在 `generate()` 中，`ModelLock` 保持目標模型和已附加的草稿模型存活，並防止其他請求在這次呼叫期間使用這些模型。
2. **`VlmHelper` 和 `Tokenizer` 準備提示。** 輔助程式套用模型的聊天範本，權杖化器再把格式化後的文字轉成權杖 ID。對外介面會先驗證準備好的提示，再分配快取槽位。
3. **`RequestScope` 選擇 `SequenceCache`。** 呼叫會啟用 `geography` 的槽位。後續請求若使用同一個 ID，且提示的開頭相符，就可以重複使用已儲存的計算結果。不同的 ID 會選擇各自儲存的狀態。
4. **`LanguageModel` 產生權杖。** 預填時會處理無法重複使用其狀態的提示權杖，解碼時則產生回答。如果已附加草稿模型，會選擇模型的推測式解碼方法。
5. **`LayerExecutor` 和 `MlaModelWithBuffer` 執行已編譯的程式。** 執行器會連接各階段的輸入和輸出。`MlaModelWithBuffer` 透過 Runner MLA 後端將程式加入佇列，由後端在 Modalix 加速器上執行。
6. **`TextStreamer` 呼叫回呼函式，`ChatResult` 則存放最終答案。** 指定文字回呼函式後，呼叫端可以在產生回答期間收到文字片段。請求會先完成回呼處理，`generate()` 才會傳回解碼後的文字、權杖 ID、指標和結束原因。

| 擁有者 | 保存的資料 | 存續期間 |
| --- | --- | --- |
| `LanguageAssets` | 已載入的模型資料，例如嵌入向量和位置表 | 由相容的已載入模型共用 |
| `SequenceCache` | 已儲存的提示權杖、注意力 KV 資料和循環狀態 | 每個已分配的快取槽位各有一份 |
| `LanguageWorkspace` | 工作緩衝區和已編譯程式的繫結 | 同一個模型的多次請求可以重複使用 |
| `RequestScope` | 作用中的請求狀態、取消檢查及回呼完成處理 | 一次呼叫 |

如果輸入權杖有誤，請先檢查提示準備。如果切換 ID 時才發生問題，請先檢查快取選擇。如果已編譯的程式執行失敗，請先檢查模型層的執行。

## 開發環境

### 執行階段和封裝

請使用 Palette SDK 建置所有執行階段套件及套件內含的測試。

```bash
./build.sh --all --clean
```

標準的建置程序會處理其所需的設定，包括子模組；請勿為標準工作流程執行單獨的依賴項啟動步驟。

有用的更精簡的建置程序：

```bash
./build.sh --clean --core
./build.sh --clean --core --dev
./build.sh --clean --cli
./build.sh --no-dist
```

`v1.0.0_B3120` 這類建置批次標籤會保留原本的 Git 標籤與成品識別。Debian 與 Python 套件版本使用 `1.0.0+b3120`，CMake 則使用數字格式的發行版本 `1.0.0`。`v1.0.0` 這類一般發行標籤仍使用版本 `1.0.0`。

輸出內容會在 `build-deb/` 中產生，並在 `dist/` 中進行分階段處理。Modalix 是執行 MLA 以及進行實際 `llima run` 驗證所必需的。

### 編譯器開發

請使用由 Model Compiler 安裝的 Python 3.12 環境。依序搜尋：

1. `/sdk-extensions/model-compiler`
2. `/sdk-add-on/model-compiler`
3. `$HOME/sdk-extensions/model-compiler`

```bash
source <model-compiler-venv>/bin/activate
python -m pip install -e '.[sdk_ext,tests]'
llima-compile --help
```

請勿建立另一個環境，以免遮蔽已安裝的編譯器套件。請使用以下方式建立發布設定檔：

```bash
./build_compiler_wheel.sh
./build_mole_package.sh
```

他們在 `build/` 中使用輪式工具，並在 `dist/compiler/` 和 `dist/mole/` 中進行階段性輸出。

### Whisper 和 ASR 的開發

公開的 `llima-compile` 工作流程涵蓋 LLM 模型和 VLM 模型。現有的 Whisper 編譯流程改用貢獻者工具：`scripts/gen_models--openai--whisper.py`。

```bash
python scripts/gen_models--openai--whisper.py \
  --model_path /path/to/openai/whisper-small \
  --output /path/to/whisper-output \
  --part all
```

在 Model Compiler 環境中執行，並明確指定模型路徑。
`--part` 接受 `all`、`encoder`、`language_detect`、`init`、`single_pre`、`single_post`，以及 `single_cache`。新增 `--enable_log_probe` 以編譯啟用日誌探測功能的解碼器輸出；使用 `--part all --enable_log_probe` 以進行完整的日誌探測建置。

Whisper 模型儲存庫中，每個編碼器層各有一個 ELF。執行階段不支援編碼器 ELF 為單一整體的舊版儲存庫；請下載分層模型，或使用目前的 LLiMa 版本重新編譯檢查點。

編譯器變更通常會影響 `sima_lmm/config/whisper_config.py`、`sima_lmm/model/whisper_*.py` 和腳本；執行階段變更會影響 `runtime/src/whisper/`。使用封裝的 C++ ASR 執行階段測試進行驗證，該測試的相關檔案位於 `tests/README.md` 中，並使用 Modalix 上的代表性音訊進行測試。這是一個 Whisper 專用的路徑，而不是一個通用的 ASR 架構框架。

### 原生圖元件

使用 `sima_lmm/model/model_graph.py` 中的 `ModelGraph`，一次綁定元件的來源權重、精度與輸出路徑。圖節點的建構放在類別內，獨立的陣列布局與命名工具則保留為模組函式。模型元件使用圖的方法，讓元件實作專注於拓撲：

```python
from sima_lmm.model.model_graph import ModelGraph

def generate_graph(self, layer_cfg, quantizable):
    graph = ModelGraph(self, {"hidden": (1, 1, self.num_tokens, self.cfg.d_model)}, quantizable)
    hidden = graph.layer_norm("model.norm", graph.inputs["hidden"])
    output = graph.mlp("model.mlp", hidden, "gelu", residual=graph.inputs["hidden"])
    graph.save([output])
```

在 `generate_graph()` 中定義獨立元件的輸入、頂層拓撲與 `graph.save()`。對於共用的圖建構，例如 Whisper 整合解碼器圖使用的 pre/cache/post 部分，保留 `_build_nodes(graph, inputs)`。

日誌範圍由 `BaseModel.gen_files()` 設定，圖建構不需要額外的日誌引數。

形狀會推論輸入型別：`quantizable=True` 使用 FP32（稍後量化的浮點圖），`False` 使用 BF16（依來源權重精度直接建構的圖）。快取等整數輸入使用 `input_dtypes={"cache": np.int8}`，名稱必須符合輸入規格。低階呼叫仍可使用現有的明確 AFE 張量規格。輸入與輸出順序遵循指定規格，形狀與輸出型別由 AFE 推論。`constant()` 將浮點資料轉為啟用值的精度；若整數常數需要特定位元寬度，例如使用 `dtype=np.int32`。節點名稱遵循 AFE 可確定的建立計數器。

圖節點的型別註記從 `model_graph.py` 匯入 `Node`。輔助函式接收圖，而非額外的 `quantizable` 旗標。`graph.constant()` 自動選擇浮點精度；主機端陣列計算需要該精度時，使用 NumPy 的 `graph.dtype`。階段旗標只保留在 `generate_graph()` 與圖建構處。

`save()` 完成 MLA 子網路並建立外層圖的輸出 tuple，保留整數輸出，在 EV 上將 BF16 輸出轉為 FP32，並使用標準成品名稱寫入檔案（浮點圖使用 `.fp32`）。若要取得完成的網路，使用 `finish()`。兩者都接受 `transform_subnet`，可在擷取外層輸出前進行模型專屬改寫。將圖本身傳給元件輔助函式，輸入、精度與來源權重仍綁定於同一物件。

以具名的 NumPy 輸入執行已完成的圖：

```python
graph.finish([output])
outputs = graph.run(hidden=x)
outputs_jax = graph.run(hidden=x, use_jax=True)
graph.save()
```

輸入名稱、形狀與資料型別必須符合宣告的輸入，不會套用隱含型別轉換。輸出遵循傳給 `finish()` 的順序。NumPy 執行使用 AFE fast mode，結果可能與 MLA 參考運算不同。`use_jax=True` 選擇 JAX 參考執行，此時 fast mode 沒有作用。JAX 運算使用所設定的後端，並可在相容的 JAX 安裝環境中使用 GPU。此 API 不會量化、編譯或在 Modalix 上執行。只完成圖一次，之後重複使用 `run()` 與 `save()`；仍可用 `save(outputs)` 一次完成並儲存圖。

常用操作包含 `add`, `sub`, `mul`, `matmul`, `concat`, `slice`, `transpose`, `reshape`, `softmax`, `topk`, `sum_channels`, `argmax`, `linear`, `conv`, `layer_norm`, `rms_norm`, `activation`, `softcap`, `mlp`, `rope`, `rope2d`, `split_heads`, `merge_heads`, `split_concat`, `clip`, `avgpool2d`, `space_to_depth`, `quant`, `dequant`。閘控 MLP 使用 `projections=("gate_proj", "up_proj", "down_proj")`，預設為 `("fc1", "fc2")`。`rms_norm("model.norm", input)` 使用語言模型設定的 epsilon 與權重偏移。vision 和 GDN 的正規化若明確指定 `epsilon`，除非也提供 `weight_offset`，否則權重偏移維持零。`rms_norm(None, input, epsilon=...)` 推論無權重的通道。RoPE 支援完整、部分與按比例的 split-half 旋轉。`rope2d(input, cos_x, sin_x, cos_y, sin_y)` 依 `[x-real, x-imag, y-real, y-imag]` 順序旋轉四等分的通道。`split_heads(input, heads, repeat=...)` 為 grouped-query 模式重複各個 head。`split_concat()` 提供 AFE 的重新分組操作，處理僅靠 reshape 無法表達的空間／權杖布局。`space_to_depth(input, blocksize)` 將完整的空間區塊合併至通道。`quant(input)` 回傳 `(int8_values, scale)`；`dequant(int8_values, scale)` 還原圖的啟用值精度。`argmax(input)` 回傳 INT32 通道索引。`slice(input, begin, end, stride, axis)` 對四維 FP32/BF16 張量中未對齊、連續的單軸通道切片，自動使用選擇器卷積；其他切片維持 AFE 的原生行為。

`linear("model.proj", input)` 解析 `model.proj.weight` 與可選的偏置，將 OI 來源權重轉為 SiMa 布局，並保留封裝的權重值、縮放係數、未對齊的群組大小與重定位中繼資料。`conv()` 推論 OIW 或 OIHW 來源布局；明確的轉換也能處理其他布局，例如 Qwen 的五維 patch 權重。`WeightOptions` 說明來源名稱、布局、權重／縮放係數／偏置轉換與重定位覆寫選項。切片群組權重時，提供對應的 `scale_process_func`；群組必須保留檢查點的實際大小。LoRA 秩與合併 adapter 行為是 `linear()` 和 `mlp()` 的明確引數。

以投影與 head 布局操作建構 attention。將 query 縮放併入 `linear()`，以保留現有投影的捨入行為：

```python
queries = graph.split_heads(graph.linear("attn.q_proj", hidden, scale=head_dim ** -0.5), heads)
keys = graph.split_heads(graph.linear("attn.k_proj", hidden), heads)
values = graph.split_heads(graph.linear("attn.v_proj", hidden), heads)
context = graph.attention(queries, keys, values)
output = graph.linear("attn.out_proj", graph.merge_heads(context))
```

`split_heads()` 透過選擇器卷積處理未對齊的 head 通道。標準 vision attention 會填補未對齊 head 的投影權重，以避免這些卷積；群組輸出權重保留原始布局。`attention()` 依 query/key 長度，為包含 cross-attention 的大型 attention 張量選擇各 head 的獨立分支。它接受加法 `mask`，且除非提供 `score_scale`，否則假設 query 已縮放。該縮放在 Q×K 之後、遮罩之前套用，保留 Qwen vision 等模型的 BF16 運算順序。遮罩必須是四維張量、向量或純量，且可廣播至 `[N,H,T_query,T_key]`；不支援的形狀會引發 `ValueError`。

`graph.matmul(lhs, rhs)` 建立 MLA 批次矩陣乘法。兩個轉置旗標都預設為 `False`；Kᵀ×V 使用 `transpose_a=True`，Q×Kᵀ 使用 `transpose_b=True`。輸入必須是四維 FP32/BF16 張量，且批次與縮約維度相符。head 數可整除時，grouped-query attention 使用隱含重複；無效的形狀或型別會引發 `ValueError`。

`graph.softmax(x)` 預設使用最後一個軸，也支援明確的 `axis`。連續單軸切片使用 `graph.slice(x, start=0, stop=128, axis=-1)`；多軸切片使用現有的 `begin`/`end`/`stride`/`axis` 列表。單軸形式的起點預設為零，必須明確指定軸與範圍內的非空邊界，並保留未對齊通道的處理。請勿混用兩種形式。

`ModelGraph` 擴充 AFE 的 `SimaBuilder`，因此可在同一物件使用原生操作與共用輔助函式：

```python
projected = graph.linear("model.proj", graph.inputs["hidden"])
output = graph.add(projected, graph.inputs["hidden"])
graph.save([output])
```

簡潔的基礎操作是 AFE 方法的直接別名，保留其簽章、型別推論與可確定的命名。較少使用的操作仍可透過同一個圖繼承的 `create_*` 方法取得。需要自訂多子網路生命週期的圖，仍可直接使用 AFE 的 `SimaBuilder` 與低階操作輔助函式。

細分布局集中由 `sima_analysis.get_tessellate_parameters()` 推論：HWC16 布局、自動 tile 大小與可確定的持久緩衝區名稱。一般元件從 `BaseModel` 繼承空的覆寫設定。具步幅的 KV 快取等特殊布局，覆寫現有的 `get_mla_input_tessellate_params()` / `get_mla_output_tessellate_params()` 方法；鍵是張量索引，負索引從尾端計算。

Whisper 元件、所有原生語言圖部分與標準 vision tower 都使用此 API；其 attention、MLP 與旋轉輔助函式共用相同實作。
DFlash 的上下文融合、K/V 投影與狀態解析器元件也使用 `generate_graph()` 和 `ModelGraph`。最終的草稿圖保留配對目標模型的已打包輸出頭權重與尺度；驗證圖則保留執行階段狀態解析器所需的 S1 與已求解中間結果輸出。

## 測試

請參考[測試指南](https://github.com/sima-neat/llima/blob/develop/tests/README.md)，選擇涵蓋受影響行為的測試。
請重複使用現有測試，必要時補上針對變更的測試。
確認必要的測試已執行並通過。

### 氣密性測試

將純粹的設定、映射、序列化、驗證和數值邏輯與模型下載分開：

```bash
pytest -q <targeted-test-path>
```

### 以模型為基礎的編譯器測試

從[編譯器測試指令](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-compiler-tests-locally)選擇受影響的測試群組，
並準備必要的模型輸入。請在測試期間產生原生 SDK 圖形及數值比較用的成品。

### 執行階段驗證

建置待驗證的執行階段套件和測試用的 extras 封存檔。
若變更涉及模型載入、推論、權杖化、多模態前處理、推測式解碼、CLI/HTTP/ZMQ
或資源生命週期，請在 Modalix 上執行[DevKit 測試指令](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-runtime-tests-on-a-devkit)。
視需要加入具代表性的冒煙測試。

```bash
llima run <model_dir> --mode cli
```

若變更涉及 VLM，請加入需要依據影像內容作答的提示。

若變更涉及已安裝的 C++ API、執行階段套件，或 Neat Core 的 GenAI API 所提供的行為，
請使用待驗證的 `sima-lmm-core` 和 `sima-lmm-dev` 套件建置 Core，
並在 Modalix 上執行受影響的 Core GenAI C++ 測試。

### 包裝驗證

使用開發環境一節的指令建置每個受影響的套件組態。
確認套件名稱、檔案擁有權、安裝資訊清單、相依性、檢查碼及中繼資料。

## 程式碼規範

### C++ 程式碼風格

本專案自有的 C++ 程式碼（`runtime/`、`tests/`）遵循同一種風格。`.clang-format` 定義排版，
`.clang-tidy` 檢查下列命名規則；兩者都在 CI 的 Code Hygiene 作業中，以 clang-format 和
clang-tidy 18 執行。`third_party/` 保留其上游風格。

| 項目 | 慣例 | 範例 |
| --- | --- | --- |
| 型別（class、struct、enum class、別名） | `PascalCase` | `VisionLanguageModel`, `MlaBuffer` |
| 方法與自由函式 | `snake_case`，通常以動詞開頭 | `generate()`, `get_tool_call_format()` |
| 公開資料欄位 | `snake_case` | `ChatResult::token_ids` |
| 私有與受保護成員 | 尾端加底線的 `snake_case` | `workspace_` |
| 靜態成員及其他靜態或全域變數 | `s_snake_case` | `s_instances` |
| `static const` / `constexpr` 設定值 | `PascalCase` | `SampleRate` |
| 參數與區域變數 | `snake_case` | `input_token_ids` |
| 範本參數 | `T_PascalCase` | `T_Value` |
| 列舉值 | `PascalCase` | `FinishReason::Stop` |
| 檔案 | `PascalCase.cpp` / `PascalCase.hpp` | `LanguageModel.cpp` |
| 巨集 | `UPPER_CASE` | |
| 命名空間與資料夾 | 小寫 | `simaai::llima`, `runtime/src/language/` |

縮寫字比照一般單字書寫：`MlaBuffer`、`KvCache`、`RopeConfig`、`VlmConfig`。

函式名稱通常以動詞開頭；回傳布林值時，則讀起來像一個問句。下表說明哪些名稱容易閱讀，
僅供參考，並非規則：更清楚的名稱優先（`ends_with_chinese_char`、
`supports_image`）。

| 前綴 | 意義 |
| --- | --- |
| `Get` / `Set` | 讀取或寫入屬性；值可能不存在時，`Get` 可回傳 `std::optional` |
| `Is` / `Has` / `Contains` / `Should` | 沒有副作用的布林查詢 |
| 動詞／過去分詞 | 動詞形式就地修改物件；過去分詞形式回傳修改後的副本，且為 `const` |
| `Create` / `Destroy` | 建立或釋放擁有資源的物件（緩衝區、程式、上下文） |
| `Make` | 純值型別的靜態工廠，該型別沒有需要釋放的資源 |
| `Allocate` / `Free` | 從集區或配置器取得槽位或記憶體，或將其歸還 |
| `From` / `To` / `As` | 從另一種表示法建構、轉換為另一種表示法，或重新解讀為另一種表示法 |
| `Find` | 可能找不到結果的搜尋；回傳 `std::optional` 或 `std::expected` |
| `Try` | 可能無法完成的嘗試；失敗屬於正常結果，回傳結果會指出是哪一種情況 |
| `Compute` | 推導出需要實際運算的結果，不同於低成本的 `Get` |
| `Queue` | 記錄稍後執行的工作 |
| `Begin` / `End` | 開啟和關閉必須成對使用的範圍 |
| `On` | 由執行階段叫用的回呼，而非直接呼叫 |
| `Load` | 從檔案或其他來源讀取資料 |

語言慣例：

- 標頭檔以 `#pragma once` 開頭；巢狀命名空間寫成 `namespace simaai::llima`。
- 僅在單一原始碼檔案內使用的輔助函式放在匿名命名空間中，而非使用 `static`。
- 覆寫的方法標註 `override`；單一引數的建構函式為 `explicit`；取值函式為
  `[[nodiscard]]`。
- 每個 `if`、`else`、`for`、`while` 和 `do` 的主體都要加上大括號，即使只有單一陳述式也一樣。
- 條件式從其 `if (`、`while (`、`for (` 或 `switch (` 所在的那一行開始；接續的各行以運算子開頭，
  clang-format 會將它們對齊在第一個運算元的下方。
- 能直接寫出型別且不顯冗贅時，優先使用明確型別而非 `auto`
  （`const float scale = static_cast<float>(value);`）。`auto` 仍適用於迭代器、lambda 運算式、
  結構化繫結和冗長的範本型別。
- 控制區塊（`if`/`else`、`for`、`while`、`switch`）的前後，以及彼此相關的陳述式群組之間，
  最好加上空白行，讓函式能按步驟閱讀。這是建議做法，
  不由工具檢查。

例外：

- 序列化結構的資料成員沿用其鍵名作為名稱：JSON 設定
  （`VlmConfig.hpp`、`WhisperConfig.hpp`）的成員加上 `// NOLINT(readability-identifier-naming): JSON key`，
  ZMQ 中繼資料（`ZmqServer.hpp`）的成員加上 `// NOLINT(readability-identifier-naming): MessagePack key`。
- C++ 或程式庫要求的名稱保留原有拼寫：`to_json` 和 `from_json`（nlohmann）、
  `sink_it_` 和 `flush_`（spdlog 的 sink）、`main`，以及 nanobind 的 `NB_MODULE` 和 msgpack 的
  `MSGPACK_DEFINE` 所產生的名稱。範圍型別會保留 `begin`/`end`；llima 目前沒有這類型別。
- 在 `runtime/devkit/Binding.cpp` 中為 Python 註冊的名稱遵循 Python 的慣例。

請在 SDK 容器中於本機檢查變更：`--changed-only` 檢查自與 `origin/develop` 的合併基準以來變更的檔案
（若要使用其他基準，請加上 `--base <ref>`），`--all` 則檢查所有檔案。
SDK 映像未內含 clang 工具，且 clang-tidy 會讀取在 SDK 中執行設定步驟所產生的編譯資料庫：

```bash
sudo apt-get install clang-format-18 clang-tidy-18 libomp-18-dev
./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
tools/ci/run_code_hygiene.sh --changed-only
```

### 相容性與界限

將已安裝的 C++ 標頭檔、CLI 指令、序列化的組態、套件中繼資料，以及產生的成品佈局視為相容性介面。 優先採用增量變更。 如果需要進行重大變更，請記錄受影響的元件、移轉方式和發布意圖；更新呼叫者、測試、範例和使用者檔案。

將編譯器、執行階段和 MoLE 依賴項分開。 執行階段狀態不得作為主機編譯的輸入。 對執行階段套件邊界的變更必須保留 `sima-lmm-core`、`sima-lmm-dev` 和 `sima-lmm-cli` 的角色，並包含適當的 API/ABI 驗證。

### 實施品質

- 目標 C++20 歲 Python 在下列位置宣告的版本： `pyproject.toml`.
- 遵循周圍的格式、命名方式，並包含群組；避免過於寬泛。
  機械格式重置。
- 盡可能減少已安裝介面的數量，並將實作細節保持私密。
- 在適當的地方新增 Python 類型註解。
- 程式碼註解請保持簡短，說明擁有權、數值假設及硬體需求等限制。請在程式碼變更請求中說明設計理由。
- 重複使用現有的輔助函式，並針對實際可能發生的失敗加入防護及備援路徑。
- 保留確定性模型選擇、圖形結構和序列化功能。
  成品名稱。記錄種子，並避免檔案系統/程序排序。
- 拒絕不支援或無效的輸入，並提供相關資訊；保留原始原因。
  跨越各層級，且永遠不會靜默地選擇另一個執行路徑。
- 協調並拆解綁定工作流程。建立緩衝區、處理程序、執行緒，以及
  明確指定暫存檔案的所有權；安全地清理部分已完成的工作。
- 在熱門程式碼路徑中，避免不必要的資源設定、複製和同步操作。

### 模型、成品、依賴項和機密資訊

允許保留的測試材料：

- 已審閱 JSON 設定合約；
- 受版本控制的案例、原始資料、容差值和比較原則；以及
- 用於已批准且不可變更的 Hugging Face/GGUF 版本。

請勿提交已下載的權重、客戶資料或產生的 ONNX、NumPy、量化模型、MPK、ELF 或執行階段模型樹。將產生的輸出儲存在已忽略或暫存目錄中。

使用 `deps/manifest.json` 來管理套件/平台的版本。將 `third_party/` 視為已包含的程式碼；隔離並記錄有意的子模組更新。請勿將編譯器依賴項新增到執行階段 Debian 套件中。

切勿提交或記錄任何 Token、SSH 憑證、私人儲存庫、已簽署的 URL 或個人路徑。將受控模型的授權權限置於版本控制系統之外，並在報告中使用公開的模型 ID、不可變的修訂版本和已刪除的日誌。

## 檔案、技能和程式碼變更請求

讀者需要新指引時，請更新[設定](setup.md)、[編譯](compilation_genai.md)、
[部署](deployment.md)、[執行階段](runtime.md)或 [MoLE](mole.md) 中相應的指南。
翻譯頁面請遵循[在地化指南](https://github.com/sima-neat/llima/blob/develop/docs/i18n/README.md)。

使用乾淨的本機儲存庫確認技能的中繼資料和探索結果。
若要驗證 Playbook 安裝，請在一次性的 Palette SDK 環境中，從儲存庫根目錄執行下列指令。
第三個指令會取代 SDK 預先安裝的編譯及執行 Playbook。

```bash
sima-cli playbooks install ./agents/skills/llima-contribute
sima-cli playbooks install ./agents/skills/llima-add-model-support
sima-cli playbooks install --force ./skills/sima-llima-compile-run
```

每次安裝應回報 `detected: 1`、`valid: 1` 和 `discarded: 0`。
`sima-cli` 的版本應符合每個 `playbook.yml` 的 `min_cli_version`。

請依照 [CONTRIBUTING.md](https://github.com/sima-neat/llima/blob/develop/CONTRIBUTING.md) 準備議題及程式碼變更請求。

## SDK 套件鎖定處理

CI 的 SDK 主機套件操作使用 `sima-neat/.github@main` 的共用輔助程式。
它僅針對已辨識的 dpkg/APT 鎖定競爭重試，每個操作最多重試 120 秒，
並在發生競爭時提供鎖定擁有者與程序的診斷資訊。
其他錯誤會立即導致失敗；鎖定檔案與持有鎖定的程序均維持不變。
此輔助程式不管理目標 sysroot 或 DevKit 的套件資料庫。
對於本機 CI 設定指令碼，請將 `SDK_PACKAGE_HELPER` 設為已審查的共用儲存庫
簽出目錄中 `scripts/sdk-package.sh` 的絕對路徑。
請參閱[共用輔助程式契約](https://github.com/sima-neat/.github/tree/main/actions/setup-sdk-package-helper)。
