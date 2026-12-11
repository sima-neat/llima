# 為 LLiMa 量化 VLA

LLiMa 以與其 LLM 和 VLM 相同的精度編譯 vision-language-action（VLA）策略。
本頁說明如何為每個圖選擇精度，以及如何使用已經量化過的
檢查點。

## 精度

每個圖只有一種精度。三種精度的激活值都是 BF16；權重為 INT8 或 INT4 的
層會在層內逐詞元量化其 BF16 輸入。

| 精度 | 權重 | 備註 |
| --- | --- | --- |
| `BF16` | BF16 | 參考品質。未提供層設定時，所有圖都是 BF16。 |
| `A_BF16_W_INT8` | INT8，每個輸出通道一個縮放因子 | 建議用於 VLA 圖。 |
| `A_BF16_W_INT4` | INT4，每個輸出通道與每組 256 個輸入通道一個縮放因子 | 權重傳輸量為 INT8 的一半；適用與 INT8 相同的標準。建議用於 GR00T 的 DiT 區塊。 |

LLiMa 以四捨五入到最接近的編碼來量化權重，不執行校準。

建置會在以 `--data` 寫出的 fixture 上與浮點模型比較；各種建置的標準請參閱
[支援的策略](vla.md#supported-policies)。

INT4 權重只在頭部權重大到成為瓶頸時才有效益，例如 GR00T 的 DiT 區塊（請參閱下方範例）。
在 π0.5 的動作專家上，INT4 權重測得每個請求 282 ms，結果為 0.9962 / 0.0296，僅以些微差距達到標準，
因此該處仍以 INT8 為支援的選擇。在 SmolVLA 的小型動作專家上，INT4 未達標準，也沒有比較快。

## 以設定檔選擇精度

以 `-c` 傳入設定檔。LLiMa 會對每個圖呼叫一次
`get_layer_configuration(model_properties, layer)`：

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "CACHE":
        return {"precision": "BF16"}
    if layer["part"] == "ACTION_EXPERT":
        # layer["index"] is the first expert layer inside the graph.
        return {"precision": "A_BF16_W_INT8"}
    return {"precision": "A_BF16_W_INT8"}
```

GR00T 的做法：DiT 區塊使用 INT4 權重；視覺塔、骨幹層、上下文圖與 K/V 產生器使用 INT8；
狀態編碼器、動作編碼器與動作解碼器使用 BF16：

``` python
INT8 = {"PRE", "POST", "VISION", "CONTEXT_LAYER", "KV_PRODUCER"}


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "DIT_BLOCK":
        return {"precision": "A_BF16_W_INT4"}
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8 else "BF16"}
```

在 Modalix DevKit 上，針對一個 SO-101 檢查點，INT4 DiT 區塊達到了標準，動作階段比 INT8 DiT 區塊快約 18%
（每組 256 個輸入通道）。

- DiT 區塊改用 INT8 只需改一個字串：為 `DIT_BLOCK` 回傳 `A_BF16_W_INT8`。
- 每組 512 個輸入通道無法在層設定中選擇；它來自以該編碼匯出的 compressed-tensors 檢查點（見下文）。

對 VLA 而言，`model_properties` 包含：

- `"model_type"`：例如 `"vla-pi05"`。
- `"num_hidden_layers"`：前綴執行的骨幹層數。
- `"layer_types"`：這些層各自的注意力類型。
- `"part_layers"`：每個動作頭部元件中每個圖的 `[first, end)` 層，
  例如 `{"ACTION_EXPERT": [[0, 18]]}`。

`layer["part"]` 的值為：

- 骨幹的 `"VISION"`、`"PRE"`、`"CACHE"`、`"POST"`，以及 Gated DeltaNet 層的
  `"LINEAR"`（前綴圖，`is_group` 為 `True`）；
- 動作頭部元件 `"ACTION_EXPERT"`、`"CONTEXT_LAYER"`、`"KV_PRODUCER"`、`"STATE_ENCODER"`、
  `"MEMORY_ENCODER"`、`"SOURCE_PRIOR"`、`"ACTION_ENCODER"`、`"DIT_BLOCK"` 與 `"ACTION_DECODER"`。

頭部元件的 `index` 是圖中的第一層或第一個區塊，因此即使每個圖的層數改變，
設定仍然有效。

透過 `node_precision`（角色名稱對應到精度，僅限 `"BF16"`），一個層可以讓個別權重投影保持比其所在圖
其他部分更高的精度。例如，動作專家使用 INT8 權重，但其 MLP 下投影除外：

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "ACTION_EXPERT":
        return {"precision": "A_BF16_W_INT8", "node_precision": {"down_proj": "BF16"}}
    return {"precision": "A_BF16_W_INT8"}
```

若指定的角色不存在於該圖中，編譯會停止，並列出該圖具有的角色。繼續（resume）的編譯必須使用相同的
`node_precision`；請參閱[設定檔參考](compilation_genai.md#configuration-file)。

## 預先量化的檢查點

只要檢查點使用 compressed-tensors，LLiMa 也能編譯線性層由其他工具量化過的
檢查點：

- 檢查點 `config.json` 中的 `quantization_config` 將 `quant_method` 設為
  `compressed-tensors`，並將 `format` 設為 `pack-quantized`；
- 權重是打包在 INT32 中的對稱 4 位元或 8 位元編碼（`weight_packed`、
  `weight_scale`、`weight_shape`，沒有 `weight_zero_point`）；
- 縮放因子為每個輸出通道一個，或每組 128 或 256 個輸入通道一個；
- 張量名稱是策略本身的名稱，與其浮點檢查點中的名稱相同。

每個圖採用其儲存權重的精度。若設定檔為某個圖要求不同的精度，則視為錯誤。
編譯進同一個圖的線性層必須以相同方式儲存：全部 INT8、全部 INT4，或全部浮點。

預先量化的動作檢查點尚未在 DevKit 上驗證。
LLiMa 會拒絕它無法正確讀取的情況：會填補欄位的打包、
無法整除輸入通道數的群組大小，以及沒有任何已編譯圖使用的量化線性層
（請只量化下方列出的層）。

LLiMa 編譯進圖中的線性層可由
`ActionModel.compiled_linears()` 列出。其他線性層不會被編譯：例如 π0.5 的
時間 MLP 與自適應正規化投影會在編譯時以 FP32 摺疊進每步的表格中，
若以量化形式儲存則會先反量化。

SmolVLA 的動作嵌入（`action_in_proj`）以及時間 MLP 輸入層（`action_time_mlp_in`）中
動作那一半，會在編譯時重新摺疊成專家第一個圖中的一個線性層與一張每步表格。LLiMa 會以反量化後的
檢查點權重用 FP32 計算該層，並以該圖的精度量化，因此這兩層儲存的編碼不會被保留。

``` python
from sima_lmm.model.action.action_model import ActionModel

model = ActionModel.from_checkpoint("pi05_checkpoint", "out/sima_files")
targets = model.compiled_linears()
```

### 以 llm-compressor 製作 compressed-tensors 檢查點

GPTQ、AWQ 與 AutoRound 在 [llm-compressor](https://github.com/vllm-project/llm-compressor)
中對策略的 PyTorch 模組執行。只對列出的線性層做對稱量化，
並以 `save_compressed=True` 儲存。最精簡的僅權重配方：

``` python
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    targets=targets,            # from ActionModel.compiled_linears()
    scheme="W4A16",            # symmetric INT4, groups of 128
)
```

將策略的 `config.json`、處理器檔案與統計資料複製到儲存的權重旁，
並加入 llm-compressor 寫出的 `quantization_config`。

### 量化感知訓練

若要針對這些精度訓練策略，請使用
[sima-neat/qat](https://github.com/sima-neat/qat)。它在微調期間模擬 LLiMa 的
`A_BF16_W_INT8` 與 `A_BF16_W_INT4`，並儲存 `llima-compile` 可直接使用的
compressed-tensors 檢查點。
