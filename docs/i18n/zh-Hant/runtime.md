# LLiMa 指令列介面

在 Modalix 上使用 `llima` CLI 來管理預先編譯的模型，並進行簡單的執行階段測試。這對於檢查模型是否能正確載入、接受提示，以及在您將其與 Neat Framework 的直接 API 或 Neat GenAI 伺服器端點整合之前，是否能產生輸出結果，都非常有用。

## 模型管理員

LLiMa 包含一個模型管理工具，透過 `llima` CLI 進行操作。您可以透過它來搜尋、下載、列出、移除，以及直接從命令列執行預先編譯的模型。模型預設儲存在 `/media/nvme/llima/models` 目錄下。設定 `LLIMA_MODELS_PATH` 以使用不同的模型目錄。

瀏覽可用的模型：

``` console
modalix:~$ llima search
modalix:~$ llima search qwen
```

透過名稱下載模型，但不要包含 `simaai/` 組織的字首：

``` console
modalix:~$ llima pull Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

模型成品會同時下載，其中最大的成品會優先排程。暫時性的 HTTP 錯誤會自動重試。對於同一個模型，下載請求會依序處理，且取消下載請求會保留所有已下載並驗證過的成品。

列出並移除本機安裝的模型：

``` console
modalix:~$ llima list
modalix:~$ llima rm Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

串流 MoE 套件需要在主機執行 PCIe 專家伺服器，或將記錄檔存放在卡上的 NVMe。
`expert_streaming` 設定位於套件的 `devkit/vlm_config.json`（[串流 MoE](streamed_moe.md)）。

## 執行 LLiMa

使用 `llima run` 作為一個簡單的執行階段，用於在 Modalix 上進行初始模型驗證。

在 CLI 模式下，聊天記錄預設會啟用。每個提示和回應都會被保留，作為下一次對話的上下文，直到您使用 `clear history` 清除它。與提示一起提交的圖片和音訊也會保留為該記錄的一部分。`clear history` 會移除已提交的提示、回應和附件。已設定的系統提示會維持有效，直到您使用 `clear system` 將其清除，或使用 `set system` 將其取代。

``` console
modalix:~$ llima run <model> [options]
```

| 論點；爭論 | 描述 |
|----|----|
| `model` | 模型 ID 或路徑（例如：`Qwen3-VL-8B-Instruct-a16w4`）。 |
| `--stt_model_path` | 語音轉文字模型的 ELF 檔案路徑（選用）。 |
| `--image_token_merge` | 在視覺編碼器之後，合併每張影像中指定比例（最多 0.5）的權杖。請參閱下方的權杖合併章節。 |

若要查看所有可用的選項，請執行 `llima run -h`。

在預設模式（`auto`）下，若原始 `.bin` 檔案位於模型的 `devkit/` 目錄中，
就會卸載嵌入表格。若沒有這些檔案，表格會保留在 DRAM 中。
使用非 NVMe 儲存裝置時會顯示警告，因為讀取速度較慢可能會降低效能。
若要將表格保留在 DRAM 中，請執行 `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off llima run <model>`。
若要強制卸載，請執行 `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=on llima run <model>`。
在此模式下，若原始檔案不存在或無效，指令就會失敗。

**範例**

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## 以權杖合併縮短影像提示詞

`--image_token_merge FRACTION`（在 C++ 中為 `VisionLanguageModel::set_image_token_merge(fraction)`）會在視覺編碼器之後，合併每張影像中指定比例的權杖。
這就是 ToMe（Bolya et al., 2023）：將影像的權杖交錯分成兩組，並將兩組之間最相似的配對平均為一個權杖。
提示詞因此變短，保留的權杖仍維持其在影像網格中的位置。

- Qwen2.5-VL、Qwen3-VL 和多模態 Qwen3.5 支援合併權杖。
  其他模型會被拒絕。
- 使用串流 Qwen3.5 MoE 的 ToMe 時，請取消設定 `COUPANG_VISUAL_GRID`。
  空間池化需要完整的影像網格。縮減影像的網格與大於零的合併比例無法同時使用。
  兩種方式都可透過 `SIMA_LLIMA_QWEN_FAST=1` 平行預處理多張影像。
- **比例：** 最多 0.5。
  預設值 0 會關閉合併。
- **速度：** 預填（prefill）以固定的權杖群組執行（已發布的 Qwen 模型為 128），因此只有在合併移除整個群組時才會縮短時間，而合併本身每張影像需要 10–20 ms。
  在 Modalix 上以 0.25 執行時，單張影像的問題在 Qwen2.5-VL-3B 上約快 18%，在影像為 196 個權杖的 Qwen3-VL-2B 上約慢 7%。
  包含多張影像的提示詞，以及每一輪都會重新預填影像的多輪對話，獲益最多。
- 只有 Qwen3.5 DFlash 支援在推測解碼時合併權杖。
  請將套件目錄傳給 `llima run`。在 C++ 中，請在目標模型上設定合併比例。草稿模型會使用縮短的序列。
- **準確度：** 合併會改變模型的輸入，因此答案可能改變。
  請以所選比例檢查您的任務；0.25 是常見的起點。
- **重複使用的影像：** `encode_images()` 產生的 `EncodedImage` 會保留其編碼時的比例。
  以其他比例使用時會引發 `std::invalid_argument`。

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-DFlash-a16w4 --image_token_merge 0.25
```

## 互動式指令

一旦在命令列介面 (CLI) 模式下啟動 `llima run`，請在提示字元處使用以下指令：

| 指令 | 描述 |
|----|----|
| `add image <file>` | 將圖片新增到目前的提示詞內容中。 |
| `add audio <file>` | 將音訊附加至支援音訊的聊天模型。 |
| `set system <prompt>` | 設定系統提示。 |
| `clear system` | 清除系統提示、聊天記錄和附件。 |
| `clear history` | 清除已提交的提示、回應和附件，同時保留系統提示。 |
| `print history` | 列印聊天記錄。 |
| `set audio <file>` | 將音訊檔案設定為要進行轉錄的查詢內容。 |
| `set language <lang>` | 設定用於轉錄的語言字串。 |
| `set lora <name>` | 使用來自 `npy_files` 資料夾的 LoRA 權重。 |
| `unset lora` | 將 LoRA 模型還原至基準模型。 |
| `enable-thinking` | 啟用思考模式，並清除聊天記錄。 |
| `disable-thinking` | 關閉思考模式並清除聊天記錄。 |
| `quit` | 退出。 |
| `help` | 列印可用的指令。 |

支援音訊的聊天模型可在 `add audio <file>` 之後接收問題或轉錄請求。`clear history` 會移除附件。音訊片段必須符合編譯時設定的音訊長度（`--max_audio_duration`）和上下文限制。`set audio` 則使用另外設定的語音轉文字模型。


## 使用 Neat 建立應用程式

在用 `llima run` 驗證您的模型後，請參閱
[GenAI 模型 ](/develop-apps/development-workflow/genai-model/)，以便透過通用的 API 端點來部署它，或直接從 C++ 或 Python 應用程式中使用它。

## 自 LLiMa 0.7 起的 C++ API 名稱

LLiMa 0.7 的 C++ API 遵循[貢獻者指南](contributing.md)的命名慣例。
標頭檔、型別和列舉值使用 `PascalCase`，函式和欄位使用 `snake_case`。
例如 `model.generate(chat, options)` 和 `ModelOptions::max_cache_slots`。
請納入 `<sima_lmm/VisionLanguageModel.hpp>`，並以 `FinishReason` 表示結果的結束原因。
CLI、Python API 和已編譯模型的格式維持不變。

## 重複使用獨立的提示詞上下文

獨立執行的 LLiMa CLI、網頁模式和 ZMQ 伺服器使用未命名的上下文。

C++ 應用程式可透過 `ModelOptions.max_cache_slots`（預設為 1）載入有容量上限的集區，並以 `GenerationOptions.cache_id` 選擇上下文。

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

每次都應傳送完整提示詞或歷史記錄。ID 用於選擇可重複使用的前綴狀態，不會儲存應用程式訊息。省略 ID 的既有上下文也會使用一個槽位。裝置快取空間在槽位首次使用時配置，權重和執行工作區則共用。`get_cache_bytes_per_slot()` 回報每個槽位的裝置位元組數，`get_cache_count()` 回報包含既有上下文的已指派數量。`remove_cache()` 解除具名關聯，`clear_caches()` 解除所有關聯，但保留實體配置。容量已滿時要求新 ID 會引發 `CacheCapacityError`，不會自動淘汰。生成期間也可使用 `get_cache_count()`。移除或清除快取時，模型必須處於閒置狀態。取消會使所選上下文失效，變更 LoRA 會使所有上下文失效。推測解碼只需為目標模型設定槽位上限。草稿模型會按需配置對應槽位，並保留槽位以供重複使用，包括由槽位上限不同的目標模型共用時。草稿模型已配置的槽位會增加目標模型的快取記憶體用量。新增選項與指標會改變值型別的配置，因此請使用相符的 LLiMa 標頭與程式庫重新建置使用端。

聊天和以權杖 ID 生成時可指定快取 ID。評分和計時使用未命名的上下文並清除其可重用狀態，因此必須有可供此上下文使用的插槽。
聊天和 Whisper 以 `FinishReason::Cancelled` 回報取消。以權杖 ID 生成、評分和計時會擲出 `RequestCancelledError`。聊天輸出和效能摘要需要明確啟用。請透過 `GenerationOptions.images` 按預留位置的順序傳入新影像和已編碼的影像。

若要在開啟回應串流前驗證並前處理聊天中的媒體，請呼叫 `auto prepared = model.prepare_chat(chat, images)`。若媒體已內嵌於聊天中，請省略 `images`。請在同一個模型上呼叫 `model.generate(*prepared, options)` 一次，並在 `options` 中指定回呼。

在最後一次回呼中要求停止，仍會取消請求。取消的聊天結果不含文字或權杖 ID。已傳給回呼的文字會保留。Whisper 可以傳回目前為止產生的轉錄文字。
