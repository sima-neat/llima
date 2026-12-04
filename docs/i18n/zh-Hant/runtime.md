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

## 執行 LLiMa

使用 `llima run` 作為一個簡單的執行階段，用於在 Modalix 上進行初始模型驗證。

在 CLI 模式下，聊天記錄預設會啟用。每個提示和回應都會被保留，作為下一次對話的上下文，直到您使用 `clear history` 清除它。與提示一起提交的圖片也會保留為該記錄的一部分。`clear history` 會移除已提交的提示、回應和所有圖片。已設定的系統提示會維持有效，直到您使用 `clear system` 將其清除，或使用 `set system` 將其取代。

``` console
modalix:~$ llima run <model> [options]
```

| 論點；爭論 | 描述 |
|----|----|
| `model` | 模型 ID 或路徑（例如：`Qwen3-VL-8B-Instruct-a16w4`）。 |
| `--stt_model_path` | 語音轉文字模型的 ELF 檔案路徑（選用）。 |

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

## 互動式指令

一旦在命令列介面 (CLI) 模式下啟動 `llima run`，請在提示字元處使用以下指令：

| 指令 | 描述 |
|----|----|
| `add image <file>` | 將圖片新增到目前的提示詞內容中。 |
| `set system <prompt>` | 設定系統提示。 |
| `clear system` | 清除系統提示、聊天記錄和圖片。 |
| `clear history` | 清除已提交的提示、回應和所有圖片，同時保留系統提示。 |
| `print history` | 列印聊天記錄。 |
| `set audio <file>` | 將音訊檔案設定為要進行轉錄的查詢內容。 |
| `set language <lang>` | 設定用於轉錄的語言字串。 |
| `set lora <name>` | 使用來自 `npy_files` 資料夾的 LoRA 權重。 |
| `unset lora` | 將 LoRA 模型還原至基準模型。 |
| `enable-thinking` | 啟用思考模式，並清除聊天記錄。 |
| `disable-thinking` | 關閉思考模式並清除聊天記錄。 |
| `quit` | 退出。 |
| `help` | 列印可用的指令。 |


## 使用 Neat 建立應用程式

在用 `llima run` 驗證您的模型後，請參閱
[GenAI 模型 ](/develop-apps/development-workflow/genai-model/)，以便透過通用的 API 端點來部署它，或直接從 C++ 或 Python 應用程式中使用它。

## 同時執行視覺模型與 GenAI 模型

LLiMa 透過 Runner MLA 後端（`simaai-runner`）執行其程式。LLiMa 在獨立的行程中執行時，會要求 MLA 排程器優先順序 10，將平台預設優先順序 0 留給對延遲敏感的視覺行程。若要覆寫此值，請在啟動前設定 `MLA_CTX_PRIORITY`；數字越小優先順序越高，負值需要 `CAP_SYS_NICE`。

應用程式也可以在同一個行程中，透過 Runner 執行視覺模型，並透過 LLiMa 執行 GenAI 模型。MLA-RT 每個行程只允許一個 MLA 上下文，因此兩個模型會共用它，並以同一個優先順序執行。該優先順序是先開啟上下文的一方所要求的值：視覺模型先開啟時為平台預設值，LLiMa 先連線時為 10。`MLA_CTX_PRIORITY` 會覆寫它。LLiMa 會一次將一個生成步驟的所有 MLA 工作加入佇列，因此在步驟進行中提交的視覺影格，會排在該步驟已加入佇列的工作之後。對於有嚴格延遲要求的視覺處理，請在不同的行程中執行視覺與 LLiMa，讓兩者各自保有自己的優先順序。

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

在最後一次回呼中要求停止，仍會取消請求。取消的聊天結果不含文字或權杖 ID。已傳給回呼的文字會保留。Whisper 可以傳回目前為止產生的轉錄文字。
