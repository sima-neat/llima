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

## ZONOS3-Mini 語音合成

在 Modalix devkit 上指定已部署的 ZONOS 模型目錄（內含 `devkit/zonos_parts.json` 和 `elf_files/`），啟動語音伺服器。

```bash
llima run /path/to/zonos --mode web
```

若要在同一個程序中提供語音和聊天服務，請使用 `llima run /path/to/chat --mode web --tts-model-path /path/to/zonos`。從另一個 shell 傳送請求；若使用遠端用戶端，請將 `localhost` 換成 devkit 的主機名稱。

```bash
curl --fail-with-body http://localhost:9998/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Good morning. Shall I open the blinds?","voice":"Liesel","response_format":"wav","seed":42,"zonos":{"speaking_rate":14,"loudness":-20,"fmax":16000}}' \
  -o morning.wav
```

每個請求都從 `devkit/voices.json` 選擇一種預設語音。選用的 `zonos` 物件接受 `speaking_rate`（每秒 UTF-8 位元組數）、`loudness`（LUFS）和 `fmax`（Hz）。省略的控制項會使用模型專為未指定值保留的分組。選用欄位 `language` 和 `seed` 的預設值分別為 `en_us` 和 `0`。這些欄位與 `zonos` 都是 LLiMa 的擴充功能。預設回應是一個完整的 44.1 kHz 單聲道 PCM16 WAV 檔案。若要立即播放，請選擇 `"response_format":"pcm"`。伺服器會以 HTTP 區塊串流傳送不含標頭的 24 kHz 單聲道有號小端序 PCM16 音訊。`POST /stop` 會中斷進行中的合成。無效請求會收到 HTTP 400。如果語音超出模型的上下文，伺服器會對 WAV 請求傳回 HTTP 400，或提早關閉已開始的 PCM 串流。請將較長的文字拆成多個較短的請求。未載入語音模型的伺服器會對語音請求傳回 HTTP 503。

C++ 應用程式可跨請求保留同一個 `ZonosModel`，並透過合成回呼接收其原生 44.1 kHz 音訊區塊。依預設，每次回呼結束後才會繼續解碼。若要讓波形重建與解碼同時進行，請使用 `synthesize_with_mode(ZonosWaveformMode::Pipelined, ...)`。回呼仍會在發出呼叫的執行緒上依序執行。首次請求會在初次需要各程式時載入它們。每段語音都會以全新的語音、注意力和編解碼器狀態開始。

使用 `backbone_abi=2` 的套件會由 CPU 讀取各路由器的分數，並為每個有效列選出兩個專家。N128 預填時，區塊內被選到的每個專家都會對整個區塊執行一次。N1 解碼會將選出的兩個專家繫結到精簡的槽位。專家輸出、Full AttnRes 儲存區、GDN 狀態和注意力 KV 快取都保留在裝置記憶體中。執行階段會將加權合併、後續混合器及下一個路由器加入佇列，然後排空佇列以讀取路由器分數。預填的最後一個路由器和音訊輸出頭只取最後一個有效列。音訊輸出頭在取樣前會排空佇列。從第一個區塊起，聲碼器都會等到有四個完整的編解碼器音框才處理。語音結束時會補齊剩餘音框，並在產生 PCM 前丟棄補齊部分的頻譜。新套件使用單一融合式 N4 ELF。舊套件則使用各自獨立的 N4 解碼階段。

較早的 WP8 套件在主機端對專家輸出加權，並使用原有的精簡 KV 更新。Runner 支援透過 `SIMA_LLIMA_RUN_DISABLE_QUEUE=1` 立即執行。

若要在 devkit 上比較佇列模式，請將 `SIMA_TEST_ZONOS_MODEL` 設為已部署的模型目錄，安裝對應版本的執行階段和 CLI，再執行 `python -m pytest -s tests/runtime/test_zonos_queue.py`。測試會逐一比較兩種佇列模式的所有輸出樣本，並回報每種模式下對同一個模型物件發出第一個及第二個請求後，收到首段音訊所需的時間。
