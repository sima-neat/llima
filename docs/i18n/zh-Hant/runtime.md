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

在 CLI 模式下，聊天記錄預設會啟用。每個提示和回應都會被保留，作為下一次對話的上下文，直到您使用 `clear history` 清除它。與提示一起提交的圖片和音訊也會保留為該記錄的一部分。`clear history` 會移除已提交的提示、回應和附件。已設定的系統提示會維持有效，直到您使用 `clear system` 將其清除，或使用 `set system` 將其取代。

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

### 偵錯：儲存 MLA 程式的輸入與輸出

設定 `SIMA_LLIMA_RUN_SAVE_INOUTS=1` 時，引擎會將其執行的每個 MLA 程式的每個輸入與輸出寫入
`debug/model_io/<program>/ifm<i>/<n>.bin` 與 `.../ofm<i>/<n>.bin`，每次執行一個檔案
（`SIMA_LLIMA_RUN_SAVE_INOUT_DIR` 可指定其他目錄）。`SIMA_LLIMA_RUN_SAVE_INOUT_FILTER` 將此功能限制在部分
程式：以逗號分隔的程式名稱片段清單（程式名稱為不含副檔名的 ELF 檔名）；只要程式名稱中出現其中一個片段
（區分大小寫），該程式就會被儲存。例如，只儲存第一層的程式與記憶編碼器：

``` console
modalix:~$ SIMA_LLIMA_RUN_SAVE_INOUTS=1 SIMA_LLIMA_RUN_SAVE_INOUT_FILTER=layer0_,memory_encoder llima run <model>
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


## 在 DevKit 上檢查機器人策略

對於機器人策略（以 `llima-compile --data` 編譯的動作模型），`llima run` 會檢查建置結果，而不是開啟聊天。
它會在 DevKit 上執行編譯時記錄的每個請求，將動作與浮點策略的動作比較，並量測請求的時間。

``` console
modalix:~$ llima run <model> [--repeat N]
```

| 引數 | 說明 |
|----|----|
| `model` | 已部署策略的模型 ID 或路徑，含其 `fixtures/` 目錄。 |
| `--repeat` | 量測延遲的請求數（預設 20），在一次暖機請求之後量測。 |

當記錄請求的平均值達到編譯時與策略一起儲存的準確度門檻（`fixtures/fixtures.json`，由建置的精度決定）時，
檢查即通過。動作以正規化的動作單位比較；機器人單位那一行則以機器人送出的指令文字與狀態重複同樣的比較。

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

超出門檻的建置會以下列內容結束：

``` console
FAIL: mean cosine 0.98950 is below the bar 0.995
Raise the precision of a part of the policy and compile again (see "Quantizing a VLA for LLiMa").
```

請參閱[為 LLiMa 量化 VLA](quantizing_vla.md)。精度沒有門檻的策略則改以 `REPORT ONLY` 結束。

具有回合記憶的策略會記錄完整的回合：`llima run` 依序重播每個回合，每個步驟都帶有機器人在其之前執行的
動作，並為每個回合印出一列。若策略還會做出離散決策（例如停止，或從少數幾條範本軌跡之一開始每個回答），
則會針對機器人單位的回答檢查這些決策：

``` console
2 episodes, every step in order with its recorded history
episode    steps    cosine   mean error  worst step  events   stop  template  end point
e00            4   0.99871      0.01012         s02   1.000    4/4       3/4      0.081
e01            4   0.99902      0.00987         s05   1.000    4/4       4/4      0.064
mean         0.99886      0.01000
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.01130
Decisions of the robot-unit answers against the floating-point policy (the reference)
stop       8 of 8 requests stop where the reference does (lane 3 above 0.7, ties within 0.02 agree); report only
template   7 of 8 requests start from the reference's template; report only
           s01: template 2, the reference's 0 (recorded margin at the request frames 0.114)
end point  8 of 8 requests end within 0.5 robot units of the reference (mean 0.052, max 0.081 at s02); report only
Latency p50 58.5 ms, p90 60.3 ms (20 requests after 1 warm-up)
PASS
```

| 報告項目 | 意義 |
|----|----|
| `events` | 每個回合中，引擎從已執行動作切分出的記憶事件與記錄的事件相同的步驟比例。 |
| `stop` | 回答在與參考相同的航點停止的請求：停止通道高於策略的閾值。數值落在閾值的平手區間內時，任一結果都視為一致。 |
| `template` | 與參考從相同範本軌跡開始的請求。每個不一致都會列出參考在其兩個最佳範本之間的差距：差距小表示參考本身就接近平手。 |
| `end point` | 回答的最後一個航點與參考的最後一個航點之間，在位置通道上的距離，以機器人單位表示。回合欄位為該回合中的最大距離。 |
| `report only` 或 `bar N of M` | 該決策檢查是否會讓執行失敗：`report only` 的檢查會印出，但不會改變結束狀態。 |

只有編譯時為該策略記錄的決策，才會出現對應的欄位與行。具有門檻的決策檢查未達標時，會加上一行 `FAIL:`，
例如 `FAIL: 7 of 8 requests stop where the reference does, the bar is 8`，且結束狀態為 `1`。

| 結束狀態 | 意義 |
|----|----|
| `0` | 平均值在門檻內，或策略沒有門檻，且每個具有門檻的決策檢查都達標。 |
| `1` | 平均值超出門檻，或某個具有門檻的決策檢查未達標。 |
| `2` | 無法執行檢查：沒有記錄的請求、動作模型不接受的選項，或載入錯誤。 |

`llima run` 會先停止正在執行的 `llima run` 工作階段。對策略使用 `--mode web` 與聊天選項會被拒絕。
若沒有 `fixtures/`，請以 `--data` 編譯策略並重新部署。若要查看時間花在哪裡，請執行
`SIMA_LLIMA_RUN_PROFILE=1 llima run <model>`：引擎會為每個請求在目前目錄的 `run.cpp.log` 寫入一行
`action-timing`。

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

## 執行動作模型

視覺-語言-動作套件（包含 `devkit/vla_config.json` 的模型目錄）透過
`simaai::llima::ActionModel` 執行。一次請求接收依編譯順序排列的攝影機影像、機器人狀態與指令，
並傳回長度為編譯時 horizon 的動作區塊：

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

引擎會正規化狀態、組成提示並進行斷詞、編碼影像、執行一次前綴語言模型，接著以 FP32 Euler 更新
依編譯時的步數積分動作頭，最後將動作反正規化。當 `model_coordinates = true` 時，`state`
已經正規化，`tokens` 可帶入提示的 token ID，動作則以正規化形式傳回。`noise` 固定 flow matching
樣本 `[horizon, action_lanes]`；若為空，則由引擎自行產生。

步數與 horizon 在編譯模型時即已固定。為其他 LLiMa 或平台版本編譯的套件會在載入時被拒絕。
影像、狀態、token 或雜訊與已編譯模型不符的請求會拋出 `std::invalid_argument`；非有限的速度或動作
會拋出 `NonFiniteActionError`，因此這類動作不會傳到機器人。請以 `ActionModel` 載入 VLA 套件，
`VisionLanguageModel` 會拒絕它。

將指令轉為小寫，或只保留字母、數字、空白與底線的指令清理，只支援 ASCII 指令：其他字元會引發
`std::invalid_argument`，並指出對應的契約欄位。使用多模態 RoPE（Qwen-VL 骨幹）時，每個攝影機影像都是必需的。
比編譯時指令長度更長的提示會保留 BOS 權杖，並在契約指定的一側截斷；以 `truncation: "none"`
編譯的模型則不截斷，而是以 `std::invalid_argument` 拒絕。

### 具有回合記憶的策略

有些策略會記住整個回合：回合中第一個決策之後的每個決策，也會讀取機器人自回合開始以來執行的內容；
這些內容會切分為事件，並錨定在先前請求的相機影格上。對於這類策略，請依序在 `ActionRequest::history`
中傳入自上一個請求以來每個已執行步驟的動作，形狀為 `[executed steps, action_dim]`，單位為機器人單位
（`model_coordinates = true` 時為正規化值）：

```cpp
std::vector<float> executed;                         // the steps executed since the last request
// ... append each executed action (action_dim values) ...
request.history = executed;
auto result = model.run(request);
```

`history` 為空時，引擎會將上一個回答的所有動作視為已執行。只有當機器人在下一個請求之前執行完整個
區塊時，這才等同於真實的記憶。執行較少動作的迴圈（例如每隔幾步重新規劃，或提早停止）必須傳入已執行的動作。

在新回合的第一個請求之前呼叫 `clear_caches()`。每個請求都延續上一個請求的回合：遺漏、重複或順序錯亂的
請求會改變記憶以及之後的每個回答。失敗或被取消的請求不會改變記憶，因此可以重新傳送。沒有記憶的策略會以
`std::invalid_argument` 拒絕非空的 `history`。

### 預先準備的相機輸入

自行準備相機編碼器輸入的呼叫端（例如在加速器上準備）以 `ActionRequest::prepared` 取代影格傳入：
每台相機一個 `PreparedCamera`，指定存放 BF16 編碼器輸入的 dma-buf 區域（`dmabuf_fd`、`offset`、
`bytes`）。`dmabuf_fd = -1` 的相機改用 `images`。由呼叫端逐台相機選擇形式，引擎不會從一種形式
退回另一種形式。

引擎會檢查每個請求：每台相機最多只能有影像或預先準備的輸入其中之一，必要的相機須有其一，`bytes`
須等於 `get_info().camera_inputs[k].bytes`，`offset` 須為 16 位元組（MLA 的 DMA 對齊）的倍數。
引擎不讀取預先準備的值本身。它會把 dma-buf 匯入 MLA 執行環境，每台相機最多保留八個匯入，因此在之後
請求中重複使用的緩衝區只會匯入一次；這些匯入會持有其 dma-buf 的參照，直到被淘汰或模型被銷毀為止。
在 `run()` 返回之前，請勿變更預先準備的緩衝區。

`camera_recipe(camera, height, width)` 說明如何從該尺寸的影格準備輸入：一到三個步驟（取樣器、來源與
目的矩形、填補、重新縮放除數、平均值與除數、輸出型別、patch 順序），其結果與引擎本身的相機轉換逐位元組
一致。

`get_info().camera_inputs[k]` 也提供相機 `k` 接受的影格尺寸 `source_height` x `source_width`（0 x 0：
任意尺寸）。`camera_recipe` 對該尺寸一定有定義；接受任意尺寸時，則對編碼器輸入尺寸一定有定義。

設定 `SIMA_LLIMA_RUN_PROFILE=1` 時，引擎會為每個請求記錄一行鍵固定的 `action-timing`：主機端準備時間，
以及視覺、前綴、請求單元與步驟各自的牆上時間、MLA 佇列時間、MLA 運作（tile）時間與工作數，另加
步驟的主機時間、後處理與總計。此模式下每個階段都會等待自己的佇列完成，因此總計會略高於預設路徑；
預設路徑會把影像、前綴與第一個步驟放在同一個佇列中執行。
