# 機器人策略（VLA）

LLiMa 可為 Modalix 編譯視覺-語言-動作（VLA）機器人策略。策略接收攝影機影像、
機器人的狀態，以及一則指令（例如「pick up the cube」），並傳回一段動作區塊，
供機器人執行。

1. 從檢查點[編譯策略](#compile-a-policy)。
2. 像任何 LLiMa 模型一樣，將輸出目錄[部署](deployment.md)到 DevKit。
3. 透過 Neat 從您的 C++ 或 Python 應用程式[執行策略](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)；
   [執行機器人策略](/tutorials/run-a-robot-policy)教學會逐步說明一次請求。

## 支援的策略

| 策略 | 檢查點 | 攝影機 | 去噪步數 | 每個請求的動作 | 權重 | 每個請求的時間 | 準確度（餘弦 / 平均誤差） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | LeRobot `type: smolvla`，在 LIBERO 上微調 | 2 × 256 × 256 | 10 | 50 × 7 | INT8（[層設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)，第一個範例） | 134.9 ms | 0.9995 / 0.0213 |
| π0.5 | LeRobot `type: pi05`，在 LIBERO 上微調 | 2 × 256 × 256 | 10 | 50 × 7 | INT8（[層設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)，第一個範例） | 約 309 ms | 0.9969 / 0.0157 |
| GR00T N1.6 | Isaac-GR00T `Gr00tN1d6`，RoboCasa | 3 × 256 × 256 | 4 | 16 × 12 | INT8，DiT 區塊為 INT4（[層設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)，GR00T 範例） | 227.8 ms | 0.9986 / 0.0124 |
| GR00T N1.7 | Isaac-GR00T `Gr00tN1d7`，在 SO-101 上微調 | 2 × 480 × 640 | 4 | 16 × 6 | INT8，DiT 區塊為 INT4（[層設定](quantizing_vla.md#choosing-precisions-with-a-configuration-file)，GR00T 範例） | 188.1 ms | 0.9980 / 0.0095 |
| OpenFly | OpenFlyV2，單一環境 | 1 × 攝影機高度 × 寬度（編譯時的尺寸，例如 1080 × 1920） | 1 | 12 × 4 | INT8 權重，BF16 激活值 | —[^openfly] | —[^openfly] |

以上數值在 Modalix DevKit（平台版本 3.0.0）上量測。「攝影機」欄列出每個請求送出的攝影機數量
與影格尺寸（高 × 寬）。每個請求的時間是從輸入攝影機影格到輸出動作的中位數時間，
包含攝影機前處理。

準確度是在從策略資料集中記錄的八個請求上，比較 DevKit 的動作與浮點策略的動作：
平均餘弦相似度（1 表示完全相同）與平均絕對誤差，兩者皆以策略的正規化動作單位計算。
OpenFly 若以 `--data` 編譯，則在該建置記錄的請求上比較，否則與參考實作比較。
任何圖使用 INT8 或 INT4 權重的建置，在餘弦達 0.995 以上且誤差不超過 0.03 時通過；
所有圖都維持 BF16 的建置，標準則為 0.999 與 0.01。

[^openfly]: 已在內部硬體上與參考實作比對驗證。

## 編譯策略

從本機的檢查點目錄編譯。LLiMa 會從檢查點的 `config.json` 辨識策略系列，
因此每個系列的指令都相同：

``` console
llima-compile -c layers.py -o pi05_out ./pi05_checkpoint --data ./libero_dataset
```

- `-c layers.py` 選擇策略每個部分的精度；請參閱
  [為 LLiMa 量化 VLA](quantizing_vla.md)。若未指定，所有圖都是 BF16。
- `--data` 指向策略訓練時使用的 LeRobot 資料集。LLiMa 會寫出八個記錄的請求（fixture）
  及其預期動作，用來檢查建置結果。`--num_fixtures` 可變更數量。
- `--tokenizer` 指向一個資料夾，內含 LLiMa 從策略骨幹的 Hugging Face 儲存庫讀取的檔案：
  `config.json`、`preprocessor_config.json`（GR00T）與權杖化器檔案（π0.5 只讀取權杖化器）。
  指定後 LLiMa 只從該資料夾讀取；未指定時則從本機 Hugging Face 快取讀取。
  恢復的建置必須指定含有相同檔案的資料夾。OpenFly 檢查點內含自己的權杖化器檔案，因此 OpenFly 會拒絕此旗標。

SmolVLA 還需要兩項條件：

- 經過微調、且其 LeRobot 處理器檔案含有 `observation.state` 與 `action`
  統計資料的策略。預訓練檢查點 `lerobot/smolvla_base` 沒有這些統計資料，
  因此會被拒絕；
- 檢查點 `vlm_model_name` 所指的 SmolVLM 骨幹設定與權杖化器。請下載一次，
  放入本機 Hugging Face 快取，或放入資料夾（`--local-dir smolvlm2`）並以 `--tokenizer smolvlm2` 指定：

``` console
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt
```

GR00T 檢查點（Isaac-GR00T）以相同的指令編譯，有兩點不同：

- 影像轉換會保留攝影機的長寬比，因此編譯後的影像尺寸取決於您的攝影機尺寸：
  請傳入 `--data`，或 `--camera_size HxW`（高 x 寬）。
- 以多個實體（embodiment）訓練的檢查點，會編譯其所記錄的實體；若要選擇其他實體，
  請使用 `--embodiment <tag>`。
- 對於使用相對動作的檢查點，請傳入 `--data`：它會把資料集的動作名稱寫入策略的處理器檔案，
  LeRobot rollout 需要這些名稱。

DiT 區塊建議使用 INT4 權重；請參閱
[為 LLiMa 量化 VLA](quantizing_vla.md#choosing-precisions-with-a-configuration-file) 中的 GR00T 範例。

OpenFly 檢查點同樣以相同的指令編譯；它們需要指定環境與攝影機尺寸，請參閱
[無人機導航（OpenFly）](#drone-navigation-openfly)。

`--embodiment`、`--camera_size` 與 `--max_instruction_tokens` 僅適用於策略，而
`--embodiment` 與 `--camera_size` 僅適用於使用它們的系列（GR00T 與 OpenFly）；
其他任何用法都會被拒絕。

前綴寬度、上下文與 K/V 快取由檢查點決定，因此
`--max_num_tokens`、`--language_group_size`、`--future_token_mask_size` 與
`--quantize_kv_cache` 不適用。除非指定 `--quantize_embeddings`，
權杖嵌入表會維持 BF16。SmolVLA 會拒絕 `--quantize_embeddings`：其前綴的狀態列
沒有 INT8 縮放比例，因此請在不使用此選項的情況下編譯。

輸出目錄包含編譯後的圖、策略的 LeRobot 設定與處理器檔案，以及 fixture。

策略接受的指令長度與其訓練時相同。若要讓每個請求更快，請以 `max_instruction_tokens`
將其編譯為較少的指令權杖；請參閱編譯指南中的
[動作模型（VLA）](compilation_genai.md#action-models-vla)。

## 無人機導航（OpenFly）

OpenFly 是適用於無人機的視覺-語言導航策略。它根據無人機的前方攝影機、位置與航向，以及一則指令
（例如「fly to the red building and land on its roof」），傳回接下來的航點：x、y 與 z，以及一個停止值；
當停止值高於策略的閾值時，飛行即結束（此時該航點的 x、y 與 z 為 0）。其語言模型混合了 Gated DeltaNet 層
與注意力層；動作專家會讀取語言模型的鍵與值，而針對每個環境訓練的運動先驗（motion prior）會挑選一條飛行範本，
再由動作專家加以修正。此策略會記住整段飛行：請參閱[回合記憶](#episode-memory)。

### 針對單一環境與單一攝影機尺寸編譯

``` console
llima-compile -o openfly_out ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920
```

- `--embodiment` 指定策略飛行所在的環境，必須是檢查點訓練時所用的環境之一；運動先驗以及位置與動作的
  正規化都採用該環境的設定。此檢查點沒有預設值：未指定 `--embodiment` 的編譯會被拒絕，並列出其環境清單。
- `--camera_size HxW` 是您的攝影機送出的影格尺寸（高 x 寬）。編譯後的影像尺寸取決於此值。
  若有 `--data`，則改從資料集讀取尺寸。
- `--max_instruction_tokens N` 設定保留給指令的列數，請參閱下文。

一個套件是針對單一環境與單一攝影機尺寸編譯的。若要在其他環境中飛行或使用其他攝影機，請重新編譯；
針對其他環境的請求不會被偵測出來，而其他尺寸的影格會被拒絕。

### 短指令與長指令

預設情況下，策略可容納最多 349 個權杖的指令（含其周圍文字）；此時每個請求都會執行
完整的前綴。若您的指令很短，請以較少的指令列編譯：每個請求都會變快，而較長的指令會被拒絕，絕不截斷。

``` console
llima-compile -o openfly_short ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920 \
    --max_instruction_tokens 64
```

`--max_instruction_tokens` 計算指令的權杖以及其周圍的固定文字（約八個權杖），因此請選擇能容納最長指令
再加八的值。

使用 1920 × 1080 攝影機時，兩種建置會編譯出以下前綴；每個請求的時間隨前綴列數增加，因此短指令建置較快：

| 建置 | 前綴列數 | 指令上限 |
| --- | --- | --- |
| 預設 | 512 | 349 個權杖 |
| `--max_instruction_tokens 64` | 224 | 約 56 個權杖 |

### 回合記憶

一段飛行中第一個請求之後的每個請求，也會讀取無人機自飛行開始以來所做的事：已執行的航點會切分為事件，
每個事件都錨定在其前後請求的攝影機影格上，而與策略一起編譯的編碼器會將這些事件轉為提示中的列。
請在 `history` 中傳入自上一個請求以來已執行的航點，並在新飛行的第一個請求之前呼叫
`clear_caches()`；請參閱[具有回合記憶的策略](runtime.md#policies-with-a-memory-of-the-episode)。

切分事件的規則由策略本身決定（`devkit/policy_contract.json` 中的 `memory`）：它會檢視最後 `window`
個已執行步驟，當某步驟與前一步驟的差異大於 `tau_action`、且距離上次結束至少 `min_gap` 步時，或距離上次
結束已達 `max_segment` 步時，結束一個事件；若設定 `live_tail`，最後一個已執行步驟也會結束一個事件。
只保留最新的 `max_events` 個事件。

### 記錄的回合與裝置上的檢查

使用 `--data` 時，編譯會記錄回合：每個回合是一段飛行從第一個影格開始的四個連續請求，彼此相隔十二個
已執行航點（一個動作區塊），每個請求都帶有自上一個請求以來已執行的航點，以及浮點策略的動作。
`--num_fixtures N` 計算的是請求數，因此 `--num_fixtures 8` 會記錄兩段飛行；過短而無法容納四個請求的飛行
會被略過，編譯會印出略過的數量。飛行的指令是資料集的 `caption`。若要記錄其他指令，請在以 `-c` 傳入的
設定檔中，於 `get_layer_configuration` 旁定義 `get_episode_instruction(model_properties, episode)`：
`episode` 包含該飛行的 `index`、`environment`、`dataset`、`instruction`（資料集中的指令）與 `length`，
函式傳回要記錄的指令，或傳回 `None` 以保留資料集的指令。

``` console
llima-compile -c layers.py -o openfly_out ./openfly_checkpoint --embodiment <environment> \
    --data ./flights_dataset --num_fixtures 8
```

資料集是 LeRobot 資料集（v3，或每個回合一個檔案的 v2.1）。無法放入編譯後指令列的指令，會在記錄任何內容
之前被拒絕，並指出是哪段飛行：請以較大的 `--max_instruction_tokens` 編譯，或從 `get_episode_instruction`
為該飛行傳回較短的指令。在含有記錄回合的套件上，`llima run`
（[在 DevKit 上檢查機器人策略](runtime.md#check-a-robot-policy-on-your-devkit)）
會從清空的記憶開始依序重播每個回合，並為每個回合印出一行：其步數、其動作的平均餘弦與平均誤差、最差的步驟，
以及 `events`，也就是記憶事件與編譯時所記錄事件相同的步驟比例。

每個記錄的請求也保存策略的決策：運動先驗選擇的飛行範本、每個航點相對於閾值的停止值，以及最後一個航點的
位置。記錄這些決策是為了將建置與浮點策略比較，並不決定 PASS 或 FAIL。每個記錄的請求也帶有浮點策略的
範本差距，也就是其兩個最佳範本分數之間的差距，裝置上的檢查會將其印在範本不一致的旁邊。

### 精度

OpenFly 套件在層設定中的部分包括：視覺塔（`VISION`）、語言模型的 Gated DeltaNet 層（`LINEAR`）與
注意力層（`PRE`、`CACHE`、`POST`）、動作專家（`ACTION_EXPERT`）、運動先驗（`SOURCE_PRIOR`），
以及記憶編碼器（`MEMORY_ENCODER`）。一個層可以透過 `node_precision` 讓個別投影保持較高的精度；請參閱
[為 LLiMa 量化 VLA](quantizing_vla.md#choosing-precisions-with-a-configuration-file)。

## 編譯後的策略需要什麼

模型目錄中的 `devkit/policy_contract.json` 描述一個請求。您需要下列欄位；
檔案的其餘部分供執行階段使用。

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

- `cameras`：依 `order` 為每台攝影機送出一個影格。`key` 是該攝影機在訓練資料集中的名稱。
  `optional` 攝影機可以不包含在請求中。
- `state.size`：狀態值的數量，依資料集的 `observation.state` 順序串接。
- `actions.horizon` × `actions.size`：一次請求傳回的動作區塊形狀。
- `robot.fps`：策略訓練時的控制頻率。

OpenFly 的合約還包含：

- `environment`：套件編譯時所針對的環境。
- `actions.stop`：停止規則 `{"lane", "threshold", "zero_lanes"}`：`lane` 值（以機器人單位表示）高於
  `threshold` 的航點，其 `zero_lanes` 會設為 0。
- `memory`：回合記憶 `{"mode", "window", "tau_action", "min_gap", "max_segment",
  "live_tail", "max_events", "tokens_per_event", "max_age", "prompt"}`。`mode` 一定會明確指定；
  `"causal"` 是唯一的規則。

## 攝影機

請將每個攝影機影格以攝影機輸出的原樣、以 `uint8` RGB 送出。策略會完全依照訓練時的方式
縮放、填補、裁切並正規化影格，因此請勿自行縮放或正規化影格。

- π0.5 與 SmolVLA 接受任何尺寸的影格：它們會以填補方式縮放。
- GR00T 與 OpenFly 針對單一影格尺寸（合約中的 `source_height` × `source_width`，於編譯策略時設定）
  進行裁切與縮放。其他尺寸的影格會被拒絕，並顯示
  `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`。

## 可能遇到的錯誤

| 訊息 | 原因 | 處理方式 |
| --- | --- | --- |
| `<checkpoint> has no config.json` | 該目錄不是已儲存的策略。 | 將 `llima-compile` 指向 LeRobot 儲存策略的目錄。 |
| `<checkpoint> has no <file>; LeRobot saves it with the policy` | 缺少處理器或統計資料檔案。 | 複製整個策略目錄，而不只是權重。 |
| `Unknown action-model family '<name>'; known: ...` | 不支援該檢查點的策略類型。 | 使用上方列出的其中一種策略。 |
| `The SmolVLA backbone <repository> is not in the local Hugging Face cache; ...` | 尚未下載 SmolVLM 骨幹檔案。 | 執行訊息中顯示的 `hf download` 指令，或以 `--tokenizer` 指定含有這些檔案的資料夾。 |
| `<family>: the --tokenizer folder <dir> has no <files>; ...` | 以 `--tokenizer` 指定的資料夾缺少策略讀取的檔案。 | 從骨幹的 Hugging Face 儲存庫將所列檔案下載到該資料夾。 |
| `<dir> is not a LeRobot dataset (no meta/info.json)` | `--data` 未指向 LeRobot 資料集。 | 傳入資料集的根目錄。 |
| `<option> does not apply to <family> checkpoints (llima-compile --<option>)` | 為不使用 `--embodiment`、`--camera_size` 或 `--tokenizer` 的系列指定了該選項。 | 省略該選項。 |
| `--<option> applies to action-model checkpoints only` | 為非策略的模型指定了策略選項。 | 省略該選項。 |
| `memory.mode ... only the causal rule is supported`，或 `... has no mode (memory.mode)` | 策略合約的記憶區塊指定了其他事件規則，或未指定規則。 | 以此版本的 LLiMa 重新編譯套件。 |
| `episode <n> (environment <name>): its instruction needs about <k> prompt tokens; the model is compiled for <m> ...` | 某段記錄飛行的指令長於編譯後的指令列。 | 以較大的 `--max_instruction_tokens` 編譯，或在 `-c` 檔案的 `get_episode_instruction` 中為該飛行傳回較短的指令。 |
| `resume would change the package written from other inputs: ...` | 以與原建置不同的選項、檢查點檔案或工具版本指定了 `--resume`。 | 傳入相同的內容，或不使用 `--resume` 重新建置。 |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 以樣本與保留 fixture 的記錄來源不同的資料集指定了 `--resume`。 | 傳入記錄 fixture 時使用的資料集，或不使用 `--resume` 重新建置。 |
| `resume would rewrite <file> with another <key>: ...` | `--resume` 會以不同於所恢復建置的內容寫入引擎的合約檔案（`policy_contract.json`、`vla_config.json`），例如機器人的靜止姿勢因某個未被任何保留 fixture 記錄的資料集 episode 而改變。 | 傳入相同的檢查點、選項與資料集，或不使用 `--resume` 重新建置。 |
| `... the group size must divide the input channels` | 預先量化的檢查點使用了 LLiMa 無法讀取的群組大小。 | 以 128 或 256 個輸入通道為一組進行量化。 |

## 後續步驟

- [為 LLiMa 量化 VLA](quantizing_vla.md)：各部分的精度與
  預先量化的檢查點。
- 透過 Neat 從 C++ 或 Python 應用程式[執行機器人策略](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)。
- [範例](https://developer.sima.ai/examples)：以策略驅動 SO-101 機械手臂。
