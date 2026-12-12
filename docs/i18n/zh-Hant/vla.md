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

以上數值在 Modalix DevKit（平台版本 3.0.0）上量測。「攝影機」欄列出每個請求送出的攝影機數量
與影格尺寸（高 × 寬）。每個請求的時間是從輸入攝影機影格到輸出動作的中位數時間，
包含攝影機前處理。

準確度是在從策略資料集中記錄的八個請求上，比較 DevKit 的動作與浮點策略的動作：
平均餘弦相似度（1 表示完全相同）與平均絕對誤差，兩者皆以策略的正規化動作單位計算。
任何圖使用 INT8 或 INT4 權重的建置，在餘弦達 0.995 以上且誤差不超過 0.03 時通過；
所有圖都維持 BF16 的建置，標準則為 0.999 與 0.01。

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
  恢復的建置必須指定含有相同檔案的資料夾。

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
  請傳入 `--data`，或在 `ActionCompileOptions` 中設定 `camera_size=(height, width)`。
- 對於使用相對動作的檢查點，請傳入 `--data`：它會把資料集的動作名稱寫入策略的處理器檔案，
  LeRobot rollout 需要這些名稱。

DiT 區塊建議使用 INT4 權重；請參閱
[為 LLiMa 量化 VLA](quantizing_vla.md#choosing-precisions-with-a-configuration-file) 中的 GR00T 範例。

前綴寬度、上下文與 K/V 快取由檢查點決定，因此
`--max_num_tokens`、`--language_group_size`、`--future_token_mask_size` 與
`--quantize_kv_cache` 不適用。除非指定 `--quantize_embeddings`，
權杖嵌入表會維持 BF16。SmolVLA 會拒絕 `--quantize_embeddings`：其前綴的狀態列
沒有 INT8 縮放比例，因此請在不使用此選項的情況下編譯。

輸出目錄包含編譯後的圖、策略的 LeRobot 設定與處理器檔案，以及 fixture。

策略接受的指令長度與其訓練時相同。若要讓每個請求更快，請以 `max_instruction_tokens`
將其編譯為較少的指令權杖；請參閱編譯指南中的
[動作模型（VLA）](compilation_genai.md#action-models-vla)。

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

## 攝影機

請將每個攝影機影格以攝影機輸出的原樣、以 `uint8` RGB 送出。策略會完全依照訓練時的方式
縮放、填補、裁切並正規化影格，因此請勿自行縮放或正規化影格。

- π0.5 與 SmolVLA 接受任何尺寸的影格：它們會以填補方式縮放。
- GR00T 針對單一影格尺寸（合約中的 `source_height` × `source_width`，於編譯策略時設定）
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
| `resume would change the package written from other inputs: ...` | 以與原建置不同的選項、檢查點檔案或工具版本指定了 `--resume`。 | 傳入相同的內容，或不使用 `--resume` 重新建置。 |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 以樣本與保留 fixture 的記錄來源不同的資料集指定了 `--resume`。 | 傳入記錄 fixture 時使用的資料集，或不使用 `--resume` 重新建置。 |
| `resume would rewrite <file> with another <key>: ...` | `--resume` 會以不同於所恢復建置的內容寫入引擎的合約檔案（`policy_contract.json`、`vla_config.json`），例如機器人的靜止姿勢因某個未被任何保留 fixture 記錄的資料集 episode 而改變。 | 傳入相同的檢查點、選項與資料集，或不使用 `--resume` 重新建置。 |
| `... the group size must divide the input channels` | 預先量化的檢查點使用了 LLiMa 無法讀取的群組大小。 | 以 128 或 256 個輸入通道為一組進行量化。 |

## 後續步驟

- [為 LLiMa 量化 VLA](quantizing_vla.md)：各部分的精度與
  預先量化的檢查點。
- 透過 Neat 從 C++ 或 Python 應用程式[執行機器人策略](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)。
- [範例](https://developer.sima.ai/examples)：以策略驅動 SO-101 機械手臂。
