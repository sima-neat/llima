# LFM2.5 Audio 貢獻者工作流程

此實驗性流程可編譯並執行支援語音輸入與輸出的 `LiquidAI/LFM2.5-Audio-1.5B`，提供專用元件編譯器、原生音訊 API，以及選用的瀏覽器麥克風／喇叭伺服器。一般的 `llima-compile`、`llima run` 和 Neat GenAIServer 介面未註冊此音訊架構。

## 模型與精度

請使用修訂版本 `95d7e5a0ca706151aa7b7989275a902007a04cbe` 的未量化檢查點。必要檔案包括根目錄的 `config.json`、`model.safetensors`、tokenizer JSON 檔案、`chat_template.jinja` 與 `audio_detokenizer/{config.json,model.safetensors}`。分片檢查點、預先量化的音訊檢查點、GGUF 與選用的舊版 Mimi 解碼器均不在本流程範圍內。參考實作為[固定提交版本的 liquid-audio](https://github.com/Liquid4All/liquid-audio/tree/19e65845923a7f136442c95137884ec61eb386aa)。

MLA 計算使用 BF16 活化值及 INT8 可量化權重（`A_BF16_W_INT8`），KV 狀態採用 BF16。CPU 嵌入表保留檢查點的資料型別，CPU 訊號處理則維持文件記載的浮點精度。這並不表示所有儲存的張量都是 INT8，或活化值採用 IEEE FP16。

權杖化器檔案包含在編譯資訊清單的指紋中。封裝時會拒絕已變更的權杖化器，或缺少這些指紋的資訊清單；請從固定的檢查點重新建置。執行階段的環境旗標在每個處理程序中只會初始化一次，因此請在載入第一個模型前設定。後端會驗證查閱表的形狀，並提供提示、工作設定及儲存的交錯排程。

## 編譯 15 秒串流設定

請使用目前 LLiMa 分支所選定的編譯器及執行階段相依套件。不支援通道置換的舊版 Model SDK 無法編譯目前的旋轉位置嵌入圖。

請在 Python 3.12 Model Compiler 環境中執行：

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm2_audio.py /path/to/snapshot \
  -o /path/to/audio-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm2_audio_runtime \
  /path/to/snapshot /path/to/audio-build
```

完整計畫共有 **104 個單元**：骨幹 49 個、編碼器 19 個、深度解碼器 22 個、音訊反向權杖化器 14 個。建置會寫出 SDK 圖、MPK 封存與 `audio_compile_manifest.json`；封裝會建立 `runtime/`，其中包含解出的 MLA ELF、主機表格、tokenizer 資源及 `audio_runtime.json`。

封裝會檢查檢查點身分、原始碼簽章、圖參數、已記錄的張量介面、原生設定及封存雜湊。每個單元必須包含一個 MLA 區段，不得有 A65 神經網路運算後備路徑。若已記錄的介面變更或缺失，系統會拒絕封裝；請先重建該單元再封裝或續跑。編譯成功本身不能證明數值一致或語音品質。

變更形狀時請使用新的輸出目錄。`--resume` 會在驗證後重用相符且完成的封存。`--keep-fp32` 會保留浮點 SDK 中間檔，否則會在編譯成功後刪除。診斷選項包括 `--component encoder`、`--unit 'encoder_n188_layer*'`、`--list` 與 `--stage export|quantize|compile|all`。部分建置仍屬部分結果，不能封裝成完整模型。

預設值仍為 256 個 mel 影格（約 2.55 秒）、16 個 token 的預填、1,024 個 token 的語言上下文，以及每個解碼區塊 12 個輸出影格。正好 15 秒需要 1,501 個 mel 影格。單影格解碼器會在每個碼框後輸出 PCM；預設的 12 影格解碼器會先緩衝最多 960 ms 語音，再解碼波形。

即使輸入較短，編碼器仍會執行整個已編譯的輸入範圍。因此，加大輸入範圍也可能增加短片段的編碼時間。實際語音變長也會增加提示 token 與預填工作，但不會改變深度解碼器或音訊反向權杖化器的形狀。將雙向輸入編碼器拆成獨立區塊並非等價操作。輸入時間與語言上下文是不同的限制。

最佳化的 64-token 預填會以 32-token 區域評估 MLP 活化值，以維持裝置的捨入行為。部分群組僅依實際 token 推進 KV／摺積狀態，並以最後一個實際資料列產生回傳的隱藏狀態。接近上下文上限、實體群組無法容納時，執行階段會改用單 token 呼叫。解碼器狀態及反 FFT 重疊狀態會在影格間持續保留。

## 建置執行階段與測試

請使用 Palette SDK 與儲存庫的建置流程：

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
```

建置會依照[儲存庫 README](https://github.com/sima-neat/llima/blob/develop/README.md#build-llima) 的相依契約解析並固定 Runner。執行階段測試也必須使用相同的 Runner 建置版本。

安裝後的 `<sima_lmm/AudioModel.hpp>` API 負責提示準備、編碼、生成與 PCM 解碼。先以 `AudioModel::get_info()` 取得已編譯的輸入上限與取樣率，再以 `AudioRequest` 及同步文字／PCM 回呼呼叫 `generate()`。輸入 PCM 是 16 kHz 單聲道 float32，樣本必須有限且介於 [-1, 1]；輸出是 24 kHz 單聲道 float32。文字回呼包含累積文字。PCM 範圍僅在各回呼期間有效。回呼回傳 false 會結束生成；請求的 `std::stop_token` 也支援從另一執行緒或回呼取消。單一模型的並行呼叫會遭拒絕。各請求會重設工作階段狀態及取樣種子，同時保留已載入的權重。

外觀介面位於 `runtime/src/vlm/`，非公開計算後端位於 `runtime/src/language/`。HTTP 伺服器僅使用安裝後的音訊 API，並未新增 Neat GenAI 工作或標準 `llima run` 支援。core 包含原生實作，dev 安裝公開標頭，extras 包含測試執行檔及選用的伺服器／網頁資源。

例如，可從建置樹部署 extras：

```bash
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

使用候選 core/dev 套件時，也可透過 extras 的 `sima_lmm_audio_model_test BUNDLE INPUT_16K_F32` 測試公開 API。此模型測試涵蓋自然 EOS、PCM 可重現性、取消、回呼失敗及在同一載入模型上的復原。

請在 Modalix 上安裝或隔離部署相符的候選 core 程式庫及其解析後的 Runner 相依套件。若採隔離方式，請解壓至相同前綴路徑，並在 core 程式庫旁保留 Runner 的 `neat/runtime/` 子目錄。不要在 DevKit 執行編譯器 Python 或安裝編譯器相依套件。將程式庫部署至 `/path/to/candidate-lib` 後執行：

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/lib/sima-lmm/tests/sima_lmm_lfm2_audio_smoke \
  /path/to/audio-build/runtime "Say hello." /tmp/reply.f32 128
```

輸出為 24 kHz 原始單聲道 float32 PCM。生成上限後的選用參數為原始單聲道 float32 16 kHz 輸入檔（或 `-`）、工作 `interleaved|asr|tts` 及重複次數。ASR 僅寫出文字、不輸出 PCM；TTS 使用參考實作的英國男性聲音。生成上限計算模型步數，而非音訊秒數。

交錯語音使用音訊 temperature 1.0／top-k 4；TTS 使用 0.8／64。文字與 ASR 採貪婪解碼。每個獨立請求都會重設狀態及取樣種子 0。時間軸、逐影格深度及波形解碼器狀態分別維持。

## 瀏覽器麥克風與喇叭伺服器

在 Modalix 啟動選用的伺服器：

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_lfm2_audio_server \
  /path/to/audio-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/lfm2_audio 8096 127.0.0.1
```

在有麥克風與喇叭的筆電上，持續執行此 SSH 通道：

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

開啟 **http://localhost:8096**，允許麥克風存取，錄製問題並送出。瀏覽器會將麥克風輸入重新取樣為單聲道 16 kHz，並以 24 kHz 播放回覆。可使用耳機或筆電內建裝置；Modalix 不需要 USB 音訊。瀏覽器的麥克風存取需要[安全情境](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)，localhost 可提供此條件，DevKit 區域網路位址的純 HTTP 則不行。

頁面會從 `/api/health` 取得錄音上限，因此 15 秒設定可錄製 15 秒，不會保留預設的 2.5 秒上限。權重持續載入，但對話狀態會隨每個請求重設。同一時間僅執行一個請求。**停止回覆**會取消生成與播放。此為單一使用者的實驗性伺服器，沒有驗證或 TLS。

HTTP 端點：

- `GET /api/health`：模型身分、輸入上限、取樣率及忙碌狀態。
- `POST /api/speech?id=ID`：使用 `Content-Type: application/octet-stream` 的原始小端序 float32 單聲道 16 kHz PCM；選用的 `task=asr` 可進行轉錄。
- `POST /api/text?id=ID`：JSON `text`、選用的 `task`（`interleaved` 或 `tts`）及 `max_steps`（1–512，預設 320）。
- `POST /api/stop?id=ID`：取消相符的請求。

生成會串流以換行分隔的 JSON `start`、累積 `text`、`audio`（base64 PCM16、24 kHz 單聲道）及 `done` 事件。`done.stop_reason` 可區分 `eos`、`max_steps`、`cancelled` 與 `callback_stopped`。達到 `max_steps` 會顯示為未完成的回答。並行請求會收到 409；無效或過大的音訊會被拒絕，而非截短。

## 驗證候選版本

編譯器檢查需要預備模型快取中的固定檢查點：

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm2_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

在 Modalix 上，以候選程式庫執行封裝後的取樣／前端／波形回歸測試及伺服器通訊協定檢查：

```bash
ctest --test-dir /tmp/lfm-audio-extras/lib/sima-lmm/tests \
  -L devkit -R '^runtime.audio_generation$' --output-on-failure
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/audio-check --max-silence-seconds 2
```

驗證器涵蓋無效輸入、競用、取消、斷線清理、可重現性、自然 EOS、生成上限狀態及選用的近無音區間檢查。無音以低於 -50 dBFS 的 10 ms 視窗測量。特定測試資料的無音上限不能證明逐字的語音／文字對齊。

預填輔助工具會比較決定性的前綴狀態與後續狀態：

```bash
sima_lmm_lfm2_audio_prefill_test BUNDLE /tmp/hidden.f32
```

`metrics_json` 與伺服器 `done` 會回報首個可見文字、首個音訊碼、首個 PCM、完成、前端／編碼器、預填、深度、解碼器及 CPU 反 FFT／重疊處理時間。錄音、輸入檔讀取、上傳／網路與播放不計入伺服器請求時間。首個 PCM 包含低音量區塊，並非首個可聽見單字。第一次請求還包含延遲載入。smoke 執行器會在波形解碼前緩衝所有音訊碼；請以 HTTP 伺服器測量串流的首個 PCM 延遲。

## 語音修正與目前限制

先前的貪婪交錯音訊策略，即使文字看似正確，仍會重現長時間低音量尾段、漏念句子及無法產生音訊結尾的問題。以 FP32 參考波形解碼器解碼擷取的音訊碼，也會重現相同無音。使用固定的參考取樣策略後，選定的短輸入與 15 秒輸入測試資料已修正。自然結束與無音檢查現已納入驗證；剪除無音或提高生成上限並非此問題的修正方式。

先前使用 SDK 3.0.0 的最佳化 15 秒設定暖機測量，在 1.58 秒問題上約為首字 101 ms／首個 PCM 366 ms；完整 15 秒輸入則約為 268／534 ms。這些選定測量不含擷取、網路與播放，且早於最新 develop 執行階段遷移。它們不是 p99、首個可聽見單字時間，也不是即時保證。

首個音訊低於 200 ms 的目標、80 ms 生成期限、更廣泛的音質、逐字完全對齊及長時間工作階段／資源行為仍未驗證。30 秒開發設定的全長 ASR 與數值行為仍有待解決，因此不是已驗證的客戶設定。目前的建置／裝置證據使用 SDK 3.0.0，但此分支要求 3.0.1，對應發行版本的驗證仍未完成。現有文字／VLM 介面及成品格式均保留；音訊套件仍屬實驗性。

DevKit CI 會以完整模型執行 ASR、TTS 和語音對話。固定版本的測試資料在 CTest 前準備；若資料遺失或損毀，工作便會失敗。準備方式、資料來源與必要的 `runtime.lfm_audio.lfm25` 測試請參閱[測試指南](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)。
