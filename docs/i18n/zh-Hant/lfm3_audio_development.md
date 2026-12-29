# LFM3 Audio 貢獻者工作流程

此實驗性流程將 `LiquidAI/LFM3-Audio-2B` 編譯至 Modalix，並透過 `<sima_lmm/AudioModel.hpp>` 執行語音輸入、轉錄、文字轉語音及交錯文字／語音。標準 `llima-compile`、`llima run` 與 Neat GenAIServer 未註冊此音訊架構。

## 檢查點與架構

請使用修訂版本 `58b8831d765fdb2e68e67595b0ff638616c7f8ce` 的浮點 safetensors 檢查點。必要編譯輸入為 `config.json`、`generation_config.json`、`model.safetensors`、tokenizer JSON 檔及 `audio_tokenizer/{config.json,model.safetensors}`。數值參考測試也需要固定檢查點的自訂 Python 檔案。編譯器載入僅檢查設定與張量標頭，不執行這些檔案；參考測試則會刻意執行經審查且固定的原始碼。

相較於 LFM2.5 Audio，24 層語言骨幹新增逐注意力頭的純量 sigmoid 閘、sandwich 正規化、寬度 7 的摺積核心，以及不同的全域／區域旋轉寬度。輸入編碼器使用具因果 32-token 視窗的 LFM2 區塊。深度解碼器以三次雙向遮罩處理預測 12 個碼本，每次確定四個槽位。LiquidCodec 使用有限純量量化與 LFM3 解碼器，因此需要新的圖與執行階段處理。

計算權重使用 INT8，活化值／KV 使用 BF16（`A_BF16_W_INT8`）。主機嵌入表保留檢查點資料型別。CPU 訊號處理負責 log-mel 擷取與反 FFT／重疊相加。BF16 並非 IEEE FP16。

原生編碼器設定檔需要 `--audio-frames >= 9`。封裝會檢查權杖化器指紋，執行階段則會驗證查閱表的形狀，包括形狀為 `[2016, 4]` 的 `fsq_codes`。後端會提供模型中繼資料、提示、工作設定及生成規則。完整模型測試會輸出輸入時長、首個可見文字與首個 PCM 的等待時間；計時從編碼前的 `AudioModel::generate` 開始。執行階段變更後，必須在裝置上重新測量時間並驗證語音。

## 編譯並準備 15 秒模型

請使用目前 LLiMa 分支所選定的編譯器及執行階段相依套件。不支援通道置換的舊版 Model SDK 無法編譯目前的旋轉位置嵌入圖。

請在 Model Compiler 環境中，從儲存庫根目錄執行：

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm3_audio.py /path/to/snapshot \
  -o /path/to/lfm3-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm3_audio_runtime \
  /path/to/snapshot /path/to/lfm3-build
```

這些是 LFM3 的預設值，語言上下文為 1,024 個 token。計畫共有 **120 個單元**：骨幹 76 個、編碼器 27 個、深度解碼器 2 個、音訊反向權杖化器 15 個。建置會寫出 SDK 圖、MPK 封存及 `audio_compile_manifest.json`。封裝會建立 `runtime/`，包含 120 個 MLA ELF、主機表格、tokenizer 資源、音訊處理器使用 BOS 前綴的 ChatML 範本，以及 `audio_runtime.json`。根目錄文字範本並不是 format-version-1 音訊提示。

封裝會驗證檢查點雜湊、圖簽章與參數、原生設定、已編譯介面及封存雜湊。每個封存必須有一個 MLA 區段，且不得使用 A65 神經網路後備路徑。原生前端、旋轉、深度排程及取樣契約會拒絕不支援的變體。僅完成編譯不能證明數值一致或語音品質。

使用 `--list`、`--component encoder` 或 `--unit 'backbone_n1_layer*'` 檢視或選擇單元。部分建置不能封裝成完整模型。`--resume` 會重用相符且完成的單元。輸入、選項或版本變更時需要新的建置目錄；圖原始碼變更則需要重新編譯。

在 16 kHz 下，此設定最多接受 240,400 個樣本（15.025 秒）。瀏覽器會將錄音控制上限向下取整為 15 秒。即使片段較短，編碼器仍執行整個已編譯範圍。實際音訊變長也會增加語言預填工作，但不會改變深度或波形解碼器形狀。

## 建置並啟動伺服器

請使用 Palette SDK 與儲存庫固定的 Runner 相依套件：

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

在 Modalix 安裝或獨立部署相符的候選 core 與 Runner 程式庫，並在 core 程式庫旁保留 Runner 的 `neat/runtime/` 目錄結構。編譯器 Python 及檢查點自訂程式碼不是裝置端相依項目。

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_audio_server \
  /path/to/lfm3-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/audio 8096 127.0.0.1
```

舊的 `sima_lmm_lfm2_audio_server` 名稱及網頁資源位置仍可使用。頁面會從 health 取得模型名稱與錄音上限。在筆電上維持此通道並開啟 **http://localhost:8096**：

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

允許瀏覽器存取麥克風，並使用筆電的麥克風與喇叭或耳機。Modalix 不需要 USB 音訊裝置。localhost 提供麥克風擷取所需的安全瀏覽器情境。伺服器一次支援一個請求，且不具驗證或 TLS。

HTTP 契約、取消及安裝後的 C++ API 與 [LFM2.5 Audio 工作流程](lfm2_audio_development.md)共用。LFM3 文字採貪婪生成，音訊則採固定的生成設定：temperature 1.0、top-k 128，對前 4,096 個影格施加 1.1 的重複懲罰。每個請求會重設狀態與取樣種子，同時保留已載入的權重。

輸入會在錄製完成的請求抵達後編碼。每解碼一個編解碼器影格即串流輸出 PCM：首次回呼含 60 ms，其後影格為 80 ms，結束時輸出剩餘的 20 ms。這些數字是播放長度，並非保證的計算時間。增量麥克風預填與全雙工對話不在此 API 範圍內。

## 驗證

請使用預備模型快取內的固定檢查點：

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm3_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

圖檢查會將骨幹摺積、帶閘注意力／旋轉路徑、融合深度解碼器、次取樣及編解碼器投影與固定參考比較。提示檢查則驗證音訊處理器的範本。

在 Modalix 上測試候選套件與執行中的伺服器：

```bash
sima_lmm_audio_model_test /path/to/lfm3-build/runtime /path/to/question-16k.f32
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/lfm3-check --max-silence-seconds 2
```

非公開的 `sima_lmm_lfm2_audio_prefill_test BUNDLE OUTPUT_F32 --long-window` 也適用於 LFM3。它會擷取跨越 256-token 區域注意力邊界、直到 1,024-token 上下文邊緣的前綴／後續狀態。加入 `--serial` 以逐 token 評估，或加入 `--check-serial` 以要求群組與逐次處理的隱藏狀態完全相同。

LFM3 骨幹預填保留完整的 64-token 投影，同時以 32-token 區域評估 MLP 活化值，採用與 LFM2.5 相同的保護方式。未分區的 64-token MLA 前饋路徑與量化 SDK 參考及逐次執行產生差異。摺積、帶閘注意力後段與最終 FFN 元件檢查可重現差異並驗證改寫。編碼器、深度與編解碼器圖策略維持原有行為。

只有一個獨立資料列的骨幹 RMS 正規化會評估兩個相同資料列，再回傳第一列。多頭 query/key 正規化維持原有形狀。對長前綴中分離出的輸入，單列 MLA 正規化與量化 SDK 的捨入結果不同。雙列形式保留 SDK 數學、權重、epsilon 及公開形狀，同時選用一致的批次核心。

請分別測量首個可見文字、首個音訊碼、首個 PCM 及完成時間。伺服器計時不含錄音、上傳、網路與播放。首個 PCM 可能很小聲，亦應以真實語音檢查可聽起點、句子涵蓋、自然 EOS、長低音量區段與持續輸出速度。元件計時與合成比較不能證明即時效能。

DevKit CI 也會以全部 120 個已編譯 ELF 執行必要的 `runtime.lfm_audio.lfm3` 測試，透過已安裝的公開 API 檢查 ASR、TTS、語音對話、自然 EOS 與復原。固定版本測試資料與準備方式請參閱[測試指南](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)。
