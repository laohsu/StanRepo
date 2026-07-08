# llama.cpp Prefill（Prompt Processing）加速研究報告

日期：2026-07-08
llama.cpp 版本：`4a7ee31`（master，2026-07-08）

## 背景

在 llama.cpp 上跑模型時，開始產生第一個字之前的「prefill」（處理輸入 prompt 的階段，
log 裡叫 *prompt eval*）常常耗時很久，尤其在沒有 GPU 的低規機器上。
本報告在一台 4 核 Intel Xeon（支援 AVX2 / AVX-512 / AVX512-VNNI）、16GB RAM 的
Linux 機器上，用 1.1B 參數的 llama 架構模型（TinyLlama 尺寸、隨機權重——benchmark
只量速度，與權重內容無關）實測各個參數對 prefill 速度的影響。

所有數據皆由 `llama-bench` / `llama-server` 實際量測（`-r 2`，誤差見 ± 值）。

## 實測結果總覽

| 實驗 | 條件 | Prefill 速度 (t/s) | 相對影響 |
|---|---|---:|---|
| 執行緒 | 1 核 (pp256) | 50.6 | 基準 |
| 執行緒 | 2 核 | 100.6 | ×1.99 |
| 執行緒 | 4 核 | 197.8 | ×3.91（幾乎線性）|
| 量化格式 | Q4_0 (pp512, 4t) | **191.5** | 最快 |
| 量化格式 | Q4_K_M | 177.9 | −7% |
| 量化格式 | F16 | 147.7 | −23% |
| Runtime repack | Q4_0，repack **開**（新版預設） | 191.5 | 基準 |
| Runtime repack | Q4_0，repack **關**（等同舊版） | 127.4 | **−33%（開啟 = +50%）** |
| 編譯最佳化 | 通用 x86-64 建置（無 AVX 最佳化） | 129.1 | −33% |
| micro-batch | `-ub 16` (pp512) | 144.7 | −24% |
| micro-batch | `-ub 64` | 184.8 | −2% |
| micro-batch | `-ub 128`~`512` | 188.8~189.3 | 飽和 |
| Flash Attention | `-fa 0` (pp2048) | 130.5 | 基準 |
| Flash Attention | `-fa 1` (pp2048) | 160.4 | **+23%** |
| Prompt cache | llama-server 冷送 1895 tokens | 12,328 ms | 基準 |
| Prompt cache | 同 prompt 再送一次 | **54 ms** | **快 227 倍** |

## 建議（依效益排序）

### 1. 升級到新版 llama.cpp（+50%，免費的最大單項）
2024 年底之後的版本內建 **runtime weight repacking**（`GGML_CPU_REPACK`，預設開啟）：
載入時把 Q4_0 權重重排成 CPU 友善的區塊格式，並用 AVX2 / AVX512-VNNI 的
int8 點積指令做 GEMM。實測 prefill 從 127 → 191 t/s。
如果你的 llama.cpp 是一年以上前編譯的，光是 `git pull` 重編就有感。

### 2. 確認編譯有吃到你 CPU 的指令集（+48% vs 通用建置）
自己編譯時預設 `GGML_NATIVE=ON` 就會用到 AVX2/AVX-512；但如果用的是
「通用」二進位檔（或很舊的發行版套件），可能只有 SSE2，prefill 直接掉三分之一。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release   # GGML_NATIVE 預設 ON
cmake --build build -j $(nproc)
```

執行時看 log 開頭的 system info，確認 `AVX2 = 1`（有的話 `AVX512_VNNI = 1` 更好）。

### 3. 重複使用的長 prompt → 用 llama-server 的 prompt cache（227 倍）
如果你的使用情境是「同一個長 system prompt / 文件 + 不同問題」，
**這是最大的一項**。llama-server 預設 `cache_prompt: true`，同一 slot 內
相同前綴的 KV cache 會直接重用，第二次起 prefill 幾乎歸零（12.3 秒 → 0.05 秒）。

要點：
- 讓 server 常駐，不要每次重啟（重啟 = cache 消失）。
- 固定不變的內容（system prompt、文件）放在 prompt **開頭**，變動的問題放最後
  —— cache 只對「相同前綴」有效。
- 舊版 `llama-cli --prompt-cache` 已移除，請改用 server 模式。

### 4. 開 Flash Attention（長 prompt +23%）
`llama-bench -fa 1` / server 加 `-fa on`（較新版本已預設 auto/on，值得確認）。
prompt 越長效益越大：2048 tokens 時 +23%，短 prompt 影響小。

### 5. 執行緒數：用滿「實體」核心
prefill 是計算密集，4 個實體核心幾乎線性加速（×3.91）。
- `-t` 設成**實體核心數**（不是超執行緒數）。llama.cpp 預設通常正確，
  但在有 E-core 的 Intel 混合架構或有背景程式搶 CPU 時值得手動調。
- 注意：decode（生成）階段是記憶體頻寬瓶頸，多執行緒幫助有限——prefill 才吃核心數。

### 6. 量化格式：CPU prefill 首選 Q4_0（或 IQ4_NL）
repack 快速路徑目前只支援 Q4_0 / IQ4_NL 這類格式，所以 CPU 上 Q4_0 的 prefill
比 Q4_K_M 快約 8%、比 F16 快 30%。若品質可接受，CPU-only 機器建議用 Q4_0。
（GPU 上則相反，K-quants 通常較好；品質敏感的話 Q4_K_M 的損失較小。）

### 7. 不要把 batch 調太小
`-ub`（micro-batch，預設 512）低於 128 會明顯變慢（16 時 −24%）。
有些教學會叫人調小省記憶體——除非真的 OOM，否則維持預設即可。

## 其他值得檢查的點

- **分清楚「模型載入」和「prefill」**：第一次跑慢，可能是從磁碟讀模型（尤其 HDD
  或記憶體不足導致 mmap 頁面反覆換出）。log 裡 `load time` 是載入、
  `prompt eval time` 才是 prefill。載入慢 → 換 SSD / `--mlock` / 加 RAM；
  prefill 慢 → 本報告的方法。
- **有任何 GPU 就用**（含內顯）：即使 VRAM 小到只能 `-ngl 8`，Vulkan/CUDA 後端
  對 prefill 的大矩陣乘法幫助也很大；prefill 正是 GPU 最擅長的部分。
- **模型大小**：本測試為 1.1B；prefill 時間大致與參數量成正比，7B 約慢 6 倍。
  若用途允許，換小模型（如 3B/4B 級）是最直接的降時法。

## 重現方法

```bash
# 執行緒
./llama-bench -m model.gguf -p 256 -n 0 -t 1,2,3,4

# 量化格式比較
./llama-bench -m q4_0.gguf -m q4_k_m.gguf -p 512 -n 0

# flash attention
./llama-bench -m model.gguf -p 2048 -n 0 -fa 0,1

# server prompt cache：同一 prompt 送兩次，比較回傳 timings.prompt_ms
./llama-server -m model.gguf -t 4 --port 8089
curl http://127.0.0.1:8089/completion -d '{"prompt":"...","n_predict":4}'
```

> 註：本測試環境為雲端容器（4 vCPU Xeon），與實際目標機器不同；
> 各項「相對」效益在一般 x86 CPU 上趨勢一致，但絕對數字會依 CPU、
> 模型大小而異。建議在目標機器上用上面的 `llama-bench` 指令重跑確認。
