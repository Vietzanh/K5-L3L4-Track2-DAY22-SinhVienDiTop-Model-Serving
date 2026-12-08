# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: SinhVienDiTop (1 người) · Máy: laptop Intel Core i7-12650H, 16 GB RAM, chỉ có GPU tích hợp Intel UHD (chạy hoàn toàn trên CPU), Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản build sẵn `win-cpu-x64` (llama-server)
Model: Qwen3-0.6B (tier `smoke`: BF16 tải về, tự `llama-quantize` ra Q8_0 và Q4_K_M; đề dùng Qwen3-8B, xem Giới hạn) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977, CPU) với **Qwen3-0.6B-Q8_0**, `-np 4`, prompt đặt khối system + tool cố định ở đầu. Ở SLO TTFT p95 ≤ 2 s, knee của `-np 4` là **0.8** req/s (p95 TTFT 1,45 s); `-np 2` chỉ có knee 0.1, `-np 1` vỡ ngay ở 0,1 req/s. Cái giá của 4 slot là ITL: tại knee 0,8, ITL p50 là 112 ms, vượt ngưỡng 100 ms, và chỉ 20 % request đạt cả hai vế SLO. Vì vậy chúng tôi khuyến nghị **vận hành ở ≤ 0,4 req/s**: p95 TTFT 1,08 s, ITL p50 85 ms, 85 % request đạt cả hai vế (goodput 0,33 req/s). Q8_0 qua gate; Q4_K_M nhanh hơn 45 % ở decode nhưng **trượt** cửa 3 (17/30 so với 22/30), nên không ship Q4_K_M.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.8 (TTFT p95); vận hành ở ≤ 0.4 để giữ ITL ≤ 100 ms | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức (attention chuẩn, GQA): bytes/token = 2 (K và V) × layers × kv_heads × head_dim × số byte mỗi phần tử (2 với f16). Đọc từ `config.json`:

| Config | layers × kv_heads × head_dim | B/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|
| Qwen3-0.6B, 1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-4B, 8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

Đối chiếu với llama-server (`-v`, dòng `llama_kv_cache: size = …` thứ hai) trên Qwen3-0.6B-Q8_0, `-c 4096`: f16 tính 448,00 MiB, server báo 448,00 MiB; KV q8_0 tính 238,00, server báo 238,00 MiB. **Lệch 0 %.** Lý do khớp nguyên: Qwen3 là attention chuẩn (GQA), không có sliding window hay layer tuyến tính, nên mọi layer đều giữ K và V cho mọi token. Với q8_0, mỗi khối 32 giá trị tốn 34 byte (32 byte + 2 byte scale), nên 448 × 34/64 = 238. Bản quant của trọng số (Q8_0) không ảnh hưởng KV: KV cache có kiểu riêng (`-ctk`/`-ctv`).

## 2 · Thứ tự prompt

**Dự đoán trước khi đo (ghi 08/12/2026, trước lần chạy `steps/2_prompt_order.py`):**
1. A nhanh hơn B, vì A giữ khối cố định ở đầu nên dùng lại được cache; nhanh hơn bao nhiêu lần thì chưa biết, chắc tuỳ độ dài khối cố định.
2. `--cache-reuse 256` giúp B nhanh lại gần bằng A.
3. Không đoán được mỗi lượt A lấy bao nhiêu token từ cache (`cache_n`).

**Kết quả** (Qwen3-0.6B-Q4_K_M, 20 lượt mỗi biến thể sau 1 lượt warm-up, `-np 1`, `-c 8192`, `n_predict 8`):

| Biến thể | TTFT trung vị | prompt_n trung vị (token phải tính) | cache_n trung vị (token lấy từ cache) |
|---|---|---|---|
| A · reuse 0 | **597 ms** | 42 | 2990 |
| B · reuse 0 | **9515 ms** | 3018 | 14 |
| B · reuse 256 | **10024 ms** | 3018 | 14 |

Dự đoán 1 **đúng**: A nhanh hơn B khoảng **16 lần**. `cache_n` cho thấy lý do: ở A, 2.990 token của khối cố định lấy từ cache, mỗi lượt chỉ tính lại 42 token (giờ + câu hỏi). Ở B, token giờ đứng đầu đổi mỗi lượt, nên chỉ 14 token trước nó khớp cache; 3.018 token phía sau phải tính lại từ đầu. Trên CPU, 3k token prefill mất khoảng 9,5 s. Mức chênh đúng là tuỳ độ dài khối cố định: phần không phải tính lại chính là khối đó.

Dự đoán 2 **sai**: `--cache-reuse 256` không cứu được B (10,0 s so với 9,5 s, `cache_n` vẫn 14). Trong llama.cpp b12977, vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt. Một token giờ đã đổi ở đầu chặn mọi khớp phía sau, dù khối 3k token phía sau giống hệt.

Thí nghiệm `--trim-demo` cho thấy reuse dùng được khi nào: prompt mới *bỏ bớt* một đoạn ở đầu (ví dụ cắt lịch sử) thay vì đổi token. Khi đó, với reuse 256, TTFT giảm từ 9.102 ms (reuse 0, `cache_n` 3) xuống **167 ms** (`cache_n` 3.002, chỉ tính lại 1 token).

Dự đoán 3: thực tế `cache_n` ≈ 2.990 ở A, tức gần như toàn bộ khối cố định.

**Bài học:** đặt phần cố định (system, luật, tool schema) ở đầu prompt, phần thay đổi (giờ, câu hỏi) ở cuối.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 17:44:59, trước khi đo): mean KLD ≤ 0,10; trùng token đầu ≥ 85 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản tốt nhất. Lý do: trợ lý trả lời tài xế về đơn, tuyến và lịch, sai một mã đơn là sai việc thật.

Đo: `llama-bench` pp512 / tg128 lặp 5 lần (mean ± stddev); KLD bằng `llama-perplexity --kl-divergence` so với base logits tự tính từ BF16 (8 chunk × 512 token, cùng `-c` cho mọi bản); 30 task LogiX tiếng Việt, greedy.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | PPL ratio | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 82.8 ± 2.8 | 589 ± 2 | 0.0592 | 85.39 | 1.046 | 17 | **trượt** (cửa 3) |
| Qwen3-0.6B-Q8_0 | 0.60 | 57.2 ± 1.7 | 273 ± 4 | 0.0013 | 97.60 | 1.001 | 22 | **qua** |
| Qwen3-0.6B-BF16 | 1.12 | 35.1 ± 0.3 | 386 ± 3 | 0 | 100.00 | 1.000 | 22 | qua (bản gốc) |

**Gate:** Q8_0 qua cả hai cửa. KLD gần bằng 0, cùng điểm tiếng Việt với BF16 (22/30). Q4_K_M qua cửa 1 (KLD 0,059 ≤ 0,10; top-1 85,39 % ≥ 85 %, sát ngưỡng) nhưng **trượt cửa 3**: 17/30 so với 22/30, tụt 16,7 điểm %, vượt xa ngưỡng 5. Ví dụ, Q4_K_M cộng 364 + 368 + 178 ra 1010 kg (đúng là 910) và trả lời sai luật COD. Cửa 1 không bắt được lỗi này: KLD trung bình nhỏ vẫn có thể che một số vị trí lệch lớn (KLD p99 = 0,50 ở Q4_K_M so với 0,013 ở Q8_0). Vì vậy không ship Q4_K_M.

**Quant tăng tốc pha nào:** decode tăng đều khi nén mạnh hơn: 35,1 → 57,2 → 82,8 t/s (Q8_0 nhanh gấp 1,6 lần BF16; Q4_K_M nhanh gấp 2,4 lần). Decode bị giới hạn bởi băng thông RAM: mỗi token phải đọc lại toàn bộ trọng số, model nhỏ hơn thì đọc nhanh hơn. Prefill **không** tăng theo cỡ model: Q8_0 (273) chậm hơn cả BF16 (386), còn Q4_K_M nhanh nhất (589). Prefill bị giới hạn bởi sức tính, nên tốc độ phụ thuộc vào mức tối ưu của kernel nhân ma trận cho từng định dạng trên CPU x86 này, không phụ thuộc số byte. Đây là giả thuyết, chúng tôi chưa kiểm chứng riêng. Kết quả này khác số của GV trên GPU Apple M4, nơi pp của ba bản gần như ngang nhau. Kết luận chung vẫn giữ: quant là cách để tăng tốc decode, không phải prefill.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán, ghi 08/12/2026 trước khi chạy `steps/4_sweep.py`:** SLO là TTFT p95 ≤ 2 s và ITL ≤ 100 ms (mặc định của đề). Dự đoán: `-np 4` cho knee cao nhất; thêm slot làm ITL của từng request chậm đi.

**Kết quả** (`results/sweep.json`, lượt đo thứ hai). Qwen3-0.6B-Q8_0, open-loop Poisson, 20 request mỗi mức, cùng một chuỗi đến (seed 22) cho mọi mức và mọi `-np`. Mỗi request có cùng prefix khoảng 3k token (đã warm-up trong mọi slot), `n_predict 32` với `ignore_eos`, `-c = 4096 × -np`. Thang rate cố định cho cả ba `-np`: 0,1 … 1,334 req/s (1 request một mình: TTFT 0,64 s, cả request 1,83 s). Ô in đậm = đạt TTFT p95 ≤ 2 s.

| rate (req/s) | `-np 1` p95 TTFT | `-np 2` p95 TTFT | `-np 4` p95 TTFT | ITL p50 `-np 1 / 2 / 4` (ms) | % request đạt cả TTFT và ITL `-np 1 / 2 / 4` |
|---|---|---|---|---|---|
| 0.100 | 2.10 s | **1.24 s** | **1.07 s** | 37 / 38 / 38 | 90 / 95 / 90 |
| 0.150 | 2.79 s | 2.33 s | **1.22 s** | 36 / 39 / 49 | 85 / 90 / 90 |
| 0.200 | 3.10 s | 2.62 s | **0.84 s** | 36 / 54 / 54 | 85 / 90 / 100 |
| 0.267 | 3.45 s | (1.88 s) | **0.85 s** | 38 / 52 / 54 | 75 / 95 / 100 |
| 0.400 | 4.51 s | 2.94 s | **1.08 s** | 39 / 55 / 85 | 45 / 85 / 85 |
| 0.533 | 6.04 s | 3.17 s | **0.95 s** | 39 / 61 / 84 | 10 / 80 / 75 |
| 0.667 | – | (2.30 s) | **1.04 s** | – / 57 / 96 | – / 90 / 55 |
| 0.800 | – | 3.76 s | **1.45 s** | – / 62 / 112 | – / 70 / 20 |
| 1.067 | – | 7.30 s ⚠ | 4.55 s | – / 62 / 113 | – / 20 / 15 |
| 1.334 | – | – | 8.24 s ⚠ | – / – / 114 | – / – / 15 |

(– = không chạy: script dừng thang rate khi p95 > 2,5 × SLO. ⚠ = hàng chờ đang dài ra. Số trong ngoặc là sau lần vỡ đầu tiên, không tính vào knee.)

**Knee** (rate cao nhất còn dưới SLO, dừng ở lần vỡ đầu tiên): `-np 1`: không có (0,1 req/s đã cho p95 2,10 s); `-np 2`: **0.1**; **`-np 4`: 0.8 req/s.** Đường `-np 2` răng cưa rõ: vỡ ở 0,15 nhưng lại dưới 2 s ở 0,267 và 0,667. Với 20 request, p95 là giá trị thứ 19, nên một request xui là đủ đổi kết quả. Goodput cao nhất: 0,195 / 0,561 / 0,380 req/s. `-np 2` có goodput cao nhất (0,561 ở 0,667 req/s) nhờ ITL thấp, nhưng TTFT p95 của nó không ổn định, nên chúng tôi không chọn nó.

**So với dự đoán:** cả hai **đúng**. `-np 4` thắng về knee: với 1 slot, request đến sát nhau phải xếp hàng sau trọn một request khác (khoảng 1,8 s), nên p95 TTFT vượt 2 s ngay ở 0,1 req/s, dù p50 chỉ 0,71 s. Với 4 slot, request mới được nhận ngay: prefix đã nằm trong cache của slot nên chỉ phải prefill khoảng 40 token, ghép chung bước tính với các request đang decode. Đây là kết quả khác máy của GV (Apple M4, `-np 2` thắng); trên máy chúng tôi, với mỗi request chỉ khoảng 40 token mới phải prefill, xếp hàng (chứ không phải sức tính) là thứ làm vỡ TTFT.

**Giá của việc thêm slot (ITL):** đúng như dự đoán, mỗi bước decode phải phục vụ nhiều request hơn nên chậm đi. ITL p50 khoảng 37 ms ở `-np 1` (không đổi theo tải), 52–62 ms ở `-np 2`, và ở `-np 4` tăng theo tải: 38 → 85 → 112 ms. Từ 0,8 req/s, `-np 4` vượt ngưỡng ITL 100 ms, nên dù TTFT còn đạt, chỉ 20 % request đạt cả hai vế SLO. Tổng số request xong mỗi giây chững ở khoảng 0,7–0,8 req/s cho cả `-np 2` và `-np 4`: CPU đã dùng hết sức tính, thêm slot chỉ chia lại thời gian chờ chứ không tạo thêm năng lực.

**Độ lặp lại:** lượt đo đầu (thang rate tự chọn 0,267 … 1,6, lưu ở `results/logs/sweep-run1-autorates.json`) cho knee `-np 4` = 0,4, vì mức 0,533 ra 2,14 s, và `-np 2` không có knee (0,267 ra 3,08 s, lượt hai 1,88 s). Thứ tự `-np 4` > `-np 2` > `-np 1` giữ nguyên qua hai lượt, nhưng con số knee cụ thể dao động lớn. Đó là lý do chúng tôi khuyến nghị vận hành ở 0,4 req/s, thấp hơn knee 0,8.

## Giới hạn

- **Model 0,6B, không phải 8B của đề.** Máy chỉ có CPU, không có GPU rời: với 8B, một prompt 3k token không có cache mất hàng chục giây nên không kịp đo đủ. Với 8B, mỗi request lâu hơn nhiều lần, knee sẽ thấp hơn nhiều, và thứ tự các `-np` có thể khác.
- **Chạy CPU trên Windows, bản build sẵn `win-cpu-x64`.** Số tốc độ phụ thuộc kernel CPU của từng định dạng (ví dụ prefill Q8_0 chậm hơn BF16) và không so trực tiếp được với số GPU của GV. Laptop có thể hạ xung khi nóng hoặc chạy pin; máy có chạy các app khác trong lúc đo, chưa tắt hết.
- **Code đã sửa cho Windows:** `servekit/server.py` dừng llama-server bằng `terminate()` thay vì `SIGINT` (Windows không gửi được SIGINT cho tiến trình con). Chỉ ảnh hưởng lúc tắt server, không ảnh hưởng số đo. Cần bật `PYTHONUTF8=1` để Python in được tiếng Việt.
- **Sweep:** 20 request mỗi mức là ít (p95 = giá trị thứ 19); hai lượt đo cho knee `-np 4` là 0,4 và 0,8 req/s. Chỉ hai lượt, chưa lặp đủ để có độ lệch chuẩn cho knee. Tiêu chí knee chỉ dùng TTFT p95 (theo `servekit/load.py`); ITL được xét riêng qua % request đạt SLO.
- **Gate:** base logits tự tính từ BF16 trên tập văn bản nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh). 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn: chênh ±1 câu (3,3 điểm) là nhiễu. Cửa 2 (context dài) chưa đo.
- **Thứ tự prompt:** chỉ đo với `-np 1` và 20 lượt; kết luận về `--cache-reuse` gắn với llama.cpp b12977.
