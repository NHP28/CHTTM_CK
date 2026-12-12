# Thực nghiệm 2 — Xếp hình tròn (AlphaEvolve, phụ lục B.12)

Thực nghiệm này độc lập với bài lập lịch trong `datacenter/`. Nhóm tự cài lại vòng lặp của AlphaEvolve ở quy mô nhỏ và so trực tiếp với con số trong bài báo.

## Bài toán

Đặt `n` hình tròn không chồng nhau vào hình vuông đơn vị sao cho tổng bán kính lớn nhất. Hình tròn thứ `i` có tâm `(x_i, y_i)` và bán kính `r_i`.

```text
cực đại hóa   S = r_1 + r_2 + ... + r_n
ràng buộc     r_i <= x_i <= 1 - r_i,  r_i <= y_i <= 1 - r_i     (nằm trong hình vuông)
              sqrt((x_i - x_j)^2 + (y_i - y_j)^2) >= r_i + r_j   (không chồng nhau, mọi i < j)
              r_i > 0
```

Bài báo (mục B.12) báo cáo với `n = 26`: kỷ lục trước đó `2,634`, AlphaEvolve đạt `2,635`. Với `n = 32`: `2,936` lên `2,937`.

## Cách hệ thống hoạt động

Thứ được tiến hóa là **chương trình Python** sinh ra cách xếp, không phải bản thân các tọa độ. Mỗi vòng dùng đúng một lần gọi LLM:

```text
Cơ sở dữ liệu chương trình ──chọn cha + vài chương trình khác──► Prompt
        ▲                                                           │
        │                                                           ▼
   lưu nếu tốt hơn trong ô ◄── Bộ đánh giá ◄── áp bản sửa ◄── LLM trả về SEARCH/REPLACE
```

| Thành phần trong bài báo | File | Cài đặt của nhóm |
| --- | --- | --- |
| Khối `EVOLVE-BLOCK`, bản sửa dạng diff (mục 2.1, 2.3) | `diffs.py`, `seeds/circle_packing.py` | Chỉ phần giữa hai dấu mốc được sửa; chấp nhận SEARCH/REPLACE hoặc viết lại cả khối |
| Prompt sampler (mục 2.2) | `prompts.py` | Đề bài, ngữ cảnh chuyên gia, chương trình cũ kèm điểm, chương trình hiện tại kèm lỗi |
| Tổ hợp LLM (mục 2.3) | `llm.py` | Một model nhanh; tùy chọn thêm model mạnh theo xác suất |
| Đánh giá nhiều tầng (mục 2.4) | `sandbox.py`, `evaluator.py`, `circle_packing.py` | Kiểm tra tĩnh → chạy thử 1 giây → chạy đủ thời gian → kiểm chứng độc lập mọi ràng buộc |
| Cơ sở dữ liệu tiến hóa (mục 2.5) | `database.py` | 3 đảo, mỗi đảo một lưới MAP-Elites 5×5 (độ dài mã × độ lệch chuẩn bán kính), di cư vòng mỗi 10 vòng |
| Vòng điều khiển | `controller.py` | Tuần tự, lưu mọi prompt/response/chương trình, tiếp tục được khi bị ngắt |

Điểm của một chương trình là tổng bán kính của cách xếp nó trả về, sau khi bộ kiểm chứng tính lại toàn bộ ràng buộc với sai số `1e-9`. Chương trình lỗi, quá thời gian hoặc trả về cách xếp sai nhận điểm 0.

## Ba cấu hình đối chứng

Lấy theo phần ablation (mục 4, Hình 8) của bài báo, giữ những mục làm được ở quy mô này:

| Cấu hình | Ý nghĩa |
| --- | --- |
| `full` | Tiến hóa + ngữ cảnh chuyên gia trong prompt |
| `no_evolution` | Mọi lần gọi đều sửa chương trình khởi đầu, không cho xem chương trình cũ |
| `no_context` | Có tiến hóa nhưng bỏ phần ngữ cảnh chuyên gia |

## Chạy thực nghiệm

Cấu hình LLM dùng chung với bài lập lịch: tạo `.env.local` từ `.env.example`, điền `ALPHA_LLM_MODEL` và `ALPHA_LLM_API_KEY`. Nếu tài khoản bị giới hạn số request mỗi phút, đặt thêm `ALPHA_LLM_MIN_INTERVAL=5`.

```powershell
python -B -X utf8 tools/check_llm_config.py --probe
```

```powershell
python -B -X utf8 run_alphaevolve.py baseline --budgets 10 60
```

```powershell
python -B -X utf8 run_alphaevolve.py study --name main --seeds 0 1 2 --iterations 60 --time-budget 10
```

```powershell
python -B -X utf8 run_alphaevolve.py report --name main
```

Lệnh `study` mặc định chạy 3 cấu hình × 3 seed × 60 mẫu = 540 lần gọi LLM. Nếu bị HTTP 429 hoặc mất mạng, chương trình dừng và giữ kết quả; chạy lại đúng lệnh đó để tiếp tục từ vòng đang dở. Lượt đã xong không bị gọi lại.

Gói miễn phí của Gemini giới hạn số request mỗi ngày theo từng project (với `gemini-3.5-flash-lite` là 500 request/ngày tại thời điểm chạy). Nếu mỗi thành viên có key riêng, ghi chúng vào `ALPHA_LLM_API_KEYS=key1,key2,...` trong `.env.local`: khi một key hết hạn mức ngày, lệnh tự chạy tiếp bằng key kế. `--key-index` chọn key bắt đầu, dùng khi chạy nhiều lượt song song.

Kết quả thô nằm ở `artifacts/alphaevolve/<tên study>/<cấu hình>_s<seed>/`. Bảng tổng hợp, `curves.png` và `best_packing.png` nằm ở `results/alphaevolve/<tên study>/`.

## Demo

```powershell
python -B -X utf8 demo_alphaevolve.py --port 8766
```

Mở `http://127.0.0.1:8766` (hoặc bấm đúp `start_demo_alphaevolve.cmd`). Trang demo đọc các lượt chạy đã lưu trong `artifacts/alphaevolve/`, nên phần phát lại không cần mạng hay API key:

- **Phát lại**: kéo thanh trượt hoặc bấm "Phát" để xem tổng bán kính tăng dần theo từng mẫu LLM, cùng cách xếp tốt nhất tại thời điểm đó.
- **Xem từng mẫu**: bấm vào một điểm để đọc ý tưởng LLM nêu ra, phần mã nó sửa so với chương trình cha, và lý do nếu mẫu bị loại.
- **Kiểm chứng cách xếp này**: kiểm lại cách xếp đang hiển thị bằng số hữu tỉ chính xác (`analysis.exact_check`), không cho sai số.
- **Chạy lại chương trình này**: chạy lại chương trình đã lưu trong 10 giây ngay trên máy. Kết quả có thể khác lúc tìm kiếm vì chương trình dùng số ngẫu nhiên.
- **Gọi LLM 1 lần**: thực hiện đúng một vòng tiến hóa thật (gọi LLM, chạy chương trình mới 5 giây, chấm điểm) và nối kết quả vào lượt `live`. Phần này cần API key còn hạn mức.

## Kết quả hiện có

Lượt chính tên `main35`: 3 cấu hình × 3 seed × 60 mẫu = 540 lần gọi `gemini-3.5-flash-lite`, mỗi chương trình chạy 10 giây,
`n = 26`. Số liệu đầy đủ nằm ở `results/alphaevolve/main35/` (`report.md`, `summary.json`, `rescale.json`, các hình).

| Cấu hình | Seed 0 | Seed 1 | Seed 2 | Trung bình ± độ lệch chuẩn | Mẫu hợp lệ | Trung vị một mẫu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Đầy đủ | 2,635977 | 2,625473 | 2,635983 | 2,6325 ± 0,0061 | 157/180 | 2,6221 |
| Không tiến hóa | 2,625310 | 2,629682 | 2,621642 | 2,6255 ± 0,0040 | 135/180 | 2,5948 |
| Không ngữ cảnh | 2,628549 | 2,630438 | 2,613805 | 2,6243 ± 0,0091 | 154/180 | 2,5883 |

Các mốc so sánh (`results/alphaevolve/baselines.json`):

| Chương trình | Thời gian cho phép | Tổng bán kính |
| --- | ---: | ---: |
| Khởi đầu: lưới 6×6, bán kính bằng nhau | 10 s | 2,166667 |
| SLSQP đa khởi tạo viết tay (không LLM) | 10 s | 2,604117 |
| SLSQP đa khởi tạo viết tay (không LLM) | 60 s | 2,626208 |
| AlphaEvolve trong bài báo | — | 2,635 |

Cách đọc các con số này:

- Hai trong ba seed của cấu hình đầy đủ đạt 2,63598, cao hơn con số 2,635 bài báo ghi. Giá trị này đã được OpenEvolve và
  ShinkaEvolve công bố sau bài báo, nên đây là tái lập mức tốt nhất đã biết, không phải kỷ lục mới.
- Chín cách xếp tốt nhất đều qua phép kiểm bằng số hữu tỉ chính xác (`analysis.exact_check`); bốn cách xếp cần trừ 1e-9 vào mỗi
  bán kính, điểm không đổi đến chữ số thứ sáu sau dấu phẩy.
- Trên điểm tốt nhất, khác biệt giữa ba cấu hình cùng chiều với bài báo nhưng chưa có ý nghĩa thống kê với 3 seed (kiểm hoán vị
  một phía: p = 0,10 và 0,15). Trên trung vị của từng lượt thì khác biệt nhất quán (p = 0,05, mức nhỏ nhất đạt được với 3 so 3).
- Chạy lại chương trình tốt nhất mà không gọi LLM: 7/9 cho đúng điểm cũ; 2 chương trình dùng số ngẫu nhiên không cố định cho điểm
  thấp hơn (ví dụ 2,635977 thành 2,629515). Điểm ghi nhận là điểm của một lần chạy; cách xếp thì đã được lưu và kiểm chứng.
- Chi phí: 3,51 triệu token, mỗi lượt 21 đến 51 phút. Gói miễn phí giới hạn 500 lần gọi mỗi ngày cho một project, nên 540 mẫu cần
  hơn một ngày hoặc nhiều khóa (`ALPHA_LLM_API_KEYS`).

## Khác biệt so với bài báo

| | Bài báo | Thực nghiệm này |
| --- | --- | --- |
| LLM | Gemini 2.0 Flash + Pro | Model cấu hình trong `.env.local` |
| Số mẫu LLM | "thousands of LLM samples" (Bảng 1) | 60 mỗi lượt (mặc định) |
| Thời gian mỗi chương trình | ví dụ 1000 giây (mục 3.2) | 10 giây (mặc định) |
| Chạy | Bất đồng bộ, song song | Tuần tự, một tiến trình |
| Tiến hóa meta-prompt | Có | Không cài |
| Kết quả trước đó | Chương trình được cho xem cách xếp tốt nhất đã có | Không truyền cách xếp, chỉ truyền mã và điểm |

Sandbox chỉ là lớp vệ sinh (lọc import, tiến trình riêng, giới hạn thời gian), không phải ranh giới bảo mật: mã do LLM viết vẫn chạy trên máy của người chạy thực nghiệm.
