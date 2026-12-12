# CHTTM_CK — Tái lập thí nghiệm lập lịch của AlphaEvolve

Dự án khảo sát phương pháp tiến hóa chương trình trong bài báo [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131), tập trung vào thí nghiệm lập lịch trung tâm dữ liệu ở mục 3.3.1.

Bài toán là phân bổ các task lên cụm máy có giới hạn CPU và RAM. Mỗi task có thời điểm đến, yêu cầu tài nguyên và thời lượng chạy. Hệ thống tìm kiếm hàm chấm điểm máy chủ nhằm tăng tỷ lệ task được tiếp nhận trong hạn chờ cho phép.

Thực nghiệm thứ hai, xếp hình tròn theo phụ lục B.12 của bài báo, nằm trong `alphaevolve/` và có hướng dẫn riêng tại [alphaevolve/README.md](alphaevolve/README.md). Phần còn lại của file này nói về bài lập lịch.

## Phương pháp

Chương trình bắt đầu từ Best Fit và tìm các biểu thức ưu tiên mới theo quy trình:

```text
Best Fit → Sinh ứng viên → Kiểm tra biểu thức → Đánh giá trên train
                     ↑                              ↓
                     └──── Chọn chương trình cha ───┘

Kết thúc tìm kiếm → Chọn bằng validation → Đánh giá trên test
```

Có hai nguồn sinh ứng viên:

- `offline`: đột biến hệ số trong một tập biểu thức số học.
- `api`: sử dụng Gemini để đề xuất biểu thức dựa trên chương trình và điểm đánh giá.

Hai chế độ tìm kiếm được dùng để đối chứng:

- `evolution`: cập nhật chương trình cha và sử dụng phản hồi từ các vòng trước.
- `no_evolution`: mỗi đề xuất đều xuất phát từ Best Fit, không sử dụng lịch sử chương trình.

Các baseline gồm First Fit, Best Fit, heuristic công bố trong bài báo và heuristic cân bằng phần dư. Heuristic bài báo chỉ dùng để đánh giá đối chứng.

## Cài đặt và chạy

Yêu cầu Python 3.11 trở lên.

```powershell
python -m pip install -r requirements.txt
python -X utf8 server.py --port 8765
```

Mở `http://127.0.0.1:8765`. Trên Windows có thể chạy `start_demo.cmd`.

Trên giao diện, chọn nguồn dữ liệu, số máy, hạn chờ và phương pháp đối chứng. Bấm **Tìm chương trình mới**, chờ hoàn tất rồi bấm **Chạy so sánh**. Nút **Phát hoạt ảnh** hiển thị lại lịch phân bổ đã tính; kết quả và log có thể tải dưới dạng JSON/ZIP.

Để so sánh trực tiếp với công thức công bố mà không tìm kiếm, chọn **Heuristic bài báo** trong mục **Ứng viên**.

## Dữ liệu

Nguồn dữ liệu là [Google Cluster Data 2011, phiên bản 2.1](https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md). Tập con gồm 50.000 task, chia theo thời gian thành 30.000 train, 10.000 validation và 10.000 test; không lặp job giữa các tập.

CPU/RAM giữ nguyên đơn vị nguồn. Thời lượng chạy được tính bằng `FINISH - SCHEDULE`. Mỗi máy mô phỏng có dung lượng CPU/RAM `[0.5, 0.4995]`; số máy và hạn chờ là tham số thực nghiệm.

Dataset đã xử lý nằm trong `datasets/processed/google2011/`. Có thể tải và tạo lại bằng:

```powershell
python -B -X utf8 tools/fetch_google_trace.py --parts 6 --max-mb 64
python -B -X utf8 tools/prepare_google_trace.py --max-tasks 50000
```

Quy tắc lọc, chia tập và checksum nằm trong [datasets/README.md](datasets/README.md). Khởi động lại server sau khi tạo lại dataset.

## Cấu hình Gemini

Dự án có sẵn `.env` chứa cấu hình mặc định. Tạo `.env.local` từ `.env.example` và điền API key của tài khoản:

```dotenv
ALPHA_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
ALPHA_LLM_MODEL=gemini-2.5-flash-lite
ALPHA_LLM_API_KEY=<api-key>
```

File `.env.local` được loại khỏi Git. Thứ tự ưu tiên cấu hình là biến môi trường, `.env.local`, rồi `.env`. Kiểm tra cấu hình và kết nối bằng:

```powershell
python -B -X utf8 tools/check_llm_config.py
python -B -X utf8 tools/check_llm_config.py --probe
```

Lệnh `--probe` gửi một đề xuất thử đến API. Sau khi kết nối thành công, chọn **LLM qua API** trên giao diện hoặc dùng `--provider api` trong CLI.

Mỗi đề xuất được thử tối đa 3 lần khi gặp HTTP 429/503. Chương trình chờ theo `Retry-After`, hoặc 20 rồi 40 giây nếu không có header. Nếu vẫn lỗi hoặc thời gian chờ được yêu cầu vượt 60 giây, lượt chạy dừng và giữ log. Lỗi xác thực hoặc lỗi mạng không tự thử lại.

## Chạy thực nghiệm

Tìm kiếm offline và so sánh chương trình được chọn với Best Fit:

```powershell
python -B -X utf8 run_datacenter.py train --dataset google2011 --provider offline --jobs 600 --machines 12 --max-wait 300 --rounds 8 --seed 42
python -B -X utf8 run_datacenter.py compare --dataset google2011 --jobs 600 --machines 12 --max-wait 300 --seed 90042 --baseline best_fit
```

Chạy benchmark với 3 seed tìm kiếm (`7`, `19`, `42`) và cả hai chế độ:

```powershell
python -B -X utf8 run_datacenter.py benchmark --dataset google2011 --provider offline --jobs 1200 --machines 12 --max-wait 300 --rounds 8
python -B -X utf8 run_datacenter.py benchmark --dataset google2011 --provider api --jobs 1200 --machines 12 --max-wait 300 --rounds 8
```

`--jobs` là mục tiêu số task mỗi lô. Các task thuộc cùng job được giữ trong một lô nên số lượng thực tế có thể khác tham số này. Mỗi lượt dùng 4 lô train, 2 validation và 5 test, không dùng toàn bộ 50.000 task. Seed tìm kiếm điều khiển chọn cha/đột biến; seed so sánh chọn một lô test bổ sung. Mã không truyền seed cho Gemini nên đầu ra API có thể thay đổi giữa các lần chạy.

Benchmark API có 48 đề xuất, tối đa 144 lần gọi HTTP nếu tất cả đều cần thử lại. Các lượt đã hoàn tất được lưu checkpoint; chạy lại cùng mã và cấu hình sẽ sử dụng lại chúng. Lượt đang dở có thể phải chạy lại từ đầu. Khi mã thay đổi, hệ thống tạo study mới.

## Hàm ưu tiên và đánh giá

Với mỗi task, simulator lọc những máy đủ CPU/RAM rồi chọn máy có điểm cao nhất. Các biến trong biểu thức là:

```python
u = cpu / free_cpu
v = ram / free_ram
a = free_cpu - cpu
b = free_ram - ram
```

Best Fit dùng `-(a+b)`. Biểu thức ứng viên được phân tích bằng AST và diễn giải trong ngữ pháp giới hạn, không thực thi Python tùy ý. Ứng viên sai cú pháp hoặc dùng biến ngoài danh sách cho phép bị loại và vẫn tính vào ngân sách.

Điểm tìm kiếm:

```text
fitness = accepted_rate - 0.001 × mean_wait / (max_wait + 1)
```

Sau tìm kiếm, tối đa 5 ứng viên tốt nhất theo train cùng chương trình ban đầu được đánh giá trên validation. Chương trình thắng được cố định trước khi đánh giá test. Chỉ số báo cáo gồm tỷ lệ tiếp nhận, thời gian chờ, mức cấp phát CPU/RAM và kết quả kiểm tra độc lập lịch phân bổ.

## Kết quả hiện có

Benchmark offline `7ef7c8b194c4cf70` đã hoàn tất 6 lượt. Mỗi lượt dùng 4.349 task train, 2.354 validation và 5.149 test. Tỷ lệ tiếp nhận được tính trung bình đều giữa các lô test rồi giữa các seed:

| Phương pháp | Tỷ lệ tiếp nhận |
| --- | ---: |
| Best Fit | 77,1699% |
| Heuristic bài báo | 79,1148% |
| Tiến hóa offline | 78,3717% |
| Không tiến hóa offline | 78,1602% |

Thực nghiệm Gemini (`gemini-2.5-flash-lite`) có hai lượt seed 7 hoàn tất trong study `18b16852eaec16a6`: `evolution` đạt 79,0497%, `no_evolution` đạt 79,2506%. Bộ benchmark chưa hoàn tất do HTTP 429; chưa có kết quả trung bình ba seed cho API. Study `ae4ac2b226350256` sử dụng mã bổ sung retry được lưu riêng và cũng dừng do 429.

Chi tiết nằm trong [results/README.md](results/README.md). File `results/datacenter/benchmark.json` hiện chứa bộ offline hoàn chỉnh. Kết quả từng lượt, prompt và phản hồi API được lưu trong `artifacts/datacenter/`.

## Cấu trúc mã nguồn

| Đường dẫn | Chức năng |
| --- | --- |
| `datacenter/public_data.py` | Đọc dữ liệu, kiểm checksum và tạo các lô thực nghiệm |
| `datacenter/simulator.py` | Ngữ pháp biểu thức và mô phỏng workload tổng hợp |
| `datacenter/event_simulator.py` | Mô phỏng Google trace theo sự kiện và kiểm tra lịch |
| `datacenter/engine.py` | Sinh ứng viên, đánh giá, chọn chương trình và so sánh |
| `datacenter/providers.py` | Cấu hình và giao tiếp API |
| `datacenter/study.py` | Benchmark nhiều seed, checkpoint và tổng hợp |
| `server.py`, `web/` | Server cục bộ và giao diện demo |
| `run_datacenter.py` | Giao diện dòng lệnh |
| `tools/` | Tải, xử lý dữ liệu và kiểm tra kết nối |
| `tests/` | Kiểm thử simulator, dữ liệu, API và thực nghiệm |
| `datasets/`, `artifacts/`, `results/` | Dữ liệu, đầu ra tìm kiếm và kết quả |

Chạy kiểm thử:

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```

## Phạm vi và giới hạn

Mô phỏng sử dụng tập con của 6 shard Google trace, máy đồng nhất, hạn chờ cố định và giả định thời lượng task không đổi theo vị trí phân bổ. Chưa mô hình hóa đầy đủ các ràng buộc, lỗi và tải nền của hệ thống Borg.

Tỷ lệ task được tiếp nhận khác với chỉ số thu hồi 0,7% tài nguyên tính toán trong bài báo. Kết quả hiện tại mang tính thăm dò do các cửa sổ test đã được xem trong phát triển; ba seed mô tả biến động tìm kiếm trên cùng dữ liệu, chưa đủ để khẳng định ý nghĩa thống kê hoặc khả năng tổng quát trên toàn bộ workload.
