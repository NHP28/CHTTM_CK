# CHTTM_CK — Tái lập thí nghiệm lập lịch của AlphaEvolve

Dự án khảo sát phương pháp tiến hóa chương trình trong bài báo [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131), tập trung vào thí nghiệm lập lịch trung tâm dữ liệu ở mục 3.3.1.

Bài toán là phân bổ các task lên cụm máy có giới hạn CPU và RAM. Mỗi task có thời điểm đến, yêu cầu tài nguyên và thời lượng chạy. Hệ thống tìm kiếm hàm chấm điểm máy chủ nhằm tăng tỷ lệ task được tiếp nhận trong hạn chờ cho phép.

## Phương pháp

Mặc định chương trình bắt đầu từ Best Fit. Có thể chọn `--initial-policy paper` để cải tiến từ heuristic công bố. Quy trình tìm kiếm gồm:

```text
Best Fit → Sinh ứng viên → Kiểm tra biểu thức → Đánh giá trên train
                     ↑                              ↓
                     └──── Chọn chương trình cha ───┘

Kết thúc tìm kiếm → Chọn bằng validation → Đánh giá trên test
```

Có hai nguồn sinh ứng viên:

- `offline`: đột biến hệ số trong một tập biểu thức số học.
- `api`: sử dụng DeepSeek hoặc Gemini để đề xuất biểu thức dựa trên chương trình và điểm đánh giá.

Hai chế độ tìm kiếm được dùng để đối chứng:

- `evolution`: cập nhật chương trình cha và sử dụng phản hồi từ các vòng trước.
- `no_evolution`: mỗi đề xuất đều xuất phát từ cùng chương trình ban đầu, không sử dụng lịch sử chương trình.

Các baseline gồm First Fit, Best Fit, heuristic công bố trong bài báo và heuristic cân bằng phần dư. Khi xuất phát từ Best Fit, heuristic bài báo chỉ làm đối chứng. Khi chọn `paper`, công thức công bố được cấp làm chương trình ban đầu và kết quả ghi rõ đây là cải tiến từ lời giải có sẵn.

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

Hiện có ba profile dữ liệu thật, chọn được trong giao diện hoặc `--dataset`:

| Profile | Tổng task | Train / validation / test | Cửa sổ mặc định mỗi lượt |
| --- | ---: | --- | --- |
| `google2011` | 50.000 | 30.000 / 10.000 / 10.000 | 4 / 2 / 5 |
| `google2011_extended` | 300.000 | 180.000 / 60.000 / 60.000 | 12 / 6 / 8 |
| `alibaba2018` | 200.000 | 120.000 / 40.000 / 40.000 | 12 / 6 / 8 |

Google mở rộng dùng 30 shard, giữ nguyên profile cũ. Alibaba dùng bảng task và metadata máy, chỉ giữ job độc lập với một instance/task. Alibaba thiếu thời điểm submit nên dùng `start_time` làm mốc đến thay thế; thời gian chờ mô phỏng không phải chờ lịch sử. Hai profile Google có phần trùng dữ liệu; kết quả benchmark cũ chỉ thuộc profile 50.000 task.

Tải và tạo lại hai bộ mới:

```powershell
python -B -X utf8 tools/fetch_google_trace.py --dataset google2011_extended --parts 30 --max-mb 192
python -B -X utf8 tools/prepare_google_trace.py --dataset google2011_extended --max-tasks 300000
python -B -X utf8 tools/fetch_alibaba_trace.py --max-mb 160
python -B -X utf8 tools/prepare_alibaba_trace.py --max-tasks 200000
```

Hai bộ mới đã kiểm tra tính toàn vẹn, chạy kiểm tra lịch trên train và hoàn tất benchmark DeepSeek (`deepseek-flash`, 16 vòng × 6 lượt, 12/6/8 cửa sổ); chi tiết xem mục **Kết quả hiện có** và [results/README.md](results/README.md). Thông số, nguồn và giới hạn xem [datasets/README.md](datasets/README.md). Phần dưới mô tả profile Google cũ.

Nguồn dữ liệu là [Google Cluster Data 2011, phiên bản 2.1](https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md). Tập con gồm 50.000 task, chia theo thời gian thành 30.000 train, 10.000 validation và 10.000 test; không lặp job giữa các tập.

CPU/RAM giữ nguyên đơn vị nguồn. Thời lượng chạy được tính bằng `FINISH - SCHEDULE`. Mỗi máy mô phỏng có dung lượng CPU/RAM `[0.5, 0.4995]`; số máy và hạn chờ là tham số thực nghiệm.

Dataset đã xử lý nằm trong `datasets/processed/google2011/`. Có thể tải và tạo lại bằng:

```powershell
python -B -X utf8 tools/fetch_google_trace.py --parts 6 --max-mb 64
python -B -X utf8 tools/prepare_google_trace.py --max-tasks 50000
```

Quy tắc lọc, chia tập và checksum nằm trong [datasets/README.md](datasets/README.md). Khởi động lại server sau khi tạo lại dataset.

## Cấu hình API

Dự án có sẵn `.env` chứa cấu hình mặc định. Tạo `.env.local` từ `.env.example` và điền API key của tài khoản. Cấu hình DeepSeek:

```dotenv
ALPHA_LLM_BASE_URL=https://api.deepseek.com
ALPHA_LLM_MODEL=deepseek-flash
ALPHA_LLM_API_KEY=<deepseek-api-key>
```

Endpoint DeepSeek dùng JSON output, tắt thinking và giới hạn 1.600 token đầu ra mỗi đề xuất. Model được kiểm tra qua API chính thức trước khi chạy. Có thể thay bằng cấu hình Gemini:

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

Với hai bộ mới, mặc định dùng 12 cửa sổ train, 6 validation và 8 test. Có thể tăng số cửa sổ (tối đa 64/tập) và số vòng tìm kiếm (tối đa 48):

```powershell
python -B -X utf8 run_datacenter.py train --dataset google2011_extended --provider api --initial-policy paper --jobs 1200 --machines 12 --max-wait 300 --rounds 32 --train-windows 24 --validation-windows 8 --test-windows 12
python -B -X utf8 run_datacenter.py train --dataset alibaba2018 --provider api --initial-policy paper --jobs 2000 --machines 4 --max-wait 30 --arrival-speedup 1000 --rounds 32
```

Cấu hình Alibaba thứ hai tạo tải cao hơn: khoảng đến được chia 1.000, CPU/RAM và thời lượng giữ nguyên. Đây là replay với tải điều chỉnh; lựa chọn tải cần dựa trên train rồi cố định trước benchmark. Với 12 máy và khoảng đến nguyên bản, các cửa sổ train đầu khá nhẹ, có thể không phân biệt được heuristic. Tăng dữ liệu hoặc số vòng không đảm bảo vượt công thức bài báo.

Thay `train` bằng `benchmark` để chạy ba seed và hai chế độ với cùng cấu hình. 32 vòng tương ứng 192 đề xuất API cho một benchmark, tối đa 576 lần gọi HTTP khi có retry. Kết quả của hai bộ mới có tên chứa dataset để giữ riêng kết quả profile cũ.

Benchmark API có 48 đề xuất, tối đa 144 lần gọi HTTP nếu tất cả đều cần thử lại. Các lượt đã hoàn tất được lưu checkpoint; chạy lại cùng mã và cấu hình sẽ sử dụng lại chúng. Lượt đang dở có thể phải chạy lại từ đầu. Khi mã thay đổi, hệ thống tạo study mới. Mỗi study giữ kế hoạch, trạng thái và bản sao mã nguồn trong `results/datacenter/studies/<study_id>/`.

Để cải tiến từ công thức công bố, dùng cùng cấu hình ở cả hai chế độ:

```powershell
python -B -X utf8 run_datacenter.py benchmark --dataset google2011 --provider api --initial-policy paper --jobs 1200 --machines 12 --max-wait 300 --rounds 8
```

Protocol `priority_search_v3` kiểm soát biến đầu vào trong prompt, cung cấp điểm train và lỗi trước đó cho chế độ tiến hóa, đồng thời tránh đánh giá lại các biểu thức có AST trùng nhau. Các đề xuất trùng hoặc lỗi vẫn tính vào ngân sách, không được gọi bù. Validation chọn ứng viên; test chỉ dùng sau khi đã lưu quyết định chọn. Bảng tổng hợp có số lần gọi HTTP, token và số ứng viên hợp lệ.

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

Thực nghiệm Gemini trước đây (`gemini-2.5-flash-lite`) có hai lượt seed 7 hoàn tất trong study `18b16852eaec16a6`: `evolution` đạt 79,0497%, `no_evolution` đạt 79,2506%. Riêng bộ Gemini chưa hoàn tất do HTTP 429; study `ae4ac2b226350256` sử dụng mã bổ sung retry cũng dừng do 429. Các kết quả này được giữ riêng theo phiên bản mã.

Ngày 12/12/2026, bộ DeepSeek `fc6e98514566abca` đã hoàn tất 3 seed × 2 chế độ × 8 đề xuất. Cả hai chế độ xuất phát từ heuristic công bố (`--initial-policy paper`), không phải tìm lại công thức từ Best Fit. Toàn bộ 48 đề xuất hợp lệ, 48 lần gọi HTTP, tổng 76.809 token. Trung bình trên cùng các lô test:

| Phương pháp | Tỷ lệ tiếp nhận | Chờ trung bình |
| --- | ---: | ---: |
| Heuristic bài báo trong mô phỏng | 79,1148% | 35,7875 giây |
| DeepSeek có tiến hóa | 79,1375% | 35,9089 giây |
| DeepSeek không tiến hóa | 79,0868% | 35,8925 giây |

Tiến hóa cao hơn heuristic bài báo **0,0226 điểm phần trăm** về tiếp nhận, đồng thời chờ lâu hơn **0,1215 giây**. Hai seed giữ nguyên tỷ lệ tiếp nhận; seed 42 tăng 0,0679 điểm phần trăm. SD giữa ba seed tìm kiếm là 0,0392 điểm phần trăm. Đây là cải thiện nhỏ trong mô phỏng, chưa chứng minh ý nghĩa thống kê, chưa đại diện cho workload mới và không tương đương chỉ số thu hồi 0,7% tài nguyên của Google.

Chương trình demo là lượt tiến hóa seed 42 đã quy định trước. Trên cửa sổ test bổ sung chọn bằng seed 90042, chương trình tiếp nhận 535/1.186 task so với 534/1.186 của heuristic bài báo; đây là một cửa sổ minh họa, không thay thế trung bình benchmark.

Chi tiết nằm trong [results/README.md](results/README.md), [benchmark DeepSeek Google 50k](results/datacenter/benchmark_api_deepseek-flash_paper.json) và [đối chiếu với heuristic bài báo](results/datacenter/deepseek_vs_paper.json). Kết quả từng lượt, prompt và phản hồi API được lưu trong `artifacts/datacenter/`. Các slide PDF/PPTX tạo trước lần chạy này vẫn dùng số liệu cũ.

### Benchmark DeepSeek trên hai bộ dữ liệu mở rộng (12/12/2026)

Cả hai bộ dùng `deepseek-flash`, `--initial-policy paper`, 3 seed (`7`, `19`, `42`) × 2 chế độ × 16 đề xuất (96 đề xuất/bộ), 12 cửa sổ train / 6 validation / 8 test và đều qua toàn bộ kiểm tra độc lập (276/276 mục audit hợp lệ mỗi bộ):

| Bộ dữ liệu & Study | Heuristic bài báo | DeepSeek có tiến hóa | DeepSeek không tiến hóa | Ghi chú |
| --- | --- | --- | --- | --- |
| `google2011_extended` (`eedd967f509a7627`, 13.431 / 5.430 / 12.674 task, 12 máy, chờ 300s) | 22,4717% · chờ 79,8190s | 22,4789% (+0,0072 đpt) · chờ **79,3045s** (-0,5145s) | **22,7207%** (+0,2490 đpt) · chờ 82,1645s | Tiến hóa thấp hơn Best Fit về tiếp nhận. Không tiến hóa nhận nhiều task nhất trong bảng và chờ lâu hơn heuristic bài báo. |
| `alibaba2018` (`e3982091da6c96b6`, 23.850 / 11.995 / 15.860 task, 4 máy, chờ 30s, tăng tốc 1000×) | **51,4576%** · chờ 9,8610s | 51,1425% (-0,3151 đpt) · chờ **9,7996s** (-0,0613s) | 51,2025% (-0,2551 đpt) · chờ 9,8198s | Cả hai chế độ nhận nhiều task hơn Best Fit và cân bằng phần dư. Heuristic bài báo có tỷ lệ tiếp nhận cao nhất. |

Tệp số liệu chi tiết: [Google mở rộng](results/datacenter/deepseek_vs_paper_google2011_extended.json) và [Alibaba 2018](results/datacenter/deepseek_vs_paper_alibaba2018.json).

Thực nghiệm bổ sung Alibaba sàng lọc lại các đề xuất DeepSeek đã lưu cùng biến thể trọng số qua train và validation. Trên 11 cửa sổ test còn lại với 20.143 task, biểu thức đã chốt đạt **50,6911%** tiếp nhận so với **50,2074%** của heuristic bài báo, nhận thêm **106 task** và giảm **0,0814 giây** chờ trung bình. Mức tăng tập trung ở một cửa sổ, đóng góp 99 task. [Phương pháp và kết quả bổ sung](results/README.md#thực-nghiệm-bổ-sung-trên-các-cửa-sổ-alibaba-còn-lại).

## Cấu trúc mã nguồn

| Đường dẫn | Chức năng |
| --- | --- |
| `datacenter/public_data.py` | Đọc dữ liệu, kiểm checksum và tạo các lô thực nghiệm |
| `datacenter/simulator.py` | Ngữ pháp biểu thức và mô phỏng workload tổng hợp |
| `datacenter/event_simulator.py` | Mô phỏng Google và Alibaba theo sự kiện và kiểm tra lịch |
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

Mô phỏng dùng các tập con Google 2011 và Alibaba 2018, máy đồng nhất, hạn chờ cố định và thời lượng task từ trace. Phiên bản Google 50k lấy 6 shard và Google 300k lấy 30 shard. Alibaba lọc job độc lập và lấy `start_time` làm mốc đến thay thế. Môi trường Borg còn có các ràng buộc, lỗi và tải nền ngoài phạm vi mô phỏng.

Mục 3.3.1 báo cáo mức thu hồi 0,7% tài nguyên sau triển khai Borg. Dự án đo tỷ lệ tiếp nhận và thời gian chờ khi chạy các heuristic trên cùng workload trong mô phỏng. Ba seed mô tả biến động tìm kiếm trên cùng các cửa sổ. Lịch sử xem test và cấu hình từng study được ghi ở [results/README.md](results/README.md).
