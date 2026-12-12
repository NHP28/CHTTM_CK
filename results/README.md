# Kết quả hiện hành

Đã bổ sung `google2011_extended` (300.000 task) và `alibaba2018` (200.000 task), kiểm tra tính toàn vẹn ở `data_validation/` và hoàn tất benchmark DeepSeek (`deepseek-flash`, 16 vòng × 6 lượt, 12/6/8 cửa sổ) cho cả hai profile mới. `alibaba2018_load_check.json` ghi lại bước kiểm tra tải chỉ trên bốn cửa sổ train đầu trước khi cố định cấu hình benchmark. Các kết quả DeepSeek 50.000 task cũ được giữ nguyên riêng biệt bên dưới.

Benchmark mới sẽ lưu tên `benchmark_<provider>_<dataset>.json` và tên model có hậu tố dataset. `datacenter/benchmark.json` tiếp tục trỏ đến benchmark hoàn tất gần nhất; các study và kết quả theo dataset giữ riêng.

## Đối chiếu ba study DeepSeek

Cả ba study khởi tạo bằng heuristic Hình 6, giữ cùng tập test trong hai chế độ và chọn ứng viên bằng validation. Tổng cộng có 18 lượt hoàn tất, 240 phản hồi API, 234 đề xuất hợp lệ và 460.012 token. Sáu đề xuất bị loại vì biểu thức vượt giới hạn AST, đều trong lượt `evolution` seed 7 của Google mở rộng. Có 738/738 bản ghi audit hợp lệ ở test chính và test bổ sung. Một lượt Alibaba ngoài 18 lượt hoàn tất dừng sau một phản hồi được lưu, nên thống kê trên mô tả ngân sách của các lượt hoàn tất.

| Tập dữ liệu | Heuristic bài báo: nhận / chờ | Có tiến hóa: Δ nhận / Δ chờ | Không tiến hóa: Δ nhận / Δ chờ | Có tiến hóa: seed thắng / hòa / thua theo tiếp nhận |
| --- | ---: | ---: | ---: | ---: |
| [Google 50k](datacenter/studies/fc6e98514566abca/benchmark.json) | 79,1148% / 35,7875 s | +0,0226 đpt / +0,1215 s | −0,0281 đpt / +0,1050 s | 1 / 2 / 0 |
| [Google 300k](datacenter/studies/eedd967f509a7627/benchmark.json) | 22,4717% / 79,8190 s | +0,0072 đpt / −0,5145 s | +0,2490 đpt / +2,3455 s | 1 / 1 / 1 |
| [Alibaba 200k](datacenter/studies/e3982091da6c96b6/benchmark.json) | 51,4576% / 9,8610 s | −0,3151 đpt / −0,0613 s | −0,2551 đpt / −0,0412 s | 0 / 0 / 3 |

Các ô Δ so với heuristic bài báo chạy trên cùng cửa sổ. Bảng dùng trung bình đều theo cửa sổ, sau đó theo seed. Cách tính gộp task `tổng accepted / tổng jobs` cho Google 300k là 14,4864% với công thức bài báo, 14,4890% với tiến hóa và 14,6731% với không tiến hóa. Khác biệt giữa hai cách tính cho thấy các cửa sổ có số task và độ khó khác nhau. Chờ trung bình chỉ tính trên task được nhận và nên đọc cùng tỷ lệ tiếp nhận.

Trên Google 300k, chế độ có tiến hóa nhỉnh hơn heuristic bài báo về hai chỉ số trung bình, nhưng tỷ lệ tiếp nhận vẫn thấp hơn Best Fit (22,6042%). Chế độ không tiến hóa đạt tiếp nhận cao nhất trong bảng và chờ lâu hơn heuristic bài báo. Ba seed cùng dùng một bộ cửa sổ, nên chỉ mô tả biến động tìm kiếm. Các cấu hình giữa ba study khác nhau, vì vậy so sánh thuật toán trong từng study sẽ phù hợp hơn so sánh tỷ lệ tuyệt đối giữa các bộ dữ liệu.

Hai chế độ có cùng số lượt gọi API trong mỗi study. Chi phí token khác nhau do chế độ tiến hóa truyền thêm phản hồi và các chương trình trước. Ví dụ trên Google 300k, `evolution` dùng 132.781 token và `no_evolution` dùng 60.544 token.

Mục 3.3.1 đánh giá công thức xếp hạng máy trong bộ mô phỏng nội bộ, sau đó đo mức thu hồi trung bình 0,7% tài nguyên hạ tầng sau triển khai Borg. Dự án áp dụng công thức đó làm đối chứng cho tỷ lệ tiếp nhận và chờ trong mô phỏng CPU/RAM. [Bài báo AlphaEvolve, mục 3.3.1 và Hình 6](https://arxiv.org/html/2506.13131v1#S3.SS3.SSS1).

Các kết quả mới nằm trong `datacenter/`. Mỗi file ghi rõ nguồn dữ liệu trong `configuration.dataset`, cấu hình, hash và nguồn đề xuất offline/API.

`datacenter/benchmark_offline.json` và `benchmark_api.json` lưu riêng từng nguồn. File `benchmark.json` là bộ hoàn chỉnh vừa chạy. Các file trong `datacenter/studies/<study_id>/` gồm plan đóng băng trước chạy, checkpoint từng lượt đã hoàn tất và bảng tổng hợp. Cặp so sánh phải cùng hash workload. Các seed thay đổi tìm kiếm, không lấy lại mẫu dataset Google.

Các kết quả cũ dùng `bestfit_start_v2`; bộ DeepSeek mới dùng `priority_search_v3`. Phải đọc `initial_policy` và `paper_role`: xuất phát từ Best Fit khác với cải tiến từ heuristic bài báo. Phân biệt kết quả offline, API thật và transport kiểm thử. Không diễn giải tỷ lệ tiếp nhận task là mức thu hồi tài nguyên 0,7% trong bài báo.

Kết quả tổng hợp trước khi dọn nằm trong `../archive/20261203_cleanup/`. Không trộn chúng với các kết quả `google2011` mới.

## DeepSeek trên Google 2011 mở rộng (`google2011_extended`) — đã hoàn tất

Study **`eedd967f509a7627`**, protocol **`priority_search_v3`**, model **`deepseek-flash`**, `--initial-policy paper`. Cấu hình: mục tiêu 1.200 task/lô, 12 máy, hạn chờ 300 giây, 16 đề xuất/lượt, seed 7/19/42 và hai chế độ; 12 cửa sổ train (13.431 task), 6 validation (5.430 task), 8 test (12.674 task). Tổng 96 đề xuất (90/96 hợp lệ), 96 lần gọi HTTP, 193.325 token, ~659 giây, 276/276 mục audit hợp lệ.

| Phương pháp | Tiếp nhận TB | Chờ TB | Chênh lệch so với bài báo |
| --- | ---: | ---: | ---: |
| First Fit / Best Fit | 22,6042% | 81,9765 giây | +0,1325 đpt |
| Cân bằng phần dư | 22,5930% | 81,5532 giây | +0,1213 đpt |
| Heuristic bài báo | 22,4717% | 79,8190 giây | 0 |
| DeepSeek có tiến hóa | 22,4789% | 79,3045 giây | +0,0072 đpt (chờ -0,5145s) |
| DeepSeek không tiến hóa | 22,7207% | 82,1645 giây | +0,2490 đpt (chờ +2,3455s) |

SD giữa 3 seed tìm kiếm: `evolution` = 0,0490 đpt, `no_evolution` = 0,3021 đpt. Tệp số liệu: `datacenter/benchmark_api_deepseek-flash_paper_google2011_extended.json`, `datacenter/deepseek_vs_paper_google2011_extended.json` và `datacenter/studies/eedd967f509a7627/`.

## DeepSeek trên Alibaba 2018 (`alibaba2018`) — đã hoàn tất

Study **`e3982091da6c96b6`**, protocol **`priority_search_v3`**, model **`deepseek-flash`**, `--initial-policy paper`. Cấu hình: mục tiêu 2.000 task/lô, 4 máy, hạn chờ 30 giây, `--arrival-speedup 1000`, 16 đề xuất/lượt, seed 7/19/42 và hai chế độ; 12 cửa sổ train (23.850 task), 6 validation (11.995 task), 8 test (15.860 task). Tổng 96/96 đề xuất hợp lệ, 96 lần gọi HTTP, 189.878 token, ~652 giây, 276/276 mục audit hợp lệ.

| Phương pháp | Tiếp nhận TB | Chờ TB | Chênh lệch so với bài báo |
| --- | ---: | ---: | ---: |
| First Fit / Best Fit | 48,4463% | 10,0541 giây | -3,0113 đpt |
| Cân bằng phần dư | 50,7257% | 9,8554 giây | -0,7319 đpt |
| Heuristic bài báo | 51,4576% | 9,8610 giây | 0 |
| DeepSeek có tiến hóa | 51,1425% | 9,7996 giây | -0,3151 đpt (chờ -0,0613s) |
| DeepSeek không tiến hóa | 51,2025% | 9,8198 giây | -0,2551 đpt (chờ -0,0412s) |

SD giữa 3 seed tìm kiếm là 0,1164 đpt với `evolution` và 0,0208 đpt với `no_evolution`. Hai chế độ hơn Best Fit/First Fit lần lượt 2,6962 và 2,7562 đpt, hơn cân bằng phần dư 0,4168 và 0,4768 đpt. Cả hai thấp hơn heuristic bài báo ở từng seed trên test chính. Chênh lệch mức tiếp nhận giữa các giai đoạn thời gian gợi ý sự thay đổi về tải. Cần thêm phân tích để xác định nguyên nhân khiến thứ hạng thay đổi. Alibaba dùng `start_time` làm mốc đến thay thế và nén khoảng cách đến 1.000 lần theo cấu hình đã cố định. Tệp số liệu nằm tại `datacenter/benchmark_api_deepseek-flash_paper_alibaba2018.json`, `datacenter/deepseek_vs_paper_alibaba2018.json` và `datacenter/studies/e3982091da6c96b6/`.

Trong đúng các cửa sổ Alibaba của study này, thời lượng task trung vị ở train, validation và test lần lượt là 58, 25 và 15 giây. Đây là một khác biệt quan sát được giữa các tập. Con số 36,8774% tiếp nhận ở train và 51,4576% ở test của heuristic bài báo phản ánh cả cấu hình cụm lẫn workload từng giai đoạn.

### Thực nghiệm bổ sung trên các cửa sổ Alibaba còn lại

`tools/refine_alibaba.py` chấm 126 biểu thức khác AST, gồm các đề xuất DeepSeek đã lưu, một lưới biến thể trọng số và các baseline dạng biểu thức. Cấu hình vẫn là 4 máy, mục tiêu 2.000 task/cửa sổ, hạn chờ 30 giây và tăng tốc 1.000 lần. Script chấm 12 cửa sổ train trải theo thời gian, chọn 16 biểu thức và thêm công thức bài báo để chấm trên 11 cửa sổ validation. Chọn biểu thức có utility cao nhất trong số ứng viên tăng cả tỷ lệ tiếp nhận và utility so với công thức bài báo trên validation. Đề xuất được chọn là **ứng viên 4 của DeepSeek seed 7, chế độ tiến hóa**, từ lượt `20261212T093248_a7f22fd2e3`. Lượt bổ sung dùng lại phản hồi DeepSeek đã lưu và không phát sinh gọi API.

Sau khi lưu quyết định chọn, script đánh giá 11 cửa sổ test từ chỉ số 10 đến 20, chứa 20.143 task thuộc các job tách khỏi những cửa sổ test và demo Alibaba đã lưu trước đó. Tỷ lệ tiếp nhận và chờ trong bảng là trung bình đều theo cửa sổ. Cột số task nhận là tổng trực tiếp.

| Heuristic | Tiếp nhận TB | Chờ TB | Số task nhận |
| --- | ---: | ---: | ---: |
| First Fit | 48,1532% | 5,9919 s | 8.822 |
| Best Fit | 48,1532% | 5,9903 s | 8.822 |
| Cân bằng phần dư | 49,8339% | 5,5041 s | 9.191 |
| Heuristic bài báo | 50,2074% | 5,4990 s | 9.273 |
| Đề xuất DeepSeek được chọn lại | **50,6911%** | **5,4175 s** | **9.379** |

Chênh lệch so với heuristic bài báo là **+0,4836 điểm phần trăm**, **−0,0814 giây** và **+106 task**. Ứng viên thắng 3 cửa sổ, hòa 6 và thua 2 theo số task nhận. Cửa sổ chỉ số 13 đóng góp 99 trong 106 task tăng ròng. Cả 55 lịch phân bổ đều qua kiểm tra độc lập. Xem kết quả như một lượt chọn lại ứng viên cho Alibaba với tập test khác. Benchmark ba seed trên tám cửa sổ test ban đầu vẫn cho thứ hạng đã nêu phía trên.

Chạy `python -B -X utf8 tools/refine_alibaba.py` để đọc kết quả lưu theo kế hoạch hiện hành. Kế hoạch ghi hash dữ liệu, cửa sổ và mã nguồn. [Kế hoạch](datacenter/alibaba_refinement/plan.json), [quyết định chọn](datacenter/alibaba_refinement/selection.json), [kết quả theo cửa sổ](datacenter/alibaba_refinement/result.json).

## DeepSeek ngày 12/12/2026: đã hoàn tất (Google 50.000 task cũ)

Study **`fc6e98514566abca`**, protocol **`priority_search_v3`**, model **`deepseek-flash`**. Cấu hình: mục tiêu 1.200 task/lô, 12 máy, hạn chờ 300 giây, 8 đề xuất/lượt, seed 7/19/42 và hai chế độ. Mỗi lượt dùng 4.349 task train, 2.354 validation, 5.149 test chính. Cả hai chế độ được cấp heuristic bài báo làm chương trình ban đầu. Đây là cải tiến từ công thức có sẵn, khác benchmark cũ bắt đầu từ Best Fit.

Kế hoạch đóng băng trước chạy tại `datacenter/studies/fc6e98514566abca/plan.json`. Bản sao mã nguồn ở thư mục `source/` cùng study; `status.json` ghi `complete`. Không đổi mã hoặc chọn chương trình theo điểm test trong bộ này.

| Phương pháp | Tiếp nhận trung bình | Chờ TB | Chênh lệch tiếp nhận so với bài báo |
| --- | ---: | ---: | ---: |
| Best Fit | 77,1699% | 38,5353 giây | -1,9449 điểm phần trăm |
| Heuristic bài báo trong mô phỏng | 79,1148% | 35,7875 giây | 0 |
| DeepSeek có tiến hóa | 79,1375% | 35,9089 giây | +0,0226 điểm phần trăm |
| DeepSeek không tiến hóa | 79,0868% | 35,8925 giây | -0,0281 điểm phần trăm |

Các giá trị lấy trung bình đều giữa các cửa sổ test rồi giữa ba seed tìm kiếm. SD tỷ lệ tiếp nhận của tiến hóa là 0,0392 điểm phần trăm, không tiến hóa là 0,0427. Không coi các cửa sổ hoặc seed tìm kiếm là mẫu dữ liệu độc lập để suy diễn kiểm định.

| Seed | Chế độ | ID được chọn | Chênh lệch tiếp nhận | Chênh lệch chờ TB |
| --- | --- | ---: | ---: | ---: |
| 7 | evolution | 0, giữ công thức gốc | 0 | 0 giây |
| 19 | evolution | 5 | 0 | -0,1262 giây |
| 42 | evolution | 1 | +0,0679 điểm phần trăm | +0,4907 giây |
| 7 | no_evolution | 5 | +0,0170 điểm phần trăm | -0,0570 giây |
| 19 | no_evolution | 3 | -0,0333 điểm phần trăm | -0,1644 giây |
| 42 | no_evolution | 7 | -0,0679 điểm phần trăm | +0,5365 giây |

Chênh lệch tính so với heuristic bài báo trên cùng hash workload. Mọi lượt có 8/8 đề xuất hợp lệ: tổng 48 đề xuất, 48 phản hồi, 48 lần gọi HTTP, 76.809 token và khoảng 440 giây thực thi. 186 mục audit ở test chính/bổ sung đều hợp lệ. Quyết định chọn từng chương trình được lưu trước khi tính test.

Kết luận giới hạn: có tiến hóa nhỉnh hơn công thức bài báo về tỷ lệ tiếp nhận trong bộ mô phỏng này, nhưng chờ trung bình tăng 0,1215 giây và mức tăng tiếp nhận nhỏ. Đây là kết quả thăm dò trên tập công khai đã được xem trong phát triển, không phải bằng chứng vượt AlphaEvolve trên hạ tầng Google hoặc tái lập mức thu hồi tài nguyên 0,7%.

Tệp số liệu:

- `datacenter/benchmark_api_deepseek-flash_paper.json`: benchmark đầy đủ, gồm cấu hình và từng lượt.
- `datacenter/deepseek_vs_paper.json`: chênh lệch, biểu thức được chọn và trạng thái audit.
- `datacenter/benchmark_api.json`: bản tổng hợp Google 50k. `datacenter/benchmark.json` trỏ đến study hoàn tất gần nhất.
- `datacenter/studies/fc6e98514566abca/`: kế hoạch, checkpoint, trạng thái, mã nguồn và benchmark.

Demo dùng lượt tiến hóa seed 42 đã quy định trước: `20261212T074510_2cdc06d45c`. Trên cửa sổ bổ sung chọn bằng seed 90042, công thức mới nhận 535/1.186 task, heuristic bài báo nhận 534/1.186; cả hai qua audit. Cửa sổ này là minh họa bổ sung, không dùng để chọn seed demo hoặc thay số trung bình.

## Lượt Gemini ngày 11/12/2026: chưa hoàn tất benchmark

Model `gemini-2.5-flash-lite`, Google 2011, mục tiêu 1.200 task/lô, 12 máy, hạn chờ 300 giây, 8 đề xuất/lượt. Study `18b16852eaec16a6` của phiên bản mã trước khi bổ sung retry có hai lượt hoàn tất trong `datacenter/studies/18b16852eaec16a6/checkpoint.json`:

| Seed | Chế độ | Biểu thức hợp lệ mới / đề xuất | Tỷ lệ tiếp nhận test |
| --- | --- | --- | --- |
| 7 | evolution | 6/8 | 79,0497% |
| 7 | no_evolution | 4/8 | 79,2506% |

Best Fit trên cùng các lô đạt 77,1699%; heuristic bài báo đạt 79,1148%. Đây mới là một cặp seed, không phải trung bình ba seed và không đủ kết luận tiến hóa tốt hơn. Mỗi lượt lưu prompt, response API thật và summary riêng trong `artifacts/datacenter/<run_id>/`. Ứng viên sai biến vẫn được tính vào ngân sách.

Benchmark Gemini dừng vì HTTP 429. Sau khi sửa transport để thử lại tối đa ba lần cho 429/503, mã tạo study mới `ae4ac2b226350256`; lượt đầu cũng dừng vì 429 sau ba lần gọi. Không chuyển checkpoint cũ sang study mới. Riêng study Gemini chưa có benchmark hoàn chỉnh; các file tổng hợp hiện hành đã được cập nhật bằng bộ DeepSeek hoàn tất bên trên.

Khi hạn mức API cho phép, chạy lại lệnh benchmark API trong README dự án. Mã và cấu hình phải giữ nguyên để dùng lại checkpoint. Các lượt dở được giữ làm bằng chứng nhưng có thể cần gọi lại từ đầu lượt; số request của chúng không được tính vào summary của study hoàn tất sau này.
