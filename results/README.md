# Kết quả hiện hành

Các kết quả mới nằm trong `datacenter/`. Mỗi file ghi rõ nguồn dữ liệu trong `configuration.dataset`, cấu hình, hash và nguồn đề xuất offline/API.

`datacenter/benchmark_offline.json` và `benchmark_api.json` lưu riêng từng nguồn. File `benchmark.json` là bộ hoàn chỉnh vừa chạy. Các file trong `datacenter/studies/<study_id>/` gồm plan đóng băng trước chạy, checkpoint từng lượt đã hoàn tất và bảng tổng hợp. Cặp so sánh phải cùng hash workload. Các seed thay đổi tìm kiếm, không lấy lại mẫu dataset Google.

Chỉ dùng protocol `bestfit_start_v2` cho số liệu mới. Phân biệt kết quả offline, API thật và transport kiểm thử. Không diễn giải tỷ lệ tiếp nhận task là mức thu hồi tài nguyên 0,7% trong bài báo.

Kết quả tổng hợp trước khi dọn nằm trong `../archive/20261203_cleanup/`. Không trộn chúng với các kết quả `google2011` mới.

## Lượt Gemini ngày 11/12/2026: chưa hoàn tất benchmark

Model `gemini-2.5-flash-lite`, Google 2011, mục tiêu 1.200 task/lô, 12 máy, hạn chờ 300 giây, 8 đề xuất/lượt. Study `18b16852eaec16a6` của phiên bản mã trước khi bổ sung retry có hai lượt hoàn tất trong `datacenter/studies/18b16852eaec16a6/checkpoint.json`:

| Seed | Chế độ | Biểu thức hợp lệ mới / đề xuất | Tỷ lệ tiếp nhận test |
| --- | --- | --- | --- |
| 7 | evolution | 6/8 | 79,0497% |
| 7 | no_evolution | 4/8 | 79,2506% |

Best Fit trên cùng các lô đạt 77,1699%; heuristic bài báo đạt 79,1148%. Đây mới là một cặp seed, không phải trung bình ba seed và không đủ kết luận tiến hóa tốt hơn. Mỗi lượt lưu prompt, response API thật và summary riêng trong `artifacts/datacenter/<run_id>/`. Ứng viên sai biến vẫn được tính vào ngân sách.

Benchmark dừng vì HTTP 429. Sau khi sửa transport để thử lại tối đa ba lần cho 429/503, mã tạo study mới `ae4ac2b226350256`; lượt đầu cũng dừng vì 429 sau ba lần gọi. Không chuyển checkpoint cũ sang study mới. Hiện chưa có `benchmark_api.json` hoàn chỉnh; `benchmark.json` vẫn là bộ offline đã hoàn tất trước đó.

Khi hạn mức API cho phép, chạy lại lệnh benchmark API trong README dự án. Mã và cấu hình phải giữ nguyên để dùng lại checkpoint. Các lượt dở được giữ làm bằng chứng nhưng có thể cần gọi lại từ đầu lượt; số request của chúng không được tính vào summary của study hoàn tất sau này.
