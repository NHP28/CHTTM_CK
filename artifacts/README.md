# Bằng chứng tìm kiếm hiện hành

Mỗi lần chạy tạo `datacenter/<run_id>/` để lưu cấu hình, dataset, mã ứng viên, điểm và log API nếu có. Kiểm tra `configuration.dataset` và `llm_used` trong summary: dùng Google trace thật không có nghĩa đã gọi LLM thật.

Protocol hiện hành là `bestfit_start_v2`. `candidate_000` phải là Best Fit; `protocol.json` ghi vai trò đối chứng của heuristic bài báo và `selection.json` ghi lựa chọn trước đánh giá test. `evidence_kind` phân biệt `offline`, `live_api` và `injected_test_provider`; kết quả provider giả lập chỉ dành cho kiểm thử.

Các run Google trước thay đổi điểm xuất phát được giữ để truy vết; không dùng lẫn với run `bestfit_start_v2`. Bản snapshot trước đổi ở `../archive/20261203_bestfit_protocol/`.

Các lần tìm kiếm cũ nằm trong `../archive/20261203_cleanup/synthetic_datacenter/artifacts/`.
