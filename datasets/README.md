# Dữ liệu đầu vào

Nguồn chính: **Google Cluster Data 2011, phiên bản 2.1**, do Google công bố. Credit Charles Reiss và John Wilkes. Dữ liệu/documentation được công bố theo CC-BY: https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md .

## Dữ liệu đã tải và xử lý

- `raw/google2011/`: schema, machine events và 6 shard task events đầu tiên, tổng 11.788.505 byte nén. Raw không đưa lên GitHub.
- `processed/google2011/`: 30.000 task train, 10.000 validation và 10.000 test ở định dạng JSON; đây là các bản ghi dẫn xuất từ trace thật, không sinh ngẫu nhiên.
- `manifests/google2011_download.json`: URL nguồn, byte size, ETag, Last-Modified và SHA256 từng file.
- `manifests/google2011_subset.json`: checksum tập con, ranh giới chia thời gian, thống kê loại bỏ và quy tắc lọc.

Đã đọc 1.086.990 sự kiện, ứng với 345.562 định danh task. Có 73.723 task vòng đời đơn giản hoàn chỉnh vượt các điều kiện ban đầu; 1.937 task thuộc job đi qua ranh giới chia tập bị loại tiếp. Cuối cùng giữ nguyên nhóm job đủ điều kiện trong ngân sách 50.000 task.

## Ý nghĩa trường và điều kiện giữ

Mỗi bản ghi lưu job ID, task index, SUBMIT/SCHEDULE/FINISH theo microsecond và CPU/memory request tại SUBMIT. Chỉ giữ đúng một sự kiện mỗi loại 0/1/4; thời điểm submit dương, thời lượng chạy dương, request hợp lệ. Loại các trường hợp thiếu thông tin, vòng đời chưa đầy đủ, restart, cập nhật tài nguyên, evict/fail/kill và yêu cầu spread.

Mô phỏng dùng arrival = SUBMIT và duration = FINISH − SCHEDULE. Không lấy FINISH − SUBMIT làm thời lượng vì giá trị đó chứa thời gian chờ lịch sử. Chuyển microsecond sang giây mà không ép về tick. Hàm ưu tiên không được xem thời lượng hoặc thời điểm kết thúc tương lai.

CPU/RAM giữ nguyên thang của nguồn. Máy mô phỏng có cấu hình `[0.5, 0.4995]`, là profile xuất hiện nhiều nhất ở machine events tại thời điểm đầu. Số máy và hạn chờ là thiết lập thí nghiệm riêng, không phải SLA hoặc cụm máy nguyên bản của trace.

## Chia tập và lô thực nghiệm

Ranh giới thời gian dựa trên phân vị 60% và 80% của thời điểm submit trong tập đủ điều kiện. Loại toàn bộ nhóm job có submit trải qua ranh giới; không lặp job giữa train, validation và test. Trong mỗi tập, ghép nhóm job theo thứ tự submit thành lô theo mục tiêu số task. Một job không bị cắt thành nhiều lô. Các lô có thể chồng khoảng thời gian vì giữ nhóm job; không giả định chúng là mẫu IID.

Pilot lấy 4 lô train, 2 validation và 5 test; không dùng toàn bộ 50.000 task trong mỗi lượt. Các lô test bổ sung không tự động là kiểm tra chuyển phân phối. Mỗi `dataset.json` lưu đúng task đã dùng và hash nguồn.

## Giới hạn

Tập con chỉ dựa trên 6 shard đầu, không đại diện toàn bộ 29 ngày. Chọn vòng đời hoàn chỉnh gây thiên lệch, nhất là với task dài chưa kết thúc trong phần tải. Một job có thể còn task khác bị loại bởi bộ lọc, nên đây chưa phải mô hình đầy đủ dependency/job. Không mô hình hóa mọi placement constraint, priority, disk, failure hoặc tương tác hiệu năng. Runtime quan sát được giả định không đổi theo cách phân bổ.

Mỗi lô bắt đầu với cụm máy trống, không giữ tải nền hoặc công việc đang chạy từ trước lô. Task lớn hơn cấu hình máy đồng nhất không thể được tiếp nhận. Đây là các giả định của mô phỏng thu nhỏ, cần nêu khi diễn giải tỷ lệ tiếp nhận.

## Tạo lại

```powershell
python -B -X utf8 tools/fetch_google_trace.py --parts 6 --max-mb 64
python -B -X utf8 tools/prepare_google_trace.py --max-tasks 50000
```

Script xác minh checksum file nguồn và vị trí trường schema trước xử lý. Khởi động lại server sau khi tạo lại dữ liệu. Xem manifest để đối chiếu nguồn thay vì sửa JSON thủ công.

Dataset tổng hợp cũ nằm trong `../archive/20261203_cleanup/legacy_components/datasets/`. Dataset của Data Center Lab cũ nằm trong `../archive/20261203_cleanup/synthetic_datacenter/artifacts/datacenter/`.
