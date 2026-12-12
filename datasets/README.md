# Dữ liệu đầu vào

## Các bộ dữ liệu hiện có

| Mã chọn trong CLI | Train | Validation | Test | Cửa sổ mặc định mỗi lượt |
| --- | ---: | ---: | ---: | --- |
| `google2011` | 30.000 | 10.000 | 10.000 | 4 / 2 / 5 |
| `google2011_extended` | 180.000 | 60.000 | 60.000 | 12 / 6 / 8 |
| `alibaba2018` | 120.000 | 40.000 | 40.000 | 12 / 6 / 8 |

Hai profile Google có phần dữ liệu trùng nhau; không cộng số task của chúng thành số mẫu độc lập. Kết quả benchmark cũ vẫn thuộc `google2011`, không phải hai bộ mở rộng. Toàn bộ file đã xử lý và manifest có thể đưa lên GitHub; raw được tải lại bằng script.

Mỗi lượt chỉ đọc số cửa sổ cấu hình, không đánh giá toàn bộ dataset. Có thể tăng bằng `--train-windows`, `--validation-windows`, `--test-windows` (1–64); chương trình báo lỗi nếu không đủ cửa sổ. Với mục tiêu 1.200 task/cửa sổ, Google mở rộng có 143 / 55 / 50 cửa sổ, Alibaba có 101 / 34 / 34. Cùng job được giữ trong một cửa sổ nên số task thực tế có thể khác 1.200.

## Google 2011 mở rộng

Đã tải 30 shard task events cùng schema và machine events, tổng 177.562.397 byte. Đọc 16.599.081 sự kiện; 916.269 task có vòng đời đơn giản hoàn chỉnh trước bước chia tập và giới hạn ngân sách. Giữ 300.000 task trong `processed/google2011_extended/`. Bộ 50.000 task cũ được giữ nguyên.

```powershell
python -B -X utf8 tools/fetch_google_trace.py --dataset google2011_extended --parts 30 --max-mb 192
python -B -X utf8 tools/prepare_google_trace.py --dataset google2011_extended --max-tasks 300000
python -B -X utf8 tools/validate_public_data.py --dataset google2011_extended --jobs 1200
```

Bộ lọc và đơn vị giống profile Google cũ bên dưới. Bộ đọc compact giảm bộ nhớ, vẫn loại task nếu gặp sự kiện bổ sung sau FINISH. Tập test mới nằm sau thời điểm sự kiện cuối của 6 shard cũ và không chứa job ID đã có trong ba tập đã xử lý cũ. Train mở rộng có thể chứa dữ liệu đã xem trước đây. Chỉ 30 shard đầu được tải, không phải mẫu đại diện toàn bộ 29 ngày.

## Alibaba Cluster Trace 2018

Nguồn: [Alibaba Open Cluster Trace Program](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018), [mô tả dữ liệu và checksum](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md), [schema](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/schema.txt). Ghi công Alibaba và tuân theo điều kiện sử dụng nghiên cứu của nguồn.

Chỉ tải `batch_task.tar.gz` và `machine_meta.tar.gz`, tổng 130.402.981 byte; không cần tải toàn bộ trace. Đã đọc 14.295.731 dòng task, còn 1.369.667 task thuộc 462.018 job đủ điều kiện trước chia tập và giới hạn 200.000 task. SHA256 hai archive được kiểm tra với giá trị công bố từ Alibaba.

```powershell
python -B -X utf8 tools/fetch_alibaba_trace.py --max-mb 160
python -B -X utf8 tools/prepare_alibaba_trace.py --max-tasks 200000
python -B -X utf8 tools/validate_public_data.py --dataset alibaba2018 --jobs 1200
```

Chỉ giữ **toàn bộ job quan sát được gồm các task độc lập có tên `task_…`, đúng một instance/task, trạng thái Terminated, thời lượng và request hợp lệ**. Nếu bất kỳ dòng nào của job có DAG, nhiều instance, lỗi, định danh lặp hoặc dữ liệu không hợp lệ thì loại cả job. Không nhân bản task thành nhiều instance và không dựng thời lượng instance giả. Bộ này không dùng để đánh giá lập lịch DAG.

Alibaba không có SUBMIT trong bảng task. `start_time` được dùng làm **mốc phát hành thay thế** cho mọi chính sách, `duration = end_time - start_time`. Trường `submit_us` trong JSON dùng chung schema nhưng bản ghi Alibaba có `arrival_is_proxy=true`. Thời gian chờ báo cáo là chờ trong mô phỏng sau mốc thay thế, không phải thời gian chờ thực tế của Alibaba.

`plan_cpu=100` tương ứng một core, `plan_mem` có thang 0–100. Chuẩn hóa CPU bằng `plan_cpu / (100 × 96)`, RAM bằng `plan_mem / 100`; profile phần cứng ban đầu có 4.033 máy 96 core, memory=100, nên máy mô phỏng có capacity `[1, 1]`. Dùng request, không thay bằng mức sử dụng quan sát. Không đưa tải container nền vào mô phỏng; runtime được giả định không đổi khi thay cách phân bổ.

## Kiểm tra tải trước thực nghiệm

`tools/validate_public_data.py` kiểm tra checksum, tính hợp lệ, thứ tự thời gian, không lặp job và dựng lại lịch **chỉ trên cửa sổ train đầu tiên**. Báo cáo kiểm tra ở `results/data_validation/`. Hai bộ mới đã có benchmark DeepSeek trên tập test chính được xác định trong kế hoạch từng study. [Kết quả từng study](../results/README.md).

Alibaba với 12 máy và 1.200 task/cửa sổ khá nhẹ: bốn cửa sổ train đầu đều đạt 100% tiếp nhận với Best Fit và công thức bài báo. Thêm dữ liệu không tự tạo ra cải thiện. Có thể thử tải có kiểm soát: `--jobs 2000 --machines 4 --arrival-speedup 1000 --max-wait 30`. Kiểm tra train cho thấy cấu hình này có hàng chờ và từ chối ở một số cửa sổ; đây là thiết lập tải nhân tạo, không phải tải nguyên bản.

`--arrival-speedup s` biến thời điểm đến thành `(mốc_đến - mốc_đầu_cửa_sổ) / s`, làm tròn đến microsecond theo đồng hồ mô phỏng. CPU, RAM và thời lượng giữ nguyên. Mặc định `s=1`. Hệ số được ghi trong cấu hình, trace, prompt và hash. Chọn tải dựa trên train rồi cố định trước benchmark. Log kiểm tra tải ở `results/data_validation/alibaba2018_load_check.json`.

## Google 2011: profile cũ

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
