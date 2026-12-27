# Demo Pilot Data – ViMOOC-KG

Thư mục này chứa **gói dữ liệu mẫu (Pilot Sample)** và notebook thu thập – chuẩn hóa theo kiến trúc **Medallion 3 tầng (`bronze` – `silver` – `gold`)**, chia chi tiết tới từng cấp nguồn để trao đổi trực tiếp với GVHD trước khi chuyển sang module `.py`.

## Cấu trúc thư mục

```text
folder2/demo/
├── 01_pilot_data_demo.ipynb
├── README.md
└── data/
    ├── bronze/                                 # Tầng dữ liệu thô nguyên trạng theo nguồn
    │   ├── demand/
    │   │   ├── vietjobs/                       # vietjobs_raw_sample.parquet (160 JD thô)
    │   │   └── tinixai/                        # tinixai_2025_2026_raw_sample.parquet (30 JD thô 2025–2026)
    │   └── supply/
    │       ├── youtube/                        # youtube_rss_raw.json (raw RSS XML / API payload)
    │       ├── mit_ocw/                        # 6-0001_data.json, 6-006_data.json, 15-071_data.json
    │       └── uit/                            # uit_catalog_raw.parquet (1.032 môn thô trước NFC)
    ├── silver/                                 # Tầng làm sạch (Unicode NFC, parse chapters/syllabus/track)
    │   ├── demand/
    │   │   ├── vietjobs/                       # vietjobs_sample_160.parquet / .csv
    │   │   └── tinixai/                        # recent_jd_2025_2026_sample_30.parquet / .csv
    │   └── supply/
    │       ├── youtube/                        # youtube_playlists_sample.parquet / .csv (45 video)
    │       ├── mit_ocw/                        # mit_ocw_courses_sample.* (3 khóa), mit_ocw_lectures_sample.* (230 bài)
    │       └── uit/                            # uit_courses_catalog.* (1.032 môn), uit_anchor_courses.csv / .json (8 môn)
    └── gold/                                   # Tầng tổng hợp & xem trước đồ thị cho GVHD
        ├── benchmarks/                         # pilot_sources_summary.*, modern_skills_comparison.*, supply_demand_coverage_matrix.*
        └── graph_preview/                      # courses_unified_preview.* (14 node Course), prerequisite_edges_preview.* (15 cạnh)
```

## Chạy lại bằng 1 lệnh (`run_pilot.py`)

```powershell
cd folder2/demo
python -m pip install -r requirements.txt
python run_pilot.py --seed 42
```

Kiểm tra nhanh các bảng Silver/Gold sẵn có (offline):

```powershell
python run_pilot.py --check-local
```

Chạy kiểm thử chống rò rỉ nhãn (từ thư mục gốc repo):

```powershell
cd ../..
python -m pytest tests/test_no_leakage.py
```

Hoặc mở [01_pilot_data_demo.ipynb](./01_pilot_data_demo.ipynb) trong Jupyter / VS Code và chọn **Run All**.

> **Lưu ý bản quyền & bảo mật:**
> * **Không commit** dữ liệu thô có giấy phép hạn chế (raw `tinixai`, tiêu đề/mô tả/transcript YouTube) và **không commit** khóa API (`.env`, `YOUTUBE_API_KEY`).
> * Khi phát hành công khai, YouTube **chỉ phát hành `video_id` / `playlist_id`** kèm script tái tạo (theo mục III.E.4 của YouTube API Services Developer Policies).
> * Dữ liệu gốc cỡ lớn (`VietJobs.csv`, `tinixai/data.parquet`) được lưu tự động trong cache Hugging Face Hub (`~/.cache/huggingface/hub/`).
> * **`VinNLP/VietJobs`** (bài báo LREC 2026) được thu thập trong **tháng 7/2025 từ TopCV**, do đó không dùng `modern_skills_comparison.csv` để kết luận dịch chuyển kỹ năng theo thời gian.
