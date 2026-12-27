# ViMOOC-KG (`CN-24520880-KienHC-LocDV`)

Repository chính thức của khóa luận tốt nghiệp **ViMOOC-KG**: Bộ dữ liệu và benchmark đồ thị tri thức song ngữ Việt–Anh có kiểm chứng cho bài toán **`Course/Lecture → kỹ năng ESCO`**.

- **Sinh viên:** Huỳnh Chí Kiên (`24520880`, `@kienhuynh22`), Đỗ Văn Lộc (`@Loc2116`)
- **GVHD:** Nguyễn Thị Anh Thư (UIT – ĐHQG TP.HCM)

## Yêu cầu môi trường
- **Python ≥ 3.10** (code sử dụng cú pháp type union `X | None`)

## Chạy nhanh & kiểm thử

```bash
cd folder2/demo
python -m pip install -r requirements.txt
python run_pilot.py --seed 42
```

Chạy bộ kiểm thử chống rò rỉ nhãn (từ thư mục gốc repo):

```bash
python -m pytest tests/test_no_leakage.py -v
```

> **Lưu ý dữ liệu & bản quyền:** Repo này **chỉ lưu mã nguồn và kiểm thử**, không lưu dữ liệu thô (`data/` đã được đưa vào `.gitignore`). Dữ liệu được lưu trữ riêng trên Google Drive của nhóm hoặc tái tạo bằng script.
