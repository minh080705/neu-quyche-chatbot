"""Unit test cho các phần logic KHÔNG cần gọi API (chạy nhanh, không tốn hạn mức).

Chạy:  python -m pytest
"""
from app.agent import calculate_gpa
from app.ingest import ARTICLE_PATTERN, make_chunks, split_long
from app.web_search import _is_trusted
from eval.evaluate_retrieval import first_correct_rank


# ---- Nhận dạng tiêu đề "Điều" / "Phụ lục" khi chia đoạn ------------------------
def _heading(line):
    m = ARTICLE_PATTERN.match(line)
    return m and m.group(1)


def test_nhan_dieu_binh_thuong():
    assert _heading("Điều 1. Phạm vi điều chỉnh") == "Điều 1"
    assert _heading("Điều 19: Chuẩn đầu ra về ngoại ngữ") == "Điều 19"


def test_nhan_dieu_bi_ocr_in_dam():
    assert _heading("**Điều 13. Học lại, thi lại**") == "Điều 13"
    assert _heading("## Điều 7: Kế hoạch") == "Điều 7"


def test_nhan_phu_luc():
    assert _heading("Phụ lục 5: Quy trình quản lý") == "Phụ lục 5"
    assert _heading("Phụ lục 2A") == "Phụ lục 2A"


def test_khong_nhan_nham_cau_dan_chieu():
    # Câu nhắc tới Điều khác giữa văn bản KHÔNG phải tiêu đề
    assert _heading("theo Điều 5 của Quy chế này") is None
    assert _heading("Điều 5 của Quy chế này quy định") is None


# ---- Cắt đoạn dài có chồng lấn -------------------------------------------------
def test_split_long_giu_nguyen_doan_ngan():
    assert split_long("abc", size=10, overlap=2) == ["abc"]


def test_split_long_co_chong_lan_va_khong_mat_chu():
    text = "".join(str(i % 10) for i in range(25))
    pieces = split_long(text, size=10, overlap=3)
    assert all(len(p) <= 10 for p in pieces)
    assert pieces[0][-3:] == pieces[1][:3]          # phần chồng lấn
    assert pieces[-1].endswith(text[-3:])           # không mất đuôi văn bản


def test_make_chunks_mang_dieu_sang_trang_sau():
    # Điều 15 bắt đầu ở trang 14 và kéo dài sang trang 15 -> đoạn ở trang 15 vẫn thuộc Điều 15
    pages = [
        {"source": "qc.pdf", "page": 14, "text": "Điều 15. Xử lý kết quả học tập\n1. Cảnh báo..."},
        {"source": "qc.pdf", "page": 15, "text": "2. Buộc thôi học...\nĐiều 16. Công nhận kết quả"},
    ]
    chunks = make_chunks(pages)
    assert [(c["page"], c["article"]) for c in chunks] == [(14, "Điều 15"), (15, "Điều 15"), (15, "Điều 16")]


# ---- Tool tính GPA ---------------------------------------------------------------
def test_gpa_tinh_dung_trong_so_tin_chi():
    assert "3.25" in calculate_gpa([3.5, 4.0, 2.5], [3, 2, 3])   # 26 / 8


def test_gpa_bao_loi_khi_du_lieu_lech():
    assert calculate_gpa([3.0, 2.0], [3]).startswith("Lỗi")
    assert calculate_gpa([], []).startswith("Lỗi")


# ---- Lọc domain tin cậy cho tra cứu web ------------------------------------------
def test_chap_nhan_domain_chinh_thong_va_trang_con():
    assert _is_trusted("https://neu.edu.vn/tin-tuc")
    assert _is_trusted("https://daotao.neu.edu.vn/vi/quy-che")
    assert _is_trusted("https://moet.gov.vn/van-ban")


def test_chan_domain_gia_mao():
    assert not _is_trusted("https://fakeneu.edu.vn/x")          # trùng đuôi nhưng không phải trang con
    assert not _is_trusted("https://neu.edu.vn.evil.com/x")     # chèn domain thật vào đầu
    assert not _is_trusted("https://vnexpress.net/neu")


# ---- Hàm chấm điểm của bộ đánh giá ------------------------------------------------
def test_first_correct_rank():
    results = [{"article": "Điều 2", "page": 1},   # Điều 2 của Quyết định ban hành, không tính
               {"article": "Phụ lục 4", "page": 29},
               {"article": "Điều 2", "page": 4}]
    assert first_correct_rank(results, ["Điều 2"]) == 3
    assert first_correct_rank(results, ["Điều 99"]) is None


# ---- Các lỗi tìm được khi tự review (vòng 1) ---------------------------------------
import pytest


def test_gpa_tin_chi_bang_0_khong_lam_sap():
    # Trước khi sửa: ZeroDivisionError
    assert calculate_gpa([3.0], [0]).startswith("Lỗi")
    assert calculate_gpa([3.0, 2.0], [3, -3]).startswith("Lỗi")


def test_gpa_diem_am_bi_tu_choi():
    assert calculate_gpa([-1.0], [3]).startswith("Lỗi")


def test_split_long_overlap_qua_lon_bao_loi_thay_vi_lap_vo_han():
    with pytest.raises(ValueError):
        split_long("x" * 50, size=10, overlap=10)


def test_make_chunks_khong_mang_dieu_sang_file_khac():
    pages = [
        {"source": "quy-che.pdf", "page": 1, "text": "Điều 27. Điều khoản thi hành\nHiệu lực..."},
        {"source": "hoc-bong.pdf", "page": 1, "text": "QUY ĐỊNH HỌC BỔNG\nPhần mở đầu chưa có Điều nào"},
    ]
    chunks = make_chunks(pages)
    assert chunks[-1]["source"] == "hoc-bong.pdf"
    assert chunks[-1]["article"] is None   # trước khi sửa: bị gán nhầm "Điều 27"
