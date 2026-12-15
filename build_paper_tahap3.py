"""
Membangun naskah paper lengkap Tahap 3 (Paket P13 — CoTracker3, Kelompok 11)
dalam format ilmiah IEEE dua kolom (A4, Times New Roman) yang rapi dan bersih,
mengambil seluruh angka langsung dari `outputs_tahap3/p13_full_results.json`.

Keluaran:
- Proyek Deep Learning_P13_CoTracker3_Kelompok11_Tahap3.docx
- Proyek Deep Learning_P13_CoTracker3_Kelompok11_Tahap3.pdf (via MS Word COM)
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


BASE_DIR = Path(r"C:\Kulyahh\Semester 5\Deep Learning")
PROJ_DIR = BASE_DIR / "p13_final"
OUT_DIR = PROJ_DIR / "outputs_tahap3"
DOCX_OUT = BASE_DIR / "Proyek Deep Learning_P13_CoTracker3_Kelompok11_Tahap3.docx"
PDF_OUT = BASE_DIR / "Proyek Deep Learning_P13_CoTracker3_Kelompok11_Tahap3.pdf"


def fmt_id(val: float, dec: int = 2, signed: bool = False) -> str:
    """Format angka memakai koma desimal sesuai kaidah Bahasa Indonesia."""
    s = f"{val:+.{dec}f}" if signed else f"{val:.{dec}f}"
    return s.replace(".", ",").replace("-", "\u2212")


def set_section_columns(section, num_cols: int = 2, space_twips: int = 360) -> None:
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    if cols:
        col_el = cols[0]
    else:
        col_el = OxmlElement("w:cols")
        sectPr.append(col_el)
    col_el.set(qn("w:num"), str(num_cols))
    col_el.set(qn("w:space"), str(space_twips))


def configure_page_margins(section) -> None:
    section.page_width = Inches(8.27)   # A4
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.78)
    section.left_margin = Inches(0.62)
    section.right_margin = Inches(0.62)


def switch_columns(doc: docx.Document, num_cols: int) -> None:
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_page_margins(sec)
    set_section_columns(sec, num_cols=num_cols, space_twips=320)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=45, bottom=45, left=65, right=65) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_booktabs_borders(table) -> None:
    """Menerapkan garis tabel bergaya IEEE/booktabs (garis horizontal bersih tanpa vertikal)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_bottom_border(row, sz: int = 8, color: str = "222222") -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            '</w:tcBorders>'
        )
        tcPr.append(tcBorders)


def add_rich_paragraph(
    doc: docx.Document,
    segments: List[Tuple[str, Optional[str]]],
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    font_size: float = 9.5,
    first_line_indent: float = 0.18,
    space_before: float = 0.0,
    space_after: float = 4.0,
    line_spacing: float = 1.08,
    keep_with_next: bool = False,
):
    """
    Menambahkan paragraf dengan format campuran:
    style code: None (normal), 'b' (bold), 'i' (italic), 'bi' (bold+italic), 'c' (Courier code).
    """
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Inches(first_line_indent)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next

    for text, sty in segments:
        r = p.add_run(text)
        if sty == "c":
            r.font.name = "Courier New"
            r.font.size = Pt(max(font_size - 1.0, 7.5))
        else:
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if sty in ("b", "bi"):
                r.bold = True
            if sty in ("i", "bi", "isub"):
                r.italic = True
            if sty in ("sub", "isub"):
                r.font.subscript = True
            if sty == "sup":
                r.font.superscript = True
    return p


def add_section_heading(doc: docx.Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(9)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.bold = True


def add_subsection_heading(doc: docx.Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(2.5)
    pf.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.5)
    r.italic = True
    r.bold = True


def add_equation(doc: docx.Document, eq_lines: List[str], eq_num: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(2.90)
    tbl.columns[1].width = Inches(0.50)
    row = tbl.rows[0]
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    c0, c1 = row.cells
    c0.width = Inches(2.90)
    c1.width = Inches(0.50)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    p0.paragraph_format.line_spacing = 1.08
    for idx, line in enumerate(eq_lines):
        if idx > 0:
            p0.add_run("\n")
        r0 = p0.add_run(line)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(9.2)
        r0.italic = True

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(2)
    p1.paragraph_format.space_after = Pt(2)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.2)


def add_table_caption(doc: docx.Document, label: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r1 = p.add_run(f"{label}. ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.5)
    r1.bold = True
    r2 = p.add_run(title.upper())
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(8.5)


def add_styled_table(
    doc: docx.Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths_in: List[float],
    col_aligns: Optional[List] = None,
    font_size: float = 7.8,
    highlight_rows: Optional[set] = None,
    bold_rows: Optional[set] = None,
    note_text: Optional[str] = None,
) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_booktabs_borders(tbl)

    # Header
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    set_row_bottom_border(hdr_row, sz=8, color="111111")

    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths_in[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "EBF1F6")
        set_cell_margins(cell, top=34, bottom=34, left=40, right=40)
        p = cell.paragraphs[0]
        p.alignment = col_aligns[j] if col_aligns else (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htxt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = True

    # Body
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = highlight_rows is not None and i in highlight_rows
        is_bd = bold_rows is not None and i in bold_rows
        keep_next = i < len(rows) - 1
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Inches(col_widths_in[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_hl:
                set_cell_shading(cell, "F2F8F2")
            elif i % 2 == 1:
                set_cell_shading(cell, "FAFAFA")
            set_cell_margins(cell, top=26, bottom=26, left=40, right=40)
            p = cell.paragraphs[0]
            p.alignment = col_aligns[j] if col_aligns else (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = keep_next
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if is_bd:
                r.bold = True

    if note_text:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.space_before = Pt(2)
        pf.space_after = Pt(5)
        pf.line_spacing = 1.04
        r = p.add_run(note_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(7.6)
        r.italic = True


def add_figure(doc: docx.Document, img_path: Path, width_in: float, label: str, caption: str) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p_cap.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.05
    r1 = p_cap.add_run(f"{label}. ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.2)
    r1.bold = True
    r2 = p_cap.add_run(caption)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(8.2)


def add_reference(doc: docx.Document, num: int, segments: List[Tuple[str, Optional[str]]]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Inches(0.24)
    pf.first_line_indent = Inches(-0.24)
    pf.space_before = Pt(0)
    pf.space_after = Pt(2.5)
    pf.line_spacing = 1.05

    r0 = p.add_run(f"[{num}] ")
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(8.2)
    for text, sty in segments:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.2)
        if sty == "i":
            r.italic = True
        elif sty == "b":
            r.bold = True


def build_paper() -> None:
    data = json.load(open(OUT_DIR / "p13_full_results.json", encoding="utf-8"))
    val = data["validation"]
    tst = data["test"]
    tm = tst["methods"]
    env = data["env"]

    doc = docx.Document()
    # Set default Normal style
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(9.5)

    # Section 0: Single-column header (Title + Authors + Banner)
    s0 = doc.sections[0]
    configure_page_margins(s0)
    set_section_columns(s0, num_cols=1)

    # Judul Paper (tetap sesuai Tahap 1–2)
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(
        "Perbaikan Prediksi Status Keterlihatan pada CoTracker3\n"
        "Menggunakan Uji Balik Dua Bingkai Berturut-turut"
    )
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(20)
    r_title.bold = True

    # Blok Penulis (3 kolom tanpa border)
    authors = [
        ("Muhammad Dzaky Dzulfahmy Waluyo", "NIM: 245150207111015", "mdzakydzw@student.ub.ac.id"),
        ("Bastian Nevan Baruch", "NIM: 245150207111011", "bastiannevan@student.ub.ac.id"),
        ("Ben Jason Maruli Ritonga", "NIM: 245150200111004", "benjason2608@student.ub.ac.id"),
    ]
    a_tbl = doc.add_table(rows=1, cols=3)
    a_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    a_tbl.autofit = False
    for idx, (name, nim, email) in enumerate(authors):
        cell = a_tbl.rows[0].cells[idx]
        cell.width = Inches(2.34)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.05
        for line, is_b, is_i, sz in (
            (name + "\n", True, False, 9.5),
            (nim + "\n", False, False, 8.5),
            ("Program Studi Teknik Informatika\n", False, True, 8.2),
            ("Fakultas Ilmu Komputer\n", False, True, 8.2),
            ("Universitas Brawijaya, Malang, Indonesia\n", False, True, 8.2),
            (email, False, False, 8.0),
        ):
            r = p.add_run(line)
            r.font.name = "Times New Roman"
            r.font.size = Pt(sz)
            r.bold = is_b
            r.italic = is_i

    # Banner identitas mata kuliah & paket
    p_ban = doc.add_paragraph()
    p_ban.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ban.paragraph_format.space_before = Pt(4)
    p_ban.paragraph_format.space_after = Pt(6)
    r_ban = p_ban.add_run(
        "Proyek Akhir Deep Learning S1 — Kelas A (CIF61346), Semester Ganjil 2026/2027 "
        "• Paket P13: CoTracker3 (Perbaikan Status Terlihat dengan Uji Balik) • Tahap 3: Paper Lengkap"
    )
    r_ban.font.name = "Times New Roman"
    r_ban.font.size = Pt(8.0)
    r_ban.italic = True
    r_ban.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    # Pindah ke format 2 kolom IEEE untuk Abstrak, Pendahuluan, dan Metode
    switch_columns(doc, num_cols=2)

    # =========================================================================
    # ABSTRAK
    # =========================================================================
    add_rich_paragraph(
        doc,
        [
            ("Abstrak—", "bi"),
            (
                "Prediksi status keterlihatan (", None),
            ("visible", "i"),
            (" vs ", None),
            ("occluded", "i"),
            (") pada pelacakan titik jangka panjang (", None),
            ("Tracking Any Point", "i"),
            (") menentukan langsung metrik ", None),
            ("Occlusion Accuracy", "i"),
            (" (OA) dan ", None),
            ("Average Jaccard", "i"),
            (" (AJ). Pada ", None),
            ("cotracker3_offline", "c"),
            (", lapisan linier ", None),
            ("visibility", "i"),
            (" dan ", None),
            ("confidence", "i"),
            (" dibekukan saat ", None),
            ("pseudo-labeling", "i"),
            (" video nyata, sementara keluaran biner ", None),
            ("CoTrackerPredictor", "c"),
            (" memakai ambang ketat ", None),
            ("vis_prob > 0,90", "c"),
            (" tanpa uji konsistensi dua arah. Penelitian ini mengevaluasi modul uji balik (", None),
            ("forward–backward check", "i"),
            (") pasca-inferensi secara luring tanpa mengubah bobot maupun koordinat lintasan maju pada TAP-Vid DAVIS (10 video validasi untuk audit dan kalibrasi, 20 video uji terpisah untuk evaluasi akhir). Hasil audit 235 ", None),
            ("track", "i"),
            (" validasi mengungkap bahwa 10,34% titik jangkar terakhir (", None),
            ("last visible", "i"),
            (") ternyata sudah tertutup menurut anotasi acuan, dengan galat pulang ke kueri (", None),
            ("d", "i"),
            ("tq", "sub"),
            (") 4,05× lebih besar (5,86 vs 1,45 piksel) dan menyumbang 90,3% ", None),
            ("false occlusion", "i"),
            (" pada ambang 16 piksel. Pada 20 video uji (415 ", None),
            ("track", "i"),
            (", 1.383 bingkai), ", None),
            ("baseline", "i"),
            (" mencapai AJ 65,91% dan OA 86,51% (10,45 detik/video). Uji balik jangkar lama 2-bingkai menurunkan AJ menjadi 64,98% (ΔAJ −0,93%, 95% CI [−1,57; −0,36]) dengan biaya 2,04×, meskipun sedikit lebih tahan lonjakan sesaat dibanding aturan 1-bingkai. Pemilihan jangkar stabil berbasis kestabilan ", None),
            ("confidence", "i"),
            (" dan gerak lokal memangkas ", None),
            ("false occlusion flip", "i"),
            (" sebesar 52,7% (260 menjadi 123), dan mekanisme ", None),
            ("gating/abstention", "i"),
            (" selektif meniadakan seluruh ", None),
            ("false occlusion", "i"),
            (" baru (AJ 65,91%) sembari hanya memproses 10,36% ", None),
            ("track", "i"),
            (" (biaya turun ke 1,47×). Eksperimen diagnostik jangkar ", None),
            ("oracle", "i"),
            (" berbasis anotasi acuan tetap menurunkan AJ (−2,20% dengan koordinat maju; −1,56% dengan koordinat acuan), membuktikan bahwa akar kegagalan tidak hanya pada reliabilitas jangkar, melainkan juga karena jarak siklus satu arah mencampuradukkan ", None),
            ("tracking drift", "i"),
            (" dengan oklusi di atas ", None),
            ("baseline", "i"),
            (" yang sudah ber-", None),
            ("recall", "i"),
            (" oklusi tinggi (92,56%). Sebaliknya, pembanding murah berupa kalibrasi ambang bawaan (", None),
            ("vis_prob > 0,70", "c"),
            (" atau ", None),
            ("vis×conf > 0,70", "c"),
            (") pada biaya 1,00× meningkatkan AJ secara signifikan menjadi 69,34% (+3,43%, 95% CI [+1,95; +5,08]) dan 69,36% (+3,45%, 95% CI [+2,18; +4,87]) pada 19 dari 20 video uji.", None),
        ],
        font_size=8.6,
        first_line_indent=0.0,
        space_after=4.0,
        line_spacing=1.05,
    )

    add_rich_paragraph(
        doc,
        [
            ("Kata Kunci—", "bi"),
            ("CoTracker3, pelacakan titik, konsistensi maju–balik, reliabilitas jangkar, status keterlihatan, TAP-Vid DAVIS, kalibrasi ambang.", "i"),
        ],
        font_size=8.5,
        first_line_indent=0.0,
        space_after=6.0,
    )

    # =========================================================================
    # I. PENDAHULUAN
    # =========================================================================
    add_section_heading(doc, "I. PENDAHULUAN")

    add_rich_paragraph(doc, [
        ("Pelacakan titik sembarang pada video (", None), ("Tracking Any Point", "i"),
        (", TAP) bertujuan mengikuti lintasan fisik titik pada permukaan objek di sepanjang urutan bingkai sekaligus menentukan status keterlihatannya, yaitu terlihat (", None),
        ("visible", "i"), (") atau tertutup (", None), ("occluded", "i"),
        (") [1], [2]. Ketepatan klasifikasi keterlihatan sangat penting bagi rekonstruksi 3D dinamis, penyuntingan video, dan estimasi gerak robotika karena koordinat keluaran selama oklusi tidak lagi merepresentasikan permukaan fisik objek [1], [2]. Pada ", None),
        ("benchmark", "i"), (" TAP-Vid [2], kesalahan status keterlihatan langsung menekan ", None),
        ("Occlusion Accuracy", "i"), (" (OA), dan titik tertutup yang keliru dinyatakan terlihat dihitung sebagai ", None),
        ("false positive", "i"), (" yang menurunkan skor gabungan ", None),
        ("Average Jaccard", "i"), (" (AJ) [2].", None),
    ])

    add_rich_paragraph(doc, [
        ("Karaev dkk. memperkenalkan CoTracker3 [1], pelacak titik berbasis Transformer dengan korelasi 4D berbasis ", None),
        ("multi-layer perceptron", "i"), (" (MLP), ", None), ("cross-track attention", "i"),
        (", serta pelatihan semi-supervised berbasis ", None), ("pseudo-labeling", "i"),
        (" pada video nyata untuk memperkecil ", None), ("sim-to-real gap", "i"),
        (". Meski akurasi posisi meningkat, prediksi keterlihatan CoTracker3 menyimpan keterbatasan struktural: saat ", None),
        ("fine-tuning", "i"), (" pada video nyata, lapisan linier ", None), ("visibility", "i"),
        (" dan ", None), ("confidence", "i"),
        (" dibekukan untuk mencegah ketidakstabilan pelatihan [1]. Akibatnya, keputusan keterlihatan bergantung pada supervisi sintetis (Kubric) dan pemotongan ambang statis pada inferensi tanpa verifikasi konsistensi dua arah. Pemeriksaan langsung pada kode resmi ", None),
        ("CoTrackerPredictor", "c"), (" (", None), ("predictor.py", "c"),
        (") menunjukkan bahwa varian luring (", None), ("cotracker3_offline", "c"),
        (") memotong probabilitas ", None), ("visibility", "i"),
        (" pada ambang sangat ketat (", None), ("thr = 0,90", "c"),
        (") dan tidak memanfaatkan skor ", None), ("confidence", "i"),
        (" saat mengembalikan masker biner.", None),
    ])

    add_rich_paragraph(doc, [
        ("Prinsip konsistensi maju–balik (", None), ("forward–backward consistency", "i"),
        (") telah lama dipakai untuk mendeteksi kegagalan pelacakan dan oklusi secara pasca-inferensi tanpa melatih ulang bobot model [4]–[6]. Titik yang masih terlihat idealnya dapat dilacak kembali mendekati lintasan majunya, sedangkan titik tertutup menyimpang jauh. Namun, ambang pada satu bingkai tunggal rawan memicu ", None),
        ("false occlusion", "i"), (" akibat lonjakan galat sesaat (", None), ("transient drift", "i"),
        ("). Selain itu, hasil awal pada tahap validasi menunjukkan persoalan yang lebih mendasar: pelacakan mundur dari titik jangkar terakhir yang dikira terlihat berisiko gagal total apabila titik jangkar tersebut sebenarnya sudah tertutup atau mengalami pergeseran posisi (", None),
        ("anchor drift", "i"), (").", None),
    ])

    add_rich_paragraph(doc, [
        ("Penelitian ini menguji secara sistematis ", None), ("hipotesis paket P13", "b"),
        (" bahwa menandai titik sebagai ", None), ("occluded", "i"),
        (" hanya ketika jarak Euclidean antara lintasan maju dan lintasan balik melampaui ambang validasi pada dua bingkai berturut-turut akan meningkatkan skor OA dan AJ pada klip TAP-Vid DAVIS dibandingkan ", None),
        ("cotracker3_offline", "c"),
        (" asli maupun aturan satu bingkai tunggal, tanpa mengubah koordinat lintasan maju. Lebih lanjut, untuk menjawab temuan ", None),
        ("anchor drift", "i"),
        (" dan memastikan perbandingan yang adil secara biaya, kami memperluas rancangan eksperimen dengan: (1) audit reliabilitas lokasi jangkar per ", None),
        ("track", "i"), ("; (2) pembanding murah berupa kalibrasi ambang bawaan ", None),
        ("visibility", "i"), (" dan ", None), ("vis×conf", "c"),
        (" (biaya 1,00×); (3) pemilihan jangkar stabil berbasis kestabilan ", None),
        ("confidence", "i"), (" serta gerak lokal dipadukan dengan mekanisme ", None),
        ("gating/abstention", "i"), (" dan uji balik selektif hemat biaya; serta (4) eksperimen diagnostik jangkar ", None),
        ("oracle", "i"), (" berbasis anotasi acuan guna mengisolasi apakah akar kendala terletak pada pemilihan jangkar atau pada kecocokan jarak siklus itu sendiri.", None),
    ])

    # =========================================================================
    # II. METODE
    # =========================================================================
    add_section_heading(doc, "II. METODE")

    add_subsection_heading(doc, "A. Metode Asli: CoTracker3 Offline dan Ekstraksi Skor Kontinu")
    add_rich_paragraph(doc, [
        ("Model dasar adalah ", None), ("cotracker3_offline", "c"),
        (" resmi [1] yang memproses klip video luring sepanjang ", None), ("T", "i"),
        (" bingkai dengan ", None), ("N", "i"),
        (" titik kueri. Fitur konvolusional multiskala (", None), ("S = 4", "i"),
        (") diekstraksi tiap bingkai dan dipadukan dengan korelasi 4D lokal serta Transformer beriterasi (", None),
        ("M = 6", "i"), (") untuk menghasilkan koordinat lintasan ", None), ("P", "i"),
        (", probabilitas keterlihatan ", None), ("v", "i"), (" = σ(", None), ("vis", "c"),
        (") ∈ [0, 1], dan probabilitas keyakinan ", None), ("c", "i"), (" = σ(", None),
        ("conf", "c"), (") ∈ [0, 1]. Pada antarmuka standar ", None), ("CoTrackerPredictor", "c"),
        (" (", None), ("predictor.py", "c"),
        ("), status keterlihatan biner ", None), ("baseline", "i"),
        (" dibentuk melalui pemotongan ambang bawaan ", None), ("v > 0,90", "c"),
        (" (dengan bingkai kueri dipaksa bernilai ", None), ("True", "c"),
        ("), sementara skor ", None), ("c", "i"), (" tidak dikembalikan ke pemanggil. Dalam modul ", None),
        ("fb_visibility.py", "c"),
        (", kami membungkus alur pra-pemrosesan dan ", None), ("support grid", "i"),
        (" 6×6 yang identik dengan ", None), ("CoTrackerPredictor", "c"),
        (" sehingga keluaran ", None), ("baseline", "i"),
        (" cocok 100% (selisih koordinat maksimum 0,000000 piksel dan masker biner identik persis), sekaligus menyediakan skor kontinu ", None),
        ("v", "i"), (" dan ", None), ("c", "i"), (" tanpa tambahan komputasi maupun perubahan bobot.", None),
    ])

    add_subsection_heading(doc, "B. Strategi Pemilihan Jangkar, Uji Balik, dan Mekanisme Gating")
    add_rich_paragraph(doc, [
        ("Seluruh perbaikan dikemas dalam modul ", None), ("toggleable", "i"),
        (" pasca-inferensi secara luring (karena pelacakan mundur mengakses bingkai setelah ", None),
        ("t", "i"), ("q", "sub"), (") dan ", None),
        ("tidak pernah mengubah koordinat lintasan maju", "b"), (" ", None),
        ("P", "i"), ("fwd", "sub"), (". Pertama, titik jangkar ", None), ("t", "i"), ("a", "sub"),
        (" ≥ ", None), ("t", "i"), ("q", "sub"), (" dipilih dengan tiga strategi pembanding:", None),
    ])

    add_rich_paragraph(doc, [
        ("1) Jangkar Lama (", "b"), ("Last Visible", "bi"), ("): ", "b"),
        ("bingkai terakhir ", None), ("t", "i"), ("last", "sub"), (" ≥ ", None), ("t", "i"), ("q", "sub"),
        (" saat ", None), ("baseline", "i"), (" masih memprediksi titik terlihat. Jika tidak ada bingkai terlihat sesudah ", None),
        ("t", "i"), ("q", "sub"), (", jangkar ditetapkan ke ", None), ("t", "i"), ("q", "sub"),
        (" sehingga tidak ada rentang uji balik yang mengubah status bawaan.", None),
    ], first_line_indent=0.12)

    add_rich_paragraph(doc, [
        ("2) Jangkar Stabil (", "b"), ("Stable Segment", "bi"), ("): ", "b"),
        ("untuk mencegah ", None), ("anchor drift", "i"),
        (", kami mendefinisikan bingkai ", None), ("t", "i"),
        (" sebagai stabil apabila memenuhi syarat serentak: prediksi terlihat (", None),
        ("v", "i"), ("t", "sub"), (" ≥ 0,95), keyakinan tinggi (", None), ("c", "i"), ("t", "sub"),
        (" ≥ 0,80), dan kecepatan gerak lokal antar-bingkai ‖", None), ("P", "i"), ("fwd,t", "sub"),
        (" − ", None), ("P", "i"), ("fwd,t−1", "sub"), ("‖", None), ("2", "sub"), (" ≤ 15 piksel/bingkai. Jangkar stabil ", None),
        ("t", "i"), ("stab", "sub"), (" dipilih pada bingkai terakhir yang mengakhiri segmen stabil kontinu minimal ", None),
        ("L", "i"), (" = 5 bingkai berturut-turut. Jika suatu ", None), ("track", "i"),
        (" tidak memiliki segmen stabil sepanjang ", None), ("L", "i"),
        (", jangkar ditandai tidak tersedia (", None), ("abstain", "i"), (").", None),
    ], first_line_indent=0.12)

    add_rich_paragraph(doc, [
        ("3) Diagnostik Jangkar Oracle (Batas Atas GT): ", "b"),
        ("untuk mengisolasi penyebab kegagalan sesuai arahan evaluasi diagnostik, jangkar ", None),
        ("t", "i"), ("oracle", "sub"), (" dipilih pada bingkai terakhir yang benar-benar terlihat menurut anotasi ", None),
        ("ground truth", "i"), (" (GT), diuji pada dua varian: memakai koordinat prediksi maju (", None),
        ("Oracle-Maju", "i"), (") dan memakai koordinat GT eksak (", None), ("Oracle-GT", "i"),
        ("). Varian ini ditandai khusus sebagai batas atas diagnostik dan bukan metode inferensi praktis.", None),
    ], first_line_indent=0.12)

    add_rich_paragraph(doc, [
        ("Kedua, urutan bingkai video dibalik sepanjang sumbu waktu dengan indeks jangkar terbalik ", None),
        ("t", "i"), ("rev", "sub"), (" = (", None), ("T", "i"), (" − 1) − ", None), ("t", "i"), ("a", "sub"),
        (". Model ", None), ("cotracker3_offline", "c"),
        (" dijalankan mundur dari titik jangkar, lalu lintasan baliknya dibalik kembali sejajar waktu asli. Untuk setiap bingkai valid ", None),
        ("t", "i"), (" ∈ [", None), ("t", "i"), ("q", "sub"), (", ", None), ("t", "i"), ("a", "sub"),
        ("], dihitung jarak siklus Euclidean (skala 256×256) serta ", None),
        ("galat pulang ke kueri", "b"), (" (", None), ("anchor return error", "i"),
        (") pada bingkai kueri ", None), ("t", "i"), ("q", "sub"), (":", None),
    ])

    add_equation(doc, ["dt = ‖Pfwd,t − Pbwd,t‖2", "dtq = ‖Pfwd,tq − Pbwd,tq‖2"], "1")

    add_rich_paragraph(doc, [
        ("Besaran ", None), ("d", "i"), ("tq", "sub"),
        (" berfungsi sebagai pemeriksaan reliabilitas jangkar tanpa GT: karena posisi kueri di ", None),
        ("t", "i"), ("q", "sub"),
        (" dijamin terlihat dan eksak, lintasan balik dari jangkar yang bebas ", None),
        ("drift", "i"), (" seharusnya kembali mendekati titik kueri (", None), ("d", "i"), ("tq", "sub"),
        (" kecil), sedangkan jangkar yang bergeser akan meleset jauh saat pulang ke ", None), ("t", "i"), ("q", "sub"), (".", None),
    ])

    add_rich_paragraph(doc, [
        ("Ketiga, kami membandingkan aturan keputusan keterlihatan berikut pada lintasan maju yang sama: (a) ", None),
        ("Baseline asli", "b"), (" (", None), ("v > 0,90", "c"), ("); (b) ", None),
        ("Pembanding murah kalibrasi ambang", "b"), (" (tanpa uji balik, biaya 1,00×) menggunakan ", None),
        ("v > τv", "c"), (" dan ", None), ("v·c > τvc", "c"), ("; (c) ", None),
        ("Aturan 1-Bingkai", "b"), (" (mengubah ", None), ("visible → occluded", "i"),
        (" tiap kali ", None), ("d", "i"), ("t", "sub"), (" > τ pada satu bingkai); (d) ", None),
        ("Aturan 2-Bingkai Berturut-turut", "b"), (" (mengubah hanya pada deretan minimal dua bingkai berturut-turut dengan ", None),
        ("d", "i"), ("t", "sub"), (" > τ, revisi dimulai sejak bingkai pertama dalam deretan); (e) ", None),
        ("Jangkar Stabil + Gating/Abstention", "b"),
        (" yang mempertahankan status semula kecuali jangkar stabil valid, ", None), ("d", "i"), ("tq", "sub"),
        (" ≤ τ", None), ("ret", "sub"), (", deretan ≥ 2 bingkai ", None), ("d", "i"), ("t", "sub"),
        (" > τ terpenuhi, dan bukti lokal mendukung (", None), ("v·c < γvc", "c"),
        ("); serta (f) ", None), ("Uji Balik Selektif Hemat Biaya", "b"),
        (" yang hanya menjalankan pelacakan mundur pada ", None), ("track", "i"),
        (" yang memiliki setidaknya satu bingkai terlihat meragukan (", None), ("v·c < γvc", "c"),
        ("), dan melewati seluruh ", None), ("backward pass", "i"),
        (" bila tidak ada ", None), ("track", "i"), (" meragukan pada video tersebut.", None),
    ])

    add_subsection_heading(doc, "C. Data, Pembagian Data, dan Pemecahan Kondisi Oklusi")
    add_rich_paragraph(doc, [
        ("Evaluasi menggunakan ", None), ("benchmark", "i"),
        (" video nyata TAP-Vid DAVIS [2], [3] (30 video asal DAVIS 2017 [3] dengan anotasi titik dan protokol TAP-Vid [2]) yang diubah ukurannya ke 256×256 piksel dengan protokol ", None),
        ("first query", "i"),
        (" (kueri diambil pada bingkai pertama titik terlihat; evaluasi dilakukan pada seluruh bingkai ", None),
        ("t > t", "i"), ("q", None),
        ("). Untuk mencegah kebocoran data, 30 video dibagi deterministik (", None), ("seed=42", "c"),
        (") pada level video menjadi ", None), ("10 video validasi", "b"),
        (" (235 ", None), ("track", "i"), (", 616 bingkai: ", None),
        ("car-roundabout, car-shadow, dogs-jump, drift-chicane, drift-straight, gold-fish, horsejump-high, lab-coat, mbike-trick, pigs", "c"),
        (") khusus untuk audit jangkar serta kalibrasi seluruh ambang, dan ", None), ("20 video uji terpisah", "b"),
        (" (415 ", None), ("track", "i"), (", 1.383 bingkai: ", None),
        ("bike-packing, blackswan, bmx-trees, breakdance, camel, cows, dance-twirl, dog, goat, india, judo, kite-surf, libby, loading, motocross-jump, paragliding-launch, parkour, scooter-black, shooting, soapbox", "c"),
        (") yang baru dibuka pada evaluasi akhir Tahap 3. Selain agregat, hasil data uji dipecah ke tiga kondisi oklusi GT: ", None),
        ("oklusi singkat", "b"), (" (durasi 1–5 bingkai; 250 segmen, 633 bingkai), ", None),
        ("oklusi panjang", "b"), (" (durasi ≥ 6 bingkai; 261 segmen, 5.429 bingkai), serta ", None),
        ("kondisi kemunculan kembali (reappearance)", "b"),
        (" yang mencakup segmen oklusi sebelum muncul kembali (3.027 bingkai), oklusi terminal hingga akhir klip (3.035 bingkai), dan bingkai terlihat pasca-muncul-kembali (4.958 bingkai).", None),
    ])

    add_subsection_heading(doc, "D. Metrik Evaluasi, Ketidakpastian, dan Pengaturan Reprodusibilitas")
    add_rich_paragraph(doc, [
        ("Kinerja diukur memakai metrik standar TAP-Vid [2] pada skala 256×256: AJ (ambang {1, 2, 4, 8, 16} px), OA, dan δ", None),
        ("vis", "sup"), ("avg", "sub"),
        (" (memastikan koordinat maju tidak berubah). Untuk membaca perilaku oklusi secara utuh, kami melaporkan ", None),
        ("Occlusion Precision", "i"), (" (Occ-P), ", None), ("Occlusion Recall", "i"),
        (" (Occ-R), ", None), ("Occ-F1", "i"), (" (kelas positif = tertutup), laju ", None),
        ("False Occlusion", "i"), (" (FO, proporsi bingkai GT-terlihat yang salah dinyatakan tertutup), jumlah ", None),
        ("flip", "i"), (" benar vs salah, serta persentase ", None), ("track", "i"),
        (" yang mengalami ", None), ("false occlusion", "i"),
        (". Ketidakpastian selisih ΔAJ dan ΔOA terhadap ", None), ("baseline", "i"),
        (" dihitung menggunakan ", None), ("bootstrap", "i"),
        (" berpasangan per video (10.000 ", None), ("resample", "i"),
        (", ", None), ("seed=42", "c"), (", interval kepercayaan 95%) [7]. Biaya komputasi diukur pada GPU yang sama untuk seluruh metode (setelah ", None),
        ("warmup", "i"), (" CUDA) berupa waktu/video, ms/bingkai, tambahan waktu per video, rasio ", None),
        ("overhead", "i"), (", dan persentase ", None), ("track", "i"),
        (" yang dilacak balik. Rincian lingkungan eksperimen dirangkum pada Tabel I.", None),
    ])

    # TABEL I (fits neatly in single column!)
    add_table_caption(doc, "TABEL I", "Pengaturan Lingkungan dan Protokol Eksperimen")
    add_styled_table(
        doc,
        headers=["Komponen", "Spesifikasi"],
        rows=[
            ["Perangkat Keras", f"{env['gpu_name']} (8 GB VRAM)"],
            ["Perangkat Lunak", f"Python {env['python']}, PyTorch {env['torch']}, CUDA {env['cuda_version']}"],
            ["Repositori & Commit", f"facebookresearch/co-tracker ({env['cotracker_commit']})"],
            ["Kode Tim / Paket", "github.com/dzkyzw/cotracker3-fb-visibility-p13 & ZIP akhir"],
            ["Model & Bobot", "cotracker3_offline (scaled_offline.pth resmi)"],
            ["Pembagian Data", "TAP-Vid DAVIS: 10 val (616 f) / 20 uji (1.383 f), seed=42"],
            ["Resolusi & Protokol", "256×256 piksel, first query, evaluasi luring (offline)"],
            ["Perintah Reproduksi", "python run_p13_experiments.py --val_count 10 --seed 42"],
        ],
        col_widths_in=[1.18, 2.24],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=7.4,
    )

    # =========================================================================
    # III. HASIL
    # =========================================================================
    add_section_heading(doc, "III. HASIL")

    add_subsection_heading(doc, "A. Revisi Tahap 2: Audit Lokasi Jangkar dan Kalibrasi Validasi")
    a5 = val["anchor_audit_summary_tau5"]
    a16 = val["anchor_audit_summary_tau16"]
    add_rich_paragraph(doc, [
        ("Pada 10 video validasi (235 ", None), ("track", "i"), (", 616 bingkai), ", None),
        ("baseline", "i"), (" ", None), ("cotracker3_offline", "c"),
        (" mereproduksi tepat angka Tahap 2: AJ = ", None), (fmt_id(val["baseline"]["AJ"]) + "%", "b"),
        (", OA = ", None), (fmt_id(val["baseline"]["OA"]) + "%", "b"),
        (", dan δ", None), ("vis", "sup"), ("avg", "sub"), (" = ", None), (fmt_id(val["baseline"]["delta_vis_avg"]) + "%", "b"),
        (", dengan rata-rata waktu inferensi 5,852 detik/video (95,00 ms/bingkai pada RTX 4060). Audit per ", None),
        ("track", "i"), (" (Tabel II dan Gambar 1) mengungkap penyebab utama degradasi uji balik: dari 232 ", None),
        ("track", "i"), (" berjangkar valid pada strategi ", None), ("Jangkar Lama", "i"),
        (", sebanyak ", None), ("24 jangkar (10,34%) sebenarnya sudah tertutup menurut GT", "b"),
        (". Kedua kelompok jangkar ini terpisah tajam oleh fitur reliabilitas tanpa GT: jangkar yang benar-benar terlihat memiliki panjang segmen stabil rata-rata 18,42 bingkai dan galat pulang ke kueri ", None),
        ("d", "i"), ("tq", "sub"), (" = 1,45 piksel, sedangkan jangkar yang tertutup hanya bertahan 4,29 bingkai stabil dengan ", None),
        ("d", "i"), ("tq", "sub"), (" = 5,86 piksel (4,05× lebih besar). Dampaknya sangat nyata: pada τ = 16 piksel, ", None),
        ("56 dari 62 (90,3%) false occlusion", "b"),
        (" pada jangkar lama berasal langsung dari 24 jangkar tertutup tersebut.", None),
    ])

    add_rich_paragraph(doc, [
        ("Beralih ke ", None), ("Jangkar Stabil", "b"),
        (" meningkatkan kemurnian jangkar GT-terlihat dari 89,66% menjadi ", None), ("94,93%", "b"),
        (" (memangkas jangkar tertutup lebih dari separuhnya: 24 → 11), menurunkan rata-rata jarak FB pada bingkai terlihat (1,61 → 1,28 piksel), dan memangkas ", None),
        ("false occlusion", "i"), (" pada τ = 5 piksel sebesar 38,1% (533 → 330 bingkai). Namun, hasil diagnostik ", None),
        ("Jangkar Oracle", "b"),
        (" pada validasi langsung menunjukkan fakta penting: meski 100% jangkar berada pada bingkai GT-terlihat, ", None),
        ("Oracle-Maju", "i"), (" tetap menghasilkan 1.193 ", None), ("false occlusion", "i"),
        (" (τ = 5 px) dan 328 ", None), ("false occlusion", "i"),
        (" (τ = 16 px) dengan ", None), ("d", "i"), ("tq", "sub"),
        (" rata-rata 6,81 piksel, karena bingkai terakhir GT-terlihat sering terjadi sesaat sebelum titik menghilang atau pasca-deformasi berat di mana pelacakan mundur mengakumulasi ", None),
        ("drift", "i"), (".", None),
    ])

    # Switch to 1-column temporarily for wide Table II + Figure 1 + Table III
    switch_columns(doc, num_cols=1)

    add_table_caption(doc, "TABEL II", "Ringkasan Audit Lokasi Jangkar pada 10 Video Validasi (235 Track)")
    add_styled_table(
        doc,
        headers=[
            "Strategi Jangkar",
            "Track Valid",
            "Jangkar GT-Terlihat",
            "Jangkar GT-Tertutup",
            "d_tq (GT-Vis / GT-Occ)",
            "Seg. Stabil (Vis / Occ)",
            "Jarak FB di GT-Vis",
            "Flip Salah (τ=5 / τ=16)",
            "Flip Benar (τ=5 / τ=16)",
        ],
        rows=[
            [
                "Jangkar Lama (Last Visible)",
                f"{a5['last']['valid_anchor_tracks']} ({fmt_id(a5['last']['valid_anchor_pct'])}%)",
                f"{a5['last']['gt_visible_anchors']} ({fmt_id(a5['last']['gt_visible_anchor_pct_of_valid'])}%)",
                f"{a5['last']['gt_occluded_anchors']}",
                f"{fmt_id(a5['last']['mean_return_err_gt_vis_anchor_px'])} / {fmt_id(a5['last']['mean_return_err_gt_occ_anchor_px'])} px",
                f"{fmt_id(a5['last']['mean_seg_len_gt_vis_anchor'])} / {fmt_id(a5['last']['mean_seg_len_gt_occ_anchor'])} f",
                f"{fmt_id(a5['last']['mean_fb_dist_on_gt_vis_px'])} px",
                f"{a5['last']['total_false_occ_flips']} / {a16['last']['total_false_occ_flips']}",
                f"{a5['last']['total_true_occ_flips']} / {a16['last']['total_true_occ_flips']}",
            ],
            [
                "Jangkar Stabil (L=5, v≥0,95, c≥0,80)",
                f"{a5['stable']['valid_anchor_tracks']} ({fmt_id(a5['stable']['valid_anchor_pct'])}%)",
                f"{a5['stable']['gt_visible_anchors']} ({fmt_id(a5['stable']['gt_visible_anchor_pct_of_valid'])}%)",
                f"{a5['stable']['gt_occluded_anchors']}",
                f"{fmt_id(a5['stable']['mean_return_err_gt_vis_anchor_px'])} / {fmt_id(a5['stable']['mean_return_err_gt_occ_anchor_px'])} px",
                f"{fmt_id(a5['stable']['mean_seg_len_gt_vis_anchor'])} / {fmt_id(a5['stable']['mean_seg_len_gt_occ_anchor'])} f",
                f"{fmt_id(a5['stable']['mean_fb_dist_on_gt_vis_px'])} px",
                f"{a5['stable']['total_false_occ_flips']} / {a16['stable']['total_false_occ_flips']}",
                f"{a5['stable']['total_true_occ_flips']} / {a16['stable']['total_true_occ_flips']}",
            ],
            [
                "[Diagnostik] Oracle GT (Koord. Maju)",
                f"{a5['oracle']['valid_anchor_tracks']} (100,00%)",
                f"{a5['oracle']['gt_visible_anchors']} (100,00%)",
                "0",
                f"{fmt_id(a5['oracle']['mean_return_err_gt_vis_anchor_px'])} / — px",
                f"{fmt_id(a5['oracle']['mean_seg_len_gt_vis_anchor'])} / — f",
                f"{fmt_id(a5['oracle']['mean_fb_dist_on_gt_vis_px'])} px",
                f"{a5['oracle']['total_false_occ_flips']} / {a16['oracle']['total_false_occ_flips']}",
                f"{a5['oracle']['total_true_occ_flips']} / {a16['oracle']['total_true_occ_flips']}",
            ],
        ],
        col_widths_in=[1.62, 0.72, 0.78, 0.56, 0.90, 0.78, 0.60, 0.54, 0.52],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 8,
        font_size=7.3,
        highlight_rows={1},
        note_text="Catatan: Data audit lengkap per track (235 baris) tersimpan pada berkas val_anchor_audit_tau5.csv dan val_anchor_audit_tau16.csv di paket kode akhir.",
    )

    add_figure(
        doc,
        OUT_DIR / "fig1_anchor_audit_val.png",
        width_in=6.7,
        label="Gambar 1",
        caption=(
            "Audit reliabilitas jangkar pada 10 video validasi TAP-Vid DAVIS (235 track). "
            "(a) Jangkar lama yang tertutup menurut GT memiliki galat pulang ke kueri (d_tq) 4,05× lebih besar "
            "dan segmen stabil 4,3× lebih pendek dibanding jangkar yang benar-benar terlihat. "
            "(b) Perbandingan jumlah flip salah (false occlusion) lintas strategi; jangkar stabil memangkas galat, "
            "gating menekannya hampir ke nol, sedangkan jangkar Oracle (GT) pun tetap menghasilkan banyak false occlusion."
        ),
    )

    # TABEL III: Kalibrasi Validasi & Hiperparameter Terkunci
    # Ambil baris kunci dari validation
    val_vis70 = [r for r in val["cheap_vis_thr_sweep"] if abs(r["threshold"] - 0.70) < 1e-6][0]
    val_vc70 = [r for r in val["cheap_vc_thr_sweep"] if abs(r["threshold"] - 0.70) < 1e-6][0]
    val_t5 = [r for r in val["fb_threshold_sweep"] if abs(r["tau"] - 5.0) < 1e-6][0]
    val_t16 = [r for r in val["fb_threshold_sweep"] if abs(r["tau"] - 16.0) < 1e-6][0]
    val_sel = val["best_gated_selective"]["summary"]
    val_sel_c = val["best_gated_selective"]["cost"]
    vb = val["baseline"]

    add_table_caption(doc, "TABEL III", "Ringkasan Kalibrasi Pembanding Murah dan Uji Balik pada Subset Validasi (10 Video, 616 Bingkai)")
    add_styled_table(
        doc,
        headers=["Metode / Konfigurasi Validasi", "AJ (%)", "OA (%)", "Occ-P (%)", "Occ-R (%)", "FO (%)", "Biaya / Video"],
        rows=[
            ["Baseline CoTracker3 Asli (vis > 0,90)", fmt_id(vb["AJ"]), fmt_id(vb["OA"]), fmt_id(vb["occ_precision"]), fmt_id(vb["occ_recall"]), fmt_id(vb["false_occ_rate"]), "5,85 s (1,00×)"],
            ["Pembanding Murah: Kalibrasi vis > 0,70", fmt_id(val_vis70["AJ"]), fmt_id(val_vis70["OA"]), fmt_id(val_vis70["occ_precision"]), fmt_id(val_vis70["occ_recall"]), fmt_id(val_vis70["false_occ_rate"]), "5,85 s (1,00×)"],
            ["Pembanding Murah: Kalibrasi vis×conf > 0,70", fmt_id(val_vc70["AJ"]), fmt_id(val_vc70["OA"]), fmt_id(val_vc70["occ_precision"]), fmt_id(val_vc70["occ_recall"]), fmt_id(val_vc70["false_occ_rate"]), "5,85 s (1,00×)"],
            ["Jangkar Lama + 1-Bingkai (τ = 5 px)", fmt_id(val_t5["last_1f"]["AJ"]), fmt_id(val_t5["last_1f"]["OA"]), fmt_id(val_t5["last_1f"]["occ_precision"]), fmt_id(val_t5["last_1f"]["occ_recall"]), fmt_id(val_t5["last_1f"]["false_occ_rate"]), "12,08 s (2,06×)"],
            ["Jangkar Lama + 2-Bingkai (τ = 5 px)", fmt_id(val_t5["last_2c"]["AJ"]), fmt_id(val_t5["last_2c"]["OA"]), fmt_id(val_t5["last_2c"]["occ_precision"]), fmt_id(val_t5["last_2c"]["occ_recall"]), fmt_id(val_t5["last_2c"]["false_occ_rate"]), "12,08 s (2,06×)"],
            ["Jangkar Lama + 2-Bingkai (τ = 16 px, terbaik Tahap 2)", fmt_id(val_t16["last_2c"]["AJ"]), fmt_id(val_t16["last_2c"]["OA"]), fmt_id(val_t16["last_2c"]["occ_precision"]), fmt_id(val_t16["last_2c"]["occ_recall"]), fmt_id(val_t16["last_2c"]["false_occ_rate"]), "12,08 s (2,06×)"],
            ["Jangkar Stabil + 2-Bingkai (τ = 16 px)", fmt_id(val_t16["stable_2c"]["AJ"]), fmt_id(val_t16["stable_2c"]["OA"]), fmt_id(val_t16["stable_2c"]["occ_precision"]), fmt_id(val_t16["stable_2c"]["occ_recall"]), fmt_id(val_t16["stable_2c"]["false_occ_rate"]), "12,12 s (2,07×)"],
            ["Jangkar Stabil + Gating Selektif (τ=5, d_tq≤2, vc<0,85)", fmt_id(val_sel["AJ"]), fmt_id(val_sel["OA"]), fmt_id(val_sel["occ_precision"]), fmt_id(val_sel["occ_recall"]), fmt_id(val_sel["false_occ_rate"]), f"{fmt_id(val_sel_c['mean_total_sec_per_video'])} s ({fmt_id(val_sel_c['overhead_ratio'])}×, 8,9% trk)"],
            ["[Diagnostik] Oracle GT (Koord. Maju, τ = 16 px)", fmt_id(val_t16["oracle_fwd_2c"]["AJ"]), fmt_id(val_t16["oracle_fwd_2c"]["OA"]), fmt_id(val_t16["oracle_fwd_2c"]["occ_precision"]), fmt_id(val_t16["oracle_fwd_2c"]["occ_recall"]), fmt_id(val_t16["oracle_fwd_2c"]["false_occ_rate"]), "12,08 s (2,06×)"],
        ],
        col_widths_in=[2.65, 0.56, 0.56, 0.64, 0.64, 0.56, 1.41],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 6,
        font_size=7.4,
        highlight_rows={1, 2},
        bold_rows={2},
        note_text="Catatan: Nilai δ_vis_avg identik 80,03% pada seluruh baris validasi. Seluruh ambang terbaik (vis > 0,70; vis×conf > 0,70; τ = 16 px untuk jangkar lama/stabil/oracle; serta τ = 5 px, d_tq ≤ 2 px, vis×conf < 0,85 untuk gating selektif) dikunci sepenuhnya sebelum membuka 20 video uji.",
    )

    # Kembali ke 2 kolom untuk narasi Hasil B
    switch_columns(doc, num_cols=2)

    add_subsection_heading(doc, "B. Hasil Evaluasi Final pada Subset Uji Terpisah (20 Video)")
    add_rich_paragraph(doc, [
        ("Seluruh konfigurasi yang telah dikunci dari validasi dievaluasi pada ", None),
        ("20 video uji terpisah", "b"), (" (415 ", None), ("track", "i"),
        (", 1.383 bingkai) dengan protokol ", None), ("first query", "i"),
        (" dan rentang evaluasi yang identik. Ringkasan lengkap disajikan pada ", None),
        ("Tabel IV", "b"), (" dan ", None), ("Gambar 2", "b"),
        (". Pada seluruh metode, nilai δ", None), ("vis", "sup"), ("avg", "sub"),
        (" tepat sama (", None), ("75,60%", "b"),
        ("), memverifikasi bahwa koordinat lintasan maju tidak pernah diubah dan seluruh selisih AJ maupun OA bersumber murni dari keputusan status keterlihatan.", None),
    ])

    add_rich_paragraph(doc, [
        ("Terdapat empat temuan utama pada data uji. ", None),
        ("Pertama", "b"), (", ", None), ("baseline", "i"), (" ", None), ("cotracker3_offline", "c"),
        (" mencapai AJ 65,91% dan OA 86,51% dengan ", None), ("Occlusion Recall", "i"),
        (" sangat tinggi (92,56%), tetapi ", None), ("Occlusion Precision", "i"),
        (" rendah (63,04%) dan ", None), ("False Occlusion Rate", "i"),
        (" sebesar 17,53% (52,0% ", None), ("track", "i"),
        (" mengalami minimal satu ", None), ("false occlusion", "i"),
        ("). Akibatnya, ", None), ("pembanding murah", "b"),
        (" berupa kalibrasi ambang bawaan tanpa uji balik (biaya 1,00×) langsung mendongkrak kinerja secara signifikan secara statistik: ", None),
        ("vis > 0,70", "c"), (" mencapai ", None), ("AJ 69,34% (ΔAJ +3,43%, 95% CI [+1,95; +5,08])", "b"),
        (" dan ", None), ("OA 90,55% (ΔOA +4,04%, 95% CI [+2,23; +6,31])", "b"),
        (" dengan menurunkan FO hampir separuhnya ke 9,00% (30,6% ", None), ("track", "i"),
        ("), unggul pada 19 dari 20 video uji. Kalibrasi ", None), ("vis×conf > 0,70", "c"),
        (" mencatat AJ tertinggi ", None), ("69,36% (ΔAJ +3,45%, 95% CI [+2,18; +4,87])", "b"),
        (" pada biaya 1,00× yang sama.", None),
    ])

    add_rich_paragraph(doc, [
        ("Kedua", "b"), (", pada mekanisme uji balik ", None), ("Jangkar Lama", "i"),
        (", aturan 2-bingkai berturut-turut memang sedikit lebih baik dibanding 1-bingkai (pada τ = 5 px: AJ 61,94% vs 61,87%, menyaring 18 ", None),
        ("false occlusion", "i"),
        (" sesaat), namun keduanya tetap menurunkan kinerja secara signifikan di bawah ", None),
        ("baseline", "i"), (" baik pada τ = 5 px (ΔAJ −3,97%, 1.199 ", None),
        ("flip", "i"), (" salah vs 124 benar) maupun τ = 16 px (AJ 64,98%, ΔAJ −0,93%, 95% CI [−1,57; −0,36], 260 ", None),
        ("flip", "i"), (" salah vs 11 benar) dengan biaya 2,04× (21,31 detik/video).", None),
    ])

    add_rich_paragraph(doc, [
        ("Ketiga", "b"), (", perbaikan pemilihan jangkar dan ", None), ("gating", "i"),
        (" bekerja sesuai rancangan: ", None), ("Jangkar Stabil", "b"),
        (" meningkatkan kemurnian jangkar GT-terlihat pada data uji dari 91,29% menjadi 93,82%, memangkas ", None),
        ("flip", "i"), (" salah sebesar ", None), ("52,7%", "b"),
        (" (260 → 123 bingkai; ", None), ("track", "i"),
        (" terdampak ", None), ("false flip", "i"), (" turun dari 18 → 8), serta mengurangi penurunan AJ hampir separuhnya (−0,93% → −0,49%). Menambahkan ", None),
        ("Gating/Abstention", "b"), (" (", None), ("d", "i"), ("tq", "sub"),
        (" ≤ 2,0 px dan ", None), ("vis×conf < 0,85", "c"),
        (") meniadakan 100% ", None), ("false occlusion", "i"),
        (" baru (0 ", None), ("flip", "i"), (" salah, AJ 65,91%, OA 86,51%). Ketika dijalankan secara ", None),
        ("Selektif", "b"),
        (", hanya ", None), ("10,36% track (43/415)", "b"),
        (" yang dilacak balik—8 dari 20 video uji tidak menjalankan ", None), ("backward pass", "i"),
        (" sama sekali (0,00 detik tambahan)—sehingga waktu ekstra turun 54,4% dari +10,87 menjadi +4,96 detik/video (rasio ", None),
        ("overhead", "i"), (" turun dari 2,04× ke ", None), ("1,47×", "b"), (").", None),
    ])

    add_rich_paragraph(doc, [
        ("Keempat", "b"), (", eksperimen diagnostik ", None), ("Jangkar Oracle", "b"),
        (" pada 20 video uji mengonfirmasi temuan validasi: baik ", None), ("Oracle-Maju", "i"),
        (" (AJ 63,71%, ΔAJ −2,20%, 95% CI [−3,57; −1,09], 559 ", None), ("flip", "i"),
        (" salah) maupun ", None), ("Oracle-GT", "i"),
        (" dengan koordinat acuan eksak (AJ 64,34%, ΔAJ −1,56%, 95% CI [−2,88; −0,64], 433 ", None),
        ("flip", "i"), (" salah) tetap menurunkan AJ dan OA di bawah ", None), ("baseline", "i"),
        (". Bahkan ", None), ("Oracle + Gating", "i"),
        (" mencatat 24 ", None), ("flip", "i"), (" yang seluruhnya keliru (0 benar, AJ 65,90%).", None),
    ])

    # Switch to 1-column for Main Table IV + Figure 2
    switch_columns(doc, num_cols=1)

    def _row_t4(key: str, short_lbl: str) -> List[str]:
        m = tm[key]
        s = m["summary"]
        c = m["cost"]
        baj = m["bootstrap_vs_baseline"]["delta_AJ"]
        boa = m["bootstrap_vs_baseline"]["delta_OA"]
        daj_str = "0,00 (ref.)" if key == "baseline" else f"{fmt_id(baj['mean_diff'], signed=True)} [{fmt_id(baj['ci95_low'], signed=True)}; {fmt_id(baj['ci95_high'], signed=True)}]"
        doa_str = "0,00 (ref.)" if key == "baseline" else f"{fmt_id(boa['mean_diff'], signed=True)} [{fmt_id(boa['ci95_low'], signed=True)}; {fmt_id(boa['ci95_high'], signed=True)}]"
        flip_str = "0 / 0" if s["flip_total"] == 0 else f"{s['flip_correct']} / {s['flip_false']}"
        return [
            short_lbl,
            fmt_id(s["AJ"]),
            daj_str,
            fmt_id(s["OA"]),
            doa_str,
            fmt_id(s["occ_precision"]),
            fmt_id(s["occ_recall"]),
            fmt_id(s["false_occ_rate"]),
            flip_str,
            f"{fmt_id(c['mean_total_sec_per_video'], 2)}s ({fmt_id(c['overhead_ratio'])}×)",
            f"{fmt_id(c['processed_tracks_pct'], 1)}%",
        ]

    add_table_caption(doc, "TABEL IV", "Hasil Evaluasi Final pada 20 Video Uji Terpisah TAP-Vid DAVIS (415 Track, 1.383 Bingkai)")
    add_styled_table(
        doc,
        headers=[
            "Metode",
            "AJ (%)",
            "ΔAJ (95% CI)",
            "OA (%)",
            "ΔOA (95% CI)",
            "Occ-P",
            "Occ-R",
            "FO (%)",
            "Flip (Ok/Err)",
            "Waktu (Ovh.)",
            "Trk Bwd",
        ],
        rows=[
            _row_t4("baseline", "Baseline CoTracker3 (vis > 0,90)"),
            _row_t4("cheap_vis_thr", "Murah: Kalibrasi vis > 0,70"),
            _row_t4("cheap_vc_thr", "Murah: Kalibrasi vis×conf > 0,70"),
            _row_t4("last_1f_t5", "Jangkar Lama + 1-Bingkai (τ=5 px)"),
            _row_t4("last_2c_t5", "Jangkar Lama + 2-Bingkai (τ=5 px)"),
            _row_t4("last_1f_val", "Jangkar Lama + 1-Bingkai (τ=16 px)"),
            _row_t4("last_2c_val", "Jangkar Lama + 2-Bingkai (τ=16 px)"),
            _row_t4("stable_2c_val", "Jangkar Stabil + 2-Bingkai (τ=16 px)"),
            _row_t4("stable_gated_full", "Stabil + Gating (Semua Track)"),
            _row_t4("stable_gated_selective", "Stabil + Gating + Selektif"),
            _row_t4("oracle_fwd_2c", "[Diag.] Oracle Koord. Maju (16 px)"),
            _row_t4("oracle_gt_2c", "[Diag.] Oracle Koord. GT (16 px)"),
            _row_t4("oracle_fwd_gated", "[Diag.] Oracle + Gating (5 px)"),
        ],
        col_widths_in=[1.72, 0.42, 0.92, 0.42, 0.92, 0.40, 0.40, 0.40, 0.54, 0.56, 0.34],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 10,
        font_size=6.8,
        highlight_rows={1, 2, 9},
        bold_rows={1, 2},
        note_text=(
            "Catatan: Nilai δ_vis_avg identik 75,60% pada seluruh baris (koordinat lintasan maju tidak diubah). "
            "95% CI dihitung dengan 10.000 bootstrap berpasangan per video (seed=42). Occ-P/Occ-R = Precision/Recall kelas oklusi (%); "
            "FO = False Occlusion Rate (%); Flip (Ok/Err) = jumlah perubahan visible→occluded benar/salah dibanding baseline; "
            "Waktu = rata-rata detik/video pada RTX 4060 (baseline 10,45 s/video, 151,10 ms/bingkai); Trk Bwd = persentase track yang dilacak balik."
        ),
    )

    add_figure(
        doc,
        OUT_DIR / "fig2_test_comparison_cost.png",
        width_in=6.8,
        label="Gambar 2",
        caption=(
            "Perbandingan kinerja dan biaya pada 20 video uji TAP-Vid DAVIS. "
            "(a) Selisih ΔAJ terhadap baseline beserta 95% bootstrap CI per video: hanya kalibrasi ambang murah "
            "yang memberi peningkatan signifikan secara statistik, sedangkan seluruh varian uji balik murni dan oracle "
            "menurunkan AJ. (b) Kurva trade-off akurasi terhadap waktu inferensi per video pada RTX 4060."
        ),
    )

    # Kembali ke 2 kolom untuk Bagian III.C dan III.D
    switch_columns(doc, num_cols=2)

    add_subsection_heading(doc, "C. Pemecahan Kondisi Oklusi (Singkat, Panjang, dan Muncul Kembali)")
    add_rich_paragraph(doc, [
        ("Tabel V dan Gambar 3 membedah kinerja pada berbagai rezim oklusi di 20 video uji. Pada ", None),
        ("oklusi singkat (1–5 bingkai)", "b"),
        (", ", None), ("baseline", "i"), (" memiliki ", None), ("recall", "i"),
        (" 87,05%, lebih rendah dibanding ", None), ("oklusi panjang (≥ 6 bingkai)", "b"),
        (" sebesar 93,20%. Uji balik ", None), ("Jangkar Lama 2-Bingkai", "i"),
        (" memang menaikkan ", None), ("recall", "i"),
        (" oklusi singkat menjadi 89,73% (τ = 5 px) dan 88,15% (τ = 16 px), serta ", None),
        ("recall", "i"), (" oklusi panjang menjadi 95,17% (τ = 5 px). Namun, temuan paling mencolok muncul pada kondisi ", None),
        ("pasca-muncul-kembali (post-reappearance visible, 4.958 bingkai)", "b"),
        (": ", None), ("baseline", "i"), (" ", None), ("cotracker3_offline", "c"),
        (" hanya mencapai akurasi terlihat ", None), ("66,36%", "b"),
        (" (artinya ", None), ("33,64% bingkai terlihat setelah objek muncul kembali tetap keliru dianggap tertutup!", "b"),
        ("). Karena uji balik bersifat satu arah (", None), ("visible → occluded", "i"),
        ("), ia justru memperburuk akurasi pasca-muncul-kembali menjadi 63,70% (τ = 5 px) dan 65,67% (τ = 16 px). Sebaliknya, melonggarkan ambang bawaan (", None),
        ("vis > 0,70", "c"), (") langsung memulihkan akurasi terlihat pasca-muncul-kembali sebesar ", None),
        ("+10,81 poin persentase", "b"), (" menjadi ", None), ("77,17%", "b"),
        (", jauh melampaui penurunan moderat pada ", None), ("recall", "i"), (" oklusi.", None),
    ])

    add_subsection_heading(doc, "D. Contoh Kasus Berhasil, Penyelamatan Anchor Drift, dan Kasus Gagal")
    add_rich_paragraph(doc, [
        ("Gambar 4 menampilkan tiga kasus konkret dari subset uji yang menjelaskan perilaku metode secara menyeluruh:", None),
    ])
    add_rich_paragraph(doc, [
        ("1) Kasus Berhasil (parkour, Titik #18, t", "b"), ("q", "sub"), (" = 45): ", "b"),
        ("objek sempat tertutup singkat pada bingkai 47–49 ketika ", None), ("baseline", "i"),
        (" masih memprediksinya terlihat. Dengan jangkar di bingkai 92, jarak siklus melonjak melampaui τ = 16 px tepat pada segmen oklusi tersebut sehingga aturan 2-bingkai memperbaiki 3 bingkai tertutup dengan hanya 1 ", None),
        ("flip", "i"), (" salah, menaikkan AJ video ", None), ("parkour", "c"),
        (" dari 25,61% ke 25,63% (satu-satunya video uji di mana jangkar lama unggul tipis atas ", None),
        ("baseline", "i"), ("). Pada kategori pembanding murah, kalibrasi ", None),
        ("vis > 0,70", "c"), (" memberi lonjakan terbesar pada ", None), ("paragliding-launch", "c"),
        (" (AJ 47,24% → 59,89%, +12,65) dan ", None), ("dog", "c"),
        (" (AJ 52,86% → 64,28%, +11,42) karena memulihkan status terlihat pasca-oklusi.", None),
    ], first_line_indent=0.12)

    add_rich_paragraph(doc, [
        ("2) Penyelamatan Anchor Drift (scooter-black, Titik #22, t", "b"), ("q", "sub"), (" = 0): ", "b"),
        ("jangkar lama diambil pada bingkai 36 tepat di tepi oklusi ketika posisi sudah bergeser, menghasilkan galat pulang ", None),
        ("d", "i"), ("tq", "sub"), (" = 39,9 px dan memicu ", None), ("34 false occlusion", "b"),
        (" di seluruh segmen awal yang sebenarnya terlihat. Jangkar stabil memindahkan jangkar mundur ke bingkai 32 sehingga kurva jarak FB turun drastis di bawah 10 px (", None),
        ("d", "i"), ("tq", "sub"), (" = 7,4 px), dan bersama ", None), ("gating", "i"),
        (" menekan kesalahan menjadi ", None), ("0 false occlusion", "b"),
        (" (AJ video ", None), ("scooter-black", "c"), (" pulih penuh dari 62,49% ke 65,97%).", None),
    ], first_line_indent=0.12)

    add_rich_paragraph(doc, [
        ("3) Kasus Gagal Cycle Drift (kite-surf, Titik #13, t", "b"), ("q", "sub"), (" = 0): ", "b"),
        ("titik terlihat di seluruh 50 bingkai (0 bingkai oklusi GT) dan jangkar di bingkai 49 ", None),
        ("benar-benar terlihat menurut GT", "b"),
        (". Namun, gerak cepat di atas ombak menyebabkan lintasan balik menyimpang hingga 170 px (", None),
        ("d", "i"), ("tq", "sub"), (" = 56,0 px pada jangkar lama; 31,0 px pada jangkar stabil), sehingga jangkar lama, jangkar stabil, maupun ", None),
        ("Oracle", "i"), (" sama-sama salah menandai ", None), ("44 dari 49 bingkai terlihat", "b"),
        (" sebagai tertutup (AJ turun 88,42% → 84,99%). Mekanisme ", None), ("gating", "i"),
        (" mendeteksi tingginya ", None), ("d", "i"), ("tq", "sub"),
        (" (> 2 px) dan menyelamatkan seluruh 44 bingkai. Sebagai batas pembanding murah, pada video ", None),
        ("judo", "c"),
        (" (satu-satunya dari 20 video uji yang turun, AJ 67,64% → 65,11%), interaksi cepat dua atlet menimbulkan banyak oklusi mendadak sehingga ambang ", None),
        ("vis > 0,70", "c"), (" terlalu permisif dan menambah ", None), ("false visible", "i"), (".", None),
    ], first_line_indent=0.12)

    # Switch to 1-column for Table V + Figure 3 + Figure 4
    switch_columns(doc, num_cols=1)

    def _row_t5(key: str, lbl: str) -> List[str]:
        rg = tm[key]["regimes"]
        return [
            lbl,
            fmt_id(rg["short_occ"]["occ_recall_pct"]) + "%",
            fmt_id(rg["long_occ"]["occ_recall_pct"]) + "%",
            fmt_id(rg["reappear_occ"]["occ_recall_pct"]) + "%",
            fmt_id(rg["terminal_occ"]["occ_recall_pct"]) + "%",
            fmt_id(rg["post_reappear_vis"]["vis_accuracy_pct"]) + "%",
            fmt_id(rg["post_reappear_vis"]["false_occ_rate_pct"]) + "%",
        ]

    add_table_caption(doc, "TABEL V", "Pemecahan Kinerja Menurut Kondisi Oklusi pada 20 Video Uji TAP-Vid DAVIS")
    add_styled_table(
        doc,
        headers=[
            "Metode",
            "Recall Oklusi Singkat (1–5 f)",
            "Recall Oklusi Panjang (≥6 f)",
            "Recall Oklusi Muncul Kembali",
            "Recall Oklusi Terminal",
            "Akurasi Terlihat Pasca-Muncul",
            "FO Pasca-Muncul",
        ],
        rows=[
            _row_t5("baseline", "Baseline CoTracker3 (vis > 0,90)"),
            _row_t5("cheap_vis_thr", "Murah: Kalibrasi vis > 0,70"),
            _row_t5("cheap_vc_thr", "Murah: Kalibrasi vis×conf > 0,70"),
            _row_t5("last_2c_t5", "Jangkar Lama 2-Bingkai (τ = 5 px)"),
            _row_t5("last_2c_val", "Jangkar Lama 2-Bingkai (τ = 16 px)"),
            _row_t5("stable_2c_val", "Jangkar Stabil 2-Bingkai (τ = 16 px)"),
            _row_t5("stable_gated_selective", "Stabil + Gating Selektif"),
            _row_t5("oracle_fwd_2c", "[Diag.] Oracle Koord. Maju (τ = 16 px)"),
        ],
        col_widths_in=[2.02, 0.84, 0.84, 0.86, 0.80, 0.88, 0.78],
        col_aligns=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 6,
        font_size=7.3,
        highlight_rows={1},
        note_text="Catatan: Jumlah sampel pada 20 video uji: oklusi singkat = 250 segmen (633 bingkai); oklusi panjang = 261 segmen (5.429 bingkai); oklusi sebelum muncul kembali = 3.027 bingkai; oklusi terminal = 3.035 bingkai; terlihat pasca-muncul-kembali = 4.958 bingkai.",
    )

    add_figure(
        doc,
        OUT_DIR / "fig3_occlusion_regimes.png",
        width_in=6.7,
        label="Gambar 3",
        caption=(
            "Perbandingan kinerja pada empat rezim oklusi di 20 video uji TAP-Vid DAVIS. "
            "Baseline CoTracker3 sudah mencapai recall tinggi pada oklusi panjang (93,2%) namun memiliki akurasi terlihat "
            "pasca-kemunculan kembali yang rendah (66,4%). Kalibrasi ambang murah (vis > 0,70) memulihkan akurasi "
            "pasca-muncul-kembali menjadi 77,2%."
        ),
    )

    add_figure(
        doc,
        OUT_DIR / "fig4_qualitative_cases.png",
        width_in=5.8,
        label="Gambar 4",
        caption=(
            "Studi kasus kualitatif pada 20 video uji TAP-Vid DAVIS (τ = 16 px). "
            "Kasus A (parkour #18): uji balik menangkap 3 bingkai oklusi yang terlewat baseline. "
            "Kasus B (scooter-black #22): jangkar stabil memindahkan jangkar dari t=36 ke t=32 dan bersama gating "
            "menghapus seluruh 34 false occlusion. "
            "Kasus C (kite-surf #13): meski jangkar di t=49 benar-benar terlihat menurut GT, cycle drift tetap memicu "
            "44 false occlusion pada seluruh varian non-gated, namun ditolak aman oleh gating d_tq ≤ 2 px."
        ),
    )

    # Kembali ke 2 kolom untuk Pembahasan, Kesimpulan, Kontribusi, Daftar Pustaka
    switch_columns(doc, num_cols=2)

    # =========================================================================
    # IV. PEMBAHASAN
    # =========================================================================
    add_section_heading(doc, "IV. PEMBAHASAN")

    add_subsection_heading(doc, "A. Akar Kegagalan: Reliabilitas Jangkar vs Kecocokan Jarak Siklus")
    add_rich_paragraph(doc, [
        ("Eksperimen diagnostik jangkar ", None), ("oracle", "i"),
        (" memberi jawaban yang tegas terhadap pertanyaan inti: jika jangkar ", None), ("oracle", "i"),
        (" memperbaiki AJ sementara jangkar prediksi tidak, maka masalahnya murni pada pemilihan jangkar; sebaliknya, jika keduanya menurunkan AJ, maka jarak siklus itu sendiri tidak memadai untuk memisahkan oklusi dari ", None),
        ("drift", "i"),
        (". Hasil kami pada validasi dan 20 video uji menunjukkan ", None), ("dua faktor simultan", "b"),
        (". Pertama, reliabilitas jangkar memang berpengaruh nyata—terbukti dari ", None),
        ("Jangkar Stabil", "i"), (" yang memangkas ", None), ("false flip", "i"),
        (" sebesar 52,7% (260 → 123) pada data uji dan memulihkan penuh video seperti ", None),
        ("scooter-black", "c"), (" serta ", None), ("libby", "c"),
        (". Kedua, karena ", None), ("Oracle-Maju", "i"), (" (−2,20% AJ) dan ", None), ("Oracle-GT", "i"),
        (" (−1,56% AJ) tetap menurunkan skor secara signifikan, ", None),
        ("jarak siklus satu arah secara fundamental mencampuradukkan tracking drift dua arah dengan oklusi", "b"),
        (", khususnya pada titik dengan gerak cepat, deformasi, atau rentang temporal panjang seperti ", None),
        ("kite-surf", "c"), (" Titik #13. Menariknya, skor ", None), ("Oracle", "i"),
        (" justru lebih rendah dari ", None), ("Jangkar Stabil", "i"),
        (" karena ", None), ("Oracle", "i"),
        (" memaksa pelacakan balik dari bingkai terakhir GT-terlihat bahkan pada titik yang sudah kabur atau hampir hilang—titik yang secara bijak dihindari oleh filter kestabilan ", None),
        ("confidence", "i"), (" dan gerak lokal.", None),
    ])

    add_subsection_heading(doc, "B. Asimetri Ambang Bawaan dan Keunggulan Pembanding Murah")
    add_rich_paragraph(doc, [
        ("Mengapa pembanding murah kalibrasi ambang (", None), ("vis > 0,70", "c"),
        (" atau ", None), ("vis×conf > 0,70", "c"),
        (") mampu unggul +3,43 hingga +3,45 poin AJ dengan 95% CI positif ketat? Penyebabnya adalah ", None),
        ("asimetri operasional CoTrackerPredictor", "b"),
        (". Ambang bawaan ", None), ("thr = 0,90", "c"),
        (" membuat model sangat agresif menandai oklusi (Occ-R 92,56%, FO 17,53%, dan FO pasca-muncul-kembali 33,64%). Pada titik operasi ini, ruang perbaikan untuk aturan satu arah (", None),
        ("visible → occluded", "i"),
        (") sangat sempit—hanya 7,44% bingkai tertutup yang belum tertangkap—sedangkan risiko menciptakan ", None),
        ("false occlusion", "i"),
        (" baru jauh lebih besar. Mengkalibrasi ambang ke 0,70 (atau memasukkan skor ", None),
        ("confidence", "i"), (" yang selama ini terbuang pada ", None), ("CoTrackerPredictor", "c"),
        (") langsung menyeimbangkan ", None), ("precision–recall", "i"),
        (" oklusi (Occ-F1 naik dari 75,00% → 79,47%) pada biaya inferensi nol.", None),
    ])

    add_subsection_heading(doc, "C. Analisis Biaya Komputasi dan Perilaku Uji Balik Selektif")
    add_rich_paragraph(doc, [
        ("Pelacakan balik penuh menggandakan waktu inferensi menjadi 2,04× (10,45 → 21,31 detik/video; 151,10 → 308,23 ms/bingkai). Pendekatan ", None),
        ("Uji Balik Selektif", "b"),
        (" hanya memproses ", None), ("10,36% track", "b"),
        (" pada data uji (43/415) dan memangkas tambahan waktu komputasi sebesar ", None), ("54,4%", "b"),
        (" (+10,87 → +4,96 detik/video; ", None), ("overhead", "i"),
        (" 1,47×). Pengamatan arsitektural penting muncul di sini: mengapa pemangkasan ~90% ", None),
        ("track", "i"),
        (" hanya memangkas 54,4% waktu ekstra? Karena ", None), ("cotracker3_offline", "c"),
        (" tetap harus mengekstraksi peta fitur konvolusional (", None), ("fnet", "c"),
        (") atas seluruh bingkai video terbalik selama minimal satu ", None), ("track", "i"),
        (" terpilih pada video tersebut; penghematan penuh (0,00 detik) hanya tercapai ketika seluruh ", None),
        ("track", "i"),
        (" pada suatu video lolos ambang keyakinan (terjadi pada 8 dari 20 video uji). Secara praktis, pada penerapan produksi, penggunaan ulang peta fitur maju yang dibalik secara temporal (", None),
        ("feature-map flipping", "i"),
        (") dapat menekan biaya pelacakan balik selektif jauh lebih rendah lagi.", None),
    ])

    add_subsection_heading(doc, "D. Keterbatasan Penelitian")
    add_rich_paragraph(doc, [
        ("Penelitian ini memiliki empat keterbatasan yang perlu dicatat. Pertama, pengujian bersifat luring (", None),
        ("offline", "i"),
        (") karena pelacakan mundur memanfaatkan bingkai masa depan, sehingga belum langsung berlaku pada mode ", None),
        ("streaming/online", "i"),
        (". Kedua, evaluasi difokuskan pada satu ", None), ("benchmark", "i"),
        (" video nyata (TAP-Vid DAVIS, 30 video) dan satu ", None), ("checkpoint", "i"),
        (" (", None), ("cotracker3_offline", "c"),
        ("), sehingga generalisasi lintas pelacak (misalnya CoTracker3 online atau TAPIR) dan dataset lain (TAP-Vid Kinetics/RGB-Stacking) masih perlu diuji pada riset lanjutan. Ketiga, aturan koreksi uji balik paket P13 bersifat satu arah (", None),
        ("visible → occluded", "i"),
        (") sehingga tidak dapat memperbaiki ", None), ("false occlusion", "i"),
        (" yang justru menjadi galat dominan pasca-kemunculan kembali. Keempat, mekanisme ", None),
        ("gating", "i"),
        (" yang dioptimasi pada validasi bersikap sangat konservatif hingga menolak seluruh ", None),
        ("flip", "i"),
        (" pada data uji; hal ini aman menjaga AJ, tetapi menunjukkan bahwa pada ambang ", None),
        ("baseline", "i"),
        (" 0,90 hampir tidak ada kandidat perubahan satu arah yang menguntungkan secara neto.", None),
    ])

    # =========================================================================
    # V. KESIMPULAN
    # =========================================================================
    add_section_heading(doc, "V. KESIMPULAN")
    add_rich_paragraph(doc, [
        ("Berdasarkan evaluasi menyeluruh pada 10 video validasi dan 20 video uji terpisah TAP-Vid DAVIS dengan protokol ", None),
        ("first query", "i"),
        (" yang adil dan koordinat lintasan maju yang tetap, ", None),
        ("hipotesis bahwa uji balik dua bingkai berturut-turut meningkatkan skor AJ dan OA pada cotracker3_offline ditolak", "b"),
        (". Pada 20 video uji, aturan dua bingkai jangkar lama menurunkan AJ sebesar −0,93% (95% CI [−1,57; −0,36]) dan OA sebesar −1,14% (95% CI [−1,92; −0,45]) pada biaya 2,04×, meskipun tetap konsisten sedikit lebih baik daripada aturan satu bingkai dalam menyaring lonjakan sesaat. Audit lokasi jangkar dan eksperimen diagnostik ", None),
        ("oracle", "i"),
        (" membuktikan bahwa kegagalan ini disebabkan oleh gabungan ", None),
        ("anchor drift", "i"),
        (" (yang dapat dikurangi 52,7% oleh jangkar stabil dan dieliminasi oleh ", None),
        ("gating", "i"), (" selektif berbiaya 1,47×) serta ketidakcocokan jarak siklus satu arah dalam membedakan ", None),
        ("tracking drift", "i"),
        (" dari oklusi di atas ", None), ("baseline", "i"),
        (" yang sudah sangat konservatif (Occ-R 92,56%, FO pasca-muncul-kembali 33,64%). Sebaliknya, kalibrasi sederhana atas ambang ", None),
        ("visibility", "i"), (" bawaan (", None), ("vis > 0,70", "c"),
        (" atau ", None), ("vis×conf > 0,70", "c"),
        (") pada biaya inferensi 1,00× terbukti menjadi solusi praktis yang unggul secara signifikan (+3,43 hingga +3,45 poin AJ; +3,58 hingga +4,04 poin OA pada 19/20 video uji).", None),
    ])

    # =========================================================================
    # KONTRIBUSI ANGGOTA TIM
    # =========================================================================
    add_section_heading(doc, "KONTRIBUSI ANGGOTA TIM")
    add_rich_paragraph(doc, [
        ("Muhammad Dzaky Dzulfahmy Waluyo (245150207111015): ", "b"),
        ("Perancangan modul uji balik modular (", None), ("fb_visibility.py", "c"),
        ("), integrasi ekstraksi skor kontinu ", None), ("visibility/confidence", "i"),
        (" pada ", None), ("cotracker3_offline", "c"),
        (", pengelolaan repositori kode dan petunjuk reproduksi, serta penulisan bagian Metode dan abstrak.", None),
    ], first_line_indent=0.0, space_after=2.5, font_size=8.6)
    add_rich_paragraph(doc, [
        ("Bastian Nevan Baruch (245150207111011): ", "b"),
        ("Eksekusi eksperimen penuh pada GPU (validasi 10 video dan uji 20 video), implementasi audit lokasi jangkar, pembanding kalibrasi ambang murah, uji balik selektif, diagnostik ", None),
        ("oracle", "i"), (", bootstrap per video, pemecahan rezim oklusi, pembuatan grafik analisis, serta penyuntingan akhir naskah IEEE.", None),
    ], first_line_indent=0.0, space_after=2.5, font_size=8.6)
    add_rich_paragraph(doc, [
        ("Ben Jason Maruli Ritonga (245150200111004): ", "b"),
        ("Kajian literatur dan verifikasi rujukan jurnal primer (CoTracker3, TAP-Vid, DAVIS, konsistensi maju–balik), penyusunan Pendahuluan, analisis kasus kualitatif (berhasil, ", None),
        ("anchor drift", "i"), (", dan ", None), ("cycle drift", "i"),
        ("), serta penulisan Pembahasan dan Kesimpulan.", None),
    ], first_line_indent=0.0, space_after=5.0, font_size=8.6)

    # =========================================================================
    # DAFTAR PUSTAKA (Sesuai 6 paper di jurnal_dl_p13.zip + bootstrap [7])
    # =========================================================================
    add_section_heading(doc, "DAFTAR PUSTAKA")

    add_reference(doc, 1, [
        ("N. Karaev, Y. Makarov, J. Wang, N. Neverova, A. Vedaldi, and C. Rupprecht, “CoTracker3: Simpler and better point tracking by pseudo-labeling real videos,” in ", None),
        ("Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)", "i"),
        (", 2025, pp. 6013–6022, doi: 10.1109/ICCV51701.2025.00568.", None),
    ])
    add_reference(doc, 2, [
        ("C. Doersch, A. Gupta, L. Markeeva, A. Recasens, L. Smaira, Y. Aytar, J. Carreira, A. Zisserman, and Y. Yang, “TAP-Vid: A benchmark for tracking any point in a video,” in ", None),
        ("Adv. Neural Inf. Process. Syst. (NeurIPS)", "i"),
        (", vol. 35, 2022, pp. 13610–13626, doi: 10.52202/068431-0989.", None),
    ])
    add_reference(doc, 3, [
        ("F. Perazzi, J. Pont-Tuset, B. McWilliams, L. Van Gool, M. Gross, and A. Sorkine-Hornung, “A benchmark dataset and evaluation methodology for video object segmentation,” in ", None),
        ("Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)", "i"),
        (", 2016, pp. 724–732, doi: 10.1109/CVPR.2016.85.", None),
    ])
    add_reference(doc, 4, [
        ("Z. Kalal, K. Mikolajczyk, and J. Matas, “Forward-backward error: Automatic detection of tracking failures,” in ", None),
        ("Proc. 20th Int. Conf. Pattern Recognit. (ICPR)", "i"),
        (", 2010, pp. 2756–2759, doi: 10.1109/ICPR.2010.675.", None),
    ])
    add_reference(doc, 5, [
        ("X. Wang, A. Jabri, and A. A. Efros, “Learning correspondence from the cycle-consistency of time,” in ", None),
        ("Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)", "i"),
        (", 2019, pp. 2561–2571, doi: 10.1109/CVPR.2019.00267.", None),
    ])
    add_reference(doc, 6, [
        ("S. Meister, J. Hur, and S. Roth, “UnFlow: Unsupervised learning of optical flow with a bidirectional census loss,” in ", None),
        ("Proc. AAAI Conf. Artif. Intell.", "i"),
        (", vol. 32, no. 1, 2018, pp. 7251–7259, doi: 10.1609/aaai.v32i1.12276.", None),
    ])
    add_reference(doc, 7, [
        ("B. Efron and R. J. Tibshirani, ", None),
        ("An Introduction to the Bootstrap", "i"),
        (". New York, NY, USA: Chapman & Hall/CRC, 1993.", None),
    ])

    doc.save(str(DOCX_OUT))
    print(f"DOCX tersimpan: {DOCX_OUT}")

    # Konversi otomatis DOCX -> PDF menggunakan Microsoft Word COM
    ps_script = f"""
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
    $doc = $word.Documents.Open("{str(DOCX_OUT)}")
    $doc.SaveAs([ref]"{str(PDF_OUT)}", [ref]17)
    $doc.Close($false)
}} finally {{
    $word.Quit()
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)
    print(f"PDF tersimpan: {PDF_OUT} ({PDF_OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_paper()
