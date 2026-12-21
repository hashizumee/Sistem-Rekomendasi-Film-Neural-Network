"""Menyusun laporan akhir di atas Template-Laporan-Makalah.docx, lalu mengekspor ke PDF via MS Word.

Struktur mengikuti template: Sampul, Kata Pengantar, Daftar Isi/Gambar/Tabel,
BAB I Pendahuluan, BAB II Landasan Teori, BAB III Pembahasan, BAB IV Penutup,
Daftar Pustaka, Lampiran. Seluruh angka diambil dari outputs/ (hasil eksperimen
yang benar-benar dijalankan).

    python src/build_report.py
"""
import copy
import os

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from common import FIG_DIR, LOG_DIR, OUT_DIR, ROOT, load_json

TEMPLATE = os.path.join(ROOT, "Template-Laporan-Makalah.docx")
REPORT_DIR = os.path.join(ROOT, "laporan")
os.makedirs(REPORT_DIR, exist_ok=True)
DOCX = os.environ.get("REPORT_DOCX") or os.path.join(REPORT_DIR, "Laporan_Kelompok11_Sistem_Rekomendasi_Film.docx")

R = load_json(os.path.join(OUT_DIR, "results.json"))
SEL = load_json(os.path.join(OUT_DIR, "selected_config.json"))
DS = load_json(os.path.join(OUT_DIR, "dataset_stats.json"))
LOGS = {t: load_json(os.path.join(LOG_DIR, f"{t}.json")) for t in
        ["final_gmf", "final_mlp", "final_neumf", "final_neumf_pre"]}
F, NEG = SEL["best_factors"], SEL["best_num_neg"]
T = R["test"]
MAIN = R["main_model"]
TEXT_W = 14.0  # lebar area teks (21 - 4 - 3 cm)


def n(x, d=4):
    """Format angka gaya Indonesia (koma desimal, titik ribuan)."""
    if isinstance(x, int):
        return f"{x:,}".replace(",", ".")
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", ",") + "%"


# ============================================================================ template
doc = Document(TEMPLATE)
body = doc.element.body
children = list(body.iterchildren())
P0 = doc.paragraphs


def set_text(p, text, bold=None):
    """Ganti teks paragraf template dengan tetap memakai format run pertama."""
    runs = p.runs
    runs[0].text = text
    if bold is not None:
        runs[0].bold = bold
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


# --- Sampul
set_text(P0[0], "SISTEM REKOMENDASI FILM MENGGUNAKAN NEURAL NETWORK")
set_text(P0[2], "Kecerdasan Buatan")
set_text(P0[6], "Donny Maulana, S.Kom., M.M.S.I.")
ANGGOTA = [("Muhammad Maulana", "312310475"), ("Arjuna Surya Esha Darmawan", "312310459")]
member = P0[14]
prev = member._p
for _ in ANGGOTA[1:]:
    new = copy.deepcopy(member._p)
    prev.addnext(new)
    prev = new
for p, (nama, nim) in zip(doc.paragraphs[14:14 + len(ANGGOTA)], ANGGOTA):
    # Satu tab dengan tab stop tetap agar kolom NIM sejajar walau panjang nama berbeda
    p.runs[0].text = ""
    p.runs[1].text = nama
    p.runs[2].text = "\t"
    p.runs[3].text = ""
    p.runs[4].text = nim
    p.paragraph_format.left_indent = Cm(1.5)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(10))
P0 = doc.paragraphs
for p in P0[:30]:
    if p.text.startswith("KELAS"):  # baris kelas/kelompok tidak dipakai
        p._p.getparent().remove(p._p)
    elif p.text.strip() == "2025":
        set_text(p, "2026")
P0 = doc.paragraphs

# --- Kata pengantar
kp = [p for p in P0 if p.text.startswith("Puji syukur")][0]
idx = P0.index(kp)
set_text(P0[idx], "Puji syukur kami panjatkan kepada Tuhan Yang Maha Esa, karena atas limpahan rahmat-Nya "
         "kami dapat menyelesaikan laporan project berjudul “Sistem Rekomendasi Film Menggunakan Neural "
         "Network” ini tepat waktu. Laporan ini disusun untuk memenuhi tugas project kelompok mata kuliah "
         "Kecerdasan Buatan dan mendokumentasikan proses perancangan, implementasi, pelatihan, "
         "pengujian, serta evaluasi model Neural Collaborative Filtering pada dataset MovieLens 100K.")
set_text(P0[idx + 1], "Ucapan terima kasih kami sampaikan kepada Bapak Donny Maulana, S.Kom., M.M.S.I. "
         "selaku dosen pengampu mata kuliah Kecerdasan Buatan yang telah memberikan arahan dan pemahaman "
         "dalam penyusunan project ini, serta kepada GroupLens Research, University of Minnesota, yang "
         "menyediakan dataset MovieLens untuk keperluan penelitian.")
set_text(P0[idx + 2], "Kami menyadari bahwa laporan ini masih memiliki kekurangan karena keterbatasan "
         "kami. Oleh karena itu, kami mengharapkan kritik dan saran yang membangun untuk penyempurnaan "
         "laporan ini. Semoga laporan ini bermanfaat bagi semua pihak yang membutuhkan.")
for p in P0[idx:idx + 10]:
    if p.text.startswith("Denpasar"):
        set_text(p, "Bekasi, 21 Desember 2026")
    elif "Kelompok" in p.text:
        set_text(p, "     Kelompok 11")


# --- Daftar gambar / tabel: sisipkan field TOC berdasarkan SEQ caption
def field_paragraph(instr, placeholder):
    p = OxmlElement("w:p")
    r = OxmlElement("w:r")
    for tag, val in (("begin", None), ("instr", instr), ("separate", None), ("text", placeholder), ("end", None)):
        if tag == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = val
        elif tag == "text":
            e = OxmlElement("w:t")
            e.text = val
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
        r.append(e)
    p.append(r)
    return p


for p in P0:
    if p.text in ("DAFTAR ISI", "DAFTAR GAMBAR", "DAFTAR TABEL"):
        p.paragraph_format.page_break_before = True
    if p.text == "DAFTAR GAMBAR":
        p._p.addnext(field_paragraph('TOC \\h \\z \\c "Gambar"', "Perbarui field untuk daftar gambar."))
    elif p.text == "DAFTAR TABEL":
        p._p.addnext(field_paragraph('TOC \\h \\z \\c "Tabel"', "Perbarui field untuk daftar tabel."))

# Daftar isi cukup 2 level (BAB dan subbab) agar ringkas
for e in body.iter(qn("w:instrText")):
    if e.text and "TOC \\o" in e.text:
        e.text = e.text.replace('"1-3"', '"1-2"')

# --- Hapus isi contoh template mulai "BAB I" (section break & sectPr akhir dipertahankan)
start = [p for p in doc.paragraphs if p.text.startswith("BAB I") and p.style.name == "Heading 1"][0]._p
remove, found = [], False
for el in body.iterchildren():
    if el is start:
        found = True
    if found and el.tag != qn("w:sectPr"):
        remove.append(el)
for el in remove:
    body.remove(el)


# ============================================================================ helper isi
def _rich(p, text, size=None):
    """Mendukung *miring* sederhana dengan penanda *...*."""
    for k, part in enumerate(text.split("*")):
        if part:
            r = p.add_run(part)
            r.italic = k % 2 == 1
            if size:
                r.font.size = Pt(size)


def BAB(roman, title):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = True
    p.add_run(f"BAB {roman}")
    p.add_run().add_break()
    p.add_run(title)
    doc.add_paragraph()


def H1(title):
    p = doc.add_paragraph(title, style="Heading 1")
    p.paragraph_format.page_break_before = True
    doc.add_paragraph()


def H2(num, title):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.left_indent = Cm(1)
    p.paragraph_format.first_line_indent = Cm(-1)
    p.paragraph_format.keep_with_next = True
    p.add_run(f"{num}\t{title}")


def H3(num, title):
    p = doc.add_paragraph(style="Heading 3")
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.first_line_indent = Cm(-1.25)
    p.paragraph_format.keep_with_next = True
    p.add_run(f"{num}\t{title}")


def P(text, indent=True, bold_prefix=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.27)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    _rich(p, text)
    return p


def BL(items, numbered=False):
    for k, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.add_run(f"{k}.\t" if numbered else "•\t")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            _rich(p, it[1])
        else:
            _rich(p, it)


def EQ(text, no):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(text).italic = True
    p.add_run(f"\t({no})")


def _seq_caption(kind, text, before=0, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.0
    COUNT[kind] += 1
    r = p.add_run(f"{kind} ")
    r.bold = True
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), f" SEQ {kind} \\* ARABIC ")
    fr = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rpr.append(OxmlElement("w:b"))
    fr.append(rpr)
    t = OxmlElement("w:t")
    t.text = str(COUNT[kind])
    fr.append(t)
    fld.append(fr)
    p._p.append(fld)
    p.add_run(". ").bold = True
    _rich(p, text)
    return p


COUNT = {"Gambar": 0, "Tabel": 0}


def FIG(name, text, width=TEXT_W):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(os.path.join(FIG_DIR, name), width=Cm(min(width, TEXT_W)))
    _seq_caption("Gambar", text, after=10)


def _shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def TABLE(header, rows, text, widths=None, size=10):
    cap = _seq_caption("Tabel", text, before=6, after=4)
    cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in zip(t.rows[0].cells, header):
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(size)
        _shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = ""
            r = c.paragraphs[0].add_run(str(v).replace("*", ""))
            r.font.size = Pt(size)
    for row in t.rows:
        for c in row.cells:
            pf = c.paragraphs[0].paragraph_format
            pf.space_after, pf.line_spacing = Pt(0), 1.0
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
    # Jaga tabel tetap utuh dalam satu halaman (baris tidak terpotong, baris menempel ke baris berikutnya)
    for k, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if k < len(t.rows) - 1:
            for c in row.cells:
                c.paragraphs[0].paragraph_format.keep_with_next = True
    if widths:
        scale = min(1.0, TEXT_W / sum(widths))
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w * scale)
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing = 1.0


def CODE(lines):
    for cmd in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.75)
        r = p.add_run(cmd)
        r.font.name, r.font.size = "Consolas", Pt(9.5)
    doc.add_paragraph()


# ============================================================================ BAB I
t_neu, t_pop, t_gmf, t_mlp = T["NeuMF"], T["Most Popular"], T["GMF"], T["MLP"]
t_pre, t_main = T["NeuMF (pre-trained)"], T[MAIN]
sv = R["seed_variation"]

BAB("I", "PENDAHULUAN")
H2("1.1", "Latar Belakang")
P("Layanan *streaming* film menyediakan ribuan judul sehingga pengguna sering mengalami "
  "*information overload*: terlalu banyak pilihan membuat pengguna sulit menemukan film yang sesuai "
  "selera. Sistem rekomendasi membantu menyaring katalog dengan memprediksi film yang kemungkinan besar "
  "diminati seorang pengguna berdasarkan riwayat interaksinya [6], [15]. Bagi penyedia layanan, "
  "rekomendasi yang relevan meningkatkan keterlibatan pengguna [7], sedangkan bagi pembuat film, "
  "film di luar daftar terpopuler berkesempatan ditemukan oleh penonton yang tepat.")
P("Pendekatan klasik yang banyak dipakai adalah *collaborative filtering* (CF) berbasis *matrix "
  "factorization* (MF), yang merepresentasikan pengguna dan film sebagai vektor laten lalu memodelkan "
  "preferensi sebagai hasil kali titik (*dot product*) kedua vektor [3]. Hasil kali titik bersifat "
  "linear sehingga kemampuannya menangkap pola interaksi yang kompleks terbatas. He dkk. [1] "
  "mengusulkan *Neural Collaborative Filtering* (NCF) yang mengganti atau melengkapi hasil kali titik "
  "dengan jaringan saraf tiruan (*neural network*) sehingga fungsi interaksi pengguna–item dapat "
  "dipelajari langsung dari data.")
P("Berdasarkan hal tersebut, project ini membangun sistem rekomendasi film menggunakan NCF pada "
  "dataset publik MovieLens 100K [2], kemudian mengujinya pada data test yang dipisahkan "
  "sejak awal serta membandingkannya dengan *baseline* sederhana.")
H2("1.2", "Rumusan Masalah")
P("Berdasarkan latar belakang tersebut, rumusan masalah dalam laporan ini adalah sebagai berikut:", indent=False)
BL(["Bagaimana membangun model *neural collaborative filtering* yang mempelajari preferensi pengguna "
    "terhadap film dari data interaksi/rating?",
    "Bagaimana kualitas ranking rekomendasi model tersebut pada data test yang tidak pernah dilihat "
    "saat training, diukur dengan HR@K dan NDCG@K?",
    "Apakah model neural (GMF, MLP, NeuMF) lebih baik daripada *baseline* acak dan rekomendasi film "
    "terpopuler, serta apa keterbatasannya?"], numbered=True)
H2("1.3", "Tujuan Penulisan")
P("Tujuan project dan penulisan laporan ini adalah sebagai berikut:", indent=False)
BL(["Mengimplementasikan model GMF, MLP, dan NeuMF menggunakan *framework* PyTorch.",
    "Melatih model dengan skema pembagian data training–validation–testing yang bebas *data leakage*.",
    "Mengevaluasi kualitas rekomendasi dengan metrik ranking, membandingkannya dengan *baseline*, serta "
    "menganalisis kesalahan dan keterbatasan model.",
    "Menyediakan demonstrasi inferensi berupa rekomendasi Top-N film untuk pengguna tertentu."],
   numbered=True)
H2("1.4", "Batasan Masalah")
BL(["Dataset yang dipakai hanya MovieLens 100K (943 pengguna, 1.682 film, 100.000 rating).",
    "Rating eksplisit diperlakukan sebagai umpan balik implisit: setiap film yang dirating dianggap "
    "pernah ditonton (positif), sesuai pengaturan He dkk. [1].",
    "Model hanya memakai ID pengguna dan ID film; genre dan demografi hanya dipakai untuk analisis.",
    "Sistem tidak menangani pengguna atau film baru (*cold-start*) dan dijalankan secara *offline*."])
H2("1.5", "Manfaat")
BL([("Bagi pengguna, ", "memperoleh daftar film yang relevan tanpa harus menelusuri seluruh katalog."),
    ("Bagi penyedia layanan, ", "menjadi dasar penerapan rekomendasi personal yang lebih baik daripada "
     "daftar film terpopuler yang sama untuk semua orang."),
    ("Bagi mahasiswa, ", "menambah pemahaman praktis tentang penerapan *neural network* dan *embedding* "
     "untuk masalah rekomendasi, mulai dari data hingga evaluasi.")])

# ============================================================================ BAB II
BAB("II", "LANDASAN TEORI")
H2("2.1", "Kecerdasan Buatan, Neural Network, dan Embedding")
P("Kecerdasan buatan adalah bidang yang membangun sistem yang mampu melakukan tugas yang memerlukan "
  "kecerdasan, salah satunya belajar dari data (*machine learning*). *Artificial Neural Network* (ANN) "
  "tersusun atas lapisan neuron; setiap neuron menghitung kombinasi linear masukan lalu menerapkan "
  "fungsi aktivasi non-linear seperti ReLU, f(x) = max(0, x), atau sigmoid, σ(x) = 1/(1+e^(−x)). Bobot "
  "jaringan dipelajari dengan meminimalkan *loss function* melalui *backpropagation* dan algoritme "
  "optimasi seperti Adam [11], [13].")
P("Data kategorikal berukuran besar seperti ID pengguna dan ID film direpresentasikan dengan lapisan "
  "*embedding*, yaitu tabel bobot yang memetakan setiap ID ke vektor padat berdimensi kecil. Embedding "
  "setara dengan perkalian vektor *one-hot* dengan matriks bobot dan dipelajari bersama parameter "
  "lainnya [6], [13].")
H2("2.2", "Collaborative Filtering dan Umpan Balik Implisit")
P("*Collaborative filtering* memprediksi preferensi seseorang berdasarkan pola preferensi pengguna lain "
  "yang serupa [15]. Umpan balik dapat berupa rating eksplisit (1–5) atau umpan balik implisit "
  "(menonton/tidak). Umpan balik implisit lebih mudah dikumpulkan, tetapi hanya berisi contoh positif; "
  "ketiadaan interaksi belum tentu berarti tidak suka [5]. Karena itu, contoh negatif diambil dengan "
  "*negative sampling* dari film yang belum ditonton [1], [4]. *Matrix factorization* memodelkan skor "
  "ŷ_ui = p_uᵀq_i dengan p_u dan q_i vektor laten pengguna u dan item i [3], sedangkan Rendle dkk. [4] "
  "memperkenalkan BPR untuk optimasi ranking dengan umpan balik implisit.")
H2("2.3", "Neural Collaborative Filtering (NCF)")
P("NCF [1] membangun kerangka umum dengan masukan ID pengguna dan ID item, lapisan embedding, "
  "lapisan-lapisan interaksi neural, dan keluaran probabilitas interaksi ŷ_ui ∈ [0,1]. Tiga instansiasi "
  "NCF yang diimplementasikan pada project ini dijelaskan sebagai berikut.")
H3("2.3.1", "Generalized Matrix Factorization (GMF)")
P("Vektor embedding pengguna dan film dikalikan per elemen, lalu diproyeksikan oleh lapisan keluaran "
  "dengan bobot h:")
EQ("ŷ_ui = σ( hᵀ (p_u ⊙ q_i) )", 1)
P("GMF merupakan generalisasi MF: jika h bernilai satu semua dan σ adalah fungsi identitas, GMF menjadi "
  "MF biasa.")
H3("2.3.2", "Multi-Layer Perceptron (MLP)")
P("Embedding pengguna dan film digabung (*concatenation*) lalu dilewatkan ke beberapa lapisan "
  "tersembunyi dengan aktivasi ReLU sehingga interaksi non-linear dapat dipelajari:")
EQ("z₁ = [p_u ; q_i],   z_l = ReLU(W_l z_(l−1) + b_l),   ŷ_ui = σ(hᵀ z_L)", 2)
H3("2.3.3", "Neural Matrix Factorization (NeuMF)")
P("NeuMF menggabungkan GMF dan MLP dengan embedding terpisah, kemudian keluaran kedua jalur digabung "
  "dan dilewatkan ke lapisan prediksi:")
EQ("ŷ_ui = σ( hᵀ [ p_uᴳ ⊙ q_iᴳ ; MLP(p_uᴹ, q_iᴹ) ] )", 3)
P("Model dilatih dengan *binary cross-entropy* (BCE) karena target berupa label biner y_ui ∈ {0,1}:")
EQ("L = − Σ [ y_ui log ŷ_ui + (1 − y_ui) log(1 − ŷ_ui) ]", 4)
H2("2.4", "Metrik Evaluasi Rekomendasi")
P("Kualitas rekomendasi diukur sebagai kualitas ranking. Pada protokol *leave-one-out* [1], item test "
  "setiap pengguna diranking bersama 99 film yang belum pernah ditonton. *Hit Ratio* (HR@K) bernilai 1 "
  "jika item test berada di Top-K. *Normalized Discounted Cumulative Gain* (NDCG@K) [14] memberi bobot "
  "lebih besar bila item berada di posisi atas, yaitu 1/log₂(rank+1) bila rank ≤ K dan 0 bila tidak. "
  "*Mean Reciprocal Rank* (MRR) adalah rata-rata 1/rank. Krichene dan Rendle [10] menunjukkan bahwa "
  "metrik berbasis sampel dapat berbeda dari ranking terhadap seluruh katalog, sehingga project ini "
  "juga melaporkan HR/NDCG *full-ranking*.")
H2("2.5", "Penelitian Terdahulu")
TABLE(["Penelitian", "Metode", "Temuan utama / relevansi"], [
    ["Koren dkk. (2009) [3]", "Matrix factorization", "Faktor laten efektif untuk CF; dasar GMF"],
    ["Hu dkk. (2008) [5]", "MF untuk data implisit", "Interaksi implisit sebagai preferensi + tingkat keyakinan"],
    ["Rendle dkk. (2009) [4]", "BPR", "Optimasi ranking pasangan positif–negatif untuk data implisit"],
    ["Cheng dkk. (2016) [8]", "Wide & Deep", "Gabungan model linear dan DNN untuk rekomendasi aplikasi"],
    ["Covington dkk. (2016) [7]", "DNN YouTube", "Embedding + DNN untuk kandidat dan ranking skala besar"],
    ["He dkk. (2017) [1]", "NCF (GMF, MLP, NeuMF)", "NeuMF mengungguli MF/BPR pada MovieLens-1M dan Pinterest"],
    ["Rendle dkk. (2020) [9]", "MF vs NCF ditinjau ulang", "MF yang di-tuning baik dapat menyamai/mengungguli MLP"],
], "Ringkasan penelitian terdahulu", widths=(4, 3.6, 6.4))
H2("2.6", "Alasan Pemilihan Metode")
P("NCF dipilih karena sesuai fokus metode topik 11 (*neural collaborative filtering*, *embedding*, "
  "*ranking*), hanya membutuhkan data interaksi, serta memiliki protokol evaluasi yang baku sehingga "
  "hasil dapat dibandingkan. Perbedaan project ini dengan He dkk. [1] adalah: (1) memakai MovieLens 100K "
  "yang lebih kecil; (2) melakukan tuning hanya pada data validation terpisah, bukan pada data test; "
  "(3) melaporkan variasi antar-*seed*, metrik *full-ranking*, cakupan katalog, dan analisis per "
  "kelompok pengguna/film untuk menanggapi kritik Rendle dkk. [9] serta Krichene & Rendle [10].")

# ============================================================================ BAB III
BAB("III", "PEMBAHASAN")
P("Bab ini membahas dataset dan pra-pemrosesan, perancangan sistem dan arsitektur model, implementasi "
  "dan skenario eksperimen, hasil evaluasi, serta analisis kesalahan.")
H2("3.1", "Dataset dan Pra-pemrosesan")
H3("3.1.1", "Sumber dan Lisensi Dataset")
P(f"Dataset yang digunakan adalah MovieLens 100K dari GroupLens Research, University of Minnesota [2], "
  f"diunduh dari https://files.grouplens.org/datasets/movielens/ml-100k.zip melalui skrip "
  f"src/download_data.py. Data dikumpulkan dari situs MovieLens pada {DS['ts_min']} hingga "
  f"{DS['ts_max']}. Lisensi mengizinkan penggunaan untuk penelitian dengan syarat menyitasi Harper & "
  f"Konstan [2], tidak menyiratkan dukungan dari University of Minnesota, tidak digunakan secara "
  f"komersial, dan tidak diredistribusi. Karena itu file dataset tidak disertakan dalam berkas "
  f"pengumpulan; dataset diunduh dengan skrip tersebut. Data pengguna sudah dianonimkan (hanya ID numerik).")
H3("3.1.2", "Deskripsi dan Distribusi Data")
rc = DS["rating_counts"]
TABLE(["Atribut", "Nilai"], [
    ["Jumlah rating (interaksi)", n(DS["n_ratings"])],
    ["Jumlah pengguna / film", f"{n(DS['n_users'])} / {n(DS['n_items'])}"],
    ["Tingkat sparsity matriks", pct(DS["sparsity"], 2)],
    ["Rating per pengguna (min / median / maks)",
     f"{DS['min_per_user']} / {n(DS['median_per_user'], 0)} / {DS['max_per_user']}"],
    ["Film dengan ≤ 5 rating", n(DS["items_le5"])],
    ["Porsi interaksi pada 10% film terpopuler", pct(DS["top10pct_share"])],
    ["Distribusi rating 1/2/3/4/5", " / ".join(n(int(rc[str(k)])) for k in range(1, 6))],
    ["Fitur yang dipakai model", "ID pengguna, ID film (label: 1 = pernah dirating)"],
], "Statistik dataset MovieLens 100K", widths=(7, 7))
P(f"Setiap pengguna memiliki minimal {DS['min_per_user']} rating. Matriks interaksi sangat jarang "
  f"({pct(DS['sparsity'], 2)} sel kosong). Gambar 1 memperlihatkan distribusi yang tidak seimbang: "
  f"sebagian besar pengguna hanya merating sedikit film, dan popularitas film membentuk pola *long-tail*. Sebanyak "
  f"{pct(DS['top10pct_share'])} interaksi terkonsentrasi pada 10% film terpopuler, sementara "
  f"{n(DS['items_le5'])} film memiliki ≤ 5 rating. Ketidakseimbangan ini menimbulkan bias popularitas "
  f"sehingga *baseline* film terpopuler menjadi pembanding yang cukup kuat.")
FIG("eda_distribusi.png", "Distribusi rating, jumlah rating per pengguna, dan popularitas film (long-tail)")
FIG("eda_genre.png", "Jumlah interaksi per genre film (untuk analisis, tidak dipakai sebagai fitur model)", 12)
H3("3.1.3", "Pra-pemrosesan")
P("Tahap pra-pemrosesan pada project ini cukup sederhana karena data yang dipakai hanya berupa ID "
  "pengguna dan ID film. Pertama, rating eksplisit diubah menjadi umpan balik implisit. Setiap pasangan "
  "(pengguna, film) yang memiliki rating diberi label 1 tanpa melihat nilai ratingnya, mengikuti He dkk. [1]. "
  "Kedua, ID pengguna (1 sampai 943) dan ID film (1 sampai 1682) dipetakan ulang ke indeks yang dimulai "
  "dari 0 supaya bisa langsung dipakai sebagai indeks lapisan embedding.")
P("Normalisasi tidak kami lakukan karena masukan model berupa ID kategorikal, bukan angka kontinu, dan "
  "keluaran model sudah berupa probabilitas dari fungsi sigmoid. Augmentasi data juga tidak relevan untuk "
  "data interaksi. Fungsi yang mirip augmentasi justru dijalankan oleh *negative sampling* yang diambil "
  "ulang di setiap epoch, sehingga model melihat contoh negatif yang berbeda-beda selama training.")
P("Contoh data sebelum pra-pemrosesan (u.data): user 196, item 242, rating 3, timestamp 881250949. "
  "Sesudah pra-pemrosesan menjadi (u = 195, i = 241, label = 1), ditambah sejumlah pasangan negatif "
  "(u = 195, j, label = 0) untuk film j yang belum ditonton pengguna tersebut.")
H3("3.1.4", "Pembagian Data Training, Validation, dan Testing")
P("Data dibagi dengan skema *leave-one-out* berbasis waktu [1]: untuk setiap pengguna, interaksi "
  "terakhir (timestamp terbesar) menjadi data test, interaksi kedua terakhir menjadi data validation, "
  "dan sisanya menjadi data training. Timestamp yang sama diurutkan berdasarkan ID film agar "
  "deterministik. Skema ini dipilih karena mirip dengan kondisi nyata, yaitu menebak film yang akan ditonton "
  "berikutnya dari riwayat sebelumnya. Selain itu, skema ini menjamin setiap pengguna terwakili di ketiga bagian.")
TABLE(["Bagian", "Interaksi positif", "Persentase", "Kegunaan"], [
    ["Training", n(DS["n_ratings"] - 2 * DS["n_users"]), pct(1 - 2 * DS["n_users"] / DS["n_ratings"], 2),
     "Mempelajari bobot model"],
    ["Validation", n(DS["n_users"]), pct(DS["n_users"] / DS["n_ratings"], 2),
     "Early stopping & pemilihan hyperparameter"],
    ["Testing", n(DS["n_users"]), pct(DS["n_users"] / DS["n_ratings"], 2), "Evaluasi akhir (sekali)"],
], "Pembagian data", widths=(2.8, 3.2, 2.6, 5.4))
P(f"Pada validation dan test, setiap item positif dipasangkan dengan 99 film yang tidak pernah dirating "
  f"pengguna tersebut (dipilih acak dengan *seed* tetap 42 dan disimpan ke file) sehingga setiap pengguna "
  f"memiliki 100 kandidat. Pada training, untuk setiap interaksi positif diambil {NEG} contoh negatif "
  f"secara acak yang diambil ulang setiap epoch, hanya dari film yang tidak ada di data training pengguna "
  f"(rasio positif:negatif 1:{NEG}).")
H3("3.1.5", "Pencegahan Data Leakage")
BL(["Pembagian berbasis waktu: model tidak dilatih dengan interaksi yang terjadi setelah item validation/test.",
    "*Negative sampling* training hanya melihat data training, sehingga model tidak memperoleh informasi "
    "tentang item validation/test.",
    "Hyperparameter dan *early stopping* dipilih hanya berdasarkan NDCG@10 validation. Data test hanya "
    "dipakai sekali di src/evaluate.py setelah seluruh training selesai.",
    "Statistik popularitas untuk *baseline* Most Popular dihitung hanya dari data training."])

H2("3.2", "Perancangan Sistem dan Arsitektur Model")
H3("3.2.1", "Diagram Alur Sistem")
P("Gambar 3 memperlihatkan alur sistem dari pengambilan data hingga keluaran rekomendasi. Seluruh tahap "
  "diotomasi oleh skrip Python sehingga eksperimen dapat diulang (*reproducible*).")
FIG("diagram_alur_sistem.png", "Diagram alur sistem rekomendasi film (disusun oleh kelompok)")
H3("3.2.2", "Arsitektur NeuMF")
nparams = {k: LOGS[k]["n_params"] for k in LOGS}
P(f"Masukan model adalah pasangan indeks pengguna u dan film i; keluarannya probabilitas ŷ_ui bahwa "
  f"pengguna akan menonton film tersebut. Arsitektur NeuMF terpilih (Gambar 4) menggunakan {F} faktor "
  f"laten. Jalur GMF memiliki embedding pengguna dan film masing-masing berdimensi {F}; jalur MLP memiliki "
  f"embedding terpisah berdimensi {F} yang digabung menjadi vektor {2 * F} lalu dilewatkan ke menara MLP "
  f"{2 * F} → {F} → {F // 2} neuron beraktivasi ReLU (pola menara menyempit seperti [1]). Vektor GMF "
  f"({F}) dan keluaran MLP ({F // 2}) digabung lalu dihubungkan ke satu neuron keluaran beraktivasi sigmoid.")
FIG("arsitektur_neumf.png", f"Arsitektur NeuMF dengan {F} faktor laten (disusun oleh kelompok)", 11.5)
TABLE(["Lapisan", "Ukuran keluaran", "Aktivasi", "Keterangan"], [
    ["Embedding GMF user / film", f"{F} / {F}", "–", "Inisialisasi N(0; 0,01)"],
    ["GMF: p ⊙ q", str(F), "–", "Perkalian per elemen"],
    ["Embedding MLP user / film", f"{F} / {F}", "–", "Inisialisasi N(0; 0,01)"],
    ["Concatenation", str(2 * F), "–", "[p ; q]"],
    ["Dense 1", str(2 * F), "ReLU", "Xavier uniform"],
    ["Dense 2", str(F), "ReLU", "Xavier uniform"],
    ["Dense 3", str(F // 2), "ReLU", "Xavier uniform"],
    ["Concat GMF + MLP", str(F + F // 2), "–", "Penggabungan dua jalur"],
    ["Output", "1", "Sigmoid", "Probabilitas interaksi"],
], f"Rincian lapisan NeuMF (total {n(nparams['final_neumf'])} parameter)", widths=(4.6, 3, 2.2, 4.2))
H3("3.2.3", "Loss Function, Optimizer, dan Alasan Pemilihan Konfigurasi")
P("Model dilatih dengan *binary cross-entropy* karena targetnya hanya dua kelas, yaitu ditonton atau tidak. "
  "Di PyTorch kami memakai BCEWithLogitsLoss [12], [16] yang sudah menggabungkan sigmoid dan BCE dalam satu "
  "fungsi sehingga perhitungannya lebih stabil. Optimizer yang dipakai adalah Adam [11] dengan *learning "
  "rate* 0,001 dan *batch size* 256, sama seperti pengaturan umum pada NCF [1].")
P(f"Training dibatasi maksimal 30 epoch. Jika NDCG@10 pada data validation tidak naik selama 5 epoch "
  f"berturut-turut, training dihentikan dan bobot dari epoch terbaik dipakai kembali (*early stopping*). "
  f"Jumlah faktor laten dicoba dari {{8, 16, 32, 64}} dan rasio negatif dari {{1, 4, 8}}. Konfigurasi "
  f"yang dipilih adalah {F} faktor dengan {NEG} negatif per positif karena memberikan NDCG@10 validation "
  f"tertinggi. Sebagai pembanding, kami memakai Random (skor acak), Most Popular (skor berdasarkan jumlah "
  f"interaksi film di data training), serta GMF dan MLP untuk melihat kontribusi masing-masing komponen NeuMF.")

H2("3.3", "Implementasi dan Skenario Eksperimen")
H3("3.3.1", "Lingkungan Implementasi")
TABLE(["Komponen", "Spesifikasi"], [
    ["Prosesor", "Intel Core i5-1135G7 @ 2,40 GHz (4 core / 8 thread), tanpa GPU"],
    ["Memori", "16 GB RAM"],
    ["Sistem operasi", "Windows 11 Home 64-bit"],
    ["Bahasa & framework", "Python 3.12.4; PyTorch 2.16.0 (CPU)"],
    ["Pustaka pendukung", "NumPy 2.0, pandas 2.2, scikit-learn 1.9, Matplotlib 3.9, Streamlit 1.59"],
], "Lingkungan perangkat keras dan perangkat lunak", widths=(4, 10))
H3("3.3.2", "Struktur Program")
TABLE(["Berkas", "Fungsi"], [
    ["src/download_data.py", "Mengunduh MovieLens 100K dari situs resmi GroupLens"],
    ["src/data.py", "Pra-pemrosesan, split leave-one-out, negative sampling"],
    ["src/models.py", "Implementasi GMF, MLP, NeuMF (PyTorch)"],
    ["src/train.py", "Loop training, early stopping, penyimpanan checkpoint & log"],
    ["src/run_experiments.py", "Seluruh skenario tuning dan model final"],
    ["src/evaluate.py", "Evaluasi data test, baseline, analisis kesalahan"],
    ["src/figures.py, src/build_report.py", "Pembuatan grafik dan laporan"],
    ["src/recommend.py, app.py", "Demo inferensi via terminal dan web (Streamlit)"],
], "Struktur kode program", widths=(5.2, 8.8))
H3("3.3.3", "Skenario Eksperimen dan Hyperparameter")
P("Eksperimen dijalankan dalam lima skenario berikut:", indent=False)
BL(["Tuning jumlah faktor laten NeuMF, yaitu 8, 16, 32, dan 64 faktor dengan rasio negatif 4.",
    f"Tuning rasio negatif NeuMF {F} faktor, yaitu 1, 4, dan 8 negatif per positif.",
    f"Perbandingan GMF, MLP, dan NeuMF dengan konfigurasi terbaik ({F} faktor, {NEG} negatif). Setiap "
    "model dilatih tiga kali dengan *seed* berbeda (42, 43, 44) untuk melihat seberapa stabil hasilnya.",
    "NeuMF dengan *pre-training*, yaitu embedding dan lapisan NeuMF diisi dari GMF dan MLP yang sudah "
    "dilatih (bobot keluaran α = 0,5) seperti pada [1], lalu dilatih ulang dengan Adam *learning rate* 0,0001.",
    "Baseline Random dan Most Popular yang diuji pada kandidat test yang sama."], numbered=True)
TABLE(["Hyperparameter", "Nilai"], [
    ["Faktor laten (dimensi embedding)", str(F)],
    ["Menara MLP", f"{2 * F} → {2 * F} → {F} → {F // 2}"],
    ["Negatif per positif (training)", str(NEG)],
    ["Optimizer / learning rate", "Adam / 0,001 (pre-trained: 0,0001)"],
    ["Batch size", "256"],
    ["Epoch maksimum / patience", "30 / 5 (early stopping pada NDCG@10 validation)"],
    ["Weight decay / dropout", "0 / 0"],
    ["Seed", "42 (model utama); 43 dan 44 untuk uji kestabilan"],
], "Konfigurasi hyperparameter model final", widths=(6, 8))
_eps = [h["time_s"] for h in LOGS["final_neumf"]["history"] if h["epoch"] > 0]
ep_time = sum(_eps) / len(_eps)
P(f"Satu epoch NeuMF memproses {n((DS['n_ratings'] - 2 * DS['n_users']) * (1 + NEG))} sampel (positif + "
  f"negatif) dan membutuhkan sekitar {n(ep_time, 0)} detik di CPU (dengan empat eksperimen berjalan "
  f"paralel). Model terbaik diperoleh pada epoch {LOGS['final_neumf']['best_epoch']} (NeuMF), "
  f"{LOGS['final_gmf']['best_epoch']} (GMF), dan {LOGS['final_mlp']['best_epoch']} (MLP).")
H3("3.3.4", "Cara Menjalankan Program")
CODE(["pip install -r requirements.txt",
      "python src/download_data.py        # unduh dataset",
      "python src/data.py                 # pra-pemrosesan & split",
      "python src/run_experiments.py      # tuning + training semua model",
      "python src/evaluate.py             # evaluasi pada data test",
      "python src/figures.py              # grafik",
      "python src/recommend.py --user 1   # demo rekomendasi (terminal)",
      "streamlit run app.py               # demo antarmuka web"])

H2("3.4", "Hasil dan Evaluasi")
H3("3.4.1", "Kurva Training dan Validation")
h_neu = pd.DataFrame(LOGS["final_neumf"]["history"])
be = LOGS["final_neumf"]["best_epoch"]
last = h_neu.iloc[-1]
best_row = h_neu[h_neu.epoch == be].iloc[0]
P(f"Gambar 5 menunjukkan loss training terus menurun pada semua model, sedangkan loss validation menurun "
  f"pada awal training lalu cenderung mendatar atau naik kembali. Untuk NeuMF, NDCG@10 validation mencapai "
  f"puncak {n(best_row['val_NDCG@10'])} pada epoch {be}; pada epoch terakhir yang dijalankan "
  f"({int(last.epoch)}) loss training {n(last.train_loss)} dan loss validation {n(last.val_loss)}, "
  f"dibandingkan {n(best_row.train_loss)} dan {n(best_row.val_loss)} pada epoch terbaik. Selisih yang "
  f"melebar ini adalah indikasi *overfitting*: model mulai menghafal interaksi training. *Early stopping* "
  f"mencegah bobot yang *overfit* dipakai karena model yang disimpan adalah model pada epoch dengan "
  f"NDCG@10 validation terbaik.")
FIG("kurva_training.png", "Kurva loss training/validation serta HR@10 dan NDCG@10 validation per epoch")
H3("3.4.2", "Hasil Tuning Hyperparameter (Data Validation)")


def best_of(tag):
    lg = load_json(os.path.join(LOG_DIR, f"{tag}.json"))
    b = max(lg["history"], key=lambda e: e["val_NDCG@10"])
    return b["val_HR@10"], b["val_NDCG@10"], b["epoch"]


rows = []
for f_ in (8, 16, 32, 64):
    hr, nd, ep = best_of(f"tune_neumf_f{f_}_neg4")
    rows.append([f"{f_} faktor, 4 negatif", n(hr), n(nd), ep])
for ng in (1, 8):
    hr, nd, ep = best_of(f"tune_neumf_f{F}_neg{ng}")
    rows.append([f"{F} faktor, {ng} negatif", n(hr), n(nd), ep])
TABLE(["Konfigurasi NeuMF", "HR@10 val", "NDCG@10 val", "Epoch terbaik"], rows,
      "Hasil tuning NeuMF pada data validation", widths=(5.5, 2.8, 2.9, 2.8))
FIG("tuning.png", "Pengaruh jumlah faktor laten dan rasio negative sampling (data validation)")
P(f"Konfigurasi dengan NDCG@10 validation tertinggi adalah {F} faktor dan {NEG} negatif per positif, "
  f"sehingga konfigurasi ini dipakai untuk seluruh model final. Data test tidak digunakan dalam pemilihan ini.")

H3("3.4.3", "Hasil pada Data Test")
order = ["Random", "Most Popular", "GMF", "MLP", "NeuMF", "NeuMF (pre-trained)"]
rows = [[m, n(T[m]["sampled"]["HR@5"]), n(T[m]["sampled"]["HR@10"]), n(T[m]["sampled"]["NDCG@10"]),
         n(T[m]["sampled"]["HR@20"]), n(T[m]["sampled"]["MRR"])] for m in order]
TABLE(["Model", "HR@5", "HR@10", "NDCG@10", "HR@20", "MRR"], rows,
      "Hasil evaluasi pada data test (943 pengguna; 1 positif + 99 negatif per pengguna)",
      widths=(4.4, 1.9, 1.9, 2.1, 1.9, 1.8))
rows = [[m, f"{n(sv[m]['HR@10']['mean'])} ± {n(sv[m]['HR@10']['std'])}",
         f"{n(sv[m]['NDCG@10']['mean'])} ± {n(sv[m]['NDCG@10']['std'])}", sv[m]["HR@10"]["n"]]
        for m in ("GMF", "MLP", "NeuMF")]
TABLE(["Model", "HR@10 (rata-rata ± std)", "NDCG@10 (rata-rata ± std)", "Jumlah seed"], rows,
      "Kestabilan hasil test terhadap tiga seed berbeda", widths=(3, 4.4, 4.4, 2.2))
FIG("perbandingan_test.png", "Perbandingan HR@10 dan NDCG@10 pada data test (error bar = std antar-seed)")
gain_pop = t_main["sampled"]["HR@10"] - t_pop["sampled"]["HR@10"]
P(f"Model utama yang dipilih berdasarkan NDCG@10 validation adalah {MAIN}. Pada data test, {MAIN} "
  f"memperoleh HR@10 = {n(t_main['sampled']['HR@10'])} dan NDCG@10 = {n(t_main['sampled']['NDCG@10'])}, "
  f"artinya untuk {pct(t_main['sampled']['HR@10'])} pengguna, film yang benar-benar ditonton berikutnya "
  f"berada di 10 besar dari 100 kandidat. Nilai ini jauh di atas Random (HR@10 = "
  f"{n(T['Random']['sampled']['HR@10'])}, sesuai nilai harapan 10/100) dan lebih baik "
  f"{n(gain_pop * 100, 1)} poin persentase dibanding Most Popular (HR@10 = {n(t_pop['sampled']['HR@10'])}). "
  f"Artinya, model memang belajar selera masing-masing pengguna, tidak sekadar menyarankan film yang sedang ramai.")
if t_gmf["sampled"]["NDCG@10"] > t_main["sampled"]["NDCG@10"]:
    P(f"Menariknya, di data test GMF memperoleh HR@10 ({n(t_gmf['sampled']['HR@10'])}) dan NDCG@10 "
      f"({n(t_gmf['sampled']['NDCG@10'])}) sedikit lebih tinggi daripada {MAIN}. Model utama tetap {MAIN} "
      f"karena pilihan ini sudah ditetapkan dari data validation sebelum data test dibuka. Kalau pilihan "
      f"diganti setelah melihat hasil test, data test ikut memengaruhi keputusan dan itu termasuk *data leakage*.")
d_ng = sv["NeuMF"]["NDCG@10"]["mean"] - sv["GMF"]["NDCG@10"]["mean"]
d_nm = sv["NeuMF"]["NDCG@10"]["mean"] - sv["MLP"]["NDCG@10"]["mean"]
P(f"Jika dilihat dari rata-rata tiga *seed* (Tabel 10), NDCG@10 NeuMF ({n(sv['NeuMF']['NDCG@10']['mean'])}) "
  f"dan GMF ({n(sv['GMF']['NDCG@10']['mean'])}) hanya berbeda {n(abs(d_ng))}. Selisih ini masih lebih kecil "
  f"daripada naik-turunnya hasil ketika *seed* diganti, jadi kami tidak bisa menyimpulkan bahwa salah satunya "
  f"lebih unggul. Berbeda dengan MLP, yang NDCG@10-nya ({n(sv['MLP']['NDCG@10']['mean'])}) lebih rendah "
  f"{n(abs(d_nm))} dibanding NeuMF secara konsisten di ketiga *seed*. Hasil ini mirip dengan temuan "
  f"Rendle dkk. [9] bahwa MF yang dilatih dengan baik bisa bersaing dengan model NCF.")
pre_better = t_pre["sampled"]["NDCG@10"] > t_neu["sampled"]["NDCG@10"]
P(f"NeuMF dengan *pre-training* memperoleh NDCG@10 test {n(t_pre['sampled']['NDCG@10'])} dibanding "
  f"{n(t_neu['sampled']['NDCG@10'])} tanpa *pre-training*; "
  + ("*pre-training* memberi sedikit peningkatan, seperti yang dilaporkan He dkk. [1]." if pre_better else
     "di dataset ini *pre-training* tidak membantu. Dugaan kami, dataset yang kecil membuat GMF dan MLP yang "
     "dipakai sebagai inisialisasi sudah hampir *overfitting* sejak awal."))
FIG("hr_at_k.png", "HR@K pada data test untuk K = 1 sampai 20", 10.5)

H3("3.4.4", "Evaluasi Full-Ranking dan Cakupan Katalog")
rows = [[m, n(T[m]["full"]["HR@10"]), n(T[m]["full"]["NDCG@10"]), n(T[m]["full"]["HR@20"]),
         pct(T[m]["coverage@10"]), n(T[m]["avg_pop_top10"], 1)] for m in order]
TABLE(["Model", "HR@10 full", "NDCG@10 full", "HR@20 full", "Coverage@10", "Rata-rata popularitas Top-10"],
      rows, "Evaluasi terhadap seluruh film yang belum ditonton (bukan 100 kandidat)",
      widths=(3.6, 2, 2.2, 2, 2.1, 2.6), size=9)
P(f"Jika item test diranking terhadap seluruh film yang belum ditonton (±1.600 film), HR@10 {MAIN} turun "
  f"menjadi {n(t_main['full']['HR@10'])}. Angka ini jauh lebih kecil karena model harus mencari satu film "
  f"di antara ribuan pilihan, bukan di antara 100 kandidat. Krichene & Rendle [10] juga mengingatkan bahwa "
  f"evaluasi dengan 100 kandidat cenderung membuat hasil terlihat lebih bagus. Kolom Coverage@10 menunjukkan proporsi katalog yang pernah muncul di Top-10 rekomendasi "
  f"seluruh pengguna: Most Popular hanya mencakup {pct(t_pop['coverage@10'])} katalog, sedangkan {MAIN} "
  f"mencakup {pct(t_main['coverage@10'])}. Rata-rata popularitas film yang direkomendasikan {MAIN} "
  f"({n(t_main['avg_pop_top10'], 1)} interaksi) tetap jauh di atas rata-rata katalog "
  f"({n(DS['n_ratings'] / DS['n_items'], 1)}), jadi model masih cenderung menyarankan film populer.")

H3("3.4.5", "Metrik Klasifikasi dan Confusion Matrix")
cl = t_main["classification"]
cm = cl["confusion_matrix"]
P(f"Instruksi tugas meminta metrik klasifikasi, jadi keluaran {MAIN} pada 94.300 pasangan kandidat test (943 "
  f"positif dan 93.357 negatif) diubah menjadi prediksi biner dengan ambang 0,5. Hasilnya: accuracy "
  f"{n(cl['accuracy'])}, precision {n(cl['precision'])}, recall {n(cl['recall'])}, F1-score "
  f"{n(cl['f1'])}, dan ROC-AUC {n(cl['roc_auc'])}. Confusion matrix (Gambar 9) berisi TN = {n(cm[0][0])}, "
  f"FP = {n(cm[0][1])}, FN = {n(cm[1][0])}, dan TP = {n(cm[1][1])}.")
P("Nilai accuracy yang tinggi di sini sebenarnya tidak banyak berarti, karena 99% pasangan kandidat adalah "
  "negatif. Model yang selalu menebak “tidak ditonton” pun sudah mendapat accuracy 0,99. Precision rendah "
  "karena banyak film yang belum ditonton memang cocok dengan selera pengguna sehingga diberi probabilitas "
  "tinggi. Film tersebut belum tentu tidak disukai, hanya saja belum ditonton. Karena tujuan sistem ini "
  "adalah mengurutkan film, kami menjadikan metrik ranking (HR, NDCG, MRR) dan ROC-AUC sebagai acuan utama.")
FIG("confusion_matrix.png", f"Confusion matrix {MAIN} pada kandidat test (ambang 0,5)", 7.5)

H2("3.5", "Analisis Kesalahan dan Pembahasan")
gu, gi = R["groups"]["user_group"], R["groups"]["item_group"]
ul, il = list(gu["count"]), list(gi["count"])
_df = pd.read_csv(os.path.join(OUT_DIR, "per_user_ranks.csv"))
_med = _df.groupby("user_group", observed=True).test_item_pop.median()
P(f"Gambar 10 membagi pengguna test berdasarkan aktivitas (kuartil jumlah interaksi training) dan "
  f"berdasarkan popularitas film test. Hasilnya di luar perkiraan kami: HR@10 {MAIN} justru tertinggi "
  f"pada pengguna yang paling sedikit aktivitasnya ({n(gu[MAIN][ul[0]])}) dan terendah pada pengguna paling "
  f"aktif ({n(gu[MAIN][ul[-1]])}). Setelah kami telusuri, film test milik pengguna paling "
  f"aktif ternyata cenderung kurang populer (median {n(float(_med.iloc[-1]), 0)} interaksi, dibanding "
  f"{n(float(_med.iloc[0]), 0)} pada kuartil terbawah). Pengguna aktif sudah menonton sebagian besar film "
  f"populer, sehingga film berikutnya yang mereka tonton biasanya film yang jarang ditonton orang dan lebih sulit ditebak.")
P(f"Berdasarkan popularitas film test, HR@10 {MAIN} untuk film dengan ≤ 10 interaksi hanya "
  f"{n(gi[MAIN][il[0]])} (n = {gi['count'][il[0]]}), sedangkan untuk film dengan > 150 interaksi mencapai "
  f"{n(gi[MAIN][il[-1]])} (n = {gi['count'][il[-1]]}). Pada kelompok film sangat populer, Most Popular "
  f"bahkan lebih baik ({n(gi['Most Popular'][il[-1]])}), tetapi baseline itu sama sekali tidak bisa menebak "
  f"film dengan ≤ 50 interaksi (HR@10 = 0), sedangkan {MAIN} masih bisa menebak sebagian. Kesalahan paling "
  f"banyak terjadi pada film yang jarang dirating, karena embedding film tersebut hanya dilatih dari sedikit contoh.")
FIG("analisis_kelompok.png", "HR@10 test per kelompok aktivitas pengguna dan per popularitas film test")
P("Selain itu, ada beberapa hal lain yang menurut kami ikut menyebabkan kesalahan prediksi:", indent=False)
BL(["Rating rendah tetap dianggap positif, sehingga film yang hanya diberi 1 bintang tetap menjadi film "
    "test yang “harus” direkomendasikan, padahal pengguna mungkin tidak menyukainya.",
    "Banyak rating diberikan pada detik yang sama, sehingga film yang dianggap “terakhir” kadang hanya "
    "ditentukan dari urutan ID film.",
    "Film yang belum ditonton belum tentu tidak disukai. Akibatnya, model bisa dianggap salah ketika memberi "
    "skor tinggi pada film yang sebenarnya cocok untuk pengguna tersebut."])
H3("3.5.1", "Contoh Hasil Rekomendasi (Demonstrasi Inferensi)")
ex = R["examples"]
rows = [[e["user_id"], e["n_train"], e["test_item"], e["test_rank_sampled"], e["test_rank_full"],
         "; ".join(e["top10"][:5])] for e in ex]
TABLE(["User", "Riwayat", "Film test (aktual)", "Rank dari 100", "Rank dari semua", f"Top-5 rekomendasi {MAIN}"],
      rows, "Contoh rekomendasi untuk beberapa pengguna", widths=(1.2, 1.5, 2.8, 1.6, 1.7, 5.2), size=9)
P("Rekomendasi dihasilkan dengan menghitung skor seluruh film untuk pengguna tersebut, membuang film yang "
  "sudah ditonton, lalu mengambil K skor tertinggi. Proses ini dapat dijalankan melalui src/recommend.py "
  "atau antarmuka web Streamlit (app.py) yang menampilkan riwayat rating tertinggi pengguna, Top-N "
  "rekomendasi, dan apakah film yang sebenarnya ditonton berikutnya masuk daftar.")
H3("3.5.2", "Kekuatan dan Kelemahan Model")
P("Kelebihan model ini adalah mampu mempelajari selera pengguna hanya dari data interaksi, tanpa perlu "
  "informasi tambahan tentang film. Hasilnya lebih baik daripada Most Popular, baik dari sisi ranking maupun "
  "variasi film yang direkomendasikan. Proses rekomendasinya juga cepat karena skor untuk 1.682 film bisa "
  "dihitung sekaligus, dan hasilnya cukup stabil walaupun *seed* diganti.")
P("Kekurangannya, model tidak bisa memberi rekomendasi untuk pengguna atau film baru (*cold-start*), masih "
  "condong ke film populer, dan kurang akurat untuk film yang jarang ditonton. Model juga cepat *overfitting* "
  "sehingga butuh *early stopping*, serta belum memanfaatkan nilai rating dan informasi konten seperti genre.")

# ============================================================================ BAB IV
BAB("IV", "PENUTUP")
H2("4.1", "Kesimpulan")
P("Berdasarkan hasil perancangan, implementasi, dan pengujian yang telah dilakukan, dapat disimpulkan "
  "sebagai berikut:", indent=False)
BL([f"Sistem rekomendasi film berbasis *Neural Collaborative Filtering* (GMF, MLP, NeuMF) berhasil dibangun "
    f"dengan PyTorch, dilatih pada MovieLens 100K, dan dapat menghasilkan rekomendasi Top-N untuk setiap pengguna.",
    f"Pada data test yang dipisahkan sejak awal, model utama {MAIN} mencapai HR@10 = "
    f"{n(t_main['sampled']['HR@10'])} dan NDCG@10 = {n(t_main['sampled']['NDCG@10'])}, lebih tinggi dibanding "
    f"Most Popular (HR@10 = {n(t_pop['sampled']['HR@10'])}) dan Random (HR@10 = "
    f"{n(T['Random']['sampled']['HR@10'])}).",
    "Perbedaan antar-model neural relatif kecil dibanding variasi antar-*seed*; manfaat utama pendekatan "
    "neural terlihat dari peningkatan terhadap baseline non-personal dan cakupan katalog yang lebih luas.",
    f"Evaluasi terhadap seluruh katalog (HR@10 = {n(t_main['full']['HR@10'])}) jauh lebih rendah daripada "
    "evaluasi 100 kandidat, sehingga hasil berbasis sampel perlu ditafsirkan dengan hati-hati."], numbered=True)
H2("4.2", "Keterbatasan")
BL(["Dataset kecil dan lama (1997–1998) sehingga belum tentu mewakili perilaku pengguna saat ini.",
    "Rating diperlakukan sebagai interaksi biner sehingga informasi suka/tidak suka hilang.",
    "Evaluasi hanya *offline* dengan satu item test per pengguna; dampak nyata terhadap kepuasan pengguna "
    "perlu diuji dengan uji A/B.",
    "Tuning hyperparameter terbatas (faktor laten dan rasio negatif) karena keterbatasan komputasi CPU.",
    "Bias popularitas dapat memperkuat dominasi film populer (*filter bubble*); pada sistem nyata, riwayat "
    "tontonan bersifat pribadi sehingga diperlukan persetujuan pengguna, anonimisasi, dan keamanan data."])
H2("4.3", "Saran")
BL(["Menambahkan fitur konten (genre, tahun) dan demografi untuk mengatasi *cold-start*.",
    "Mencoba model sekuensial (GRU4Rec/SASRec) yang memanfaatkan urutan tontonan.",
    "Memakai rating ≥ 4 sebagai positif atau loss berbobot rating agar preferensi negatif terwakili.",
    "Menambahkan regularisasi (dropout, weight decay) dan *re-ranking* untuk keberagaman rekomendasi.",
    "Menguji pada dataset lebih besar (MovieLens-1M/25M) dengan GPU."])

# ============================================================================ Daftar pustaka
H1("DAFTAR PUSTAKA")
refs = [
    "X. He, L. Liao, H. Zhang, L. Nie, X. Hu, dan T.-S. Chua, \"Neural Collaborative Filtering,\" dalam "
    "Proc. 26th Int. Conf. World Wide Web (WWW), 2017, hlm. 173–182, doi: 10.1145/3038912.3052569.",
    "F. M. Harper dan J. A. Konstan, \"The MovieLens Datasets: History and Context,\" ACM Trans. "
    "Interactive Intelligent Systems, vol. 5, no. 4, Art. 19, 2015, doi: 10.1145/2827872.",
    "Y. Koren, R. Bell, dan C. Volinsky, \"Matrix Factorization Techniques for Recommender Systems,\" "
    "Computer, vol. 42, no. 8, hlm. 30–37, 2009, doi: 10.1109/MC.2009.263.",
    "S. Rendle, C. Freudenthaler, Z. Gantner, dan L. Schmidt-Thieme, \"BPR: Bayesian Personalized Ranking "
    "from Implicit Feedback,\" dalam Proc. 25th Conf. Uncertainty in Artificial Intelligence (UAI), 2009, hlm. 452–461.",
    "Y. Hu, Y. Koren, dan C. Volinsky, \"Collaborative Filtering for Implicit Feedback Datasets,\" dalam "
    "Proc. IEEE Int. Conf. Data Mining (ICDM), 2008, hlm. 263–272, doi: 10.1109/ICDM.2008.22.",
    "S. Zhang, L. Yao, A. Sun, dan Y. Tay, \"Deep Learning Based Recommender System: A Survey and New "
    "Perspectives,\" ACM Computing Surveys, vol. 52, no. 1, Art. 5, 2019, doi: 10.1145/3285029.",
    "P. Covington, J. Adams, dan E. Sargin, \"Deep Neural Networks for YouTube Recommendations,\" dalam "
    "Proc. 10th ACM Conf. Recommender Systems (RecSys), 2016, hlm. 191–198, doi: 10.1145/2959100.2959190.",
    "H.-T. Cheng dkk., \"Wide & Deep Learning for Recommender Systems,\" dalam Proc. 1st Workshop on Deep "
    "Learning for Recommender Systems (DLRS), 2016, hlm. 7–10, doi: 10.1145/2988450.2988454.",
    "S. Rendle, W. Krichene, L. Zhang, dan J. Anderson, \"Neural Collaborative Filtering vs. Matrix "
    "Factorization Revisited,\" dalam Proc. 14th ACM Conf. Recommender Systems (RecSys), 2020, hlm. 240–248, "
    "doi: 10.1145/3383313.3412488.",
    "W. Krichene dan S. Rendle, \"On Sampled Metrics for Item Recommendation,\" dalam Proc. 26th ACM SIGKDD "
    "Int. Conf. Knowledge Discovery & Data Mining (KDD), 2020, hlm. 1748–1757, doi: 10.1145/3394486.3403226.",
    "D. P. Kingma dan J. Ba, \"Adam: A Method for Stochastic Optimization,\" dalam Proc. 3rd Int. Conf. "
    "Learning Representations (ICLR), 2015. arXiv:1412.6980.",
    "A. Paszke dkk., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" dalam Advances "
    "in Neural Information Processing Systems 32 (NeurIPS), 2019, hlm. 8024–8035.",
    "I. Goodfellow, Y. Bengio, dan A. Courville, Deep Learning. Cambridge, MA: MIT Press, 2016.",
    "K. Järvelin dan J. Kekäläinen, \"Cumulated Gain-Based Evaluation of IR Techniques,\" ACM Trans. "
    "Information Systems, vol. 20, no. 4, hlm. 422–446, 2002, doi: 10.1145/582415.582418.",
    "F. Ricci, L. Rokach, dan B. Shapira, Eds., Recommender Systems Handbook, 3rd ed. New York: Springer, 2022.",
    "PyTorch Contributors, \"PyTorch Documentation,\" https://pytorch.org/docs/stable/ (diakses Desember 2026).",
]
for k, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1)
    p.paragraph_format.first_line_indent = Cm(-1)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    p.add_run(f"[{k}]\t{ref}")

# ============================================================================ Lampiran
H1("LAMPIRAN")
P("Lampiran A. Lembar Kontribusi dan Pembagian Kerja", indent=False).runs[0].bold = True
P("Kelompok beranggotakan dua orang sehingga acuan pembagian kerja empat anggota pada Bagian D instruksi "
  "tugas disesuaikan secara proporsional. Seluruh anggota tetap memahami keseluruhan project, mulai dari "
  "dataset, arsitektur model, proses training, hingga hasil evaluasi.")
TABLE(["Anggota (Nama/NIM)", "Peran", "Bagian laporan & kode", "Bukti kontribusi"], [
    [f"{ANGGOTA[0][0]} / {ANGGOTA[0][1]}", "Koordinator; data",
     "BAB I–II; subbab 3.1; src/download_data.py, src/data.py, EDA",
     "Draf BAB I–II, daftar pustaka, statistik dataset, grafik distribusi, skema split"],
    [f"{ANGGOTA[1][0]} / {ANGGOTA[1][1]}", "Model, training, evaluasi & demo",
     "Subbab 3.2–3.5; src/models.py, src/train.py, src/run_experiments.py, src/evaluate.py, app.py",
     "Log training, checkpoint, hasil tuning, tabel metrik, analisis kesalahan, demo Streamlit"],
    ["Seluruh anggota", "Integrasi", "BAB IV, validasi hasil, presentasi", "Review bersama, slide presentasi"],
], "Pembagian kerja anggota kelompok", widths=(3.2, 2.4, 4.4, 4))
P("Lampiran B. Repositori dan Berkas Pendukung", indent=False).runs[0].bold = True
P("Kode program lengkap, konfigurasi eksperimen (outputs/selected_config.json dan log per eksperimen di "
  "outputs/logs/), checkpoint model (outputs/checkpoints/), hasil evaluasi (outputs/results.json, "
  "outputs/test_metrics_table.csv, outputs/per_user_ranks.csv), dan seluruh grafik (outputs/figures/) "
  "disertakan dalam repositori https://github.com/hashizumee/Sistem-Rekomendasi-Film-Neural-Network.")
P("Lampiran C. Contoh Top-10 Rekomendasi Lengkap", indent=False).runs[0].bold = True
for e in ex:
    P(f"User {e['user_id']} (film test aktual: {e['test_item']}): " +
      "; ".join(f"{k}. {t}" for k, t in enumerate(e["top10"], 1)), indent=False)
P("Lampiran D. Pernyataan Penggunaan AI Generatif", indent=False).runs[0].bold = True
P("Sesuai ketentuan nomor 16, kelompok menyatakan bahwa asisten AI generatif digunakan sebagai alat bantu "
  "dalam penyusunan kerangka kode dan draf laporan. Seluruh kode telah dijalankan dan seluruh angka pada "
  "laporan dihasilkan oleh program yang benar-benar dieksekusi (berkas JSON di folder outputs). Kelompok "
  "telah memeriksa kebenaran kode, hasil, dan isi laporan, serta bertanggung jawab penuh atas isinya.")



# ============================================================================ penomoran sitasi (IEEE)
def renumber_citations():
    """Nomori ulang sitasi sesuai urutan kemunculan pertama di teks, lalu urutkan daftar pustaka."""
    import re
    pat = re.compile(r"\[(\d+)\]")
    paras = list(body.iter(qn("w:p")))
    start = next(k for k, p in enumerate(paras)
                 if "".join(t.text or "" for t in p.iter(qn("w:t"))).strip() == "DAFTAR PUSTAKA")
    ref_paras = [p for p in paras[start + 1:]
                 if re.match(r"\[\d+\]", "".join(t.text or "" for t in p.iter(qn("w:t"))))][:len(refs)]
    order = []
    for p in paras[:start]:
        for t in p.iter(qn("w:t")):
            for m in pat.finditer(t.text or ""):
                k = int(m.group(1))
                if k not in order:
                    order.append(k)
    order += [k for k in range(1, len(refs) + 1) if k not in order]  # yang tidak dikutip di akhir
    new_no = {old: new for new, old in enumerate(order, 1)}
    for p in paras[:start]:
        for t in p.iter(qn("w:t")):
            if t.text and pat.search(t.text):
                t.text = pat.sub(lambda m: f"[{new_no[int(m.group(1))]}]", t.text)
    anchor = ref_paras[0].getprevious()
    for p in ref_paras:
        p.getparent().remove(p)
    for old in reversed(order):
        p = ref_paras[old - 1]
        t = next(p.iter(qn("w:t")))
        t.text = pat.sub(f"[{new_no[old]}]", t.text, count=1)
        anchor.addnext(p)
    print("Urutan sitasi:", {f"[{o}]": f"[{n_}]" for o, n_ in new_no.items()})


renumber_citations()
doc.save(DOCX)
print(f"DOCX disimpan: {DOCX}")


def export_pdf(path):
    """Memperbarui daftar isi/gambar/tabel lalu mengekspor ke PDF menggunakan MS Word (Windows)."""
    try:
        import win32com.client
    except ImportError:
        print("pywin32 tidak tersedia; buka DOCX di Word, Update Field, lalu Save As PDF secara manual.")
        return
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        d = word.Documents.Open(os.path.abspath(path))
        d.Fields.Update()
        for toc in d.TablesOfContents:
            toc.Update()
        d.Save()
        pdf = os.path.splitext(path)[0] + ".pdf"
        d.SaveAs2(os.path.abspath(pdf), FileFormat=17)
        print(f"PDF disimpan: {pdf}  (jumlah halaman: {d.ComputeStatistics(2)})")
        d.Close(False)
    finally:
        word.Quit()


export_pdf(DOCX)
