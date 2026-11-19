#!/usr/bin/env python3
"""Generate PDF ringkasan hasil pengujian robot self-balancing + pertanyaan pembimbing."""
from fpdf import FPDF
from fpdf.enums import XPos, YPos
import os

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
OUT = "/root/human-tracking-robot/docs/rangkuman_hasil_pengujian.pdf"


class PDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("DVS", "", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, "Ringkasan Hasil Pengujian Robot Self-Balancing Dua Roda", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("DVS", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Halaman {self.page_no()}/{{nb}}", align="C")


pdf = PDF()
pdf.add_font("DVS", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
pdf.add_font("DVS", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
pdf.set_auto_page_break(auto=True, margin=18)
pdf.alias_nb_pages()


def title(text):
    pdf.set_font("DVS", "B", 16)
    pdf.cell(0, 10, text, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def subtitle(text):
    pdf.set_font("DVS", "", 10)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 6, text, align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)


def h1(text):
    pdf.set_font("DVS", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 9, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)


def h2(text):
    pdf.set_font("DVS", "B", 11)
    pdf.cell(0, 7, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


def body(text):
    pdf.set_font("DVS", "", 10)
    pdf.multi_cell(0, 5.5, text)
    pdf.ln(2)


def bullet(text):
    pdf.set_font("DVS", "", 10)
    x = pdf.get_x()
    pdf.cell(5, 5.5, chr(8226))
    pdf.multi_cell(0, 5.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def table(headers, rows, widths):
    """Manual table renderer with correct borders, alignment, and wrapping."""
    pad = 1.5  # padding each side of a cell
    lh = 4.6   # line height
    total = sum(widths)

    def render_row(cells, widths_, bold=False, align="L"):
        # compute wrapped lines for each cell
        pdf.set_font("DVS", "B" if bold else "", 9)
        wrapped = []
        for cell, w in zip(cells, widths_):
            lines = pdf.multi_cell(w - 2 * pad, lh, str(cell), split_only=True)
            wrapped.append(lines)
        nlines = max(len(l) for l in wrapped)
        row_h = nlines * lh
        x = pdf.get_x()
        y = pdf.get_y()
        # page-break guard
        if y + row_h > pdf.page_break_trigger:
            pdf.add_page()
            x, y = pdf.get_x(), pdf.get_y()
        for i, (cell, w) in enumerate(zip(cells, widths_)):
            cx = x + sum(widths_[:i])
            cy = y
            pdf.rect(cx, cy, w, row_h, "D")
            pdf.set_xy(cx + pad, cy + 0.8)
            txt = "\n".join(wrapped[i])
            pdf.multi_cell(w - 2 * pad, lh, txt, align=align)
        pdf.set_xy(x, y + row_h)

    # header
    render_row(headers, widths, bold=True, align="C")
    for row in rows:
        render_row(row, widths, bold=False, align="L")
    pdf.ln(3)


# ============ HALAMAN SAMPUL ============
pdf.add_page()
pdf.ln(30)
title("Ringkasan Hasil Pengujian")
pdf.ln(2)
pdf.set_font("DVS", "B", 14)
pdf.cell(0, 9, "Robot Self-Balancing Dua Roda", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.set_font("DVS", "", 12)
pdf.cell(0, 8, "dengan Kendali PID", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
pdf.ln(12)
subtitle(
    "Haudil 'Ulum (2311107009)\n"
    "Teknik Elektro, Telkom University Purwokerto\n"
    "Pembimbing 1: Yulian Zetta Maulana, S.T., M.T.\n"
    "Pembimbing 2: Slamet Indriyanto, S.T., M.T.\n\n"
    "19 November 2026"
)
pdf.ln(6)
h2("Tujuan dokumen")
body(
    "Dokumen ini merangkum seluruh hasil pengujian tuning kendali PID pada robot "
    "self-balancing dua roda berbasis Arduino Nano dan MPU6050, menganalisis "
    "penyebab limit cycle yang tersisa, serta merumuskan pertanyaan yang perlu "
    "didiskusikan dengan pembimbing sebelum penyusunan Bab IV laporan Tugas Akhir."
)

# ============ 1. LATAR BELAKANG ============
pdf.add_page()
h1("1. Latar Belakang dan Tujuan Pengujian")
body(
    "Robot self-balancing dua roda berbasis Arduino Nano, MPU6050, dan driver L298N "
    "sudah mampu berdiri tegak namun masih menunjukkan osilasi tunak (limit cycle) "
    "dengan amplitudo sekitar \u00b14\u20136 derajat. Tujuan pengujian adalah mengecilkan "
    "osilasi tersebut ke arah \u00b11\u20132 derajat dengan mengubah satu variabel kontrol "
    "pada setiap pengujian, serta mengidentifikasi batas performa yang ditentukan "
    "oleh perangkat keras."
)
body(
    "Setiap percobaan mengubah satu parameter (Kp, Kd, deadzone sudut, MIN_ENGAGE, "
    "atau trim setpoint) sambil mempertahankan parameter lainnya, kemudian "
    "dievaluasi menggunakan metrik berikut pada 5 detik terakhir data perekaman "
    "(frekuensi sampel sekitar 50 Hz):"
)
bullet("RMS (Root Mean Square) error sudut \u2014 ukuran energi osilasi keseluruhan")
bullet("Persentase waktu dalam pita \u00b11\u00b0, \u00b12\u00b0, \u00b13\u00b0 \u2014 ukuran kualitas berdiri tegak")
bullet("Puncak error absolut \u2014 amplitudo maksimum osilasi")

# ============ 2. KONFIGURASI DASAR ============
h1("2. Konfigurasi Dasar (Baseline)")
body("Parameter awal yang menjadi pembanding seluruh varian:")
table(
    ["Parameter", "Nilai"],
    [
        ["Kp", "10"],
        ["Ki", "30"],
        ["Kd", "0.3"],
        ["ANGLE_DEADZONE_DEG", "0.8"],
        ["MIN_ABS_PWM", "60"],
        ["PWM_SCALE", "1.0"],
        ["Setpoint", "0"],
    ],
    [90, 90],
)
body(
    "Pemetaan PWM motor dilakukan secara monoton dari rentang 1..255 ke "
    "MIN_ABS_PWM..255, sehingga keluaran PID nonzero selalu menghasilkan PWM \u2265 60 "
    "dan tidak ada loncatan diskontinu pada ambang. Konfigurasi ini dipertahankan "
    "karena hasil pengujian menunjukkan penurunan MIN_ABS_PWM ke bawah 60 membuat "
    "motor tidak berputar, dan penurunan PWM_SCALE ke 0.5 melemahkan torsi penahan."
)

# ============ 3. HASIL PENGUJIAN ============
pdf.add_page()
h1("3. Hasil Pengujian Tuning")

h2("3.1 Variasi Kp (Kp = 8, 9, 10, 12, 15)")
body(
    "Pengujian Kp = 8 dan Kp = 9 menghasilkan performa lebih buruk daripada Kp = 10 "
    "(RMS sekitar 1.76\u20131.86\u00b0 pada permukaan kasar). Menaikkan Kp ke 12 dan 15, "
    "baik pada PID standar maupun PID manual dengan derivatif terfilter (low-pass "
    "D_ALPHA = 0.15), selalu menyebabkan overshoot dan robot tidak mampu berdiri "
    "tegak dari kondisi miring. Kp = 10 dipertahankan."
)

h2("3.2 Variasi Kd (0.3, 0.4, 1.0)")
body(
    "Kd = 1.0 membuat overshoot parah dan robot tidak mampu pulih dari kemiringan. "
    "Kd = 0.4 pada permukaan halus menghasilkan RMS 1.81\u00b0, waktu \u00b12\u00b0 71.6%, dan "
    "puncak \u00b15.01\u00b0 \u2014 lebih buruk daripada Kd = 0.3 (RMS 1.53\u00b0). Kenaikan Kd "
    "memperkuat noise derivatif sensor. Kd = 0.3 dipertahankan."
)

h2("3.3 Variasi Deadzone Sudut (0.4\u00b0, 0.6\u00b0, 0.8\u00b0, 1.0\u00b0)")
body("Hasil lengkap pada 5 detik terakhir:")
table(
    ["Deadzone", "Halus RMS", "Halus \u00b12\u00b0", "Kasar RMS", "Kasar \u00b12\u00b0"],
    [
        ["1.0\u00b0", "1.64\u00b0", "80%", "2.12\u00b0", "67%"],
        ["0.8\u00b0", "1.83\u00b0", "75%", "1.72\u00b0", "72%"],
        ["0.6\u00b0", "1.53\u00b0", "79%", "1.63\u00b0", "79%"],
        ["0.4\u00b0", "1.80\u00b0", "69%", "1.38\u00b0", "87%"],
    ],
    [30, 36, 32, 36, 32],
)
body(
    "Deadzone 0.6\u00b0 adalah satu-satunya konfigurasi yang unggul konsisten pada kedua "
    "permukaan. Deadzone 0.4\u00b0 memberikan hasil terbaik pada permukaan kasar (RMS "
    "1.38\u00b0, waktu \u00b12\u00b0 87%) namun memburuk pada permukaan halus, karena ambang "
    "kecil membuat motor terlalu sering menerima kick minimum akibat noise sensor. "
    "Deadzone dipilih 0.6\u00b0."
)

h2("3.4 Variasi MIN_ENGAGE (30, 40)")
body(
    "MIN_ENGAGE mematikan motor ketika keluaran PID mentah berada di bawah ambang "
    "tertentu, sehingga tidak ada kick PWM minimum. Hasil:"
)
table(
    ["Konfigurasi", "Halus RMS", "Halus \u00b12\u00b0", "Kasar RMS", "Kasar \u00b12\u00b0"],
    [
        ["Tanpa engage", "1.53\u00b0", "79%", "1.63\u00b0", "79%"],
        ["MIN_ENGAGE 30", "2.02\u00b0", "72.6%", "2.18\u00b0", "66.7%"],
        ["MIN_ENGAGE 40", "robot mudah jatuh", "-", "-", "-"],
    ],
    [46, 28, 26, 28, 26],
)
body(
    "Pada MIN_ENGAGE = 30, sekitar 78% waktu motor dalam keadaan mati pada 5 detik "
    "terakhir, namun RMS justru memburuk. Ambang 30 hampir selalu terlewati sehingga "
    "tidak banyak mengurangi aktivitas motor, sementara saat melewati ambang "
    "terjadi loncatan diskontinu dari 0 ke sekitar PWM 82. MIN_ENGAGE = 40 membuat "
    "robot mudah jatuh karena motor terlalu sering dimatikan sehingga kehilangan "
    "torsi penahan. MIN_ENGAGE tidak diadopsi sebagai baseline."
)

pdf.add_page()
h2("3.5 Trim Setpoint (+0.5\u00b0)")
body(
    "Trim setpoint +0.5\u00b0 pada permukaan kasar menghasilkan RMS 2.15\u00b0, waktu \u00b12\u00b0 "
    "63.1%, dan puncak \u00b15.88\u00b0. Dibandingkan setpoint 0 (RMS 1.87\u00b0, waktu \u00b12\u00b0 "
    "72.2%, puncak \u00b16.13\u00b0), trim menggeser posisi fisik robot tetapi tidak "
    "menghilangkan osilasi dan memperburuk metrik. Setpoint 0 dipertahankan."
)

# ============ 4. KONFIGURASI TERBAIK ============
h1("4. Konfigurasi Terbaik yang Terukur")
table(
    ["Parameter", "Nilai"],
    [
        ["Kp", "10"],
        ["Ki", "30"],
        ["Kd", "0.3"],
        ["ANGLE_DEADZONE_DEG", "0.6"],
        ["MIN_ABS_PWM", "60"],
        ["PWM_SCALE", "1.0"],
        ["Setpoint", "0"],
        ["MIN_ENGAGE", "tidak digunakan"],
    ],
    [90, 90],
)
body("Hasil pada 5 detik terakhir:")
table(
    ["Permukaan", "RMS", "\u00b11\u00b0", "\u00b12\u00b0", "\u00b13\u00b0", "Puncak"],
    [
        ["Halus", "1.53\u00b0", "51.4%", "79.4%", "94.5%", "\u00b14.37\u00b0"],
        ["Kasar", "1.63\u00b0", "41.8%", "79.3%", "93.9%", "\u00b14.54\u00b0"],
    ],
    [30, 24, 22, 22, 22, 28],
)
body(
    "Waktu pulih awal (dari kemiringan \u00b120\u00b0 menuju sekitar setpoint) mencapai "
    "sekitar 0.4\u20130.5 detik, menunjukkan respons transien yang cepat."
)

# ============ 5. ANALISIS ============
h1("5. Analisis Limit Cycle yang Tersisa")
body(
    "Osilasi \u00b14\u20135 derajat yang tersisa pada konfigurasi terbaik bukan berasal dari "
    "gain PID yang belum optimal. Hal ini dibuktikan oleh beberapa temuan:"
)
bullet(
    "Kenaikan gain (Kp > 10) selalu menyebabkan overshoot, bukan perbaikan."
)
bullet(
    "Ketika aktuator dimatikan pada error kecil (mode MIN_ENGAGE), robot "
    "dapat berdiri tegak tanpa osilasi. Ini menunjukkan kick PWM minimum "
    "(60) lebih besar daripada torsi koreksi yang dibutuhkan pada error kecil."
)
bullet(
    "Penggunaan derivatif terfilter tidak mengubah munculnya overshoot pada "
    "gain tinggi, sehingga noise derivatif bukan penyebab utama."
)
bullet(
    "Variasi antar-pengulangan pada permukaan yang sama sering lebih besar "
    "daripada selisih halus-kasar, menunjukkan faktor mekanis dominan."
)
body(
    "Faktor perangkat keras yang membatasi performa: torsi minimum motor "
    "(deadband gearbox), backlash mekanik, delay loop kendali, getaran sensor "
    "MPU6050, dan letak pusat massa. Perbaikan lebih lanjut memerlukan perubahan "
    "perangkat keras, bukan tuning PID."
)

# ============ 6. PENGAMATAN MIN_ENGAGE ============
pdf.add_page()
h1("6. Pengamatan Khusus: Robot Tegak Tanpa Osilasi pada MIN_ENGAGE")
body(
    "Pada mode MIN_ENGAGE, meskipun error rata-rata lebih tinggi, terdapat kondisi "
    "di mana robot dapat berdiri tegak tanpa osilasi. Mekanismenya: saat keluaran "
    "PID mentah berada di bawah ambang, motor dimatikan sehingga kick PWM minimum "
    "tidak muncul. Tanpa kick, tidak ada pelempar melewati setpoint, sehingga "
    "osilasi hilang."
)
body(
    "Namun perilaku ini bersifat lokal pada zona diam. Begitu gangguan eksternal "
    "(permukaan miring, dorongan, variasi beban) mendorong error melewati ambang, "
    "motor menyala kembali dan kick minimum memunculkan osilasi lagi. Pada "
    "MIN_ENGAGE = 40 zona diam lebar sehingga robot sering tenang, tetapi saat "
    "keluar zona, kick memukul plant yang kehilangan torsi penahan sehingga robot "
    "mudah jatuh."
)
body(
    "Pengamatan ini merupakan bukti empiris terkuat bahwa limit cycle bersumber "
    "dari torsi minimum motor, bukan dari gain PID. Untuk analisis lebih lanjut, "
    "diperlukan metrik tambahan: durasi kontinu dalam pita, jumlah kejadian keluar "
    "pita, dan persentase waktu motor mati."
)

# ============ 7. ARSITEKTUR ROBOT KEDUA ============
h1("7. Arsitektur Robot Kedua (Pelacak Manusia)")
body(
    "Sebagai pengembangan, dirancang robot pelacak manusia berbasis Raspberry Pi 3 "
    "Model B+, webcam, driver L298N mini, dan servo SG90. Deteksi menggunakan OpenCV "
    "HOG + SVM, target dikunci melalui antarmuka web. Kode tersedia pada repositori "
    "github.com/haudilulum/human-tracking-robot. Arsitektur ini tidak terkait langsung "
    "dengan tuning PID robot balancing, namun menjadi rencana pengembangan lanjutan."
)

# ============ 8. KESIMPULAN ============
pdf.add_page()
h1("8. Kesimpulan Sementara")
bullet(
    "Konfigurasi terbaik terukur: Kp = 10, Ki = 30, Kd = 0.3, deadzone 0.6\u00b0, "
    "tanpa MIN_ENGAGE. Menghasilkan RMS 1.53\u20131.63\u00b0 dan waktu dalam \u00b12\u00b0 sekitar "
    "79% pada kedua permukaan."
)
bullet(
    "Limit cycle \u00b14\u20135\u00b0 tersisa dibatasi oleh torsi minimum motor dan mekanik, "
    "bukan oleh gain PID. Sudah diuji Kp 8/9/10/12/15, Kd 0.3/0.4/1.0, deadzone "
    "0.4/0.6/0.8/1.0\u00b0, MIN_ENGAGE 30/40, trim setpoint, dan derivatif terfilter."
)
bullet(
    "Pengamatan berdiri tegak tanpa osilasi pada MIN_ENGAGE mengkonfirmasi kick PWM "
    "minimum sebagai penyebab osilasi."
)
bullet(
    "Perbaikan signifikan memerlukan motor dengan deadband lebih kecil (gearbox "
    "rasio lebih tinggi atau motor brushless + ESC)."
)

# ============ 9. PERTANYAAN PEMBIMBING ============
h1("9. Pertanyaan untuk Pembimbing")
body(
    "Berikut pertanyaan yang perlu didiskusikan sebelum penyusunan Bab IV:"
)

qs = [
    ("Metrik evaluasi",
     "Apakah metrik RMS, persentase waktu dalam pita \u00b11/2/3\u00b0, dan puncak error "
     "yang digunakan sudah memadai untuk membuktikan kestabilan? Atau perlu "
     "ditambahkan metrik transien standar seperti waktu naik, waktu steady-state, "
     "overshoot persen, dan error steady-state untuk konsistensi dengan literatur?"),
    ("Batas osilasi sebagai hasil",
     "Apakah hasil RMS 1.53\u20131.63\u00b0 dengan puncak \u00b14.5\u00b0 dapat diterima sebagai "
     "hasil TA, atau harus diposisikan sebagai kegagalan mencapai target \u00b11\u20132\u00b0? "
     "Bagaimana framing yang tepat mengingat batasnya bersifat perangkat keras?"),
    ("Pengujian tambahan",
     "Apakah diperlukan pengulangan pengujian (misal 3\u20135 kali per konfigurasi) "
     "untuk menilai signifikansi perbedaan permukaan halus vs kasar, mengingat "
     "variasi antar-run cukup besar?"),
    ("Perbandingan dengan jurnal",
     "Jurnal pembanding melaporkan overshoot 0.6%, error steady-state 0.6%, dan "
     "waktu steady-state 4.5 detik pada setpoint 177.5\u00b0. Namun grafiknya memakai "
     "metrik transien yang berbeda dengan metrik RMS dan pita waktu. Apakah "
     "perbandingan langsung dengan jurnal perlu dilakukan, atau cukup didiskusikan "
     "sebagai konteks?"),
    ("Bukti MIN_ENGAGE",
     "Pengamatan robot tegak tanpa osilasi pada MIN_ENGAGE berbasis observasi "
     "visual, belum dikuantifikasi. Apakah perlu pengujian khusus dengan metrik "
     "durasi kontinu dalam pita untuk menjadikannya bukti formal di Bab IV?"),
    ("Ganti motor",
     "Rekomendasi teknis adalah mengganti motor dengan deadband lebih kecil. "
     "Apakah perubahan perangkat keras semacam ini masih dalam lingkup TA, atau "
     "cukup ditulis sebagai saran pengembangan di Bab V?"),
    ("Ruang lingkup Bab IV",
     "Apakah arsitektur robot kedua (pelacak manusia berbasis Raspberry Pi) perlu "
     "dimasukkan ke laporan, atau cukup dibahas terpisah?"),
]
for i, (judul, isi) in enumerate(qs, 1):
    pdf.set_font("DVS", "B", 10)
    pdf.cell(0, 6, f"{i}. {judul}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("DVS", "", 10)
    pdf.multi_cell(0, 5.5, isi)
    pdf.ln(3)

# ============ 10. LANGKAH SELANJUTNYA ============
h1("10. Langkah Selanjutnya")
bullet("Konfirmasi ruang lingkup Bab IV dan metrik evaluasi dengan pembimbing.")
bullet("Melakukan pengulangan pengujian terkontrol (3\u20135 kali) untuk konfigurasi terbaik.")
bullet("Mendokumentasikan pengamatan MIN_ENGAGE dengan metrik durasi stabilitas.")
bullet("Menyusun Bab III (Perancangan Sistem) dan Bab IV (Hasil dan Analisis).")

pdf.output(OUT)
print("PDF written:", OUT)
print("Pages:", pdf.page_no())
