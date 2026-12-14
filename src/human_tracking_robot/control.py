"""Target lock dan kontrol diferensial.

Kontroler sengaja konservatif: motor hanya diperintah saat target terkunci
masih terlihat baru-baru ini. Selain itu keluaran motor nol.

Robot ini tidak memakai servo pan: arah hadap kamera tetap, jadi target yang
bergeser ke samping hanya mengubah perintah putar (diferensial) kedua roda.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

from .appearance import Signature, blend_signature, signature_similarity
from .config import ControlConfig
from .hardware import Command


def distance_band(control: ControlConfig) -> tuple[float, float]:
    """Rentang tinggi bounding box (px) tempat robot berhenti maju/mundur."""
    return (
        control.distance_target_height_px - control.distance_tolerance_px,
        control.distance_target_height_px + control.distance_tolerance_px,
    )


def box_action(box_h: float, box_cx: float, frame_width: float,
               control: ControlConfig, settled: bool = False) -> str:
    """Keputusan gerak dari bounding box: BELOK / MAJU / MUNDUR / BERHENTI.

    Dipakai kontroler dan dashboard (baris "Kotak target") sekaligus, supaya
    aksi yang tampil selalu sama dengan perintah yang dikirim ke motor.
    """
    dx = (box_cx - frame_width / 2.0) / frame_width if frame_width else 0.0
    if abs(dx) > control.center_tolerance:
        return "BELOK"
    return distance_action(box_h, control, settled)


def distance_action(box_h: float, control: ControlConfig,
                    settled: bool) -> str:
    """Keputusan maju/mundur/berhenti dengan histeresis.

    `settled` True berarti robot sudah berada di pita berhenti. Selama settled,
    pita diperlebar sebesar distance_hysteresis_px di kedua sisi, sehingga
    noise tinggi kotak beberapa piksel tidak memicu maju-mundur bergantian.
    """
    low, high = distance_band(control)
    if settled:
        low -= control.distance_hysteresis_px
        high += control.distance_hysteresis_px
    if box_h > high:
        return "MUNDUR"
    if box_h < low:
        return "MAJU"
    return "BERHENTI"


@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    weight: float
    # Tanda tangan warna torso; None berarti gating penampilan tidak dipakai.
    hist: Optional[Sequence[float]] = None


def contains(detection: Detection, x: float, y: float) -> bool:
    return (
        detection.x <= x <= detection.x + detection.w
        and detection.y <= y <= detection.y + detection.h
    )


class TargetController:
    def __init__(self, control: ControlConfig) -> None:
        self.control = control
        self.locked_box: Optional[tuple[float, float, float, float]] = None
        self.last_seen_at: float = 0.0
        self.last_height: Optional[float] = None
        # Akumulator pulsa belok (lihat _pulsed). Nilai 0..1 menyatakan sisa
        # jatah "on" yang belum diberikan.
        self._pulse_acc: float = 0.0
        # Pulsa yang SEDANG keluar dan batas waktunya. Satu periode kendali
        # (0,08 s) terlalu pendek untuk mengalahkan gesekan statis gearbox:
        # motor berkedut lalu diam, jadi robot tampak "tidak mau belok" walau
        # PWM sudah di atas lantai. Mode pencarian tidak terkena masalah ini
        # karena menembak kontinu ~0,25 s. Pulsa belok karena itu di-latch
        # selama turn_pulse_s, bukan satu tick.
        self._pulse_until: float = 0.0
        self._pulse_pwm: int = 0
        # Waktu saat koreksi dinyatakan SELESAI (target menyeberang / tanda
        # berbalik). Latch pulsa tidak boleh menyala lagi sesudah ini, tapi
        # TETAP menyala bila berhentinya hanya karena anggaran sudut habis -
        # motor butuh turn_pulse_s penuh untuk mengalahkan gesekan statis.
        self._pulse_cancel_at: float = -1e9
        # True bila kotak target pernah BENAR-BENAR bergeser sejak acuan
        # sudut ditetapkan. Selama False, anggaran tidak boleh bertambah dari
        # estimasi PWM - kalau bertambah, putaran imajiner menghabiskan
        # anggaran sementara roda belum berputar dan robot berhenti.
        self._moved_since_ref: bool = False
        # Kotak + waktu burst maju/mundur terakhir. Sama seperti belok:
        # gerbang berbasis kotak mencegah burst diulang pada data yang sama.
        self._last_move_box: Optional[tuple] = None

        self._last_move_at: float = -1e9
        # Perkiraan px per (PWM x detik) untuk rem prediktif, dipelajari dari
        # pergeseran tinggi kotak antar deteksi. Nilai awal konservatif; makin
        # sering robot bergerak, makin tepat.
        # px per (PWM x detik). Orde besarnya: robot menempuh ~120 px dalam
        # 1,5 s pada PWM 110 -> ~0,7. Nilai ini hanya titik awal; gain
        # diperbarui dari pergeseran kotak nyata setiap deteksi.
        self._px_gain: float = 0.5
        self._px_gain_samples: int = 0
        # Tinggi kotak dan waktu saat pengukuran terakhir dipakai.
        self._last_move_h: Optional[float] = None
        self._last_move_t: float = -1e9
        self._move_pwm_sum: float = 0.0
        # Anggaran putar: sudut (derajat) yang masih boleh ditempuh untuk
        # koreksi yang sedang berjalan. Dihitung ulang setiap ada deteksi
        # baru, lalu menyusut selama robot berputar. Tanpa ini perintah belok
        # yang sama diulang ~12 kali (periode 0,08 s) selama satu selang
        # inferensi ~1 s, sehingga robot menyapu 25-30 derajat dan melewati
        # target yang cuma butuh 5 derajat.
        self._turn_budget_deg: float = 0.0
        self._last_turn_at: Optional[float] = None
        # Nilai dx yang menjadi acuan anggaran putar berjalan. Anggaran hanya
        # diisi ulang bila dx berubah berarti; kotak yang digeser optical flow
        # tiap frame tidak dihitung sebagai koreksi baru.
        self._budget_dx: Optional[float] = None
        self._budget_at: Optional[float] = None
        # Pembatas keras per-lock: sudut yang dibutuhkan saat target dikunci
        # dan total sudut yang sudah disapu sejak itu. Tidak bergantung pada
        # kalibrasi, jadi tetap benar walau deg_per_pwm meleset.
        self._lock_need_deg: Optional[float] = None
        self._lock_dx0: Optional[float] = None
        # Mesin burst belok: burst pendek -> diam (settle) -> ukur ulang.
        self._burst_started: Optional[float] = None
        self._settle_until: float = 0.0
        # Gain belajar: rasio laju putar sebenarnya terhadap deg_per_pwm
        # tertulis. Diperbarui tiap kali satu burst selesai dan sudutnya bisa
        # diukur dari pergeseran target. Mulai 1.0 = percaya nilai config.
        self._turn_gain: float = 1.0
        # Sudut yang sudah ditempuh burst berjalan (derajat, estimasi).
        self._burst_deg: float = 0.0
        self._burst_dx0: Optional[float] = None
        # Sisa anggaran yang lebih kecil dari satu pulsa. Tidak dibuang, tapi
        # ditabung: tanpa tabungan ini robot berhenti permanen beberapa derajat
        # di luar tengah, karena setiap deteksi baru memberi anggaran yang
        # kembali lebih kecil dari satu pulsa.
        self._turn_carry_deg: float = 0.0
        # Mesin burst maju/mundur, alasan sama dengan burst belok: deteksi ~1 s
        # sedangkan periode kendali 0,08 s, jadi perintah jarak yang sama
        # diulang ~12 kali dan robot menembus pita berhenti.
        self._move_started: Optional[float] = None
        self._move_settle_until: float = 0.0
        self._move_action: str = "BERHENTI"
        # Histeresis: setelah berhenti, target harus keluar pita sejauh
        # distance_hysteresis_px sebelum robot bergerak lagi.
        self._distance_settled: bool = False

        self.appearance: Optional[Signature] = None
        # State mencari ulang target yang hilang lewat timeout.
        self._searching = False
        self._search_dir = 1  # -1 = putar kiri, +1 = putar kanan
        # Mesin burst pencarian: putar sebentar, diam lama supaya kamera
        # sempat menghasilkan frame tajam. Berputar terus membuat gambar blur
        # dan model tidak pernah menemukan target.
        self._search_started: Optional[float] = None
        # Waktu deteksi terakhir yang SUDAH dipakai untuk memerintahkan pulsa.
        # Satu pulsa per data segar: dengan inferensi ~1 detik dan periode
        # kendali 0,08 detik, perintah yang sama diulang ~12 kali dan robot
        # menyapu 12 pulsa untuk satu koreksi - itulah overshoot yang membuat
        # target terlewat. Menunggu data baru membatasi overshoot maksimum
        # pada SATU pulsa, berapa pun laju putar sebenarnya.
        self._last_fire_seen: float = -1.0
        # Kotak target saat pulsa terakhir keluar. Gerbang "satu pulsa per
        # deteksi segar" TIDAK boleh memakai last_seen_at: camera.snapshot()
        # menyajikan kotak yang sama selama 1,67 detik, dan command()
        # memanggil update() tiap 0,08 detik sehingga last_seen_at selalu
        # segar. Penanda yang benar adalah kotak itu sendiri.
        self._last_fire_box: Optional[tuple] = None
        self._last_fire_at: float = -1e9
        # Aksi terakhir (BELOK/MAJU/MUNDUR/BERHENTI): dipakai mendeteksi
        # transisi supaya pulsa belok pertama tidak perlu menabung duty dulu.
        self._last_action: str = ""
        # Kapan pulsa yang sedang berjalan harus berhenti (dipendekkan
        # sebanding galat). Dihitung sekali saat pulsa dimulai.
        self._pulse_stop_at: float = 0.0
        # Acuan belajar gain per pulsa: dx sebelum pulsa dan sudut yang
        # diperkirakan keluar oleh pulsa itu.
        self._gain_dx0: Optional[float] = None
        self._gain_deg: float = 0.0
        # Berapa pulsa keluar sejak acuan sudut ditetapkan. Dipakai memutus
        # kunci "anggaran habis" ketika target tidak bergeser sama sekali.
        self._pulses_since_ref: int = 0
        # Waktu acuan sudut ditetapkan. PENTING: jangan pakai
        # _pulses_since_ref sebagai syarat buka-koreksi-baru. Penghitung itu
        # HANYA naik ketika pulsa benar-benar keluar, sedangkan cabang
        # "anggaran habis" justru tidak pernah mengeluarkan pulsa - jadi
        # syarat itu tidak pernah tercapai dan robot diam permanen dengan
        # status BELOK. Waktu selalu maju, jadi aman.
        self._ref_at: float = -1e9
        self._search_settle_until: float = 0.0
        # Sudut yang sudah disapu pencarian pada putaran ini. Timer buta
        # berhenti sebelum 360 derajat karena cap burst + jeda tidak
        # menghasilkan sapuan penuh; akumulator ini membuat sapuan berhenti
        # tepat setelah satu putaran.
        self._search_deg: float = 0.0

    def lock(self, x: float, y: float, w: float, h: float,
             hist: Optional[Sequence[float]] = None) -> None:
        self.locked_box = (float(x), float(y), float(w), float(h))
        self.last_height = float(h)
        self.last_seen_at = time.monotonic()
        self.appearance = tuple(hist) if hist else None
        self._lock_dx0 = None
        self._lock_need_deg = None

    def unlock(self) -> None:
        self.locked_box = None
        self.last_height = None
        self.appearance = None
        self._searching = False
        self._lock_need_deg = None
        self._lock_dx0 = None

    def is_locked(self) -> bool:
        return self.locked_box is not None

    def is_searching(self) -> bool:
        return self._searching

    def _center(self) -> tuple[float, float]:
        assert self.locked_box is not None
        x, y, w, h = self.locked_box
        return x + w / 2.0, y + h / 2.0

    def select(self, detections: list[Detection],
               frame_width: Optional[float] = None) -> Optional[Detection]:
        """Pilih deteksi yang merupakan target terkunci.

        Dua tahap. Tahap pertama seperti sebelumnya: kandidat harus memuat
        titik pusat kotak lama, jadi target yang hampir diam selalu terpilih.
        Bila tidak ada yang memuat - target bergerak cepat atau kamera baru
        saja berputar - tahap kedua memilih kandidat terdekat dari pusat lama
        yang lolos gerbang penampilan, asalkan jaraknya masih wajar. Tanpa
        tahap kedua, satu kali target melesat keluar dari kotak lama sudah
        cukup membuat lock dilepas dan robot masuk mode mencari.
        """
        if self.locked_box is None:
            return None
        cx, cy = self._center()
        best: Optional[Detection] = None
        best_distance = float("inf")
        cadangan: Optional[Detection] = None
        cadangan_jarak = float("inf")
        cadangan_luar: Optional[Detection] = None
        cadangan_luar_jarak = float("inf")
        for det in detections:
            if not contains(det, cx, cy):
                # Kandidat cadangan: lolos gerbang penampilan dan tidak jauh
                # lebih dari tinggi target (satu langkah orang berjalan).
                if self.appearance is not None and det.hist is not None:
                    similarity = signature_similarity(self.appearance, tuple(det.hist))
                    if similarity < self.control.appearance_threshold:
                        continue
                jauh = abs(det.x + det.w / 2.0 - cx) + abs(det.y + det.h / 2.0 - cy)
                # Batas memakai lebar target, bukan tingginya: tinggi orang
                # besar (300 px) sehingga batas itu meloloskan orang lain di
                # ujung frame. Dua lebar target cukup untuk satu-dua frame
                # gerak cepat, tapi tidak sampai ujung frame.
                # Batas jendela cadangan memakai LEBAR FRAME, bukan lebar
                # kotak. Satu pulsa belok menempuh ~13 derajat, dan target di
                # frame 480 px bergeser ~110 px - jauh melebihi 2x lebar kotak
                # (160 px) kalau target kecil. Dengan batas lama, satu pulsa
                # sudah cukup membuat select() mengembalikan None -> lock
                # dilepas -> robot masuk mode cari dan DIAM. Itu gejala
                # "robot tidak mau belok, hanya roda sebelah yang mutar".
                # Gerbang penampilan tetap menjaga agar orang lain ditolak.
                batas = frame_width if frame_width else det.w * 2.0
                if jauh <= batas and jauh < cadangan_jarak:
                    cadangan, cadangan_jarak = det, jauh
                # Di luar jendela pun tetap diingat kalau penampilannya cocok
                # DAN kotaknya masih menyentuh frame. Robot yang berbelok cepat
                # (atau target yang berjalan menjauh) menggeser kotak melebihi
                # satu lebar frame. Dengan hanya jendela, select() balik None,
                # locked_box tidak pernah diperbarui, dx mentok di nilai lama,
                # dan robot berputar terus satu arah tanpa henti - terukur dx
                # -3,1 (-312% lebar frame) sebelum target hilang. Penampilan
                # tetap menjaga agar orang lain tidak dikira target.
                if (frame_width and det.x + det.w > 0 and det.x < frame_width
                        and jauh < cadangan_luar_jarak):
                    cadangan_luar, cadangan_luar_jarak = det, jauh
                continue
            # Gerbang penampilan: orang lain yang berada di posisi sama tetap
            # ditolak kalau warna/pakaiannya berbeda dari target terkunci.
            if self.appearance is not None and det.hist is not None:
                similarity = signature_similarity(self.appearance, det.hist)
                if similarity < self.control.appearance_threshold:
                    continue
            distance = abs(det.x + det.w / 2.0 - cx) + abs(det.y + det.h / 2.0 - cy)
            if distance < best_distance:
                best = det
                best_distance = distance
        if best is not None:
            return best
        if cadangan is not None:
            return cadangan
        return cadangan_luar

    def update(self, detection: Optional[Detection], now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        if detection is not None:
            self.locked_box = (detection.x, detection.y, detection.w, detection.h)
            self.last_height = detection.h
            self.last_seen_at = now
            self._searching = False  # target ketemu lagi
            if detection.hist is not None:
                self.appearance = blend_signature(self.appearance, detection.hist)

    def _reacquire(self, detections: list[Detection]) -> Optional[Detection]:
        """Cari deteksi dengan penampilan paling mirip target terkunci.

        Berbeda dengan `select()` yang mengharuskan kandidat memuat titik
        pusat kotak lama (target diam di tempat), pencarian ulang boleh
        menangkap target di mana pun dalam frame - robot yang berputar akan
        melihatnya dari arah lain. Tanpa appearance, kandidat tidak bisa
        diverifikasi dan dibiarkan lewat.
        """
        if self.appearance is None:
            return None
        best: Optional[Detection] = None
        best_sim = self.control.appearance_threshold
        for det in detections:
            if det.hist is None:
                continue
            similarity = signature_similarity(self.appearance, det.hist)
            if similarity >= best_sim:
                best, best_sim = det, similarity
        return best

    def _turn_within_budget(self, magnitude: int, direction: float,
                            dx: float, now: float,
                            control: ControlConfig) -> tuple[int, float]:
        """Batasi total sudut belok untuk SATU koreksi.

        Kecepatan putar sudah diatur `_pulsed` (akumulator duty: rerata PWM
        sebanding galat, setiap pulsa di atas stall). Fungsi ini hanya menjaga
        hal yang tidak bisa dijaga `_pulsed`: total sudut yang disapu untuk
        satu koreksi tidak melebihi sudut yang dibutuhkan.

        Tanpa batas ini, target yang diam di tepi frame membuat robot
        mengulang pulsa lantai selamanya - terukur 32 derajat untuk kebutuhan
        15,9, target menyeberang tengah, keluar frame sisi lain, lock hilang.

        Sudut yang sudah disapu dihitung dari dx NYATA (pergeseran target di
        frame), bukan dari integrasi PWM: integrasi PWM-lah yang meleset saat
        deg_per_pwm salah kalibrasi.
        """
        # Jeda setelah overshoot: biarkan kamera dan optical flow menetapkan
        # posisi target yang baru sebelum mengoreksi lagi.
        galat_deg = abs(dx) * control.fov_deg
        if now < self._settle_until:
            return 0, 0.0
        # Satu pulsa per deteksi segar. Deteksi hanya diperbarui ~1x/detik
        # (inferensi), sedangkan periode kendali 0,08 detik: tanpa gerbang ini
        # perintah yang sama diulang 12 kali dan satu koreksi menyapu 12 pulsa
        # (~150 derajat) padahal yang dibutuhkan 16. Target menyeberang dan
        # keluar frame. Menunggu data baru membatasi overshoot maksimum pada
        # satu pulsa, berapa pun laju putar sebenarnya dan berapa pun salah
        # kalibrasi deg_per_pwm.
        # Satu pulsa per deteksi segar, TAPI dengan batas waktu: kalau kotak
        # belum berubah padahal sudah lewat turn_settle_s, tetap boleh
        # menembak lagi. Tanpa batas waktu, deteksi 0,60 fps berarti satu
        # pulsa per 1,67 detik - robot merangkak terlalu lambat untuk
        # mengejar target yang bergerak.
        # Gerbang ini WAJIB berbasis waktu saja. Versi sebelumnya mensyaratkan
        # kotak target BERUBAH sebelum boleh menembak lagi. Di lapangan
        # (deteksi 0,60 fps, target diam di pinggir frame) kotak tidak pernah
        # berubah, jadi gerbangnya menahan selamanya: robot menembak sekali
        # lalu diam, menunggu perubahan yang tidak akan datang. Terukur hanya
        # 25% duty - pulsa 0,24 s tiap 1,6 s - dan mata membacanya sebagai
        # "tidak mau belok". Mode pencarian tidak melewati fungsi ini sama
        # sekali, itu sebabnya search bisa berputar normal.
        if now - self._last_fire_at < control.turn_settle_s:
            return 0, 0.0
        # Kotak BASI = posisi target tidak diketahui lagi. Deteksi di Pi
        # datang tiap ~1,6 s, sedangkan settle hanya 0,1 s: tanpa gerbang ini
        # robot menembak ~9 pulsa berturut-turut pada kotak yang SAMA, dan
        # pada simulasi dx nyata menyeberang dari +0,60 ke -0,58 sebelum satu
        # pun deteksi baru datang. Itu osilasi yang dilaporkan. Menunggu data
        # baru membatasi overshoot maksimum pada satu pulsa.

        if self._lock_dx0 is None:
            self._lock_dx0 = dx
            self._lock_need_deg = galat_deg
            self._pulses_since_ref = 0
            self._ref_at = now
            self._moved_since_ref = False
            return magnitude, galat_deg

        # Tanda dx berbalik = target sudah menyeberang titik tengah. Robot
        # WAJIB berhenti berbelok sekarang: berapa pun laju putar sebenarnya,
        # berbelok lagi hanya menjauh. Tanpa ini, robot yang berputar lebih
        # cepat daripada dugaan akan melewati target, berbelok balik, melewati
        # lagi - spiral yang makin lebar (terukur dx -6,7 di simulasi).
        # Overshoot ini juga bukti langsung bahwa deg_per_pwm terlalu kecil,
        # jadi gain dinaikkan sebanding.
        if self._lock_dx0 * dx < 0:
            # Tanda berbalik bisa berarti dua hal: target benar-benar
            # menyeberang (gain terlalu kecil) ATAU robot berputar terus
            # memakai kotak basi lalu kotak baru datang sudah di sisi lain.
            # Kasus kedua TIDAK membuktikan apa pun soal gain - belajar dari
            # situ justru membuat gain meledak dan putaran makin liar.
            # Hanya belajar bila penyeberangannya JAUH lebih besar dari satu
            # pulsa - kalau tidak, itu cuma overshoot normal satu pulsa dan
            # gain akan membengkak tanpa sebab (terukur 2,84), membuat latch
            # selalu dipotong dan motor hanya berkedut.
            seberang = (abs(self._lock_dx0) + abs(dx)) * control.fov_deg
            if (now - self.last_seen_at <= control.stale_turn_s
                    and seberang > 2.0 * self._pulse_deg()):
                if self._burst_deg > 1e-6:
                # Sudut nyata yang ditempuh = |dx0| + |dx| (menyeberang nol).
                    nyata = (abs(self._lock_dx0) + abs(dx)) * control.fov_deg
                    rasio = nyata / self._burst_deg
                    self._turn_gain *= 0.5 + 0.5 * min(max(rasio, 1.0), 6.0)
                    self._turn_gain = max(
                        control.turn_gain_min,
                        min(control.turn_gain_max, self._turn_gain))
            # Tandai overshoot: jangan buru-buru belok balik. Robot sudah
            # MELEWATI titik tengah, jadi koreksi ini SELESAI - bukan koreksi
            # baru ke arah sebaliknya. Tanpa jeda ini robot langsung berbelok
            # balik dengan PWM penuh dan melewati lagi (spiral makin lebar,
            # terukur dx -6,7).
            self._lock_dx0 = dx
            self._lock_need_deg = abs(dx) * control.fov_deg
            self._burst_deg = 0.0
            self._pulse_acc = 0.0
            self._pulses_since_ref = 0
            self._moved_since_ref = False
            # Tanda berbalik = pulsa sebelumnya MENYEBERANG. Acuan baru, jadi
            # sudut yang sudah ditempuh harus dinolkan; kalau tidak, sisa
            # sudut dihitung terhadap pulsa lama dan selalu 0 -> robot berhenti
            # 12 derajat di luar tengah.
            self._burst_deg = 0.0
            self._pulse_acc = 0.0
            self._settle_until = now + control.turn_settle_s
            self._pulse_cancel_at = now
            return 0, 0.0

        # Galat MEMBESAR sementara robot berbelok ke arah galat = salah satu
        # dari dua hal: target menjauh lebih cepat daripada putaran robot,
        # atau robot sudah melewati dan data lama belum diperbarui. Dua-duanya
        # dijawab sama: BERHENTI berbelok dan beri jeda supaya posisi target
        # ditetapkan ulang. Versi lama justru menghitung ulang anggaran dan
        # MELANJUTKAN putaran, sehingga target terdorong keluar frame lalu
        # hilang - keluhan "objek terlewat saat belok".
        # Acuan HARUS dipindahkan ke posisi sekarang. Versi lama membiarkan
        # _lock_dx0 tetap, dan itu membekukan koreksi SELAMANYA begitu target
        # bergeser lebih jauh dari posisi saat koreksi dimulai: syarat
        # |dx| > |_lock_dx0| jadi benar di setiap tick, return 0 berulang,
        # dan satu-satunya jalan keluar adalah mengunci ulang target. Gejala
        # lapangan persis itu - "kadang harus klik target lagi baru mau
        # belok". Terjadi saat orang berjalan ke tepi frame, bukan saat diam.
        if abs(dx) > abs(self._lock_dx0) + 1e-9:
            self._pulse_acc = 0.0
            self._settle_until = now + control.turn_settle_s
            self._lock_dx0 = dx
            self._lock_need_deg = abs(dx) * control.fov_deg
            self._burst_deg = 0.0
            return 0, 0.0

        if self._lock_need_deg is None:
            return magnitude, galat_deg
        # Sudut yang sudah TERUKUR dari dx (pergeseran target di frame) vs
        # yang diperkirakan dari PWM. Yang menentukan kapan berhenti adalah
        # pengukuran; estimasi hanya dipakai selama pengukuran belum bergerak
        # sama sekali (deteksi statis / target diam persis di tempat).
        terukur = (abs(self._lock_dx0) - abs(dx)) * control.fov_deg
        # Estimasi integrasi PWM dan pengukuran pergeseran frame HARUS
        # disinkronkan setiap kali pengukuran segar datang. Tanpa ini
        # keduanya bercabang: estimasi bilang 16 derajat, pengukuran 9, dan
        # `tersapu` memakai yang lebih kecil -> sisa muncul lagi -> robot
        # mengulang koreksi yang sudah selesai, lalu gain belajar dari rasio
        # yang salah dan menurun, yang justru MEMBESARKAN pwm_laju. Robot
        # berputar bolak-balik melewati target (terukur 22-47% lebar frame).
        if terukur > 1e-6:
            tersapu = max(terukur, self._burst_deg) if self._burst_deg > 0 else terukur
        else:
            tersapu = self._burst_deg
        # Anggaran sudut HABIS = berhenti berbelok, tidak peduli apakah
        # pengukuran masih bergerak atau tidak. Pemeriksaan "sisa < satu
        # pulsa" saja tidak cukup: kalau sisa sudah negatif (anggaran
        # terlampaui), kondisi itu tidak pernah tercapai dan pulsa terus
        # keluar - terukur dx -3,1 (312% lebar frame) sebelum target keluar
        # bidang pandang.
        # Anggaran habis. Dua kemungkinan, dan keduanya butuh jawaban
        # berbeda. Kalau target SUDAH mendekati tengah, koreksi selesai -
        # diam. Kalau target MASIH jauh di luar toleransi, anggaran itu
        # sudah tidak relevan (target bergeser, robot tidak menempuh sudut
        # yang diperkirakan, atau deteksi macet): buka koreksi BARU dari
        # posisi sekarang. Versi sebelumnya mengunci terus di sini, dan
        # karena status tetap BELOK sementara motor nol, gejalanya persis
        # "status belok tapi robot diam saja".
        if tersapu >= self._lock_need_deg - 1e-9:
            # Anggaran habis. Ini TIDAK boleh mengunci robot diam selama
            # target masih di luar toleransi.
            #
            # Pelajaran dari lapangan: deteksi 0.60 fps, dan camera.snapshot()
            # menyajikan kotak yang SAMA selama 1,67 detik. command() memanggil
            # update() tiap tick 0,08 detik, jadi last_seen_at selalu segar
            # dan |dx| tidak pernah berubah sedikit pun. Syarat "harus ada
            # kemajuan" karena itu tidak pernah terpenuhi -> robot diam
            # selamanya dengan status BELOK. Persis yang dilaporkan.
            #
            # Jawabannya: hitung berapa pulsa yang sudah keluar sejak acuan
            # ditetapkan. Kalau sudah cukup banyak sementara target TIDAK
            # bergeser, berarti sudut per pulsa jauh lebih kecil dari dugaan
            # (kalibrasi deg_per_pwm meleset jauh ke bawah) atau target
            # berjalan menjauh secepat putaran. Dua-duanya dijawab dengan
            # membuka koreksi baru - kalau tidak, robot berhenti permanen.
            self._pulse_acc = 0.0
            if abs(dx) <= control.center_tolerance:
                return 0, 0.0
            # Acuan ini sudah berumur cukup lama sementara target masih di
            # luar toleransi -> buka koreksi baru dari posisi sekarang.
            # Berbasis waktu, bukan jumlah pulsa: cabang ini tidak pernah
            # memancarkan pulsa sehingga penghitung pulsa mustahil naik.
            if now - self._ref_at >= control.turn_give_up_s:
                self._lock_dx0 = dx
                self._lock_need_deg = galat_deg
                self._burst_deg = 0.0
                self._pulses_since_ref = 0
                self._ref_at = now
                self._moved_since_ref = False
                return magnitude, galat_deg
            return 0, 0.0
        sisa = self._lock_need_deg - tersapu
        # Jangan pernah memblokir total di sini. Blokir total pernah membuat
        # galat 5,8 derajat (kurang dari satu pulsa 6,4 derajat) membeku:
        # sisa < setengah pulsa -> return 0 selamanya, robot berhenti 5,8
        # derajat di luar tengah dan tidak pernah mengoreksi. Cukup kembalikan
        # sisa-nya; _pulsed yang mengatur duty supaya pulsa terakhir keluar
        # jarang sehingga tidak melewati target.
        if sisa <= 0.0:
            self._pulse_acc = 0.0
            return 0, 0.0
        # Gain belajar dari TOTAL koreksi: sudut nyata vs sudut yang
        # diperintahkan. Ini yang membuat robot berhenti tepat walau
        # deg_per_pwm meleset jauh - tanpa ini estimasi selalu mengalahkan
        # pengukuran dan robot diblokir 15 derajat sebelum tengah.
        # Gain belajar dari perbandingan estimasi LAMA vs pengukuran, dihitung
        # SEBELUM estimasi disinkronkan - kalau tidak rasionya selalu 1 dan
        # gain tidak pernah belajar apa pun.
        if terukur > 1e-6 and self._burst_deg > 1e-6:
            rasio = terukur / self._burst_deg
            self._turn_gain *= 0.7 + 0.3 * min(max(rasio, 1e-3), 10.0)
            self._turn_gain = max(control.turn_gain_min,
                                  min(control.turn_gain_max, self._turn_gain))
        if terukur > 1e-6:
            # Sinkronkan estimasi ke kenyataan yang terukur.
            self._burst_deg = terukur
            self._moved_since_ref = True
        # Anggaran HANYA boleh bertambah dari putaran yang TERUKUR (kotak
        # bergeser), atau dari estimasi PWM selama belum ada satu pun
        # pengukuran.
        #
        # Versi sebelumnya selalu menambah anggaran dari estimasi PWM. Saat
        # target diam di pinggir frame (kotak tidak bergeser sama sekali),
        # anggaran terpakai oleh putaran IMAJINER: 28,2 derajat dianggap
        # tersapu padahal kebutuhan cuma 26,5 dan roda belum menggelinding.
        # Akibatnya siklus 2,16 detik berisi 0,24 detik on lalu 1,92 detik
        # diam menunggu acuan baru - terbaca di lapangan sebagai "robot tidak
        # mau belok". Gerakan nyata tidak pernah berbohong; estimasi bisa.
        return magnitude, max(0.0, sisa)

    def _move_pwm(self, desired: float, control: ControlConfig) -> int:
        """PWM maju/mundur proporsional dengan ambang gerak.

        Cacat aslinya: forward_pwm/reverse_pwm dipakai sebagai LANTAI, jadi
        galat 10 px dan galat 300 px sama-sama memerintah 105 PWM. Robot
        melaju penuh untuk koreksi sekecil apa pun, menembus pita berhenti,
        deteksi berikutnya melihat kotak lebih kecil, robot mundur, menembus
        lagi - oskilosi yang dilaporkan.

        Sekarang proporsional murni, dan di bawah ambang gerak robot memang
        TIDAK bergerak. Untuk sumbu jarak itu perilaku yang benar: kalau
        koreksi yang dibutuhkan lebih kecil daripada yang bisa dilakukan
        motor, berhenti adalah jawaban yang tepat.
        """
        if desired <= 0:
            return 0
        # Proporsional, tapi tidak pernah di bawah ambang gerak: kalau robot
        # sudah memutuskan harus bergerak, PWM sub-ambang hanya membuat motor
        # berdengung tanpa gerak. Berhenti hanya diputuskan oleh pita berhenti
        # (termasuk histeresis), bukan oleh PWM yang kebetulan terlalu kecil.
        magnitude = int(max(desired, control.move_min_pwm))
        return min(magnitude, self._move_cap(control))

    def _is_far(self, control: ControlConfig) -> bool:
        """Target masih jauh? Dasar: tinggi kotak, bukan galat, supaya
        nilainya tidak berubah-ubah saat robot bergerak."""
        h = self.last_height
        return h is not None and h <= control.move_far_height_px

    def _move_cap(self, control: ControlConfig) -> int:
        """Batas PWM maju/mundur. Saat jauh boleh lebih tinggi dari max_pwm."""
        if self._is_far(control):
            return max(control.max_pwm, min(control.move_far_pwm, 255))
        return control.max_pwm

    def _move_within_burst(self, action: str, distance_error: float,
                           now: float, control: ControlConfig) -> int:
        """Batasi maju/mundur pada burst + jeda, supaya tidak menembus pita.

        Deteksi datang ~1 s, periode kendali 0,08 s. Tanpa burst, perintah
        jarak yang sama diulang ~12 kali: robot menembus pita berhenti,
        deteksi berikutnya melihat kotak lebih kecil, robot mundur, menembus
        lagi, maju lagi. Oskilasi yang dilaporkan pengguna.
        """
        far = self._is_far(control)
        if not far and now < self._move_settle_until:
            return 0
        # Satu burst per deteksi SEGAR, alasan sama dengan belok: deteksi
        # datang tiap ~1,5 s di Pi, sedangkan siklus burst hanya 0,5 s. Tanpa
        # gerbang ini robot menembak tiga burst pada kotak yang sama, melewati
        # pita berhenti, lalu deteksi berikutnya menyuruh mundur - dan
        # sebaliknya. Oskilasi maju-mundur yang dilaporkan.
        # Gerbang ini hanya boleh menahan MULAINYA burst baru, bukan
        # memotong burst yang sedang berjalan. Versi lama memakai
        # _last_move_at (waktu tembak terakhir) tanpa syarat itu, sehingga
        # setiap tick di dalam burst langsung memblokir tick berikutnya:
        # burst 0,30 s terpotong jadi satu tick 0,08 s dan duty maju cuma
        # 35%. Di lantai terbaca sebagai "maju merambat" walau target masih
        # jauh dan PWM 147.
        if (self._move_started is None
                and self._last_move_box == self.locked_box
                and now - self._last_move_at < control.move_settle_s):
            return 0
        if self._move_started is not None and self._move_action != action:
            # Arah berubah: tutup burst lama, mulai yang baru.
            self._move_started = None
        if self._move_started is None:
            self._move_started = now
            self._move_action = action
            self._distance_settled = False
        if not far and now - self._move_started >= control.move_burst_s:
            self._move_started = None
            self._move_settle_until = now + control.move_settle_s
            return 0
        # REM PREDIKTIF. Deteksi datang tiap ~1,5 s di Pi, jadi robot bergerak
        # BUTA selama itu. Kalau galat sekarang masih jauh, melaju penuh
        # membuat robot melewati pita berhenti sebelum satu pun deteksi baru
        # datang memberitahunya - lalu deteksi berikutnya menyuruh mundur, dan
        # sebaliknya. Osilasi yang dilaporkan.
        #
        # Karena itu jarak yang AKAN ditempuh selama satu selang deteksi ikut
        # diperhitungkan: berhenti bila galat sekarang ditambah jarak itu
        # sudah melewati pita. Ini meniru rem di depan lampu merah, bukan
        # baru mengerem setelah melewatinya.
        px_ke_pita = max(0.0, abs(distance_error) - control.distance_tolerance_px)
        if px_ke_pita <= 1e-9:
            return 0
        # px per (PWM*detik) diperkirakan dari respons sebelumnya; tanpa riwayat
        # pakai nilai awal konservatif.
        px_per_pwm_s = self._px_gain
        # Laju yang boleh dipakai agar berhenti tepat di pita:
        boleh_pwm = px_ke_pita / max(px_per_pwm_s * control.detect_latency_s, 1e-3)
        desired = min(abs(distance_error) * control.proportional_distance,
                      boleh_pwm)
        magnitude = self._move_pwm(desired, control)
        if magnitude:
            self._last_move_box = self.locked_box
            self._last_move_at = now
            self._move_pwm_sum += magnitude * control.control_period_s
        # Pelajari px per PWM-detik dari gerak nyata. Hanya dari data SEGAR:
        # memakai kotak basi berarti mengaitkan pergeseran lama dengan PWM
        # sekarang, dan gain jadi kacau.
        h = self.last_height
        if (h is not None and self._last_move_h is not None
                and now - self.last_seen_at <= control.stale_turn_s
                and self._move_pwm_sum > 1e-6):
            dp = abs(self._last_move_h - h)
            if dp > 1e-6:
                contoh = dp / self._move_pwm_sum
                # Rata-rata bergerak: satu pengukuran bisa terganggu gerak target.
                self._px_gain = 0.7 * self._px_gain + 0.3 * contoh
                self._px_gain_samples += 1
        if h is not None:
            self._last_move_h = h
            self._move_pwm_sum = 0.0
        return magnitude

    def _pulse_deg(self) -> float:
        """Sudut yang disapu satu pulsa latch (poros: selisih roda = 2x PWM).

        Sengaja TANPA `_turn_gain`: gain itu tebakan yang bisa membengkak
        (terukur 2,84) dan kalau dipakai di sini latch selalu dianggap
        berlebih lalu dipotong - motor hanya berkedut 0,08 s. Nilai config
        deg_per_pwm adalah acuan yang stabil.
        """
        return (2.0 * self._pulse_pwm * self.control.deg_per_pwm
                * self.control.turn_pulse_s)

    def _pulsed(self, desired: float, control: ControlConfig,
                sisa_deg: Optional[float] = None) -> int:
        """PWM belok efektif. Di bawah turn_pwm motor diam karena gesekan
        gearbox, jadi kecepatan lebih rendah dicapai dengan memulsa PWM pada
        lantai, bukan dengan menurunkan PWM.

        Akumulator menambah duty setiap periode kendali; bila mencapai 1,
        PWM lantai diberikan satu periode dan akumulator dikurangi 1. Rerata
        PWM karena itu tepat sebanding dengan `desired`, sementara setiap
        pulsa yang keluar selalu di atas stall.
        """
        floor = control.turn_pwm
        if desired <= 0:
            self._pulse_acc = 0.0
            return 0
        if desired >= floor:
            self._pulse_acc = 0.0
            return int(desired)
        # Satu pulsa poros menempuh sudut tertentu. Kalau sisa sudut lebih
        # kecil dari itu, duty dikurangi proporsional supaya pulsa keluar
        # lebih jarang - bukan penuh lalu melewati target.
        if sisa_deg is not None:
            pulsa_deg = 2.0 * floor * control.deg_per_pwm * self._turn_gain \
                * control.control_period_s
            if pulsa_deg > 1e-9:
                ruang = min(1.0, max(0.0, sisa_deg / pulsa_deg))
                desired = min(desired, floor * ruang)
        self._pulse_acc += desired / floor
        if self._pulse_acc >= 1.0:
            self._pulse_acc -= 1.0
            return floor
        return 0

    def _search_command(self, now: float, frame_width: int) -> Command:
        """Putar di tempat mencari target; berhenti total saat waktu habis."""
        control = self.control
        lost_for = now - self.last_seen_at
        if lost_for > control.target_timeout_s + control.search_timeout_s:
            # Target benar-benar pergi: lepas lock, berhenti mencari.
            self.unlock()
            return Command()
        if not self._searching:
            assert self.locked_box is not None
            cx = self.locked_box[0] + self.locked_box[2] / 2.0
            # Mulai dari sisi terakhir target terlihat.
            self._search_dir = -1 if cx < frame_width / 2.0 else 1
            self._searching = True
            self._search_started = None
            self._search_settle_until = 0.0
            self._search_deg = 0.0

        # Putar berhenti-berhenti, bukan terus-menerus. Berputar tanpa jeda
        # membuat gambar blur sehingga model tidak menemukan target sama
        # sekali: robot berputar makin cepat dan makin buta.
        if now < self._search_settle_until:
            return Command()
        # Durasi burst dihitung dari SUDUT yang boleh disapu, bukan detik
        # tetap. search_pwm poros bisa 80 derajat/detik; burst 0,30 detik
        # berarti 24 derajat - hampir setengah frame, kamera blur sepanjang
        # sapuan dan target terlewat.
        # Laju memakai gain yang SUDAH dipelajari dari koreksi belok: selama
        # ini sapuan memakai deg_per_pwm mentah, jadi kalau angka itu meleset
        # robot berhenti mencari setelah seperempat putaran (akumulasi 360
        # derajat versi angka, tubuh baru 76).
        laju = (2.0 * control.search_pwm * control.deg_per_pwm
                * max(self._turn_gain, 0.05))
        burst_s = (control.search_burst_deg / laju) if laju > 1e-9 \
            else control.search_burst_s
        burst_s = min(max(burst_s, 0.05), control.search_burst_s)
        # Satu putaran penuh lalu berhenti. Timer buta berhenti sebelum 360:
        # cap burst_s (0,20 s) memotong sapuan 30 derajat menjadi 24, dan
        # search_timeout_s habis di sekitar 320 derajat - persis yang
        # dilaporkan di lapangan. Sudut diakumulasi dari PWM yang benar-benar
        # keluar, jadi tidak bergantung pada tebakan waktu.
        if self._search_deg >= control.search_full_deg - 1e-9:
            self.unlock()
            return Command()
        if self._search_started is None:
            self._search_started = now
        if now - self._search_started >= burst_s:
            self._search_started = None
            self._search_settle_until = now + control.search_settle_s
            return Command()

        # Sapuan POROS, sama seperti belok: roda luar maju search_pwm, roda
        # dalam mundur sama besar. Satu roda saja tidak cukup - roda yang
        # menyeret lantai memakan seluruh gaya putar dan robot diam.
        # search_pwm sengaja rendah: berputar terlalu cepat membuat gambar
        # blur, model tidak menemukan siapa pun, robot menyapu melewati target.
        besar = min(control.search_pwm, control.max_pwm)
        # Akumulasi sudut nyata per tick kendali (0,08 s). Dipakai untuk
        # berhenti tepat setelah 360 derajat.
        self._search_deg += (2.0 * besar * control.deg_per_pwm
                             * max(self._turn_gain, 0.05)
                             * control.control_period_s)
        if self._search_dir < 0:
            return Command(-besar, besar)
        return Command(besar, -besar)

    def fresh(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return (
            self.locked_box is not None
            and (now - self.last_seen_at) <= self.control.target_timeout_s
        )

    def command(self, detections: list[Detection], frame_width: int,
                now: Optional[float] = None) -> tuple[Command, Optional[Detection]]:
        """Return (perintah motor, deteksi yang terpilih saat ini)."""
        now = time.monotonic() if now is None else now
        control = self.control

        if self.locked_box is None:
            return Command(), None

        target = self.select(detections, frame_width)
        if target is not None:
            self.update(target, now)

        if not self.fresh(now):
            # Target hilang: coba kunci ulang lewat gerbang penampilan;
            # kalau tidak ketemu, berputar di tempat mencari.
            reacquired = self._reacquire(detections)
            if reacquired is not None:
                self.update(reacquired, now)
                target = reacquired
            else:
                return self._search_command(now, frame_width), target

        target_cx = self.locked_box[0] + self.locked_box[2] / 2.0
        dx = (target_cx - frame_width / 2.0) / frame_width  # -0.5 .. 0.5

        if self.last_height is not None:
            distance_error = self.last_height - control.distance_target_height_px
        else:
            distance_error = 0.0

        # Aksi dihitung lewat box_action supaya label overlay dan perintah
        # motor tidak bisa berbeda; cabang di bawah hanya menghitung besarnya.
        # Simpan aksi sebelumnya SEBELUM ditimpa: transisi ke belok dipakai
        # untuk memicu pulsa pertama tanpa menabung duty.
        aksi_sebelumnya = self._last_action
        action = box_action(self.last_height if self.last_height is not None
                            else control.distance_target_height_px,
                            target_cx, frame_width, control,
                            self._distance_settled)
        self._last_action = action

        if action == "BELOK":
            direction = -1.0 if dx < 0 else 1.0
            # Proporsional murni: galat kecil = PWM kecil. turn_pwm hanya lantai
            # agar motor benar-benar bergerak (di bawah itu motor diam), bukan
            # tambahan tetap — tambahan tetap membuat galat 0,11 langsung
            # memerintah ~100 PWM dan robot menyeberang melewati target.
            desired = abs(dx) * control.proportional_turn
            # Belok dibatasi turn_max_pwm, BUKAN max_pwm. Dengan max_pwm 180,
            # target di tepi frame (dx 0.7) memerintah 126 PWM; robot berputar
            # begitu cepat sehingga target keluar bidang pandang sebelum
            # koreksi berikutnya datang (inferensi ~1 s), lalu hilang.
            desired = min(desired, float(control.turn_max_pwm))
            # Batas LAJU SUDUT, bukan PWM.
            #
            # deg_per_pwm sering salah kalibrasi (PWM 40 poros ternyata 80
            # derajat/detik padahal tertulis 1.0/PWM). Frame cuma 53 derajat
            # dan inferensi ~1 detik, jadi tanpa batas laju satu koreksi
            # menyapu seluruh frame sebelum frame berikutnya diproses dan
            # target hilang.
            #
            # Batasnya PROPORSIONAL terhadap galat, bukan angka tetap: sudut
            # yang dibutuhkan = |dx| * fov. Kalau sudut itu ditempuh dalam
            # koreksi_s, lajunya = sudut / koreksi_s. Dengan begitu galat
            # besar tetap cepat, galat kecil tetap halus, dan keduanya selesai
            # kira-kira satu siklus inferensi.
            #
            # Poros: kedua roda menyumbang, laju = 2 * PWM * deg_per_pwm *
            # gain. Maka PWM yang boleh = laju / (2 * deg_per_pwm * gain).
            rr = control.deg_per_pwm * max(self._turn_gain, 1e-6)
            if rr > 1e-9:
                sudut = abs(dx) * control.fov_deg
                laju = sudut / max(control.turn_correction_s, 1e-3)
                # Lantai laju: satu pulsa poros (turn_pwm) menempuh
                # 2*turn_pwm*deg_per_pwm*periode derajat. Kalau laju yang
                # diminta jauh di bawah itu, akumulator butuh belasan periode
                # untuk satu pulsa (galat 5,8 derajat -> 20 periode -> 1,6 s
                # diam, robot tampak tidak mau belok). Lantai ini memaksa
                # minimal satu pulsa per ~4 periode, jadi duty 25% dan robot
                # tetap mengoreksi dalam ~0,3 s.
                # Faktor 0,25 dulu dipilih saat turn_pwm 40 (lantai 20 deg/s).
                # Setelah turn_pwm naik ke 60 lantainya jadi 30 deg/s dan
                # menelan galat kecil maupun sedang: galat 0,20 dan 0,45 sama
                # sama berhenti di 30 deg/s, jadi PWM tidak lagi sebanding
                # galat. 0,15 memberi lantai 18 deg/s - masih cukup untuk
                # keluar dari akumulator dalam ~4 periode.
                laju = max(laju, 0.15 * 2.0 * control.turn_pwm * rr)
                laju = min(laju, control.turn_rate_max_dps)
                desired = min(desired, laju / (2.0 * rr))
            # Data deteksi yang menua tidak boleh dipakai terus-menerus: dengan
            # inferensi ~1,75 s, perintah yang sama diulang puluhan kali dan
            # robot berputar jauh melewati target. Redam perlahan setelah
            # stale_turn_s, habis tepat saat target_timeout_s.
            age = now - self.last_seen_at
            if age > control.stale_turn_s:
                span = max(control.target_timeout_s - control.stale_turn_s, 1e-3)
                fade = 1.0 - (age - control.stale_turn_s) / span
                desired *= max(0.0, min(1.0, fade))
            # Di bawah lantai motor diam, jadi kecepatan rendah dicapai lewat
            # pulsa — bukan dengan PWM sub-stall yang tidak menggerakkan apa pun.
            #
            # Urutan mengikuti 677372a: DUTY dulu, lalu BATAS anggaran.
            # Membalik urutan (membatasi magnitude mentah lalu memulsanya)
            # membuat pulsa lantai bisa keluar melebihi sisa anggaran, karena
            # _pulsed mengembalikan turn_pwm penuh tanpa tahu sisa sudutnya.
            # Transisi MAJU -> BELOK harus langsung mengoreksi. Akumulator
            # duty dulu harus "menabung" beberapa periode sebelum pulsa
            # pertama keluar (terukur 0,48 s diam setelah target bergeser ke
            # tepi). Saat arah aksi BARU berubah ke belok, tabungan diisi
            # penuh supaya pulsa pertama keluar seketika.
            if aksi_sebelumnya != "BELOK":
                self._pulse_acc = 1.0
            magnitude = self._pulsed(float(desired), control)
            # SATU pulsa per kotak deteksi. Deteksi di Pi datang tiap
            # 1,6-1,7 s sedangkan periode kendali 0,08 s: tanpa gerbang ini
            # 9-15 pulsa ditembak berturut-turut memakai kotak yang SAMA, dan
            # terukur dx nyata menyeberang dari +0,60 ke -0,76 sebelum kamera
            # sempat memberi posisi baru. Itu osilasi yang dilaporkan.
            #
            # Gerbangnya berbasis IDENTITAS kotak, bukan waktu: `last_seen_at`
            # diperbarui tiap tick karena kotak yang sama terus dikirim, jadi
            # timestamp tidak pernah "basi". Kecuali kotak itu sudah terlalu
            # tua - kalau detektor berhenti sama sekali, jangan mengunci.
            if (magnitude and self._last_fire_box == self.locked_box
                    and now - self._last_fire_at < control.turn_wait_fresh_s):
                magnitude = 0
            magnitude, _ = self._turn_within_budget(magnitude, direction,
                                                   dx, now, control)
            # Latch pulsa: satu periode kendali (0,08 s) terlalu pendek untuk
            # mengalahkan gesekan statis gearbox - motor berkedut lalu diam.
            # Pulsa yang sudah mulai WAJIB bertahan turn_pulse_s. Refactor
            # sebelumnya menghapus ini tanpa sengaja dan duty belok jatuh.
            # Latch hanya MELANJUTKAN pulsa yang masih searah. Kalau lapisan
            # di atas sudah memutuskan berhenti (magnitude 0 - mis. tanda
            # berbalik, target menyeberang), latch TIDAK boleh menghidupkan
            # lagi: dulu ia menimpa keputusan itu dan robot tetap berbelok
            # balik menyeberang dari +0,24 ke -0,49.
            if (now < self._pulse_until and self._pulse_pwm
                    and now >= self._pulse_cancel_at):
                # JANGAN memotong berdasarkan `sisa` dari
                # _turn_within_budget: _lock_need_deg dihitung ulang dari dx
                # terkini tiap tick, jadi sisa hampir selalu ~0 setelah pulsa
                # pertama dan latch akan selalu dibunuh - motor cuma berkedut
                # 0,08 s.
                #
                # Yang benar: PULSA DIPENDEKKAN SEBANDING GALAT. Satu pulsa
                # penuh menyapu ~0,36-0,45 dx, jadi galat kecil pun dikoreksi
                # berlebihan dan robot berosilasi. Pemendekan dilakukan pada
                # DURASI (lihat _pulse_stop_at), bukan amplitudo.
                # Berhenti lebih awal bila pulsa ini akan menyapu lebih
                # banyak dari sisa galat. _pulse_stop_at dihitung SEKALI saat
                # pulsa dimulai - kalau diperbarui tiap tick (now + durasi),
                # pulsa tidak pernah berakhir dan robot berputar liar
                # (terukur dx +5,16 dalam 20 detik).
                if now >= self._pulse_stop_at:
                    magnitude = 0
                else:
                    magnitude = max(control.turn_min_pwm,
                                    int(self._pulse_pwm))
            elif magnitude:
                # Waktu berhenti pulsa: durasi penuh dipendekkan sebanding
                # galat. Amplitudo TIDAK diturunkan - sejak diukur bahwa motor
                # baru bergerak di PWM 80, pulsa di bawah itu hanya berdengung
                # dan galat kecil tidak pernah terkoreksi.
                satu_pulsa_dx = (2.0 * magnitude * control.deg_per_pwm
                                 * control.turn_pulse_s / control.fov_deg)
                fraksi_awal = 1.0
                if satu_pulsa_dx > 1e-9:
                    fraksi_awal = min(1.0, max(0.0, abs(dx) / satu_pulsa_dx))
                self._pulse_stop_at = now + max(
                    control.control_period_s,
                    control.turn_pulse_s * fraksi_awal)
                # Panjang pulsa mengikuti laju putar yang TERUKUR, bukan yang
                # ditebak. Dengan deg_per_pwm meleset 5x, pulsa 0,16 s hanya
                # menyapu ~1 derajat: 26 pulsa untuk kebutuhan 26,5 dan 20
                # detik terbuang. turn_gain di bawah 1 berarti laju nyata
                # lebih lambat dari dugaan, jadi pulsa diperpanjang sebanding
                # (dibatasi turn_pulse_max_s supaya tidak meliar saat gain
                # sedang rendah sementara laju sebenarnya normal).
                lama = control.turn_pulse_s / max(self._turn_gain, 0.2)
                lama = min(lama, control.turn_pulse_max_s)
                self._pulse_until = now + lama
                self._pulse_pwm = magnitude
            if magnitude:
                # Gain belajar dari SETIAP pulsa, bukan hanya saat menyeberang.
                # Dulu gain hanya diperbarui ketika tanda dx berbalik, jadi
                # dengan deg_per_pwm yang meleset 5x robot menembak 24 pulsa
                # (dx 0,50 -> 0,11, sisa 20 detik) sementara anggaran
                # dianggap belum habis: gain baru naik 1,00 -> 2,22 setelah
                # 24 pulsa. Diukur per pulsa, selisih antara sudut yang
                # diperkirakan dan pergeseran target nyata langsung terlihat
                # dan gain mengejar dalam beberapa pulsa.
                if self._gain_dx0 is not None and self._gain_deg > 1e-6:
                    geser = abs(self._gain_dx0 - abs(dx)) * control.fov_deg
                    if geser > 1e-6:
                        rasio = geser / self._gain_deg
                        self._turn_gain *= 0.7 + 0.3 * min(max(rasio, 0.2), 4.0)
                        self._turn_gain = max(control.turn_gain_min,
                                             min(control.turn_gain_max,
                                                 self._turn_gain))
                self._gain_dx0 = dx
                self._gain_deg = (magnitude * control.turn_pulse_s
                                  * control.deg_per_pwm * self._turn_gain)
                # Pulsa keluar: deteksi ini sudah terpakai. Tunggu frame baru
                # sebelum boleh menembak lagi.
                self._last_fire_seen = self.last_seen_at
                self._last_fire_box = self.locked_box
                self._last_fire_at = now
                self._pulses_since_ref += 1
            # Belok = POROS: satu roda maju, roda lain MUNDUR sama besar.
            #   belok kiri  -> kiri mundur, kanan maju
            #   belok kanan -> kiri maju,   kanan mundur
            # Tiga versi sebelumnya gagal di titik yang sama: roda yang tidak
            # ikut menggelinding menyeret lantai, jadi gaya putar habis untuk
            # melawan gesekan. Gejalanya persis yang dilaporkan - "hanya roda
            # sebelah yang mutar, robot tidak bergerak". Poros memberi gaya
            # putar dua kali lipat dan pusat putar tepat di tengah robot.
            besar = min(magnitude, control.max_pwm)
            # Target JAUH: jangan berputar di tempat. Poros murni membuat
            # robot berputar tanpa pernah mendekat, sehingga jarak tidak
            # pernah berkurang dan robot "berhenti" walau target masih jauh -
            # persis yang dilaporkan (147 px padahal target 300 px).
            # Kalau jarak masih di luar pita, gabungkan belok dengan maju:
            # roda LUAR lebih cepat, roda DALAM tetap maju. Hasilnya busur
            # yang mendekat sekaligus memusatkan target.
            # Busur hanya bila target SUDAH dekat tengah. Kalau target masih
            # di pinggir, memusatkan target lebih penting daripada mendekat:
            # maju sambil belok mendorong robot ke arah target yang belum
            # pasti, dan target di pinggir frame paling mudah keluar bidang
            # pandang. Keluhan lapangan: "target dipinggir lalu di lock, robot
            # langsung maju bukan belok" - busur dipakai terlalu dini.
            arc_ok = (abs(dx) <= control.arc_max_dx
                      and distance_error < -control.distance_tolerance_px)
            if action == "BELOK" and arc_ok:
                # Roda dalam TIDAK boleh nol: roda yang menyeret lantai
                # memakan seluruh gaya putar (pelajaran dari versi poros).
                # Lantai maju = ambang gerak, jadi kedua roda menggelinding.
                lambat = max(control.forward_pwm, control.turn_pwm)
                cepat = min(lambat + besar, control.max_pwm)
                if direction < 0:
                    # Target di kiri: belok kiri sambil maju.
                    left, right = lambat, cepat
                else:
                    left, right = cepat, lambat
            elif direction < 0:
                left, right = -besar, besar
            else:
                left, right = besar, -besar
        elif action in ("MAJU", "MUNDUR"):
            magnitude = self._move_within_burst(action, distance_error,
                                                now, control)
            # MUNDUR = kotak lebih tinggi dari rentang berhenti (terlalu dekat).
            left = right = -magnitude if action == "MUNDUR" else magnitude
        else:
            # Sudah di pita berhenti: catat settled untuk histeresis.
            self._distance_settled = True
            self._move_started = None
            self._move_action = "BERHENTI"
            left = right = 0

        return Command(left=left, right=right), target
