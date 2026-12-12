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
        self._search_settle_until: float = 0.0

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

    def select(self, detections: list[Detection]) -> Optional[Detection]:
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
                batas = det.w * 2.0
                if jauh <= batas and jauh < cadangan_jarak:
                    cadangan, cadangan_jarak = det, jauh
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
        return best if best is not None else cadangan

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
                            control: ControlConfig) -> int:
        """Batasi putar pada sudut yang memang dibutuhkan untuk memusatkan target.

        Masalah yang diperbaiki: perintah belok dihitung dari satu deteksi,
        lalu perintah yang sama diulang tiap periode kendali (0,08 s) sampai
        deteksi berikutnya tiba (~1 s). Selama selang itu robot menyapu sudut
        jauh melebihi kebutuhannya, target menyeberangi titik tengah, keluar
        frame sisi lain, dan lock hilang.

        Perbaikannya: kebutuhan sudut dihitung sekali per deteksi
        (|dx| * fov_deg), lalu dijadikan anggaran. Setiap periode kendali
        mengurangi anggaran sebesar sudut yang benar-benar ditempuh
        (PWM * deg_per_pwm * dt). Begitu anggaran habis, perintah belok nol -
        robot menunggu deteksi berikutnya, bukan berputar terus.
        """
        if self._last_turn_at is None:
            self._last_turn_at = now
        dt = max(0.0, now - self._last_turn_at)
        self._last_turn_at = now
        dt = dt if dt > 1e-6 else control.control_period_s

        # 1. Jeda setelah burst. Kamera dan pelacakan optik diberi waktu
        # memperbarui posisi target; tanpa jeda ini koreksi berikutnya menumpuk
        # di atas koreksi yang belum selesai.
        if now < self._settle_until:
            return 0

        # 2. Burst baru: catat dx acuan supaya sudut yang ditempuh bisa diukur
        # dari pergeseran target ketika burst ditutup.
        if self._burst_started is None:
            self._burst_started = now
            self._burst_deg = 0.0
            self._burst_dx0 = dx
        # Anggaran sudut MILIK SATU KOREKSI, bukan milik satu burst. Kalau
        # diisi ulang setiap burst baru, robot berbelok sedikit-sedikit terus
        # selama galat masih ada dan menyapu jauh melebihi kebutuhan -
        # terukur 89 derajat untuk kebutuhan 16. Hanya galat yang BERUBAH
        # berarti yang dianggap koreksi baru.
        # ... tapi kalau pengukuran basi (target macet di posisi lama karena
        # deteksi tertinggal), anggaran HARUS diisi ulang - kalau tidak robot
        # diam selamanya padahal galat masih besar.
        basi = (self._budget_at is not None
                and now - self._budget_at > control.turn_settle_s * 2)
        if (self._budget_dx is None
                or basi
                or abs(dx - self._budget_dx) > control.center_tolerance / 2.0):
            self._budget_dx = dx
            self._budget_at = now
            self._turn_budget_deg = abs(dx) * control.fov_deg + self._turn_carry_deg
            self._turn_carry_deg = 0.0
            # Kebutuhan sudut untuk koreksi ini, dipakai pembatas keras.
            self._lock_need_deg = abs(dx) * control.fov_deg
            if self._lock_dx0 is None:
                self._lock_dx0 = dx
        if self._turn_budget_deg <= 0.0:
            return 0

        # 3. Burst berjalan terlalu lama: hentikan. Ini yang menahan robot saat
        # laju putar sebenarnya jauh lebih besar daripada dugaan, yaitu ketika
        # deg_per_pwm salah kalibrasi.
        if now - self._burst_started >= control.turn_burst_s:
            self._end_burst(now, dx, 0, control)
            return 0

        # 3a. Pembatas keras: total sudut yang DISAPU sejak target dikunci
        # tidak boleh jauh melebihi sudut yang dibutuhkan saat itu. Ini satu-
        # satunya pembatas yang tidak bergantung pada deg_per_pwm maupun gain
        # belajar, jadi tetap benar walau kalibrasi meleset 2-3 kali.
        # Sudut yang sudah BENAR-BENAR ditempuh dibaca dari pergeseran target
        # (dx nyata), bukan dari estimasi PWM - estimasi itulah yang meleset.
        tersapu = 0.0
        if self._lock_dx0 is not None:
            tersapu = abs(abs(self._lock_dx0) - abs(dx)) * control.fov_deg
        if (self._lock_need_deg is not None
                and tersapu >= self._lock_need_deg * 1.5 + 4.0):
            self._turn_carry_deg = 0.0
            self._turn_budget_deg = 0.0
            self._end_burst(now, dx, 0, control)
            return 0

        # 3b. Tanda dx berbalik = target sudah menyeberang titik tengah.
        # Berhenti SEKARANG, tanpa menunggu anggaran atau akhir burst. Ini
        # pembatas yang tidak bergantung pada gain maupun deg_per_pwm: berapa
        # pun laju putar sebenarnya, begitu dx berganti tanda, berbelok lagi
        # hanya akan menjauh. Terukur: laju 2,5x menyapu 95 derajat untuk
        # kebutuhan 37 derajat sebelum pembatas ini dipasang.
        if (self._burst_dx0 is not None and self._burst_dx0 * dx < 0):
            self._turn_carry_deg = 0.0
            self._turn_budget_deg = 0.0
            self._end_burst(now, dx, 0, control)
            return 0

        # Roda luar berputar DUA KALI perintah (roda-maju: sisi dalam diam),
        # jadi sudut yang ditempuh tiap periode dihitung dari sisi luar.
        langkah_luar = 2.0 * magnitude * control.deg_per_pwm * self._turn_gain * dt
        # Satu pulsa sisi luar sudah menempuh sudut tertentu. Kalau sisa
        # anggaran lebih kecil dari itu, pulsa tidak boleh diberikan: PWM
        # lantai 40 x 2 selama 0,08 s menempuh ~16 derajat pada laju 2,5x,
        # sedangkan sisa anggaran bisa tinggal 3 derajat. Pulsa yang lebih
        # besar dari kebutuhan justru membuat target lewat.
        pulsa_deg = 2.0 * control.turn_pwm * control.deg_per_pwm * self._turn_gain * dt
        if self._turn_budget_deg < pulsa_deg:
            self._turn_carry_deg = self._turn_budget_deg
            self._turn_budget_deg = 0.0
            self._end_burst(now, dx, 0, control)
            return 0

        langkah = langkah_luar
        if langkah >= self._turn_budget_deg:
            if langkah > 0:
                magnitude = max(0, int(magnitude * self._turn_budget_deg / langkah))
            self._burst_deg += self._turn_budget_deg
            self._turn_budget_deg = 0.0
            self._end_burst(now, dx, magnitude, control)
            return magnitude
        self._turn_budget_deg -= langkah
        self._burst_deg += langkah
        return magnitude

    def _end_burst(self, now: float, dx: float, sisa: int,
                   control: ControlConfig) -> None:
        """Tutup burst dan perbarui gain dari sudut yang terukur.

        Gain membandingkan sudut yang sebenarnya ditempuh (dibaca dari
        pergeseran target di frame) dengan sudut yang diperkirakan dari
        deg_per_pwm. Kalau laju putar sebenarnya lebih tinggi, gain naik dan
        burst berikutnya lebih pendek. Dengan cara ini kalibrasi deg_per_pwm
        hanya perlu mendekati.
        """
        if self._burst_dx0 is not None and abs(dx) < abs(self._burst_dx0):
            nyata = (abs(self._burst_dx0) - abs(dx)) * control.fov_deg
            dugaan = self._burst_deg
            if dugaan > 1e-6 and nyata > 1e-6:
                rasio = nyata / dugaan
                # Sebagian saja: satu pengukuran bisa terganggu noise gerak
                # target, jangan sampai gain melonjak.
                self._turn_gain *= 0.7 + 0.3 * rasio
                self._turn_gain = max(control.turn_gain_min,
                                      min(control.turn_gain_max, self._turn_gain))
        self._burst_started = None
        self._burst_dx0 = None
        self._settle_until = now + control.turn_settle_s
        if sisa <= 0:
            self._turn_budget_deg = 0.0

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
        return min(magnitude, control.max_pwm)

    def _move_within_burst(self, action: str, distance_error: float,
                           now: float, control: ControlConfig) -> int:
        """Batasi maju/mundur pada burst + jeda, supaya tidak menembus pita.

        Deteksi datang ~1 s, periode kendali 0,08 s. Tanpa burst, perintah
        jarak yang sama diulang ~12 kali: robot menembus pita berhenti,
        deteksi berikutnya melihat kotak lebih kecil, robot mundur, menembus
        lagi, maju lagi. Oskilasi yang dilaporkan pengguna.
        """
        if now < self._move_settle_until:
            return 0
        if self._move_started is not None and self._move_action != action:
            # Arah berubah: tutup burst lama, mulai yang baru.
            self._move_started = None
        if self._move_started is None:
            self._move_started = now
            self._move_action = action
            self._distance_settled = False
        if now - self._move_started >= control.move_burst_s:
            self._move_started = None
            self._move_settle_until = now + control.move_settle_s
            return 0
        desired = abs(distance_error) * control.proportional_distance
        return self._move_pwm(desired, control)

    def _pulsed(self, desired: float, control: ControlConfig) -> int:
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

        # Putar berhenti-berhenti, bukan terus-menerus. Berputar tanpa jeda
        # membuat gambar blur sehingga model tidak menemukan target sama
        # sekali: robot berputar makin cepat dan makin buta.
        if now < self._search_settle_until:
            return Command()
        if self._search_started is None:
            self._search_started = now
        if now - self._search_started >= control.search_burst_s:
            self._search_started = None
            self._search_settle_until = now + control.search_settle_s
            return Command()

        # Sapu dengan pola yang sama seperti belok: kedua roda MAJU, roda
        # luar lebih cepat. Versi sebelumnya memakai satu roda saja dengan
        # PWM search_pwm 55, yang nyaris sama dengan lantai 40 sehingga
        # differensialnya praktis nol dan robot tidak berputar sama sekali.
        dalam = min(control.turn_pwm, control.max_pwm)
        luar = min(control.turn_pwm + control.search_pwm, control.max_pwm)
        if self._search_dir < 0:
            return Command(dalam, luar)
        return Command(luar, dalam)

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

        target = self.select(detections)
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
        action = box_action(self.last_height if self.last_height is not None
                            else control.distance_target_height_px,
                            target_cx, frame_width, control,
                            self._distance_settled)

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
            magnitude = self._pulsed(desired, control)
            # Batasi pada sudut yang memang dibutuhkan; tanpa ini perintah yang
            # sama diulang selama satu selang inferensi dan robot melewati target.
            magnitude = self._turn_within_budget(magnitude, direction, dx, now, control)
            # Roda maju semua, tidak ada yang mundur:
            #   belok kiri  -> kiri lambat (dalam), kanan cepat (luar)
            #   belok kanan -> kiri cepat (luar),   kanan lambat (dalam)
            # Roda dalam tetap turn_pwm supaya ikut maju, bukan mengerem.
            # Differensial dikali dua: dengan differensial hanya sebesar
            # magnitude, selisih kedua roda terlalu kecil sehingga putaran
            # terasa sangat lambat (roda dalam mengerem relatif terhadap luar).
            # Besar sapuan tetap dibatasi anggaran sudut, jadi memperbesar
            # differensial tidak membuat target terlewat.
            dalam = min(control.turn_pwm, control.max_pwm)
            luar = min(control.turn_pwm + 2 * magnitude, control.max_pwm)
            if direction < 0:
                left, right = dalam, luar
            else:
                left, right = luar, dalam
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
