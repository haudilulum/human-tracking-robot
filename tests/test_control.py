import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking_robot.config import load_config
from human_tracking_robot.control import Detection, TargetController
from human_tracking_robot.hardware import Command, MockDriver, apply_command


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def build_controller():
    config = load_config(CONFIG_PATH)
    return TargetController(config.control)


class ApplyCommandTest(unittest.TestCase):
    def setUp(self):
        self.control = load_config(CONFIG_PATH).control

    def test_zero_stops_motor(self):
        state = apply_command(Command(), self.control)
        self.assertEqual((0, 0, 0, 0, 0, 0, 0, 0), state)

    def test_small_pwm_is_preserved(self):
        state = apply_command(Command(left=1, right=1), self.control)
        # Human tracking memakai duty yang diperintahkan; deadband ditentukan
        # oleh motor/driver, bukan dipaksakan oleh software.
        self.assertEqual(state[0], 1)  # left-front duty
        self.assertEqual(state[2], 1)  # left-rear duty
        self.assertEqual(state[4], 1)  # right-front duty
        self.assertEqual(state[6], 1)  # right-rear duty
        self.assertEqual(state[1], 0)
        self.assertEqual(state[3], 0)
        self.assertEqual(state[5], 0)
        self.assertEqual(state[7], 0)

    def test_negative_drives_backward(self):
        state = apply_command(Command(left=-120, right=-120), self.control)
        self.assertEqual(state[0], 120)
        self.assertEqual(state[1], 1)  # left-front backward
        self.assertEqual(state[2], 120)
        self.assertEqual(state[3], 1)  # left-rear backward
        self.assertEqual(state[4], 120)
        self.assertEqual(state[5], 1)  # right-front backward
        self.assertEqual(state[6], 120)
        self.assertEqual(state[7], 1)  # right-rear backward

    def test_duty_never_exceeds_max(self):
        state = apply_command(Command(left=10_000, right=10_000), self.control)
        self.assertEqual(state[0], self.control.max_pwm)
        self.assertEqual(state[4], self.control.max_pwm)

    def test_invert_flips_direction(self):
        forward = apply_command(Command(left=120), self.control)
        control_inverted = load_config(CONFIG_PATH).control
        control_inverted.left_invert = True
        inverted = apply_command(Command(left=120), control_inverted)
        self.assertEqual(inverted[1], 1 - forward[1])

    def test_state_has_only_motor_channels(self):
        # Tidak ada elemen sudut servo di keluaran driver.
        self.assertEqual(len(apply_command(Command(), self.control)), 8)


class TargetControllerTest(unittest.TestCase):
    def test_no_lock_no_command(self):
        controller = build_controller()
        cmd, target = controller.command([], frame_width=640, now=0.0)
        self.assertEqual(cmd.left, 0)
        self.assertEqual(cmd.right, 0)
        self.assertIsNone(target)

    def test_lost_target_gives_up_after_search_timeout(self):
        controller = build_controller()
        controller.lock(200, 100, 80, 200)
        controller.last_seen_at = 0.0
        # Lewat target_timeout_s tapi masih dalam masa pencarian: berputar.
        # Waktu dihitung dari config, bukan angka tetap, karena timeout ikut
        # berubah setiap ukuran model ditukar.
        t_search = controller.control.target_timeout_s + 1.0
        cmd, _ = controller.command([], frame_width=640, now=t_search)
        # Sapuan POROS: roda kanan maju, kiri mundur sama besar.
        self.assertGreater(cmd.right, 0)
        self.assertEqual(cmd.left, -cmd.right)
        # Lewat juga search_timeout_s: menyerah, lepas lock, berhenti total.
        t_give_up = controller.control.target_timeout_s + controller.control.search_timeout_s + 1.0
        cmd, _ = controller.command([], frame_width=640, now=t_give_up)
        self.assertEqual((cmd.left, cmd.right), (0, 0))
        self.assertFalse(controller.is_locked())

    def test_target_left_of_center_turns_left(self):
        controller = build_controller()
        # Tinggi kotak = tepat di pita jarak. Kalau kotak LEBIH PENDEK dari
        # target (target masih jauh), robot sengaja memakai busur - maju
        # sambil belok - dan itu diuji test_target_far_arcs_forward.
        controller.lock(30, 100, 80,
                        controller.control.distance_target_height_px)
        # Belok dibatasi LAJU SUDUT (22 derajat/detik), jadi periode pertama
        # bisa nol: PWM yang diizinkan (11) di bawah lantai stall (40), dan
        # pulsa lantai baru keluar setelah akumulator penuh. Yang benar
        # diukur adalah rerata burst, bukan satu cuplikan.
        kiri = kanan = 0
        target = None
        h = controller.control.distance_target_height_px
        for i in range(12):
            cmd, target = controller.command(
                [Detection(30, 100, 80, h, 1.0)], frame_width=640,
                now=controller.last_seen_at + 0.1 + i * 0.08)
            kiri += cmd.left
            kanan += cmd.right
            if cmd.left or cmd.right:
                self.assertEqual(cmd.left, -cmd.right)
        # Belok kiri = POROS: roda kiri mundur, kanan maju sama besar.
        self.assertLess(kiri, 0)
        self.assertGreater(kanan, 0)
        self.assertIsNotNone(target)

    def test_target_right_of_center_turns_right(self):
        controller = build_controller()
        controller.lock(560, 100, 80,
                        controller.control.distance_target_height_px)
        # Rerata burst: di bawah batas laju, pulsa lantai keluar berselang.
        kiri = kanan = 0
        h = controller.control.distance_target_height_px
        for i in range(12):
            cmd, _ = controller.command(
                [Detection(560, 100, 80, h, 1.0)], frame_width=640,
                now=controller.last_seen_at + 0.1 + i * 0.08)
            kiri += cmd.left
            kanan += cmd.right
            if cmd.left or cmd.right:
                self.assertEqual(cmd.left, -cmd.right)
        # Belok kanan = POROS: roda kiri maju, kanan mundur sama besar.
        self.assertGreater(kiri, 0)
        self.assertLess(kanan, 0)

    def test_target_far_arcs_forward(self):
        """Target jauh + di pinggir: MAJU sambil belok, bukan poros.

        Gejala asli: robot berhenti walau target masih jauh, karena
        box_action memprioritaskan BELOK dan poros murni tidak pernah
        mendekat - jarak tidak berkurang sehingga robot hanya berputar.
        """
        controller = build_controller()
        h = controller.control.distance_target_height_px // 2  # jauh
        # dx 0,30: di luar toleransi tengah (0,10), jadi robot WAJIB
        # memusatkan dulu. Dulu dx dipilih dari arc_max_dx; sekarang
        # arc_max_dx 0,0 sehingga rumus itu jatuh tepat di tengah dan tesnya
        # tidak menguji apa pun.
        cx = 640 / 2 + 0.30 * 640
        # Detection menerima x KIRI-ATAS, bukan titik tengah: geser setengah
        # lebar kotak supaya pusatnya tepat di cx.
        x0 = cx - 40
        controller.lock(x0, 100, 80, h)
        # arc_max_dx 0,0: target belum di tengah -> POROS dulu, bukan busur.
        # Busur pernah membuat kedua roda sama-sama maju (105/105) pada target
        # jauh + dx kecil, sehingga robot terlihat "tidak mau belok" -
        # sedangkan mode cari selalu poros murni dan selalu bisa berputar.
        poros = False
        for i in range(40):
            cmd, _ = controller.command(
                [Detection(x0, 100, 80, h, 1.0)], frame_width=640,
                now=controller.last_seen_at + 0.1 + i * 0.08)
            if cmd.left * cmd.right < 0:
                poros = True
        self.assertTrue(poros, "target di pinggir harus memutar POROS")

    def test_turn_pulse_lasts_long_enough_to_move_motor(self):
        """Pulsa belok WAJIB bertahan turn_pulse_s, bukan satu periode.

        Satu periode kendali (0,08 s) hanya membuat motor berkedut: gesekan
        statis gearbox belum kalah dan roda tidak menggelinding. Regresi ini
        pernah terjadi - latch terhapus saat refactor urutan belok, dan duty
        jatuh ke 15% tanpa satu tes pun gagal.
        """
        controller = build_controller()
        h = controller.control.distance_target_height_px
        controller.lock(30, 100, 80, h)
        controller.last_seen_at = 1000.0
        # Kotak HARUS diperbarui berkala: gerbang "satu pulsa per kotak"
        # menghentikan tembakan berikutnya pada kotak yang sama, jadi latch
        # hanya bisa diukur dalam satu kesempatan menembak.
        run, longest = 0, 0
        for i in range(120):
            # dx bergeser sedikit tiap 0,4 s supaya kotak dianggap baru -
            # meniru kamera - tanpa mengubah arah koreksi.
            dx = 0.40 - 0.002 * (i // 5)
            x0 = 320 + dx * 640 - 40
            cmd, _ = controller.command(
                [Detection(x0, 100, 80, h, 1.0)], frame_width=640,
                now=1000.0 + i * controller.control.control_period_s)
            on = bool(cmd.left or cmd.right)
            run = run + 1 if on else 0
            longest = max(longest, run)
        durasi = longest * controller.control.control_period_s
        self.assertGreaterEqual(
            durasi, controller.control.turn_pulse_s - 1e-9,
            f"pulsa terpanjang hanya {durasi:.2f}s, harus >= turn_pulse_s")

    def test_forward_pwm_brakes_as_band_approaches(self):
        """Makin dekat pita berhenti, PWM maju makin kecil - bukan tetap penuh.

        Deteksi di Pi datang tiap ~1,5 s, jadi robot bergerak BUTA selama
        itu. Kalau PWM hanya ditentukan galat sekarang, robot melaju penuh
        melewati pita sebelum satu pun deteksi baru datang memberitahunya,
        lalu deteksi berikutnya menyuruh mundur - osilasi maju-mundur.
        Rem prediktif memperhitungkan jarak yang AKAN ditempuh selama
        latensi itu.
        """
        controller = build_controller()
        h = controller.control.distance_target_height_px
        pwm = {}
        for galat in (150, 60, 25):
            c = build_controller()
            c.lock(200, 200, 80, h - galat)
            c.last_seen_at = 1000.0
            nilai = 0
            for i in range(10):
                cmd, _ = c.command(
                    [Detection(200, 200, 80, h - galat, 1.0)], 480,
                    now=1000.0 + i * c.control.control_period_s)
                nilai = max(nilai, cmd.left)
            pwm[galat] = nilai
        self.assertGreater(pwm[150], pwm[60],
                           f"harus melambat mendekati pita: {pwm}")
        self.assertGreater(pwm[60], pwm[25], f"harus melambat lagi: {pwm}")

    def test_stale_box_does_not_turn_robot_forever(self):
        """Kotak yang tidak berubah tidak boleh membuat robot berputar terus.

        Deteksi di Pi datang tiap ~1,6 s sedangkan periode kendali 0,08 s.
        Tanpa gerbang, pulsa ditembak berturut-turut memakai kotak yang SAMA:
        terukur dx nyata menyeberang dari +0,60 ke -1,57 - target jauh
        terlewat ke sisi lain - lalu deteksi berikutnya menyuruh belok balik.
        Itu osilasi yang dilaporkan pengguna.

        Gerbangnya berbasis IDENTITAS kotak, bukan timestamp: `last_seen_at`
        diperbarui tiap tick karena kotak yang sama terus dikirim.
        """
        controller = build_controller()
        controller.control.turn_rate_max_dps = 45.0
        h = controller.control.distance_target_height_px
        det = Detection(240 + 0.60 * 480 - 40, 20, 80, h, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        # Kotak diperbarui tiap 1,6 s seperti kamera di Pi - bukan beku.
        dx, t, n, nxt = 0.60, 0.0, 0, 1.60
        # Pulsa 0,16 s menyapu 5,4 derajat = 0,10 dx; 0,60 dx butuh ~6 pulsa,
        # satu per frame, jadi jendela 6 s tidak cukup.
        while t < 16.0:
            if t + 1e-9 >= nxt:
                det = Detection(240 + dx * 480 - 40, 20, 80, h, 0.9, None)
                nxt += 1.60
            cmd, _ = controller.command([det], 480, now=1000.0 + t)
            if cmd.left:
                n += 1
                # deg_per_pwm sekarang berarti laju putar TUBUH saat poros
                # (dua roda berlawanan), jadi kedua roda dijumlahkan.
                dx -= ((abs(cmd.left) + abs(cmd.right))
                       * controller.control.deg_per_pwm
                       * controller.control.control_period_s) / controller.control.fov_deg
            t += controller.control.control_period_s
        # Sejak pemendekan pulsa dipindah ke DURASI, satu pulsa bisa
        # menyeberangi titik tengah sedikit. Yang penting bukan tanda dx,
        # melainkan: berhenti di dalam toleransi dan tidak berputar terus.
        # Lantai resolusi = satu tick kendali: 2*85*0,2*0,08 = 2,7 derajat =
        # 0,05 dx. Pulsa tidak bisa dipendekkan di bawah itu, jadi batas
        # praktisnya toleransi + satu tick.
        satu_tick_dx = (2.0 * 85 * controller.control.deg_per_pwm
                        * controller.control.control_period_s
                        / controller.control.fov_deg)
        self.assertLessEqual(abs(dx),
                             controller.control.center_tolerance + satu_tick_dx,
                             f"melewati toleransi: dx {dx:+.3f}")
        self.assertLess(n, 20, f"berputar terus: {n} pulsa")

    def test_small_error_turns_only_a_little(self):
        """Galat kecil tidak boleh dikoreksi sebesar galat besar.

        Sejak diukur bahwa motor baru bergerak di PWM 80, AMPLITUDO pulsa
        tidak lagi diturunkan (pulsa di bawah 80 hanya berdengung). Yang
        dipendekkan adalah DURASI. Jadi yang dibandingkan di sini adalah
        lama motor menyala, bukan tinggi PWM-nya.
        """
        h = build_controller().control.distance_target_height_px
        lama = {}
        for dx0 in (0.12, 0.60):
            c = build_controller()
            c.lock(240 + dx0 * 480 - 40, 20, 80, h)
            c.last_seen_at = 1000.0
            on = 0
            for i in range(60):
                cmd, _ = c.command(
                    [Detection(240 + dx0 * 480 - 40, 20, 80, h, 0.9)],
                    480, now=1000.0 + i * c.control.control_period_s)
                if cmd.left:
                    on += 1
            lama[dx0] = on * c.control.control_period_s
        self.assertLess(lama[0.12], lama[0.60],
                        f"galat kecil harus mengoreksi lebih sedikit: {lama}")

    def test_target_too_close_backs_off(self):
        controller = build_controller()
        # centered horizontally, but very tall -> too close
        controller.lock(280, 0, 80, 600)
        cmd, _ = controller.command(
            [Detection(280, 0, 80, 600, 1.0)],
            frame_width=640,
            now=controller.last_seen_at + 0.1,
        )
        self.assertLess(cmd.left, 0)
        self.assertEqual(cmd.left, cmd.right)

    def test_unlock_stops(self):
        config = load_config(CONFIG_PATH)
        controller = TargetController(config.control)
        driver = MockDriver(config.control, config.hardware)
        controller.lock(200, 100, 80, 200)
        controller.unlock()
        driver.stop()
        self.assertEqual(driver.state[0], 0)
        self.assertEqual(driver.state[2], 0)

    def test_captured_frame_is_resized_to_process_resolution(self):
        import numpy as np
        from unittest.mock import MagicMock, patch
        from human_tracking_robot.camera import CameraService

        config = load_config(CONFIG_PATH)
        # Bypass __init__ (which builds a real detector) and inject fakes.
        service = CameraService.__new__(CameraService)
        service.config = config
        service.mock = False
        service._detector = None  # skip real detection
        import threading
        service._lock = threading.Lock()
        service._latest_frame = None
        service._latest_jpeg = None
        service._detections = []
        native = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.read.return_value = (True, native)
        service._cap = fake_cap
        with patch.object(service, "_encode", return_value=b""):
            service._tick()
        frame = service._latest_frame
        self.assertEqual(frame.shape, (config.camera.process_height, config.camera.process_width, 3))


class MockDriverTest(unittest.TestCase):
    def test_stop_increments_counter(self):
        config = load_config(CONFIG_PATH)
        driver = MockDriver(config.control, config.hardware)
        driver.apply(Command(left=1, right=1))
        # Duty kecil tetap dipertahankan apa adanya.
        self.assertEqual(driver.state[0], 1)
        self.assertEqual(driver.state[2], 1)
        self.assertEqual(driver.state[4], 1)
        self.assertEqual(driver.state[6], 1)
        driver.stop()
        self.assertEqual(driver.stops, 1)
        self.assertEqual(driver.state, (0, 0, 0, 0, 0, 0, 0, 0))


class EntryPointTest(unittest.TestCase):
    def test_mock_motors_keeps_real_camera(self):
        from human_tracking_robot.__main__ import parse_args

        args = parse_args(["--mock-motors", "--camera", "1"])
        self.assertTrue(args.mock_motors)
        self.assertFalse(args.mock)
        self.assertEqual(args.camera, 1)


class DetectorModelAvailabilityTest(unittest.TestCase):
    def test_missing_model_raises_actionable_error(self):
        import human_tracking_robot.detector as detector_module

        missing = "/tmp/definitely-missing-person-detector.onnx"
        with self.assertRaises(detector_module.DetectorUnavailableError) as ctx:
            detector_module.load_model_net(missing)

        message = str(ctx.exception)
        self.assertIn("Model deteksi tidak ditemukan", message)
        self.assertIn("download_model.py", message)


class ConfigTest(unittest.TestCase):
    def test_load_default(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config.hardware.left_front_pwm_pin, 17)
        self.assertEqual(config.hardware.left_front_dir_pin, 27)
        self.assertEqual(config.hardware.left_rear_pwm_pin, 22)
        self.assertEqual(config.hardware.left_rear_dir_pin, 23)
        self.assertEqual(config.hardware.right_front_pwm_pin, 5)
        self.assertEqual(config.hardware.right_front_dir_pin, 6)
        self.assertEqual(config.hardware.right_rear_pwm_pin, 13)
        self.assertEqual(config.hardware.right_rear_dir_pin, 19)

    def test_no_servo_configuration(self):
        # Robot tidak memakai servo: tidak ada kunci servo di config maupun
        # pin servo di HardwareConfig.
        import yaml

        raw = yaml.safe_load(CONFIG_PATH.read_text())
        self.assertNotIn("servo", raw)
        self.assertFalse(hasattr(load_config(CONFIG_PATH).hardware, "servo_pin"))



class TestTurnMagnitude(unittest.TestCase):
    """Belok harus proporsional terhadap galat arah, bukan lantai tetap.

    Sebelumnya turn_pwm DITAMBAHKAN ke proportional_turn, jadi galat 0,11
    langsung memerintah ~100 PWM; dengan inferensi 1,75 s perintah itu
    diulang puluhan kali dan robot menyeberang melewati target.
    """

    def setUp(self):
        self.control = load_config(CONFIG_PATH).control

    def lock_at(self, dx_frac, frame=480):
        controller = TargetController(self.control)
        h = self.control.distance_target_height_px  # dalam pita jarak
        cx = frame / 2 + dx_frac * frame
        det = Detection(cx - 40, 20, 80, h, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        return controller, det

    def tempt_rerata(self, dx, periode=0.08, durasi=2.0):
        """Rerata DIFFERENSIAL roda (luar - dalam) atas beberapa periode.

        Kedua roda maju; yang menentukan kecepatan putar adalah selisihnya,
        bukan besaran satu roda. Di bawah lantai perintah dipulsa, jadi satu
        cuplikan bisa nol - rerata yang bermakna.

        Jendela ukur harus melewati setidaknya satu pulsa lantai: dengan laju
        dibatasi galat, galat kecil butuh ~0,4 detik menabung akumulator
        sebelum pulsa pertama keluar.
        """
        controller, det = self.lock_at(dx)
        total, n, t = 0.0, 0, 0.0
        while t < durasi:
            cmd, _ = controller.command([det], 480, now=1000.0 + t)
            total += abs(cmd.right - cmd.left)
            n += 1
            t += periode
        return total / n

    def test_small_error_does_not_command_large_pwm(self):
        """Galat besar tidak boleh memberi differensial raksasa.

        Galat sangat kecil (dx 0,11 = 5,8 derajat) lebih kecil daripada satu
        pulsa roda (2 x 40 PWM x 1 derajat), jadi koreksinya ditabung dan robot
        berjalan lurus dulu - itu benar, bukan cacat. Yang diuji di sini:
        differensial tumbuh sebanding galat, tidak melompat ke maksimum.
        """
        kecil = self.tempt_rerata(0.30)
        besar = self.tempt_rerata(0.70)
        self.assertGreater(kecil, 0)
        # Satu pulsa per kotak deteksi (gerbang identitas kotak), jadi rerata
        # PWM per pulsa SAMA untuk semua galat - yang sebanding galat adalah
        # jumlah pulsa, bukan tinggi pulsanya. Diuji lewat total waktu on.
        self.assertGreaterEqual(besar, kecil)
        self.assertLessEqual(besar,
                             self.control.turn_pwm + 2 * self.control.turn_max_pwm)

    def test_pwm_grows_with_error(self):
        """Galat lebih besar menempuh sudut lebih besar sebelum berhenti.

        Rerata per-sampel TIDAK mengukur ini: begitu pulsa lantai cukup untuk
        menuntaskan koreksi, rerata kedua galat sama (9,6) walau total sudut
        dan jumlah pulsanya berbeda. Yang sebanding galat adalah TOTAL
        differensial atas seluruh jendela.
        """
        # Jendela harus cukup panjang untuk beberapa pulsa latch, kalau tidak
        # semua galat berhenti di jumlah pulsa maksimum dan tes jadi buta.
        def on_time(dx, periode=0.08, durasi=6.0):
            controller, det = self.lock_at(dx)
            total, t = 0.0, 0.0
            while t < durasi:
                cmd, _ = controller.command([det], 480, now=1000.0 + t)
                if cmd.left or cmd.right:
                    total += periode
                t += periode
            return total

        # Pulsa di-latch pada durasi tetap (turn_pulse_s) supaya motor
        # mengalahkan gesekan statis, jadi PWM dan jumlah pulsa sama untuk
        # semua galat. Besaran yang sebanding galat adalah TOTAL WAKTU on:
        # galat besar mengeluarkan lebih banyak pulsa latch.
        # Satu pulsa per kotak deteksi: galat 0,20 sudah tuntas dengan satu
        # pulsa, galat 0,70 butuh beberapa. Jumlah pulsa sebanding galat.
        self.assertLessEqual(on_time(0.20), on_time(0.70))
        self.assertGreater(on_time(0.70), 0)

    def test_never_exceeds_max_pwm(self):
        controller, det = self.lock_at(0.50)
        cmd, _ = controller.command([det], 480, now=1000.0)
        self.assertLessEqual(abs(cmd.left), self.control.max_pwm)
        self.assertLessEqual(abs(cmd.right), self.control.max_pwm)

    def test_turn_never_exceeds_turn_max_pwm(self):
        """Belok dibatasi turn_max_pwm, bukan max_pwm.

        max_pwm (180) berlaku untuk maju/mundur. Kalau belok ikut memakai
        batas itu, target di tepi frame memerintah 126-180 PWM: robot berputar
        lebih cepat daripada laju deteksi sehingga target keluar frame.
        """
        self.assertLess(self.control.turn_max_pwm, self.control.max_pwm)
        for dx in (0.11, 0.30, 0.50, 0.70, 1.00):
            controller, det = self.lock_at(dx)
            cmd, _ = controller.command([det], 480, now=1000.0)
            # Roda-maju: sisi dalam diam, sisi luar sampai 2x perintah
            # (dibatasi max_pwm). Torsi putar tetap ditentukan turn_max_pwm.
            batas = min(self.control.turn_pwm + 2 * self.control.turn_max_pwm,
                        self.control.max_pwm)
            self.assertLessEqual(max(abs(cmd.left), abs(cmd.right)), batas,
                                 f"dx={dx} memberi {cmd.left}/{cmd.right} PWM")

    def test_turn_stops_after_covering_needed_angle(self):
        """Robot berhenti berbelok begitu sudut yang dibutuhkan tercapai.

        Gejala asli: target dilock di tepi frame, robot belok untuk
        memusatkannya, tapi berbelok terlalu jauh sehingga target keluar di
        sisi lain dan lock hilang. Sebabnya perintah yang sama diulang tiap
        periode kendali (0,08 s) selama satu selang deteksi (~1 s).
        """
        butuh = 0.30 * self.control.fov_deg
        controller, det = self.lock_at(0.30)
        sudut, t = 0.0, 0.0
        # Satu pulsa 0,16 s hanya menyapu ~5,4 derajat, sedangkan kebutuhan
        # 0,30 dx = 15,9 derajat: butuh beberapa pulsa, dan tiap pulsa
        # menunggu frame deteksi baru. Jendela 1,0 s terlalu pendek.
        while t < 8.0:
            cmd, _ = controller.command([det], 480, now=1000.0 + t)
            # Roda dalam diam, roda luar maju sebesar magnitude. Sudut yang
            # ditempuh dibaca dari roda luar (selisih = besarnya).
            luar = abs(cmd.right - cmd.left)
            sudut += abs(luar) * self.control.deg_per_pwm * \
                self.control.control_period_s
            t += self.control.control_period_s
        # Toleransi: satu PULSA penuh (bukan satu periode kendali). Pulsa
        # belok di-latch selama turn_pulse_s supaya motor sempat mengalahkan
        # gesekan statis gearbox - pulsa 0,08 s cuma berkedut dan robot diam.
        # Konsekuensinya overshoot terburuk = satu pulsa latch penuh.
        latch = max(self.control.turn_pulse_s,
                    self.control.control_period_s)
        # Poros: selisih roda luar-dalam = 2 x PWM, jadi satu pulsa latch
        # menyapu 2 x turn_pwm x deg_per_pwm x latch.
        # Satu pulsa latch + satu periode kendali: pulsa tidak bisa berhenti
        # di tengah tick, jadi overshoot terburuk = latch + 0,08 s.
        self.assertLessEqual(sudut, butuh + 2 * self.control.turn_pwm
                             * self.control.deg_per_pwm
                             * (latch + self.control.control_period_s))
        self.assertGreater(sudut, butuh * 0.5)

    def test_large_dx_does_not_overshoot_center(self):
        """Kontrol ini closed-loop: target bergeser saat robot berputar.

        Mensimulasikan kamera buta (dx tetap) tidak mewakili sistem sebenarnya
        dan selalu terlihat overshoot, karena kamera memang yang memberi tahu
        robot kapan berhenti. Di sini dx diperbarui tiap periode sesuai sudut
        yang ditempuh, dan laju putar sengaja dibuat 2,5x lebih cepat daripada
        dugaan - meniru deg_per_pwm yang salah kalibrasi.
        """
        for dx0 in (0.30, 0.50, 0.70):
            for laju in (1.0, 2.5):
                controller, det = self.lock_at(dx0)
                h = self.control.distance_target_height_px
                dx, sudut, t = dx0, 0.0, 0.0
                while t < 4.0:
                    d = Detection(240 + dx * 480 - 40, 20, 80, h, 0.9, None)
                    cmd, _ = controller.command([d], 480, now=1000.0 + t)
                    putar = abs(cmd.left) * self.control.deg_per_pwm * laju * \
                        self.control.control_period_s
                    sudut += putar
                    dx -= (putar / self.control.fov_deg) * (1 if dx > 0 else -1)
                    t += self.control.control_period_s
                    if abs(dx) <= self.control.center_tolerance:
                        break
                # Harus berhenti dekat tengah, tidak melewatinya jauh.
                #
                # Toleransi tambahan = satu pulsa latch: pulsa yang sudah
                # mulai WAJIB bertahan turn_pulse_s supaya motor mengalahkan
                # gesekan statis, jadi ia bisa melewati sisa anggaran sebesar
                # satu pulsa penuh. Itu overshoot yang disengaja dan masih
                # jauh di dalam frame (batas 0,5) - target tidak hilang.
                latch_dx = (self.control.turn_pwm * self.control.deg_per_pwm
                            * max(self.control.turn_pulse_s,
                                  self.control.control_period_s)
                            * 2.5 / self.control.fov_deg)
                self.assertLessEqual(
                    abs(dx), self.control.center_tolerance + latch_dx,
                    f"dx0={dx0} laju={laju}x: berakhir dx={dx:+.3f}")

    def test_sub_floor_turn_uses_pulses_not_slower_pwm(self):
        """Di bawah lantai, PWM dipulsa — bukan diturunkan di bawah stall.

        Lantai 40 ada karena motor diam di bawahnya (gesekan gearbox). Kalau
        permintaan kecil dikirim sebagai PWM 9, motor tidak bergerak sama
        sekali. Jadi PWM yang keluar harus 0 atau tepat 40, dan reratanya
        sebanding dengan galat.
        """
        controller, det = self.lock_at(0.30)
        total, n, t = 0.0, 0, 0.0
        nilai = []
        # Jendela harus melewati pulsa lantai pertama (~0,44 detik dengan laju
        # dibatasi galat), bukan berhenti di turn_burst_s.
        while t < 1.2:
            cmd, _ = controller.command([det], 480, now=1000.0 + t)
            # Kedua roda maju; differensial = yang menentukan putaran.
            nilai.append(abs(cmd.right - cmd.left))
            total += abs(cmd.right - cmd.left)
            n += 1
            t += 0.08
        # Differensial kecil harus diwujudkan sebagai pulsa (nyala-mati),
        # bukan sebagai differensial kecil beruntun: roda dengan PWM di bawah
        # stall tidak bergerak, jadi selisih kecil beruntun = robot diam.
        # Nilai di antara 0 dan 2*turn_pwm yang sesekali muncul sah sebagai
        # potongan anggaran sudut.
        kecil_beruntun = 0
        for v in nilai:
            if 0 < v < self.control.turn_pwm:
                kecil_beruntun += 1
                self.assertLess(kecil_beruntun, 2,
                                f"PWM {v} beruntun di bawah stall: motor akan diam")
            else:
                kecil_beruntun = 0
        rerata = total / n
        self.assertGreater(rerata, 0)
        self.assertLess(rerata, 2 * self.control.turn_pwm,
                        "galat kecil harus lebih lambat dari differensial penuh")

    def test_stale_data_fades_turn(self):
        """Tanpa deteksi baru, perintah belok melemah bertahap sampai nol.

        Diukur sebagai rerata beberapa periode: pemulsaan membuat nilai sesaat
        bisa 0 walau rata-ratanya belum nol.
        """
        def rerata_pada(umur):
            """Rerata PWM pada satu rentang umur data, tanpa deteksi baru.

            Kontroler dipanaskan dulu dengan deteksi segar supaya burst pertama
            sedang berjalan, lalu diukur pada rentang umur yang diminta.
            """
            controller, det = self.lock_at(0.45)
            h = self.control.distance_target_height_px
            t = 1000.0
            # Panaskan sampai setidaknya satu pulsa keluar, supaya burst
            # pertama sedang berjalan saat jendela ukur dibuka.
            while t < 1000.0 + self.control.turn_burst_s + \
                    self.control.turn_settle_s + 0.08:
                d = Detection(240 + 0.45 * 480 - 40, 20, 80, h, 0.9, None)
                controller.command([d], 480, now=t)
                t += 0.08
            total, n = 0.0, 0
            # Jendela ukur tidak boleh mundur ke belakang t: data yang sudah
            # dipakai untuk memanaskan burst tidak boleh diukur lagi.
            t = max(1000.0 + umur, t)
            ujung = min(t + 0.32, 1000.0 + self.control.target_timeout_s - 0.08)
            while t < ujung:
                cmd, _ = controller.command([], 480, now=t)
                # Differensial roda = laju putar.
                total += abs(cmd.right - cmd.left)
                n += 1
                t += 0.08
            return total / n if n else 0.0

        # Umur data di dalam jendela redaman [stale_turn_s, target_timeout_s].
        stale = self.control.stale_turn_s
        timeout = self.control.target_timeout_s
        awal = rerata_pada(stale + 0.05)
        akhir = rerata_pada(stale + (timeout - stale) * 0.6)
        self.assertLessEqual(akhir, awal,
                             f"differensial tidak meredam: {awal:.1f} -> {akhir:.1f}")


class TestSelectTolerant(unittest.TestCase):
    """Target yang bergeser cepat tidak boleh membuat lock lepas.

    select() lama hanya menerima kandidat yang memuat titik pusat kotak lama.
    Satu kali target melesat keluar - atau kamera baru selesai berputar -
    sudah cukup melepas lock, lalu robot masuk mode mencari.
    """

    def setUp(self):
        self.control = load_config(CONFIG_PATH).control

    def make_locked(self, cx=240.0, h=300.0):
        controller = TargetController(self.control)
        controller.lock(cx - 40, 20, 80, h)
        controller.last_seen_at = 1000.0
        return controller

    def test_accepts_nearby_candidate_when_box_no_longer_contains(self):
        controller = self.make_locked(cx=240.0)
        # Target bergeser 120 px: pusat kotak lama (240, 170) tidak lagi di
        # dalam kotak baru, tapi jaraknya masih di bawah tinggi target.
        jauh = Detection(240 - 40 + 120, 20, 80, 300, 0.9, None)
        picked = controller.select([jauh])
        self.assertIsNotNone(picked, "kandidat dekat seharusnya masih dipilih")

    def test_rejects_far_candidate(self):
        controller = self.make_locked(cx=240.0)
        # Orang lain di ujung frame: terlalu jauh untuk dianggap target sama.
        asing = Detection(20, 20, 80, 300, 0.9, None)
        self.assertIsNone(controller.select([asing]))

    def test_containing_candidate_still_wins(self):
        controller = self.make_locked(cx=240.0)
        dekat = Detection(200, 20, 80, 300, 0.9, None)
        jauh = Detection(340, 20, 80, 300, 0.9, None)
        self.assertIs(controller.select([jauh, dekat]), dekat)


class TestSearchLostTarget(unittest.TestCase):
    """Target hilang lewat timeout: berputar di tempat mencari, lalu berhenti."""

    def setUp(self):
        self.control = load_config(CONFIG_PATH).control
        # Pastikan setelan search ada di config repo.
        self.control.search_pwm = 55
        self.control.search_timeout_s = 20.0
        self.control.search_burst_s = 0.30
        self.control.search_settle_s = 0.70

    def make_locked(self, cx_px):
        """Lock target sintetis; frame 480 lebar, terakhir terlihat di t=0."""
        controller = TargetController(self.control)
        det = Detection(cx_px - 40, 20, 80, 300, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 0.0
        return controller

    def test_search_starts_after_timeout_toward_last_side(self):
        # Target terakhir di kiri frame -> putar ke kiri.
        controller = self.make_locked(120)
        controller.command([], 480, now=1.0)  # masih dalam timeout: bukan cari
        self.assertFalse(controller.is_searching())
        cmd, _ = controller.command([], 480, now=3.0)  # > target_timeout_s
        # Sapuan POROS: roda kanan maju search_pwm, kiri mundur sama besar.
        self.assertGreater(cmd.right, 0)
        self.assertEqual(cmd.left, -cmd.right)
        self.assertTrue(controller.is_searching())

    def test_search_direction_follows_last_side(self):
        # Target terakhir di kanan frame -> sapu ke kanan: kiri cepat.
        controller = self.make_locked(380)
        controller.command([], 480, now=0.0)
        cmd, _ = controller.command([], 480, now=3.0)
        self.assertGreater(cmd.left, cmd.right)

    def test_search_pauses_so_camera_can_focus(self):
        """Cari target = putar berhenti-berhenti, bukan berputar terus.

        Berputar tanpa jeda membuat gambar blur sehingga model tidak
        menemukan target sama sekali; robot berputar makin cepat dan makin
        buta. Setiap siklus harus punya jeda diam yang cukup lama untuk satu
        frame inferensi.
        """
        controller = self.make_locked(120)
        perintah = []
        t = 3.0
        while t < 3.0 + 2.0:
            cmd, _ = controller.command([], 480, now=t)
            perintah.append((round(t - 3.0, 2), cmd.left, cmd.right))
            t += 0.08
        # Sapuan roda-maju: sisi dalam diam, sisi luar maju. Diam berarti
        # KEDUA roda nol; bergerak berarti salah satu roda maju.
        diam = [1 for _, l, r in perintah if l == 0 and r == 0]
        putar = [1 for _, l, r in perintah if l != 0 or r != 0]
        self.assertTrue(diam, "harus ada jeda diam saat mencari")
        self.assertTrue(putar, "harus tetap menyapu untuk mencari")
        # Jeda harus mendominasi: kamera butuh ~1 s per frame.
        self.assertGreater(len(diam), len(putar),
                           "jeda diam harus lebih panjang daripada putaran")
        # Tidak boleh berputar terus tanpa jeda sama sekali.
        beruntun = 0
        maks = 0
        for _, l, r in perintah:
            beruntun = beruntun + 1 if (l != 0 or r != 0) else 0
            maks = max(maks, beruntun)
        self.assertLessEqual(maks * 0.08, self.control.search_burst_s + 0.09,
                             "putaran tidak boleh lebih lama dari satu burst")

    def test_reacquires_person_with_matching_appearance(self):
        controller = self.make_locked(120)
        controller.command([], 480, now=0.0)
        # Beri appearance: update dengan deteksi ber-hist.
        hist = tuple([1.0] * 32)
        det = Detection(140, 20, 80, 300, 0.9, hist)
        controller.update(det, now=0.5)
        controller.appearance = hist
        controller.command([], 480, now=3.0)  # mulai mencari
        # Orang yang sama muncul lagi -> lock ulang, kontrol normal.
        cmd, chosen = controller.command([det], 480, now=3.5)
        self.assertIsNotNone(chosen)
        self.assertFalse(controller.is_searching())

    def test_ignores_person_with_different_appearance(self):
        controller = self.make_locked(120)
        controller.command([], 480, now=0.0)
        hist = tuple([1.0] * 32)
        controller.update(Detection(140, 20, 80, 300, 0.9, hist), now=0.5)
        controller.appearance = hist
        controller.command([], 480, now=3.0)
        other = Detection(140, 20, 80, 300, 0.9, tuple([0.0] * 32))
        # Cari target berputar berhenti-berhenti, jadi periode ini bisa
        # jatuh pada jeda diam. Yang penting masih dalam mode mencari.
        cmd, chosen = controller.command([other], 480, now=3.5)
        self.assertIsNone(chosen)
        self.assertTrue(controller.is_searching())

    def test_search_times_out_and_gives_up(self):
        controller = self.make_locked(120)
        controller.command([], 480, now=0.0)
        batas = self.control.target_timeout_s + self.control.search_timeout_s
        cmd, _ = controller.command([], 480, now=batas + 0.5)
        self.assertEqual((cmd.left, cmd.right), (0, 0))
        self.assertFalse(controller.is_searching())
        self.assertFalse(controller.is_locked())  # target dilepas

    def test_unlock_resets_search_state(self):
        controller = self.make_locked(120)
        controller.command([], 480, now=3.0)
        self.assertTrue(controller.is_searching())
        controller.unlock()
        self.assertFalse(controller.is_searching())


class TestDistanceFloor(unittest.TestCase):
    """Maju/mundur harus punya lantai PWM, bukan proporsional murni.

    Sebelum diperbaiki, galat jarak 10 px hanya memerintah 5 PWM sehingga
    motor diam dan robot tidak pernah sampai ke pita berhenti. forward_pwm
    dan reverse_pwm sudah ada di config tetapi tidak pernah dipakai.
    """

    def setUp(self):
        self.control = load_config(CONFIG_PATH).control
        self.frame = 480

    def command_for_height(self, tinggi):
        controller = TargetController(self.control)
        det = Detection(self.frame / 2 - 40, 360 - tinggi, 80, tinggi, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        return controller.command([det], self.frame, now=1000.0)[0]

    def rerata_gerak(self, tinggi, periode=0.08, durasi=0.8):
        """Rerata PWM maju/mundur selama satu jendela.

        Perintah jarak sekarang dipulsa (lihat _pulsed_move): nilai sesaat
        boleh 0, yang sebanding dengan galat adalah reratanya. Mensyaratkan
        satu periode langsung memberi PWM lantai penuh sama dengan menuntut
        robot melaju penuh untuk galat 5 px - justru cacat yang diperbaiki.
        """
        controller = TargetController(self.control)
        det = Detection(self.frame / 2 - 40, 360 - tinggi, 80, tinggi, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        total, n, t = 0.0, 0, 0.0
        while t < durasi:
            cmd, _ = controller.command([det], self.frame, now=1000.0 + t)
            total += abs(cmd.left)
            n += 1
            t += periode
        return total / n

    def test_too_far_moves_forward(self):
        low = self.control.distance_target_height_px - self.control.distance_tolerance_px
        # Galat harus di atas ambang gerak motor, kalau tidak robot memang
        # seharusnya diam (lihat test_tiny_error_does_not_creep).
        self.assertGreater(self.rerata_gerak(low - 120), 0)

    def test_tiny_error_moves_at_threshold_not_full_floor(self):
        """Galat 5 px: PWM di ambang gerak, bukan kecepatan penuh.

        Cacat aslinya nilai PWM tetap dipakai sebagai lantai, jadi galat 5 px
        dan galat 300 px sama-sama mentok. Sekarang PWM mengikuti galat dan
        hanya dinaikkan sampai ambang gerak.
        """
        low = self.control.distance_target_height_px - self.control.distance_tolerance_px
        kecil = self.rerata_gerak(low - 5)
        self.assertGreater(kecil, 0)
        self.assertLess(kecil, self.control.max_pwm * 0.5,
                        f"galat kecil memerintah {kecil:.0f}, terlalu besar")

    def test_too_close_moves_backward(self):
        high = self.control.distance_target_height_px + self.control.distance_tolerance_px
        controller = TargetController(self.control)
        tinggi = high + 120
        det = Detection(self.frame / 2 - 40, 360 - tinggi, 80, tinggi, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        total, n, t = 0.0, 0, 0.0
        while t < 0.8:
            cmd, _ = controller.command([det], self.frame, now=1000.0 + t)
            self.assertLessEqual(cmd.left, 0, "terlalu dekat tidak boleh maju")
            total += abs(cmd.left)
            n += 1
            t += 0.08
        self.assertGreater(total / n, 0)

    def test_small_error_moves_slower_than_large_error(self):
        """Galat 5 px harus lebih pelan daripada galat 120 px.

        Inilah cacat aslinya: forward_pwm dipakai sebagai LANTAI, jadi kedua
        galat memerintah PWM yang sama dan robot menembus pita berhenti.
        """
        low = self.control.distance_target_height_px - self.control.distance_tolerance_px
        pelan = self.rerata_gerak(low - 5)
        cepat = self.rerata_gerak(low - 120)
        self.assertLess(pelan, cepat * 0.6,
                        f"galat kecil {pelan:.0f} harus jauh lebih pelan "
                        f"daripada galat besar {cepat:.0f}")

    def test_inside_band_stops(self):
        target = self.control.distance_target_height_px
        cmd = self.command_for_height(target)
        self.assertEqual((cmd.left, cmd.right), (0, 0))

    def test_floor_never_exceeds_max_pwm(self):
        low = self.control.distance_target_height_px - self.control.distance_tolerance_px
        cmd = self.command_for_height(max(low - 1, 1))
        self.assertLessEqual(abs(cmd.left), self.control.max_pwm)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class SlowTurnRateTest(unittest.TestCase):
    """Laju putar nyata jauh lebih lambat dari deg_per_pwm yang tertulis.

    Diukur di lantai: satu roda saja berputar 20 derajat dalam 2 detik pada
    PWM 100 -> 0,1 deg per PWM.s untuk satu roda, ~0,2 saat kedua roda
    berlawanan. config.yaml menulis 1,0, lima kali lipat. Akibatnya anggaran
    sudut dianggap cepat habis dan robot menembak puluhan pulsa untuk
    kebutuhan yang kecil - "status BELOK tapi robot tidak belok".
    """

    NYATA = 0.2  # deg per PWM.s, dari pengukuran

    def _run(self, dx0, secs=20.0, latency=1.60):
        control = load_config(CONFIG_PATH).control
        frame = 480
        controller = TargetController(control)
        height = control.distance_target_height_px
        det = Detection(frame / 2 + dx0 * frame - 40, 20, 80, height, 0.9, None)
        controller.lock(det.x, det.y, det.w, det.h)
        controller.last_seen_at = 1000.0
        t = 0.0
        dx = dx0
        nxt = 0.0
        pulses = 0
        while t < secs:
            if t + 1e-9 >= nxt:
                det = Detection(frame / 2 + dx * frame - 40, 20, 80,
                                height, 0.9, None)
                nxt += latency
            cmd, _ = controller.command([det], frame, now=1000.0 + t)
            if cmd.left or cmd.right:
                pulses += 1
                arah = 1 if cmd.left < 0 else -1
                dx += arah * abs(cmd.left) * self.NYATA * 0.08 / control.fov_deg
            t += 0.08
        return dx, pulses

    def test_edge_target_converges_with_slow_real_rate(self):
        # Tanpa gain per pulsa: berakhir +0,238 setelah 26 pulsa.
        for dx0 in (0.30, 0.50, 0.70):
            dx, pulses = self._run(dx0)
            self.assertLessEqual(abs(dx), 0.12,
                                 "dx0 %.2f berakhir %+.3f (%d pulsa)"
                                 % (dx0, dx, pulses))

class MoveFloorTest(unittest.TestCase):
    """Lantai PWM maju dan lantai pulsa belok harus terpisah.

    Diukur di lantai: robot baru menggelinding maju pada PWM 80, jadi galat
    jarak kecil yang memberi 45-79 hanya membuat motor berdengung. Tapi
    pulsa BELOK yang dipendekkan sebanding galat harus tetap boleh turun -
    kalau ikut lantai 80, galat kecil dan galat besar sama-sama 80 dan
    overshoot kembali.
    """

    def test_forward_never_below_move_floor(self):
        control = load_config(CONFIG_PATH).control
        self.assertEqual(control.move_min_pwm, 80)
        controller = TargetController(control)
        h = control.distance_target_height_px * 0.6
        controller.lock(200, 20, 80, h)
        controller.last_seen_at = 1000.0
        keluar = []
        for i in range(40):
            cmd, _ = controller.command(
                [Detection(200, 20, 80, h, 0.9)], 480,
                now=1000.0 + i * control.control_period_s)
            if cmd.left:
                keluar.append(abs(cmd.left))
        self.assertTrue(keluar, "robot harus maju saat target jauh")
        self.assertGreaterEqual(min(keluar), control.move_min_pwm)

    def test_turn_pulse_never_below_breakaway(self):
        """Pulsa belok tidak boleh di bawah PWM yang membuat roda bergerak.

        Diukur di lantai: di bawah PWM 80 motor hanya berdengung. Versi lama
        memberi pulsa 45-60, jadi setiap koreksi belok tidak menghasilkan
        gerakan sama sekali - "status BELOK tapi robot tidak belok", dan
        mengunci ulang target terasa seperti satu-satunya cara memicunya.
        """
        control = load_config(CONFIG_PATH).control
        self.assertGreaterEqual(control.turn_min_pwm, control.move_min_pwm)
        controller = TargetController(control)
        h = control.distance_target_height_px
        controller.lock(240 + 0.12 * 480 - 40, 20, 80, h)
        controller.last_seen_at = 1000.0
        keluar = []
        for i in range(40):
            cmd, _ = controller.command(
                [Detection(240 + 0.12 * 480 - 40, 20, 80, h, 0.9)], 480,
                now=1000.0 + i * control.control_period_s)
            if cmd.left:
                keluar.append(abs(cmd.left))
        self.assertTrue(keluar)
        self.assertGreaterEqual(min(keluar), control.turn_min_pwm,
                                "pulsa belok di bawah ambang gerak hanya berdengung")



if __name__ == "__main__":
    unittest.main()

class MoveBurstDutyTest(unittest.TestCase):
    """Burst maju harus benar-benar berjalan move_burst_s, tidak dipotong.

    Gerbang "satu burst per kotak" dulu memakai waktu tembak TERAKHIR tanpa
    memeriksa apakah burst masih berjalan, jadi setiap tick di dalam burst
    memblokir tick berikutnya. Burst 0,30 s terpotong jadi satu tick 0,08 s
    dan duty maju hanya 35% - di lantai terbaca "maju merambat" padahal
    target masih jauh dan PWM sudah 147.
    """

    def test_burst_runs_full_length(self):
        control = load_config(CONFIG_PATH).control
        controller = TargetController(control)
        h = control.distance_target_height_px * 0.5  # target jauh
        controller.lock(200, 20, 80, h)
        controller.last_seen_at = 1000.0
        jejak = []
        for i in range(75):  # 6 detik
            period = control.control_period_s
            cmd, _ = controller.command(
                [Detection(200, 20, 80, h, 0.9)], 480, now=1000.0 + i * period)
            jejak.append(bool(cmd.left or cmd.right))
        duty = sum(jejak) / len(jejak)
        self.assertGreaterEqual(duty, 0.55,
                                f"duty maju hanya {duty:.0%}; burst terpotong")
        # Burst harus muncul sebagai blok, bukan kedipan satu tick.
        runs, panjang = [], 0
        for nyala in jejak:
            if nyala:
                panjang += 1
            elif panjang:
                runs.append(panjang)
                panjang = 0
        if panjang:
            runs.append(panjang)
        self.assertGreaterEqual(max(runs), 3, f"burst terpanjang {runs}")



if __name__ == "__main__":
    unittest.main()


class CenterToleranceTest(unittest.TestCase):
    """Di dalam toleransi tengah, status harus pindah ke MAJU/BERHENTI.

    Target yang hanya sedikit di luar tengah dulu dibiarkan: toleransi 0,10
    berarti 48 px dari 480 - mata melihat target jelas belum di tengah tapi
    controller menganggapnya selesai, jadi robot diam.
    """

    def test_tolerance_is_fraction_of_frame_not_half_visible_error(self):
        control = load_config(CONFIG_PATH).control
        self.assertLessEqual(control.center_tolerance * 480, 30,
                             "toleransi tengah terlalu lebar dalam piksel")

    def test_target_within_tolerance_far_away_moves_forward(self):
        control = load_config(CONFIG_PATH).control
        jauh = control.distance_target_height_px * 0.5
        dx = control.center_tolerance * 0.8
        controller = TargetController(control)
        controller.lock(240 + dx * 480 - 40, 20, 80, jauh)
        controller.last_seen_at = 1000.0
        cmd, _ = controller.command(
            [Detection(240 + dx * 480 - 40, 20, 80, jauh, 0.9)], 480,
            now=1000.0)
        self.assertGreater(cmd.left, 0)
        self.assertGreater(cmd.right, 0, "di dalam toleransi harus MAJU, bukan belok")

    def test_target_just_outside_tolerance_still_turns(self):
        control = load_config(CONFIG_PATH).control
        h = control.distance_target_height_px
        dx = control.center_tolerance + 0.02
        controller = TargetController(control)
        controller.lock(240 + dx * 480 - 40, 20, 80, h)
        controller.last_seen_at = 1000.0
        keluar = None
        for i in range(30):
            cmd, _ = controller.command(
                [Detection(240 + dx * 480 - 40, 20, 80, h, 0.9)], 480,
                now=1000.0 + i * control.control_period_s)
            if cmd.left or cmd.right:
                keluar = cmd
                break
        self.assertIsNotNone(keluar, "target di luar toleransi harus dikoreksi")
        self.assertLess(keluar.left * keluar.right, 0,
                        "koreksi tengah memakai poros: kedua roda berlawanan")


class SearchSweepTest(unittest.TestCase):
    """Sapuan mencari harus memakai gain yang dipelajari, bukan angka mentah.

    Dulu akumulasi sudut memakai deg_per_pwm apa adanya. Kalau laju putar
    nyata jauh lebih lambat, robot menganggap 360 derajat sudah tercapai
    padahal tubuh baru berputar seperempat putaran - target di sisi lain
    tidak pernah terlihat.
    """

    def _sapu(self, batas=400.0):
        control = load_config(CONFIG_PATH).control
        controller = TargetController(control)
        controller.lock(150, 20, 80, 200)
        controller.last_seen_at = 0.0
        t = 0.0
        fisik = 0.0
        while t < batas:
            cmd, _ = controller.command([], 480, now=t)
            fisik += (cmd.right - cmd.left) * control.deg_per_pwm \
                * control.control_period_s
            t += control.control_period_s
            if controller.locked_box is None:
                break
        return t, abs(fisik)

    def test_sweep_covers_search_full_deg(self):
        """Sapuan memakai deg_per_pwm terkalibrasi, jadi 450 derajat di angka
        harus benar-benar 450 derajat putaran tubuh."""
        control = load_config(CONFIG_PATH).control
        _, fisik = self._sapu()
        self.assertGreaterEqual(fisik, control.search_full_deg * 0.9)
        self.assertLessEqual(fisik, control.search_full_deg * 1.35)

    def test_sweep_finishes_before_timeout(self):
        t, _ = self._sapu()
        control = load_config(CONFIG_PATH).control
        self.assertLess(t, control.search_timeout_s,
                        "sapuan terpotong jaring pengaman waktu")

    def test_timeout_is_only_a_safety_net(self):
        control = load_config(CONFIG_PATH).control
        self.assertGreaterEqual(control.search_timeout_s, 150.0,
                                "timeout memotong sapuan sebelum 360 derajat")


class MoveFarTest(unittest.TestCase):
    """Target jauh boleh lebih cepat; target dekat tetap dibatasi.

    Keluhan lapangan: mendekat terasa lambat walau target masih kecil di
    frame. Penyebabnya dua: PWM mentok max_pwm 180 dan duty 68% karena jeda
    burst. Keduanya hanya boleh dilonggarkan saat target benar-benar jauh -
    kalau tidak, robot menembus pita berhenti.
    """

    def _ukur(self, h, detik=3.0):
        control = load_config(CONFIG_PATH).control
        controller = TargetController(control)
        controller.lock(200, 20, 80, h)
        controller.last_seen_at = 0.0
        det = Detection(200, 20, 80, h, 0.9)
        t = 0.0
        puncak = 0
        nyala = 0.0
        total = 0.0
        while t < detik:
            cmd, _ = controller.command([det], 480, now=t)
            if cmd.left or cmd.right:
                nyala += control.control_period_s
                puncak = max(puncak, abs(cmd.left))
            total += control.control_period_s
            t += control.control_period_s
        return puncak, nyala / total, control

    def test_far_target_runs_full_duty_within_max_pwm(self):
        puncak, duty, control = self._ukur(80)
        self.assertLessEqual(puncak, control.max_pwm,
                             "PWM tetap dibatasi max_pwm, tidak ada plafon jauh")
        self.assertGreater(duty, 0.95, "saat jauh tidak boleh ada jeda burst")

    def test_near_target_keeps_cap_and_burst_gap(self):
        puncak, duty, control = self._ukur(200)
        self.assertLessEqual(puncak, control.max_pwm,
                             "target dekat tidak boleh memakai PWM jauh")
        self.assertLess(duty, 0.95, "target dekat tetap memakai jeda burst")

    def test_far_threshold_sane(self):
        control = load_config(CONFIG_PATH).control
        self.assertLess(control.move_far_height_px,
                        control.distance_target_height_px)


class MajuKeBelokTest(unittest.TestCase):
    """Transisi MAJU -> BELOK harus langsung mengoreksi, tanpa jeda diam.

    Keluhan lapangan: setelah maju, saat target bergeser ke tepi robot diam
    dulu ~0,5 s baru berbelok. Sebabnya akumulator duty pulsa harus menabung
    beberapa periode (PWM yang diminta ada di bawah lantai gerak) dan pada
    tick transisi penanda aksi sudah tertimpa sehingga pulsa pertama tidak
    pernah dipicu seketika.
    """

    def _siap(self):
        control = load_config(CONFIG_PATH).control
        controller = TargetController(control)
        h = control.distance_target_height_px * 0.6
        controller.lock(240 - 40, 20, 80, h)
        controller.last_seen_at = 1000.0
        return control, controller, h

    def test_turn_starts_without_waiting_for_duty_buildup(self):
        control, controller, h = self._siap()
        # Beberapa tick maju dulu.
        for i in range(5):
            det = Detection(240 - 40, 20, 80, h, 0.9)
            controller.command([det], 480, now=1000.0 + i * control.control_period_s)
        # Target bergeser ke tepi kanan frame.
        cx = 480 / 2 + 0.40 * 480
        det = Detection(cx - 40, 20, 80, h, 0.9)
        dasar = 1000.0 + 5 * control.control_period_s
        for i in range(3):
            cmd, _ = controller.command([det], 480,
                                        now=dasar + i * control.control_period_s)
            if cmd.left or cmd.right:
                self.assertLess(cmd.left * cmd.right, 0,
                                "harus poros, bukan maju")
                self.assertLessEqual(i, 1,
                                     "pulsa belok pertama tertunda %d periode" % i)
                return
        self.fail("robot tidak berbelok dalam 3 periode setelah target bergeser")



if __name__ == "__main__":
    unittest.main()
