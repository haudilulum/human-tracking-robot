import unittest

from human_tracking_robot.motor_test import Step, build_ramp, build_steps, run


class FakeDriver:
    def __init__(self):
        self.applied = []
        self.stops = 0

    def apply(self, cmd):
        self.applied.append((cmd.left, cmd.right))
        return cmd

    def stop(self):
        self.stops += 1


class BuildStepsTest(unittest.TestCase):
    def test_forward_drives_both_sides_forward(self):
        steps = build_steps("forward", duty=60, seconds=1.0, pause=0.3, max_pwm=255)
        move = steps[0]
        self.assertEqual((move.label, move.left, move.right), ("maju", 60, 60))
        self.assertAlmostEqual(move.seconds, 1.0)

    def test_backward_uses_negative_signed_duty(self):
        steps = build_steps("backward", duty=50, seconds=1.0, pause=0.3, max_pwm=255)
        self.assertEqual((steps[0].left, steps[0].right), (-50, -50))

    def test_left_moves_only_left_side(self):
        steps = build_steps("left", duty=40, seconds=0.5, pause=0.3, max_pwm=255)
        self.assertEqual((steps[0].left, steps[0].right), (40, 0))

    def test_spin_left_runs_sides_in_opposite_directions(self):
        steps = build_steps("spin-left", duty=40, seconds=0.5, pause=0.3, max_pwm=255)
        self.assertEqual((steps[0].left, steps[0].right), (-40, 40))

    def test_every_motion_step_is_followed_by_stop(self):
        steps = build_steps("all", duty=40, seconds=0.2, pause=0.1, max_pwm=255)
        labels = [s.label for s in steps]
        stops = [i for i, s in enumerate(steps) if (s.left, s.right) == (0, 0)]
        self.assertTrue(stops, "harus ada langkah berhenti")
        for i in stops:
            self.assertEqual(labels[i], "berhenti")
            self.assertGreater(i, 0)
            self.assertNotEqual((steps[i - 1].left, steps[i - 1].right), (0, 0))
        self.assertEqual((steps[-1].left, steps[-1].right), (0, 0))

    def test_all_contains_each_direction_once(self):
        steps = build_steps("all", duty=40, seconds=0.1, pause=0.1, max_pwm=255)
        moves = [(s.left, s.right) for s in steps if (s.left, s.right) != (0, 0)]
        self.assertEqual(
            moves,
            [(40, 40), (40, 0), (0, 40), (40, -40), (-40, 40), (-40, -40)],
        )

    def test_duty_is_clamped_to_max_pwm(self):
        steps = build_steps("forward", duty=400, seconds=1.0, pause=0.1, max_pwm=200)
        self.assertEqual(steps[0].left, 200)
        self.assertEqual(steps[0].right, 200)

    def test_zero_duty_is_rejected(self):
        with self.assertRaises(ValueError):
            build_steps("forward", duty=0, seconds=1.0, pause=0.1, max_pwm=255)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            build_steps("terbang", duty=40, seconds=1.0, pause=0.1, max_pwm=255)


class RunTest(unittest.TestCase):
    def test_run_applies_each_step_and_sleeps_its_duration(self):
        driver = FakeDriver()
        steps = [Step("maju", 60, 60, 0.4), Step("berhenti", 0, 0, 0.1)]
        slept = []
        run(steps, driver=driver, sleep=slept.append)
        self.assertEqual(driver.applied, [(60, 60), (0, 0), (0, 0)])
        self.assertEqual(slept, [0.4, 0.1])
        self.assertEqual(driver.stops, 1)

    def test_run_stops_motors_when_interrupted(self):
        driver = FakeDriver()
        steps = [Step("maju", 60, 60, 5.0), Step("berhenti", 0, 0, 0.1)]

        def interrupted(_seconds):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run(steps, driver=driver, sleep=interrupted)
        self.assertEqual(driver.applied[-1], (0, 0))

    def test_run_reports_progress(self):
        driver = FakeDriver()
        messages = []
        run([Step("maju", 30, 30, 0.1)], driver=driver, sleep=lambda _s: None,
            notify=messages.append)
        self.assertTrue(any("maju" in m for m in messages))


class RunRepeatTest(unittest.TestCase):
    def test_repeat_runs_the_pattern_several_times(self):
        driver = FakeDriver()
        steps = [Step("maju", 40, 40, 0.1), Step("berhenti", 0, 0, 0.1)]
        cycles = run(steps, driver=driver, sleep=lambda _s: None, repeat=3)
        self.assertEqual(cycles, 3)
        self.assertEqual(driver.applied.count((40, 40)), 3)
        self.assertEqual(driver.stops, 1)

    def test_loop_keeps_running_until_interrupted(self):
        driver = FakeDriver()
        steps = [Step("maju", 40, 40, 0.1)]

        state = {"calls": 0}

        def sleep_until_interrupt(_seconds):
            state["calls"] += 1
            if state["calls"] == 4:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run(steps, driver=driver, sleep=sleep_until_interrupt, repeat=0)
        self.assertEqual(state["calls"], 4)
        self.assertEqual(driver.applied[-1], (0, 0))


class ForwardBackwardPatternTest(unittest.TestCase):
    def test_maju_mundur_alternates_full_sides(self):
        steps = build_steps("maju-mundur", duty=50, seconds=1.0, pause=0.2, max_pwm=255)
        moves = [(s.label, s.left, s.right) for s in steps if (s.left, s.right) != (0, 0)]
        self.assertEqual(moves, [("maju", 50, 50), ("mundur", -50, -50)])


class ServoStepsRemovedTest(unittest.TestCase):
    """Program tes motor tidak lagi menguji servo; servo tidak boleh disentuh."""

    def test_motor_test_module_has_no_servo_steps(self):
        import human_tracking_robot.motor_test as motor_test

        self.assertFalse(hasattr(motor_test, "servo_steps"))


class BuildRampTest(unittest.TestCase):
    """Tangga PWM untuk mencari deadzone per arah.

    Deadzone MX1508 tidak simetris: PWM yang membuat robot menggelinding
    mundur bisa hanya mendengungkan motor saat maju. Tanpa pengukuran per
    arah, satu move_min_pwm memaksa kompromi - maju merayap, mundur melesat.
    """

    def test_ramp_goes_up_then_down(self):
        steps = build_ramp("maju", 20, 30, 5, 1.0, 0.5, 255)
        gerak = [s for s in steps if s.left]
        self.assertEqual([s.left for s in gerak], [20, 25, 30, 30, 25, 20])

    def test_ramp_backward_is_negative(self):
        steps = build_ramp("mundur", 20, 30, 5, 1.0, 0.5, 255)
        for step in steps:
            if step.left:
                self.assertLess(step.left, 0)

    def test_ramp_never_exceeds_max_pwm(self):
        steps = build_ramp("maju", 60, 200, 20, 1.0, 0.5, 80)
        self.assertTrue(all(abs(s.left) <= 80 for s in steps))

    def test_ramp_has_neutral_pause_between_steps(self):
        steps = build_ramp("maju", 20, 30, 5, 1.0, 0.4, 255)
        self.assertEqual(steps[1].left, 0)
        self.assertAlmostEqual(steps[1].seconds, 0.4)

    def test_ramp_rejects_bad_range(self):
        with self.assertRaises(ValueError):
            build_ramp("maju", 60, 20, 5, 1.0, 0.5, 255)


class MeasureRampTest(unittest.TestCase):
    """Ukur cm/detik per PWM, bukan menebak dari roda berputar.

    Roda bisa berputar di udara atau selip, jadi "roda mulai bergerak" bukan
    bukti robot bergerak. Sensor ultrasonik memberi angka cm/detik sehingga
    PWM yang benar-benar menggerakkan robot bisa dipisahkan dari PWM yang
    hanya memutar roda.
    """

    def test_reports_distance_moved_per_pwm(self):
        bacaan = iter([100.0, 70.0, 100.0, 40.0])  # dua langkah, masing-masing 2 bacaan
        diterapkan = []
        from human_tracking_robot.motor_test import measure_ramp
        hasil = measure_ramp(
            "maju", [20, 40], 2.0,
            drive=diterapkan.append,
            read_cm=lambda: next(bacaan),
            sleep=lambda s: None,
            notify=lambda m: None,
        )
        self.assertEqual(diterapkan[0], 20)
        self.assertEqual(diterapkan[1], 0)   # selalu berhenti sesudah langkah
        self.assertEqual(hasil, [(20, -30.0), (40, -60.0)])

    def test_backward_uses_negative_duty(self):
        from human_tracking_robot.motor_test import measure_ramp
        diterapkan = []
        bacaan = iter([50.0, 80.0])
        measure_ramp("mundur", [30], 1.0, drive=diterapkan.append,
                     read_cm=lambda: next(bacaan), sleep=lambda s: None,
                     notify=lambda m: None)
        self.assertEqual(diterapkan[0], -30)
        self.assertEqual(diterapkan[1], 0)

    def test_sensor_without_echo_is_skipped(self):
        from human_tracking_robot.motor_test import measure_ramp
        pesan = []
        hasil = measure_ramp("maju", [20], 1.0, drive=lambda d: None,
                             read_cm=lambda: None, sleep=lambda s: None,
                             notify=pesan.append)
        self.assertEqual(hasil, [])
        self.assertTrue(any("gema" in p for p in pesan))


if __name__ == "__main__":
    unittest.main()
