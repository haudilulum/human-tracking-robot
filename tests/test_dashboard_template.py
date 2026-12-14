"""Cek template dashboard: label angka harus ikut kosong saat objek hilang."""

import re
import unittest
from pathlib import Path

TEMPLATE = (Path(__file__).resolve().parents[1]
            / "src" / "human_tracking_robot" / "templates" / "index.html")


class DetectionCounterTest(unittest.TestCase):
    def setUp(self):
        self.html = TEMPLATE.read_text()

    def test_counter_written_unconditionally(self):
        """Angka deteksi harus ditulis juga saat daftarnya kosong.

        Bug lapangan: dashboard tetap menampilkan "1 deteksi" padahal tidak
        ada objek, karena penulisan angka dibungkus `if (state.detections
        .length)`. Penulisan sekarang harus berada di luar penjaga itu.
        """
        pola = re.compile(
            r"if\s*\(\s*state\.detections\.length\s*\)\s*\{[^}]*det-count",
            re.S)
        self.assertIsNone(pola.search(self.html),
                          "penulisan det-count masih dibungkus cek panjang")

    def test_markup_not_written_with_text_content(self):
        """Teks ber-tag HTML harus ditulis lewat innerHTML.

        Bug lapangan: status pencarian ditulis dengan
        textContent = '<strong ...>BERPUTAR MENCARI</strong>', sehingga yang
        tampil di dashboard adalah tag mentahnya, bukan tulisan tebalnya.
        """
        # Penulisan bisa terpecah ke beberapa baris, jadi diperiksa sebagai
        # satu teks: dari `textContent =` sampai titik koma berikutnya.
        for pola in (r"textContent\s*=[^;]{0,300}<strong",
                     r"textContent\s*=[^;]{0,300}<br"):
            temuan = re.search(pola, self.html, re.S)
            if temuan:
                potongan = self.html[temuan.start():temuan.start() + 120]
                self.assertIsNone(temuan, f"markup lewat textContent: {potongan!r}")

    def test_counter_assignment_exists(self):
        self.assertIn('$("det-count").textContent = state.detections.length;',
                      self.html)


if __name__ == "__main__":
    unittest.main()
