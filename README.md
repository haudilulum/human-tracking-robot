# Human Tracking Robot

Robot pelacak manusia berbasis Raspberry Pi, webcam, dua sisi motor DC, L298N mini tanpa pin ENA/ENB, dan servo SG90 untuk pan kamera.

## Fitur

- Deteksi manusia dari webcam menggunakan OpenCV HOG + SVM bawaan.
- Klik kotak manusia pada web untuk mengunci target.
- Servo pan mengikuti posisi horizontal target.
- Dua sisi motor mengikuti target melalui kontrol diferensial.
- PWM diberikan langsung ke `IN1` dan `IN3`; `IN2` dan `IN4` dipakai sebagai pasangan arah.
- Mode aman: motor berhenti jika target hilang, kamera gagal, atau watchdog kontrol kedaluwarsa.
- `--mock` untuk menjalankan web dan pengujian tanpa GPIO/camera hardware.

## Wiring BCM

| Fungsi | GPIO |
|---|---:|
| L298N sisi kiri PWM | GPIO18 / IN1 |
| L298N sisi kiri arah | GPIO23 / IN2 |
| L298N sisi kanan PWM | GPIO13 / IN3 |
| L298N sisi kanan arah | GPIO27 / IN4 |
| Sinyal servo pan | GPIO12 |

Untuk arah motor yang terbalik, ubah `LEFT_INVERT` atau `RIGHT_INVERT` di `config.yaml`.

**Penting:** IN1/IN2 dan IN3/IN4 adalah pasangan input masing-masing kanal. Jangan menghubungkan PWM ke pin ENA/ENB karena modul yang dipakai tidak memilikinya. Motor kiri depan-belakang diparalelkan pada satu kanal dan motor kanan depan-belakang pada kanal lain hanya jika arus stall total masih aman.

Gunakan suplai motor terpisah untuk L298N dan buck converter 5 V terpisah untuk Raspberry Pi/servo. Satukan GND Raspberry Pi, L298N, buck converter, servo, dan negatif baterai motor. Jangan memberi daya servo dari GPIO.

## Target platform: Raspberry Pi 3 Model B+

Diuji secara desain pada Pi 3B+ (4x Cortex-A53 1.4 GHz, 1 GB RAM):

- Pinout 40-pin sama, jadi mapping di `config.yaml` berlaku tanpa perubahan.
- OpenCV HOG berjalan sekitar 2-5 FPS pada 480x360; gunakan resolusi proses
  kecil agar deteksi tetap responsif.
- Pi 3B+ membutuhkan 5 V / 2.5 A; beri buck converter berkapasitas >= 3 A
  bila servo ikut diberi daya dari jalur yang sama.
- Jangan memberi daya Pi dari pin 5V GPIO jika buck converter drop saat
  servo bergerak; bisa menyebabkan Pi reboot.

## Instalasi

```bash
sudo apt update
sudo apt install -y python3-venv python3-opencv
cd human-tracking-robot
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Jika OpenCV sistem belum tersedia, gunakan `pip install opencv-python` sebagai pengganti `python3-opencv`.

## Menjalankan

Tanpa hardware:

```bash
python3 -m src.human_tracking_robot --mock
```

Dengan Raspberry Pi dan webcam USB:

```bash
python3 -m src.human_tracking_robot --config config.yaml
```

Buka `http://IP_RASPBERRY_PI:8000`, lalu klik kotak manusia untuk lock target. Tombol **Unlock** menghentikan motor dan melepas target.

Kamera dapat dipilih:

```bash
python3 -m src.human_tracking_robot --camera 0 --config config.yaml
```

## Perilaku kontrol

- `target_x` di kiri frame: robot berbelok kiri.
- `target_x` di kanan frame: robot berbelok kanan.
- Target terlalu kecil: robot maju mendekat.
- Target terlalu besar: robot mundur menjauh.
- Target berada dalam toleransi tengah: robot berhenti atau bergerak lurus sesuai error jarak.
- Tidak ada target yang cocok selama `target_timeout_s`: motor berhenti.

Kontrol motor bersifat konservatif dan bukan pengganti emergency stop fisik. Letakkan sakelar utama baterai motor yang mudah dijangkau.

## Konfigurasi utama

`config.yaml` berisi pin, batas PWM, parameter deteksi, servo, dan kontrol. Nilai `min_pwm` adalah PWM minimum efektif motor; sesuaikan berdasarkan pengujian motor. Jangan langsung memasang dua motor paralel sebelum mengukur arus stall dan suhu driver.

## Pengujian

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall src tests
```

Unit test hanya memverifikasi logika dan tidak membuktikan robot aman atau stabil pada hardware nyata. Uji awal dengan roda terangkat, PWM rendah, dan sakelar daya siap diputus.

## Struktur

```text
src/human_tracking_robot/
├── __main__.py       # entry point
├── config.py         # konfigurasi YAML
├── camera.py         # capture, deteksi, frame JPEG
├── control.py        # target lock dan kontrol diferensial
├── hardware.py       # driver GPIO/servo dan mock
├── web.py            # Flask API dan dashboard
└── templates/index.html
```
