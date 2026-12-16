# Human Tracking Robot

Robot pelacak manusia berbasis Raspberry Pi, webcam, dan empat motor DC lewat dua modul MX1508. Kamera dipasang tetap; tidak ada servo.

## Fitur

- Deteksi manusia dari webcam menggunakan YOLOv8n via OpenCV DNN.
- Klik kotak manusia pada web untuk mengunci target.
- Kamera terpasang tetap (tanpa servo pan); target yang bergeser ke samping
  langsung diterjemahkan jadi putaran diferensial kiri/kanan.
- Empat motor DC lewat dua modul MX1508 mengikuti target dengan kontrol
  diferensial: sisi kiri dan kanan berlawanan arah untuk berbelok, searah untuk
  maju/mundur.
- PWM diberikan langsung ke `IN1` dan `IN3`; `IN2` dan `IN4` dipakai sebagai pasangan arah.
- Mode aman: motor berhenti jika target hilang, kamera gagal, atau watchdog kontrol kedaluwarsa.
- Pengaman halangan opsional (3× HC-SR04 kiri/tengah/kanan): jarak <= ambang memaksa motor berhenti, terlepas dari visi.
- `--mock` untuk menjalankan web tanpa GPIO maupun kamera hardware (kamera sintetis).
- `--mock-motors` untuk memakai kamera laptop/webcam nyata dengan motor tetap disimulasikan.

## Detektor orang

Menggunakan **YOLOv8n (ONNX, COCO)** via OpenCV DNN — bukan HOG lama.
Keunggulan YOLOv8n vs HOG:
- Mendeteksi orang yang terpotong (setengah badan, duduk, di balik meja).
- Lebih tangguh terhadap oklusi parsial.
- Jalan di OpenCV 4 dan 5 (tidak bergantung `HOGDescriptor`).

Model default repo adalah **320** (`models/yolov8n-320.onnx`, ~13 MB), karena
di Pi 3B+ model 640 butuh ~4,1 s/frame sedangkan 320 ~1,03 s. File resmi
Ultralytics hanya tersedia dalam 640, jadi 320 dibuat sekali dengan export:

```bash
# di laptop (butuh pip install ultralytics)
yolo export model=yolov8n.pt format=onnx imgsz=320
scp yolov8n.onnx pi@<ip-pi>:~/human-tracking-robot/models/yolov8n-320.onnx
```

Kalau mesin yang dipakai punya ultralytics + torch, skrip ini bisa langsung
melakukannya:

```bash
python3 scripts/download_model.py --imgsz 320
```

Mau pakai model 640 resmi (CPU lebih kuat, atau timeout dinaikkan ke 6.0)?
Unduh lalu sesuaikan `config.yaml`:

```bash
python3 scripts/download_model.py          # menulis models/yolov8n.onnx (640)
# set model_path: models/yolov8n.onnx, input_width/height: 640
```

### Pindah ukuran model (320 / 640)

`model_path`, `input_*`, dan `target_timeout_s` harus berubah bersamaan —
input yang tidak cocok dengan ukuran export membuat deteksi selalu kosong
tanpa pesan error. `scripts/use_imgsz.py` menulis ketiganya ke
`config.local.yaml` (aman dari rsync) dan menolak jalan kalau modelnya belum ada.

| Ukuran | Pi 3B+ (4 thread) | Deteksi/detik | `target_timeout_s` |
|---|---|---|---|
| 320 (default) | ~1,03 s | ~1 | 1.5 |
| 640 | ~4,1 s | ~0,24 | 6.0 |

320 empat kali lebih cepat dari 640, tapi orang yang jauh (lebih dari ~4 m)
lebih sering terlewat.

```bash
# di laptop: export sekali (butuh ultralytics), lalu kirim
python3 scripts/download_model.py --imgsz 320
scripts/deploy_pi.sh                      # models/*.onnx ikut tersalin

# di Pi
.venv/bin/python scripts/use_imgsz.py 320     # pindah ke 320
.venv/bin/python scripts/use_imgsz.py --show  # cek setelan efektif
.venv/bin/python scripts/use_imgsz.py --reset # balik ke default repo (320)
```

## Wiring BCM (dua modul MX1508, 4 motor)

Dengan dua modul, tiap motor punya kanal sendiri — tidak ada motor paralel.
MX1508 tidak punya pin ENA/ENB: PWM masuk langsung ke pin IN.

| Motor | PWM (IN ganjil) | Arah (IN berpasangan) |
|---|---|---|
| Kiri-depan | GPIO17 / IN1 (driver kiri) | GPIO27 / IN2 |
| Kiri-belakang | GPIO22 / IN3 (driver kiri) | GPIO23 / IN4 |
| Kanan-depan | GPIO5 / IN1 (driver kanan) | GPIO6 / IN2 |
| Kanan-belakang | GPIO13 / IN3 (driver kanan) | GPIO19 / IN4 |

Untuk arah motor yang terbalik, ubah `left_invert` atau `right_invert` di `config.yaml`.
Tidak ada pin servo di `config.yaml`. GPIO12 sekarang dipakai TRIG sensor ultrasonik kiri (lihat bagian pengaman halangan).

**Penting:** Tiap pasangan IN (IN1/IN2 dan IN3/IN4) adalah input satu kanal; arah ditentukan mana yang HIGH, kecepatan oleh duty PWM di pin IN tersebut. Satu motor per kanal, jangan memparalelkan dua motor: batas kontinu MX1508 sekitar 1,2–1,5 A per kanal dan modul ini tidak punya pembatas arus. Tegangan motor (VM) maksimum 10 V, jadi 2S 7,4–8,4 V aman langsung, 3S wajib lewat buck. Elco 100 µF/10 V bawaan board terlalu mepet untuk 8,4 V — ganti 25 V, tambah sekring 5 A di jalur positif, dan pantau suhu IC saat pengujian awal.

Gunakan suplai motor langsung dari baterai (via sekring) untuk kedua MX1508 dan buck converter 5 V terpisah untuk Raspberry Pi. Pi hanya memberi sinyal 3,3 V dan ground. Satukan GND Raspberry Pi, kedua MX1508, buck converter, dan negatif baterai motor.

### Mengukur beban sebelum menyusun daya

Angka arus motor mainan bervariasi antar-unit, jadi ukur sendiri. Jangan
menentukan buck atau sekring dari spesifikasi di toko.

| Yang diukur | Cara | Batas acuan |
|---|---|---|
| Arus stall satu motor | tahan poros, baca arus puncak < 1 s | 1,2–1,5 A per kanal MX1508 |
| Arus jalan empat motor | robot di lantai, ammeter seri di jalur baterai, PWM maksimum | dasar pemilihan sekring |

Aturan praktis:

- Buck 5 V minimal 3 A untuk Pi 3B+ (tanpa servo, 3 A cukup).
- Sekring di jalur positif baterai motor, nilainya di atas arus jalan terukur dan di bawah kemampuan kabel (5 A cukup untuk 2S dengan 4 motor kecil).
- Elco 470–1000 µF/25 V di terminal VM tiap modul kalau kabel baterai lebih dari 20 cm. Elco 100 µF/10 V bawaan board tidak cukup untuk 8,4 V.
- Kabel motor minimal 20 AWG; kabel sinyal ke IN cukup 24–26 AWG.
- 2S (7,4–8,4 V) boleh langsung ke VM. 3S (11,1–12,6 V) wajib lewat buck ke ≤ 10 V.
- PWM motor berjalan di 1 kHz. lgpio hanya sanggup PWM software sampai sekitar 10 kHz, jadi jangan menaikkan frekuensi tanpa menguji ulang.
- Uji satu kanal dulu dengan roda terangkat: pastikan IN dari Pi 3,3 V benar-benar membuat motor berputar sebelum memasang keempatnya.

## Pengaman halangan (3 sensor ultrasonik)

Visi hanya mendeteksi kelas `person`. Kursi, tembok, kabel, atau hewan tidak
pernah muncul di daftar deteksi, jadi tanpa sensor tambahan robot akan menabrak
halangan yang tidak terlihat itu. `safety.py` membaca tiga HC-SR04 (kiri,
tengah, kanan) dan menerapkan penghindaran di jalur perintah motor:

```
halangan terdeteksi -> BERHENTI selama hold_s (0,4 s)
                     -> BELOK ke sisi yang lebih bebas, PWM naik bertahap
                        0 -> avoid_pwm selama AVOID_RAMP_S (0,8 s)
                     -> terus menghindar sampai jalur depan > ambang + margin
                     -> lanjut pengejaran target
kedua sisi tertutup  -> MUNDUR lurus menjauhi halangan (bila allow_reverse)
data sensor basi     -> BERHENTI (data basi tidak boleh memicu belok buta)
```

Perilaku ini diterapkan setelah `controller.command()` dan sebelum
`driver.apply()`, jadi berlaku walau target masih terkunci dan terlihat.

Dua setelan baru di blok `sensors:`:

- `avoid_pwm: 55` — PWM belok di tempat saat menghindar; dicapai bertahap
  selama `AVOID_RAMP_S` (0,8 s), bukan seketika. PWM penuh sejak langkah
  pertama membuat robot berputar lebih cepat daripada laju deteksi sehingga
  target keluar frame dan lock hilang. Lantai ramp = `control.turn_pwm`.
- `clear_margin_cm: 10.0` — jarak ekstra di atas ambang yang dianggap
  "jalur benar-benar bebas"; tanpa margin, robot berhenti-maju berulang
  di tepi ambang (histeresis).

### Penempatan

```
        kiri      tengah      kanan
          \          |          /
           \  ~30°   |   ~30°  /
            [HC]    [HC]    [HC]
         ┌──────────────────────┐
         │        robot         │
```

Tengah menghadap lurus, kiri/kanan dimiringkan ~30° keluar supaya sudut
bodi juga tertutup. Pasang 5–10 cm di atas lantai, sejajar lantai — kalau
menunduk, lantai sendiri terbaca sebagai halangan.

### Wiring (BCM)

| Sensor | TRIG | ECHO (lewat divider) | Pin fisik TRIG / ECHO |
|---|---|---|---|
| kiri | GPIO12 | GPIO16 | 32 / 36 |
| tengah | GPIO20 | GPIO21 | 38 / 40 |
| kanan | GPIO26 | GPIO25 | 37 / 22 |

Ketiganya: VCC → 5 V (pin 2/4), GND → GND bersama dengan MX1508 dan buck.
Pin ini tidak bentrok dengan motor (17/27/22/23/5/6/13/19); `load_config`
menolak start kalau ada pin sensor yang dobel atau dipakai motor.

**ECHO mengeluarkan 5 V — wajib divider di tiap sensor**, langsung ke Pi bisa
merusak GPIO:

```
ECHO ──[1 kΩ]──┬── GPIOxx (Pi)
               └──[2 kΩ]── GND        -> ~3,3 V
```

Tiga sensor menarik ~45 mA dari rel 5 V; aman untuk UBEC/buck 5 V.

### Konfigurasi

```yaml
sensors:
  enabled: true                   # false = tanpa sensor (default repo)
  labels: [kiri, tengah, kanan]
  trig_pins: [12, 20, 26]
  echo_pins: [16, 21, 25]
  stop_distance_cm: 25            # ambang umum
  stop_distances_cm: [18, 25, 18] # per sensor; samping lebih kecil
  hold_s: 0.4                     # tetap stop 0,4 s setelah halangan hilang
  inter_read_s: 0.01              # jeda antar sensor, cegah gema silang
  allow_reverse: true             # mundur lurus tetap boleh
```

Perilaku:

- Sensor dibaca **bergantian** dengan jeda `inter_read_s`, bukan serentak:
  gema satu sensor bisa tertangkap sensor lain dan terbaca sebagai halangan
  palsu.
- Pembacaan berjalan di **thread sendiri**. Satu putaran tiga sensor ~60 ms,
  jadi loop kontrol (`control_period_s: 0.08`) tidak pernah menunggu gema.
- Kalau thread sensor macet dan tidak ada data baru > 0,5 s, robot **berhenti**
  (status `sensor diam` di dashboard) — data basi tidak dianggap aman.
- Ambang samping lebih kecil (18 cm) supaya robot masih bisa lewat pintu atau
  lorong tanpa berhenti terus.
- `allow_reverse`: sensor menghadap depan, jadi mundur lurus menjauhi halangan
  tetap diizinkan; belok di tempat tetap diblok karena bodi bisa menyerempet.

### Menguji sensor sebelum mengaktifkan

```bash
cd ~/human-tracking-robot
sudo -E .venv/bin/python scripts/test_distance.py --seconds 15
sudo -E .venv/bin/python scripts/test_distance.py --only tengah   # satu sensor
```

Contoh keluaran:

```
kiri  80.3 | tengah  95.1 | kanan  77.8 cm
kiri  79.9 | tengah  12.4 | kanan  78.1 cm  <-- STOP (tengah)
```

Cek wiring: tutup **satu** sensor dengan telapak tangan (~10 cm); hanya kolom
sensor itu yang boleh turun. Kalau kolom lain yang berubah, kabel tertukar.
Sensor yang tidak pernah bergema dilaporkan di akhir (cek VCC, GND, divider,
TRIG/ECHO tertukar). lgpio butuh akses `/dev/gpiochip*`; kalau gagal,
jalankan dengan `sudo -E`.

### Batasan yang perlu diketahui

- Ultrasonik mengukur jarak, bukan jenis benda. Kain/gorden tebal, busa, dan
  permukaan miring menyerap/membelokkan gema sehingga bisa terbaca jauh atau
  `?` (tidak ada gema).
- `?` diperlakukan sebagai "tidak menghalangi". Sensor yang selalu `?` berarti
  wiring salah, bukan jalan kosong.
- Benda tipis (kaki kursi, kabel) dan benda lebih rendah dari sensor bisa
  lolos di antara kerucut sensor.
- Sensor ini pengaman tambahan, bukan pengganti bumper dan sakelar fisik.

Dashboard menampilkan baris **Halangan**: status `aman` / `STOP` /
`sensor diam`, lalu jarak tiap sensor kiri · tengah · kanan; sensor yang memicu
stop ditandai merah. Datanya dari field `safety` di `/state`.

## Target platform: Raspberry Pi 3 Model B+

Diuji secara desain pada Pi 3B+ (4x Cortex-A53 1.4 GHz, 1 GB RAM):

- Pinout 40-pin sama, jadi mapping di `config.yaml` berlaku tanpa perubahan.
- YOLOv8n (ONNX) lebih akurat daripada HOG tetapi lebih berat di CPU. Inferensi tidak memblokir stream MJPEG; ukur FPS deteksi aktual pada Pi 3B+.
- Pi 3B+ membutuhkan 5 V / 2.5 A; beri buck converter berkapasitas >= 3 A.
- Jangan memberi daya Pi dari pin 5V GPIO; buck yang drop saat motor start
  bisa menyebabkan Pi reboot.

## Instalasi

### Raspberry Pi (32-bit, armv7l)

```bash
sudo apt update
sudo apt install -y python3-venv python3-opencv libopenblas0 libgomp1
cd human-tracking-robot
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install --index-url https://www.piwheels.org/simple \
    --extra-index-url https://pypi.org/simple \
    "opencv-python-headless>=5.0"
pip install -r requirements.txt
python3 -c "import cv2; print(cv2.__version__, cv2.__file__)"
```

Wajib berakhir dengan versi **5.x** dan path di dalam `.venv`. Kalau masih 4.x,
deteksi akan selalu kosong — lihat catatan di bawah. `python3-opencv` dari apt
tetap dipasang sebagai cadangan, tetapi paket di dalam venv yang dipakai.

### Tes motor MX1508 lewat GPIO

Program tes terpisah dari layanan tracking; tidak berjalan otomatis, tidak
menyalakan systemd, dan hanya menggerakkan motor. PWM dan arah dikirim ke pin
IN driver lewat `lgpio` sesuai `config.yaml`, jadi program
ini harus dijalankan di Raspberry Pi dengan driver MX1508 tersambung — tidak
ada mode simulasi. Jalankan dari folder repo:

```bash
# Tes GPIO sungguhan, semua pola; perlu konfirmasi MULAI
sudo PYTHONPATH=src .venv/bin/python -m src.human_tracking_robot.motor_test \
  --motor all --duty 50 --seconds 0.5 --pause 1

# Keempat roda maju/mundur bergantian terus-menerus untuk cek konfigurasi
sudo PYTHONPATH=src .venv/bin/python -m src.human_tracking_robot.motor_test \
  --motor maju-mundur --duty 60 --seconds 1 --pause 0.2 --loop

# Satu arah saja
sudo PYTHONPATH=src .venv/bin/python -m src.human_tracking_robot.motor_test \
  --motor forward --duty 40 --seconds 1
```

`--loop` mengulang pola sampai `Ctrl+C` (motor langsung dihentikan), sedangkan
`--repeat N` mengulang sejumlah siklus lalu berhenti sendiri. Pola
`maju-mundur` menggerakkan keempat roda bersamaan: maju, jeda, mundur, jeda.

Pada pin bawaan: PWM kiri-depan 17, kiri-belakang 22, kanan-depan 5,
kanan-belakang 13; pin arah 27/23/6/19; PWM motor 1 kHz.

Pilihan `--motor`: `forward`, `backward`, `maju-mundur`, `left`, `right`, `spin-left`,
`spin-right`, atau `all`. Mulai duty rendah. Tiap gerak dibatasi durasinya, ada
jeda stop, dan `Ctrl+C` mematikan motor. Angkat roda dari lantai, pastikan robot
tidak dapat meluncur, serta siapkan cara memutus baterai motor. Jika motor
berputar arah sebaliknya, ubah `left_invert`/`right_invert` di config, bukan
kodenya.

## Mengirim pembaruan ke Pi (`scripts/deploy_pi.sh`)

Pi tidak perlu akses GitHub. Tarik commit di laptop, lalu salin isi repo.
Default target **`pi@raspberrypi.local:~/human-tracking-robot`** — nama mDNS,
dipilih karena IP DHCP Pi berubah setelah reboot dan membuat deploy gagal
`status 255`.

```bash
# di laptop, dari folder repo
scripts/deploy_pi.sh
# jaringan tanpa mDNS/avahi, atau hostname lain
PI=pi@10.40.47.20 scripts/deploy_pi.sh
PI=pi@pi.local DEST=/home/pi/human-tracking-robot scripts/deploy_pi.sh
# hanya mengirim, tanpa git pull (dipakai hook)
scripts/deploy_pi.sh --no-pull
```

Sebelum rsync, skrip mengetes `ssh $PI true`. Kalau tidak tersambung, keluar
dengan `status 3` dan pesan yang menyebut cara memakai IP langsung — bukan
kegagalan rsync yang membingungkan.

Pasang sekali agar setiap `git pull` di laptop langsung menyalin ke Pi:

```bash
scripts/install_deploy_hook.sh      # menulis .git/hooks/post-merge (target mDNS)
PI=pi@192.168.1.20 scripts/install_deploy_hook.sh   # target IP tetap
rm .git/hooks/post-merge            # untuk mematikan lagi
```

Hook berjalan setelah pull sukses, menulis log ke `/tmp/deploy_pi_hook.log`,
memakai `BatchMode=yes` (tidak menunggu password), dan tidak pernah
menggagalkan pull. Raspberry Pi memakai autentikasi kunci, jadi sekali saja:

```bash
# kalau ssh-copy-id menjawab "No identities found", laptop belum punya kunci:
ssh-keygen -t ed25519 -C "laptop" -N ""
ssh-copy-id pi@raspberrypi.local
ssh pi@raspberrypi.local true && echo "kunci OK"
```

Tanpa kunci, hook hanya mencatat kegagalan autentikasi (status 255) di log dan
pull tetap jalan.

Skrip menjalankan `git pull --ff-only` di laptop, `rsync` ke Pi, lalu mencetak
setelan efektif dari Pi sebagai bukti file sudah sampai:

```
model=/home/pi/human-tracking-robot/models/yolov8n-320.onnx input=320 timeout=2.5
```

## Mengambil hasil pengujian dari Pi (`scripts/ambil_hasil_pi.sh`)

Arah sebaliknya, khusus data. `deploy_pi.sh` sengaja tidak menyentuh `data/`
supaya rekaman di Pi tidak tertimpa; skrip ini yang menariknya ke laptop.

```bash
# di laptop, dari folder repo -> ./hasil-pi
scripts/ambil_hasil_pi.sh
PI=pi@10.40.47.20 scripts/ambil_hasil_pi.sh
scripts/ambil_hasil_pi.sh --semua     # ikut data/frame dan data/video (bisa besar)
```

Yang diambil: `data/eval`, `data/respons`, `data/trial`, `data/label`. Tidak
memakai `--delete`, jadi berkas di laptop hanya ditambah atau ditimpa dan
tidak ada yang berubah di Pi. Ini yang memasok Tabel 4.2 sampai 4.6 dan
Gambar 4.2 di laporan.

Yang **tidak** dikirim maupun dihapus: `.git`, `.venv`, `config.local.yaml`,
`*.csv`, `*.log`. Model ONNX di `models/` **ikut** tersalin (sekali ~13 MB,
sesudahnya hanya bila file berubah) karena model tidak ada di git. Kalibrasi
lokal di `config.local.yaml` tetap aman karena dikecualikan.

### Menyalakan otomatis saat boot (systemd)

Kalau `sudo systemctl status human-tracking-robot` menjawab *Unit ... could not
be found*, layanannya belum dipasang. Pasang sekali dari folder repo di Pi:

```bash
cd ~/human-tracking-robot
scripts/install_service.sh                 # driver GPIO asli
scripts/install_service.sh --mock-motors   # uji web+kamera tanpa GPIO
scripts/install_service.sh --dry-run       # lihat unit-nya dulu, tidak dipasang
```

Skrip membuat `/etc/systemd/system/human-tracking-robot.service` dengan
`User=root` (akses `/dev/gpiochip*` dan kamera), `PYTHONPATH=src`,
`Restart=on-failure`, lalu `enable --now`. Setelah itu:

```bash
sudo systemctl restart human-tracking-robot   # terapkan config/kode baru
sudo systemctl status  human-tracking-robot
journalctl -u human-tracking-robot -f         # log langsung
```

Selama layanan belum dipasang dan program dijalankan manual
(`python3 -m human_tracking_robot`), cukup `Ctrl+C` lalu jalankan lagi untuk
menerapkan perubahan — Pi tidak perlu di-reboot.

### Laptop / PC (x86_64)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install "opencv-python-headless>=5.0"
```

### Kenapa OpenCV harus 5.x

`models/yolov8n.onnx` dari rilis assets Ultralytics memakai **opset 20**.
OpenCV 4.5 (apt Bookworm) maupun 4.10 (piwheels) memuat model itu **tanpa
error**, tetapi hasil `forward()`-nya salah: skor orang hanya ~0,01 dan kelas
acak seperti *tennis racket* muncul ~0,24. Gejalanya menyesatkan karena kamera,
model, dan konfigurasi semuanya tampak normal — yang terlihat hanya "kamera
jalan tapi tidak ada kotak deteksi".

Dengan OpenCV 5.x hasil pada foto uji `bus.jpg` adalah 4 orang dengan skor
0,84–0,89. Piwheels menyediakan wheel `opencv-python-headless` untuk armv7l,
jadi tidak perlu build dari source; PyPI biasa tidak punya wheel armv7l dan
akan gagal di tahap `patchOpenEXR`.

## Menjalankan

Tanpa hardware:

```bash
.venv/bin/python -m src.human_tracking_robot --mock
```

Frame mock berisi satu orang sintetis, jadi seluruh alur klik → lock → perintah
motor bisa dicoba di laptop tanpa GPIO dan tanpa model ONNX. Setelah di-lock,
kotak orang itu berubah oranye dan berlabel `TARGET 0.99`.

Dengan kamera laptop/webcam tetapi tanpa motor dan GPIO:

```bash
.venv/bin/python -m src.human_tracking_robot --mock-motors
```

Jika kamera laptop bukan indeks `0`:

```bash
.venv/bin/python -m src.human_tracking_robot --mock-motors --camera 1
```

Dengan Raspberry Pi dan webcam USB:

```bash
.venv/bin/python -m src.human_tracking_robot --config config.yaml
```

Buka `http://IP_RASPBERRY_PI:8000`, lalu klik kotak manusia untuk lock target. Tombol **Unlock** menghentikan motor dan melepas target.

Di stream video setiap deteksi hanya diberi label **confidence score** YOLO,
mis. `orang 0.62`: seberapa yakin isi kotak itu orang, skala 0–1 apa adanya
seperti keluaran YOLO (bukan persen) supaya bisa dibanding langsung dengan
ambang `detection.confidence: 0.35`. Angka ini bukan jarak; hanya dipakai
menyaring kotak. Nilai rendah saat orang terpotong di tepi frame itu wajar.
Target yang sedang dikunci digambar dengan kotak oranye lebih tebal, sudut
tebal, dan label `TARGET 0.91`.
Penanda hilang otomatis saat target tidak terlihat lebih dari
`target_timeout_s`. Setelah itu robot **berputar di tempat mencari**
(`search_pwm`, ke sisi terakhir target terlihat). Selama mencari, kandidat
person hanya diterima bila penampilannya (warna torso) mirip target lama, jadi
orang lain yang lewat tidak akan diclock. Lewat `search_timeout_s` (8 s) robot
menyerah: lock dilepas, motor berhenti, dan lock harus dipasang ulang dari
dashboard.

Ukuran bounding box **hanya untuk target** dan ditampilkan di dashboard, bukan
di kotak — baris **Kotak target**, mis.
`300 px (berhenti 275–325 px) → BERHENTI`:

- tinggi kotak target sekarang (dasar penilaian jarak: makin tinggi = makin dekat);
- rentang berhenti = `distance_target_height_px` ± `distance_tolerance_px`;
- aksi robot: `MAJU` (< rentang) / `BERHENTI` / `MUNDUR` (> rentang) / `BELOK`
  (target belum di tengah). Dihitung dengan `control.box_action`, fungsi yang
  sama dengan perintah motor, jadi dashboard selalu sama dengan yang dikirim
  ke driver.

Untuk menyetel jarak berhenti: berdiri di jarak yang diinginkan, baca angka px
di baris ini, lalu isi `distance_target_height_px` dengan angka itu.

Kamera dapat dipilih:

```bash
.venv/bin/python -m src.human_tracking_robot --camera 0 --config config.yaml
```

## Pelacakan target

Detektor hanya memberi kotak baru sekitar sekali per detik, jadi ada dua lapis
pelacakan murah yang berjalan di setiap frame kamera:

1. **Optical flow antar-deteksi** (`tracking.py`) — titik sudut di dalam kotak
   dilacak dengan Lucas-Kanade pada frame skala 1/2, lalu kotak digeser sesuai
   median pergeseran titik. Biaya ±6 ms/frame untuk 4 kotak. Hasilnya overlay
   dan kontrol tetap mengikuti orang yang berjalan, bukan kotak basi. Matikan
   dengan `camera.flow_enabled: false`.
2. **Tanda tangan warna torso** (`appearance.py`) — histogram HSV bagian badan
   (15%–65% tinggi kotak, 20%–80% lebar) dibandingkan dengan histogram saat
   target dikunci. Kotak yang miripnya di bawah `control.appearance_threshold`
   tidak dipakai untuk mengunci ulang, sehingga orang lain yang menutupi pusat
   kotak lama tidak otomatis dianggap target.

Keduanya bukan pengenal orang (re-ID). Dua orang dengan pakaian sangat mirip
masih bisa tertukar; kalau itu masalah, naikkan ambang atau tambahkan model
re-ID seperti OSNet.

### Kenapa gerakan terasa patah-patah / delay

Penyebab utamanya **waktu inferensi**, bukan resolusi layar atau FPS kamera.
YOLOv8n di Pi 3B+ butuh ~1,03 s per frame pada input 320 bila OpenCV memakai
4 thread (640 = 4,1 s; dengan 3 thread 320 melambat ke
1,30 s). Artinya kotak baru terbit ~1 kali per detik, dan sebelum ada catch-up
kotak itu juga menggambarkan orang **1,03 s yang lalu** — orang sudah berjalan
sekitar 1 meter saat kotaknya muncul.

Yang sekarang dikerjakan kode untuk menutupinya:

1. **Optical flow antar-frame** (`camera.flow_enabled`) menggeser kotak pada
   tiap frame kamera 15 FPS, jadi kotak tidak diam menunggu inferensi.
2. **Catch-up** (`camera.catch_up`) merambatkan kotak hasil inferensi melewati
   frame-frame yang terekam selama inferensi berjalan, jadi saat terbit kotak
   sudah di posisi sekarang. Diuji dengan detektor 0,5 s dan orang bergerak
   90 px/s: jarak kotak ke orang turun dari **78 px → 12 px**, dengan biaya
   tambahan 12–20 ms sekali per deteksi (bukan per frame).
3. **Batas thread OpenCV** (`detection.threads: 3`) menyisakan satu core untuk
   capture + encode JPEG, supaya video tidak tersendat saat inferensi jalan.

Angka sebenarnya bisa dibaca di dashboard (baris `Stream` dan `Deteksi`) atau
`GET /state` → `metrics`: `stream_fps`, `detect_fps`, `infer_ms`,
`catch_up_ms`, `frame_age_ms`. Untuk mengukur langsung di Pi tanpa menjalankan
robot:

    cd /human-tracking-robot && export PYTHONPATH=src
    .venv/bin/python scripts/bench_detect.py

Skrip itu mencetak waktu inferensi per panggilan dan saran
`target_timeout_s`. Cara membaca metrik dashboard:

- `stream_fps` jauh di bawah `camera.fps` (15) → CPU penuh: turunkan
  `camera.process_width/height` (480×360 → 320×240) atau `camera.fps` ke 10.
  Jangan turunkan `detection.threads` di bawah 4: diukur di Pi 3B+ (320),
  threads 4 = 1,78 s, 3 = 2,31 s, 2 = 3,22 s, 1 = 6,32 s.
- `infer_ms` masih ~1700 dan gerakan masih terlalu tertinggal → pakai model
  320: `python3 scripts/download_model.py --imgsz 320`, ubah `model_path`
  serta `input_*` ke 320, dan `target_timeout_s` ke 1.5. Deteksi jadi ~1 FPS,
  lebih responsif, tapi orang kecil di kejauhan lebih sering terlewat.
- `catch_up_ms` besar (ratusan ms) → frame rate kamera terlalu tinggi untuk
  CPU; turunkan `camera.fps` ke 10.

Resolusi input model (320) memang berpengaruh linear terhadap delay, tetapi
menaikkan/menurunkan resolusi stream (480×360) tidak memperbaiki delay kotak —
itu hanya memengaruhi beban encode dan tampilan.

Karena kotak hasil flow diterbitkan pada setiap frame kamera, kontroler terus
memperbarui `last_seen_at` selama target terlihat — `target_timeout_s` baru
berfungsi sebagai pengaman ketika frame berhenti datang. Kalau
`camera.flow_enabled: false`, kotak hanya diperbarui sekali per inferensi,
sehingga `target_timeout_s` harus lebih besar dari waktu inferensi (lihat
komentar di `config.yaml`).

## Perilaku kontrol

- `target_x` di kiri frame: robot berbelok kiri.
- `target_x` di kanan frame: robot berbelok kanan.
- Target terlalu kecil: robot maju dengan PWM minimal `forward_pwm`.
- Target terlalu besar: robot mundur dengan PWM minimal `reverse_pwm`.
- Target berada dalam toleransi tengah: motor berhenti (0 PWM).
- Gerak maju/mundur proporsional terhadap galat jarak, tetapi tidak pernah di
  bawah lantai `forward_pwm`/`reverse_pwm` — di bawah itu motor tidak bergerak
  sama sekali, sehingga galat kecil akan membuat robot diam di tempat.
- PWM belok = `|dx| * proportional_turn` (110), dibatasi `turn_max_pwm` (80)
  — batas belok dipisah dari `max_pwm` (180) yang berlaku untuk maju/mundur.
  Dengan satu batas bersama, target di tepi frame memerintah 126-180 PWM dan
  robot berputar lebih cepat daripada laju deteksi.
- **Burst + jeda + gain belajar.** Belok dijalankan dalam burst 0,20 s, lalu
  robot diam 0,30 s (`turn_settle_s`) supaya kamera sempat memperbarui posisi
  target. Tanpa jeda itu, sudut yang benar-benar ditempuh tidak pernah
  terukur dan koreksi berikutnya menumpuk di atas yang belum selesai. Setiap
  burst yang selesai membandingkan sudut perkiraan dengan pergeseran target
  nyata, lalu gain belajar (`turn_gain_min` 0,25 sampai `turn_gain_max` 3,0)
  menyesuaikan diri. Artinya `deg_per_pwm` tidak perlu tepat - cukup mendekati.
- **Butir pulsa terhalus.** Satu pulsa lantai 40 selama 0,08 s menempuh ~8
  derajat pada laju putar nyata 2,5x. Kalau sisa anggaran lebih kecil dari
  itu, pulsa tidak diberikan dan sisanya ditabung ke deteksi berikutnya.
  Tanpa tabungan, robot berhenti permanen beberapa derajat di luar tengah.
- **Anggaran sudut putar.** Perintah belok dihitung dari satu deteksi, lalu
  dulu diulang tiap periode kendali (0,08 s) sampai deteksi berikutnya tiba
  (~1 s) — 12 kali perintah yang sama, menyapu 25-30 derajat, padahal target
  di pinggir hanya butuh ~5. Sekarang kebutuhan sudut dihitung sekali per
  deteksi (`|dx| * fov_deg`) sebagai anggaran, lalu menyusut sebesar sudut
  yang benar-benar ditempuh (`PWM * deg_per_pwm * dt`). Begitu habis, belok
  nol dan robot menunggu deteksi berikutnya. Hasil ukur: sudut yang ditempuh
  sama dengan sudut yang dibutuhkan di semua galat (0% lebih).
  Anggaran hanya diisi ulang bila `dx` berubah lebih dari
  `center_tolerance / 2` — optical flow menggeser kotak tiap frame kamera,
  dan itu bukan koreksi baru.
- `select()` menerima kandidat di luar kotak lama bila jaraknya di bawah dua
  lebar target dan penampilannya cocok. Tanpa ini, satu kali target melesat
  keluar kotak lama sudah cukup melepaskan lock.
- Di bawah `turn_pwm` (40) motor diam (gesekan gearbox), jadi kecepatan lebih
  rendah dicapai dengan **memulsa** PWM 40, bukan menurunkan PWM ke nilai
  sub-stall yang tidak menggerakkan apa pun. Rerata PWM mengikuti galat arah:

  | dx | rerata | puncak |
  |----|--------|--------|
  | 0,11 | 9 | 40 |
  | 0,20 | 22 | 40 |
  | 0,30 | 31 | 40 |
  | 0,50 | 55 | 55 |
  | 0,70 | 77 | 77 |
  | 1,00 | 80 | 80 |
- Perintah belok diredam bertahap setelah data deteksi lebih tua dari
  `stale_turn_s` (0,25 s) dan habis tepat di `target_timeout_s`. Tanpa redaman,
  satu perintah belok diulang ~13 kali selama satu selang inferensi dan robot
  menyeberang melewati target.
- Tidak ada target yang cocok selama `target_timeout_s`: motor berputar mencari
  (`search_pwm`), lalu berhenti total setelah `search_timeout_s`.
- Kamera berhenti mengirim frame lebih lama dari `target_timeout_s`: deteksi
  dianggap kosong dan motor berhenti (watchdog frame, bukan watchdog perintah).

Kontrol motor bersifat konservatif dan bukan pengganti emergency stop fisik. Letakkan sakelar utama baterai motor yang mudah dijangkau.

## Konfigurasi utama

`config.yaml` berisi pin motor, batas PWM, parameter deteksi, dan kontrol.
Tidak ada bagian `servo`: kamera dipasang tetap, jadi tidak ada pin, sudut,
atau kalibrasi pan yang perlu diatur.

PWM yang diperintahkan oleh kontroler dipakai apa adanya oleh driver; deadband
motor ditentukan oleh hardware motor/driver, bukan dipaksakan oleh software.
Jangan langsung menjalankan robot sebelum mengukur arus stall dan memantau suhu
driver.

### Setelan mencari target yang hilang

```yaml
search_pwm: 55         # PWM putar saat menyapu
search_burst_s: 0.20   # lama satu sapuan
search_settle_s: 1.00  # jeda diam sesudahnya
search_timeout_s: 20.0 # menyerah & lepas lock
```

Berputar terus-menerus saat mencari adalah kesalahan: kamera ikut bergerak,
gambar blur, model tidak menemukan apa pun, robot berputar makin cepat dan
makin buta. Sekarang putar 0,20 s lalu **wajib diam 1,0 s** (duty ~24%,
rerata putar ~13 PWM), supaya setiap jeda menghasilkan setidaknya satu frame
tajam untuk inferensi ~1 s.

Kalau masih blur, TURUNKAN `search_burst_s` atau naikkan `search_settle_s`
satu detik penuh per langkah. JANGAN sentuh `search_pwm` - itulah yang
menggerakkan kamera.

### Kecepatan maju

```yaml
proportional_distance: 1.10  # dulu 0,55: galat 100 px hanya 55 PWM
move_burst_s: 0.30
move_settle_s: 0.20          # duty maju 60%
```

Maju lama karena dua hal: galat 100 px hanya memerintah 55 PWM
(`proportional_distance` 0,55), dan duty burst hanya 40%. Sekarang galat
100 px memerintah 110 PWM dan duty 60%. Robot tetap tidak menembus pita
berhenti karena itu tugas histeresis 20 px, bukan tugas PWM yang kecil.

### Setelan maju/mundur

```yaml
distance_hysteresis_px: 20.0  # target harus keluar pita sejauh ini sebelum robot gerak lagi
move_burst_s: 0.20            # satu burst maju/mundur
move_settle_s: 0.30           # jeda wajib sesudahnya
move_min_pwm: 45              # PWM minimum yang menggerakkan motor
```

Dulu `forward_pwm` dipakai sebagai lantai, jadi galat 5 px memerintah PWM
105 dan robot menembus pita berhenti lalu mundur menembusnya lagi
(maju-mundur tanpa henti). Sekarang PWM mengikuti galat
(`galat x proportional_distance`), dan berhenti diputuskan oleh pita
275-325 px plus histeresis 20 px. Kalau robot berhenti sebelum cukup dekat,
turunkan `move_min_pwm` sampai motor benar-benar bergeming.

### Setelan burst belok

```yaml
turn_burst_s: 0.20    # lama satu burst belok
turn_settle_s: 0.30   # jeda wajib sesudahnya, kamera memperbarui posisi
turn_gain_min: 0.25   # batas bawah gain belajar
turn_gain_max: 3.0    # batas atas
```

Kalau robot terlihat ragu (belok-diam-belok-diam) terlalu sering, naikkan
`turn_burst_s` sedikit. Kalau masih menyapu lewat, turunkan `turn_burst_s` -
bukan `turn_pwm`. Jangan turunkan `turn_settle_s` di bawah 0,25 s: kamera dan
pelacakan optik butuh waktu itu untuk memberi posisi target yang sudah benar.

### Kalibrasi dua parameter putar

`fov_deg` dan `deg_per_pwm` menentukan berapa jauh robot berputar. Salah
kalibrasi tidak membuat robot gagal bergerak, tapi koreksinya meleset:

```bash
# fov_deg: taruh orang di tepi kiri frame, ukur sudut dari sumbu robot ke orang.
#          Ulangi di tepi kanan. fov_deg = sudut kiri + sudut kanan.
#          Bawaan 53 derajat = sudut pandang horizontal kamera Pi.

# deg_per_pwm: perintah PWM 100 selama 2 detik, ukur sudut yang ditempuh.
#              deg_per_pwm = sudut / (100 * 2)
#              Bawaan 1.0 = 100 PWM menempuh 100 derajat per detik.
```

Kalau robot masih menyapu terlalu jauh saat memusatkan target, `deg_per_pwm`
yang sebenarnya lebih besar dari nilai tertulis — naikkan. Kalau berhenti
sebelum target sampai tengah, turunkan.

### Setelan khusus mesin (`config.local.yaml`)

`config.yaml` yang di-track sekarang sudah berisi setelan Pi 3B+ (model 320,
`target_timeout_s` 1,5 s), jadi board itu tidak perlu overlay lagi. Pakai
`config.local.yaml` hanya untuk nilai yang khusus satu unit dan tidak boleh ikut
ter-commit atau tertimpa, misalnya hasil kalibrasi PWM:

```yaml
control:
  turn_pwm: 95
  proportional_distance: 0.6
  turn_max_pwm: 95
```

`load_config()` membaca `config.yaml` lalu menimpanya dengan `config.local.yaml` bila ada. Hanya kunci yang ditulis di overlay yang berubah; sisanya tetap mengikuti versi yang di-track, sehingga opsi baru dari repo otomatis ikut terpakai. File ini masuk `.gitignore`, jadi tidak pernah ikut ter-commit atau tertimpa sinkronisasi, dan perintah jalan tetap sama:

```bash
.venv/bin/python -m src.human_tracking_robot --config config.yaml
```

Untuk melihat nilai efektif setelah overlay:

```bash
PYTHONPATH=src python3 -c "from human_tracking_robot.config import load_config; c=load_config('config.yaml'); print(c.detection.model_path, c.detection.input_width, c.control.target_timeout_s)"
```

## Pengambilan data evaluasi (Tabel 3.2)

Tiga skrip untuk mengisi durasi, jumlah frame, dan jumlah anotasi per sesi.

Perekaman dijalankan dengan **program robot dihentikan** (`systemctl stop`).
Kamera harus diam: frame yang akan dianotasi manual tidak boleh bergerak, dan
latensi deteksi tidak boleh tercampur beban kendali motor. Kondisi tiap sesi
karena itu menjelaskan variasi yang dihadapkan ke detektor, bukan perilaku
robot:

- S1 pencahayaan terang, target berjalan lambat
- S2 pencahayaan redup, target berjalan lambat
- S3 jarak awal target 1-3 m
- S4 kecepatan target lambat lalu sedang
- S5 dua orang dalam bidang pandang

Pengujian perilaku robot (Tabel 4.4-4.6) memakai kode skenario yang sama tapi
dijalankan terpisah dengan robot bergerak dan target dikunci dari dasbor.

```bash
# 1. rekam satu sesi (hentikan layanan dulu agar kamera tidak dipakai ganda)
sudo systemctl stop human-tracking-robot
.venv/bin/python scripts/rekam_sesi.py --kode S1 --detik 180
#    -> data/video/S1.mp4

# 2. ambil frame berinterval untuk dianotasi (1 frame tiap 15 frame = 1 detik)
.venv/bin/python scripts/ambil_frame_anotasi.py --kode S1 --interval 15
#    -> data/frame/S1/000015.png, 000030.png, ...

# 3. setelah anotasi selesai, hitung ringkasannya
.venv/bin/python scripts/hitung_dataset.py
```

`data/label/S1/000015.txt` berisi anotasi YOLO untuk frame `000015.png`
(`kelas x_tengah y_tengah lebar tinggi`, nilai 0..1). Satu baris = satu kotak,
jadi "jumlah anotasi" pada laporan = total baris seluruh berkas txt sesi itu.

Pra-anotasi untuk mempercepat (opsional, tetap wajib diperiksa manual):

```bash
.venv/bin/python scripts/pra_anotasi.py --kode S1 S2 S3 S4 S5
#    -> data/label/<sesi>/*.txt berisi kotak awal dari detektor AI
#    Tanpa --timpa, .txt yang sudah dikoreksi tidak ditimpa saat dijalankan ulang.
#    Hasil model BUKAN ground truth: periksa tiap kotak, tambahkan orang yang
#    terlewat (khas S5), hapus kotak ganda, sebelum eval_deteksi.py dipakai.
```

Untuk memeriksa cepat tanpa membuka frame satu per satu, buat lembar kontak
(20 frame berlabel per gambar, kotak digambar dari .txt yang ada):

```bash
.venv/bin/python scripts/kontak_anotasi.py --kode S5 --daftar s5_satu_kotak.txt
#    -> data/kontak/S5_01.png ... (nama frame + jumlah kotak di tiap sel)
```

### Anotasi frame di Roboflow

Anotasi adalah ground truth, jadi tetap diputuskan manusia. Roboflow hanya
mempercepat menggambar dan mengekspor ke format YOLO. Kerjakan di laptop;
Pi tidak perlu internet untuk langkah ini.

**1. Tarik frame dari Pi**

```bash
rsync -avh --progress pi@raspberrypi.local:~/human-tracking-robot/data/frame/ \
    ~/data-pi/frame/
```

Kalau mDNS gagal, ganti `raspberrypi.local` dengan IP Pi (`hostname -I` di Pi).

**2. Buat proyek di roboflow.com**

- Daftar/masuk, lalu **Create New Project**
- Project type: **Object Detection**
- Nama proyek: mis. `human-tracking-robot`
- Annotation group: biarkan kosong

**3. Unggah frame satu sesi per batch**

- **Upload** → pilih semua `.png` dari `~/data-pi/frame/S1`
- Tunggu sampai selesai; Roboflow menyimpan nama berkas, jadi `000015.png`
  tetap `000015.png` dan nanti bisa dipasangkan kembali dengan anotasi

**4. Anotasi**

- Buka tiap gambar, tekan `B`, tarik kotak mengelilingi **seluruh tubuh orang
  yang terlihat**, termasuk bagian yang terpotong tepi frame
- Kelas: `person` (satu kelas saja; kelas lain diabaikan saat evaluasi)
- Anotasi **semua** orang di frame, bukan hanya target — kalau ada orang lain
  melintas (S5), dia juga dapat kotak
- Frame tanpa orang: biarkan kosong tanpa kotak (tetap diekspor, jadi tidak
  dihitung sebagai FN)

**5. Ekspor format YOLO**

- **Generate** → pilih **Train/Test/Valid split: None** (jangan dibagi; semua
  frame harus masuk satu set)
- **Preprocessing**: None. **Augmentation**: None. Augmentasi akan mengubah
  koordinat kotak dan merusak evaluasi
- **Generate**, lalu unduh format **YOLOv8** (zip)

**6. Pasang hasilnya ke repo**

Isi zip: `data.yaml`, `images/`, `labels/*.txt`. Yang dipakai hanya `labels/`.

```bash
# sesuaikan nama folder hasil ekstrak
unzip ~/Downloads/human-tracking-robot.yolov8.zip -d ~/data-pi/roboflow

# Roboflow menamai label sama dengan gambar (000015.txt), jadi bisa langsung
# disalin ke folder sesi yang sesuai
mkdir -p ~/data-pi/label/S1
cp ~/data-pi/roboflow/train/labels/*.txt ~/data-pi/label/S1/     # cek nama folder

# periksa pasangan gambar-label sebelum dikirim
python3 - <<'EOF'
from pathlib import Path
img = {p.stem for p in Path.home().joinpath("data-pi/frame/S1").glob("*.png")}
lbl = {p.stem for p in Path.home().joinpath("data-pi/label/S1").glob("*.txt")}
print("frame:", len(img), "label:", len(lbl), "cocok:", len(img & lbl))
print("label tanpa frame:", sorted(lbl - img)[:5])
EOF
```

Angka `cocok` harus sama dengan jumlah frame. Kalau tidak, ada berkas yang
hilang atau salah nama.

**7. Kirim balik ke Pi**

```bash
rsync -avh ~/data-pi/label/ \
    pi@raspberrypi.local:~/human-tracking-robot/data/label/
```

**8. Hitung ringkasan**

```bash
ssh pi@raspberrypi.local
cd ~/human-tracking-robot
.venv/bin/python scripts/hitung_dataset.py --durasi-nyata 180
```

Kolom Anotasi dan Frame teranotasi kini terisi. Ulangi langkah 3–7 untuk S2
sampai S5; jangan campur sesi dalam satu unggahan agar folder label tetap
terpisah.

**Catatan penting soal evaluasi.** Ground truth tidak boleh berasal dari
prediksi model yang sedang diuji, karena precision dan recall akan mendekati
1,0 secara definisi. Kalau memakai bantuan pra-anotasi, setiap kotak tetap
harus diperiksa dan dikoreksi manusia. Roboflow punya fitur *Smart Polygon* /
*Auto-label*; jangan aktifkan untuk frame yang akan dipakai mengevaluasi model
itu sendiri.

**Kalau malas manual.** labelImg (`pip install labelImg`) melakukan hal sama
secara offline: `Open Dir` ke folder frame, `Change Save Dir` ke folder label,
pilih format YOLO, tekan `W` untuk menggambar, `Ctrl+S` menyimpan,
`D` frame berikutnya. Roboflow dipilih karena bisa diakses dari browser mana
saja dan ekspornya sudah berupa `.txt`.

## Pengambilan data evaluasi (Tabel 4.2 sampai 4.6)

Lima skrip, satu urutan. Semua menulis ke `data/eval/`, `data/respons/`, atau
`data/trial/` dalam bentuk JSON/CSV yang tinggal dipasang ke laporan.

Kamera dan GPIO dipakai eksklusif, jadi layanan dimatikan dulu dan dinyalakan
lagi di akhir:

```bash
cd ~/human-tracking-robot
sudo systemctl stop human-tracking-robot

# --- Tabel 4.2: lima aspek fungsional -------------------------------------
PYTHONPATH=src .venv/bin/python scripts/verifikasi_fungsional.py
#    A1 pemilihan/kunci target, A2 terjemahan perintah ke GPIO (pin dibaca
#    balik lewat gpio_read), A3 pembacaan tiga sensor ULTRASONIK SUNGGUHAN,
#    A4 dasbor, A5 penghentian saat halangan.
#    A5 meminta Anda meletakkan halangan di depan sensor tengah selama 3 detik;
#    tanpa halangan hasilnya GAGAL.
#    --mock: sensor tiruan, hanya untuk memeriksa bentuk keluaran - ditandai
#    "(sensor tiruan)" dan bukan data laporan.
#    -> data/eval/tabel_4_2.json

# --- Tabel 4.3: precision, recall, F1, latensi per sesi (IoU 0,5) ---------
.venv/bin/python scripts/eval_deteksi.py --sesi S1 S2 S3 S4 S5
#    Butuh data/frame/<sesi>/ dan data/label/<sesi>/ dari
#    scripts/ambil_frame_anotasi.py + anotasi YOLO (lihat bagian Tabel 3.2).
#    Baseline HOG+SVM dilatih sekali dari anotasi yang sama:
.venv/bin/python scripts/eval_deteksi.py --sesi S1 --latih-baseline

# Memperlihatkan alurnya langkah demi langkah (tidak mengubah data)
.venv/bin/python scripts/demo_baseline.py
#    -> data/eval/tabel_4_3.csv (10 baris: 5 sesi x 2 metode)

# --- Tabel 4.5: latensi, FPS, CPU, RAM dua ukuran masukan ----------------
.venv/bin/python scripts/ukur_komputasi.py --frames 30 --imgsz 320
.venv/bin/python scripts/ukur_komputasi.py --frames 30 --imgsz 640
#    Ukuran 640 memerlukan models/yolov8n.onnx (scripts/download_model.py).
#    -> data/eval/tabel_4_5.json, dikunci per ukuran ({"320": ..., "640": ...})
#    Tanpa --imgsz: memakai model di config.yaml dan juga menulis
#    data/eval/tabel_4_6.json untuk setelan aktif.
#    Tiap entri menyimpan sampel mentah (latensi_semua, cpu_semua, ram_semua)
#    karena Tabel 4.6 menuntut SD, CI 95 %, dan uji Mann-Whitney.

# --- Tabel 4.4: 50 trial robot-level (5 skenario x 10) -------------------
for s in S1 S2 S3 S4 S5; do for i in $(seq -w 1 10); do
  PYTHONPATH=src .venv/bin/python scripts/rekam_respons.py --kode $s-$i --detik 20
done; done
#    Skrip ini menjalankan kontroler, pengaman, kamera, dan driver yang sama
#    seperti layanan, tanpa dasbor. Target dikunci otomatis ke kotak TERBESAR
#    saat trial mulai, jadi berdirilah sendiri di depan kamera pada saat itu;
#    baris "target dikunci: tinggi ... px" menandakan trial siap.
#    Pada S5 (dua orang) kotak terbesar belum tentu orang yang dituju, jadi
#    tentukan posisinya dengan --pilih 0..1 lebar frame, mis. target di kanan:
#      ... rekam_respons.py --kode S5-$i --detik 20 --pilih 0.75
#    -> data/respons/<kode>.csv (t, tinggi, galat, PWM) + .png per trial
#    Gambar 4.2 memakai salah satu CSV ini:
.venv/bin/python scripts/rekam_respons.py --plot data/respons/S1-01.csv

# --- Tabel 4.4 dan 4.6 dari CSV trial ------------------------------------
.venv/bin/python scripts/hitung_hasil_trial.py --s5-gagal S5-04,S5-09
#    Kriteria sukses Tabel 3.4: S1/S2 gagal bila ada celah waktu > 3 s,
#    S3/S4 gagal bila rerata tinggi 3 detik terakhir di luar 270-330 px,
#    S5 dinilai manual lewat --s5-gagal (trial yang targetnya tertukar).
#    -> data/trial/tabel_4_4.csv (satu baris per trial)
#    -> data/trial/tabel_4_6.json (rerata +- SD, CI 95 %, Mann-Whitney 320 vs 640)

sudo systemctl start human-tracking-robot
```

Jumlah baris per tabel:

- Tabel 4.2: 5 baris (A1-A5), satu baris per aspek.
- Tabel 4.3: 10 baris (5 sesi x 2 metode). Sumber: frame diam Tabel 3.2.
- Tabel 4.4: 50 baris (5 skenario x 10 ulangan). Sumber: trial robot bergerak.
- Tabel 4.5: 2 baris (320 dan 640 piksel).
- Tabel 4.6: ringkasan dari Tabel 4.4 (RMSE, success rate) ditambah Tabel 4.5
  (latensi, FPS, CPU, RAM), satu kolom untuk metode usulan.

`hitung_hasil_trial.py` dan `rekap_trial.py` sama-sama menulis
`data/trial/tabel_4_4.csv`. Pakai salah satu: yang pertama dari CSV
`rekam_respons.py`, yang kedua dari berkas JSON log trial. Jangan dijalankan
bergantian, isinya akan saling menimpa.

`eval_deteksi.py` mencocokkan kotak dengan IoU 0.5 secara greedy satu-ke-satu
(satu prediksi hanya boleh cocok ke satu ground truth). Detektor pembanding
HOG+SVM dihitung sendiri di `src/human_tracking_robot/hog.py`: sel 8x8, blok
2x2, 9 bin orientasi, normalisasi L2-Hys, 3.780 fitur per jendela 64x128, dan
SVM linear dilatih dengan Pegasos. Tidak perlu scikit-image atau scikit-learn,
karena OpenCV 5.x sudah menghapus `cv2.HOGDescriptor` maupun `cv2.ml`. Dengan
`--latih-baseline` bobotnya dilatih tanpa sesi yang sedang diuji
(leave-one-session-out), supaya baseline tidak menilai dirinya pada gambar yang
sudah dilihatnya saat latihan.

## Pengujian

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall src tests
```

Unit test hanya memverifikasi logika dan tidak membuktikan robot aman atau stabil pada hardware nyata. Uji awal dengan roda terangkat, PWM rendah, dan sakelar daya siap diputus.

## Struktur

```text
src/human_tracking_robot/
├── __main__.py       # entry point: parse argumen, rakit layanan, jalankan Flask
├── config.py         # dataclass konfigurasi + load_config (overlay config.local.yaml)
├── camera.py         # capture thread, deteksi async, frame JPEG
├── detector.py       # YOLOv8n ONNX lewat OpenCV DNN
├── control.py        # target lock, cari ulang, kontrol diferensial
├── appearance.py     # histogram HSV torso untuk gating target
├── tracking.py       # optical flow antar-deteksi (Lucas-Kanade)
├── safety.py         # tiga HC-SR04: berhenti, belok ke sisi bebas
├── hardware.py       # driver GPIO (8 pin MX1508) dan mock
├── motor_test.py     # tes motor manual (tanpa dashboard)
├── overlay.py        # kotak + label confidence + penanda TARGET
├── web.py            # Flask API dan dashboard
└── templates/index.html

scripts/                        # skrip pengumpul data laporan
├── install_service.sh          # daftarkan systemd unit
├── install_deploy_hook.sh      # hook post-merge -> deploy_pi.sh
├── deploy_pi.sh                # kirim ke Pi lewat rsync
├── download_model.py           # unduh/export model ONNX
├── use_imgsz.py                # tukar ukuran model (320/640)
├── bench_detect.py             # ukur waktu inferensi di mesin ini
├── test_distance.py            # uji HC-SR04 tanpa robot
├── rekam_sesi.py               # rekam video sesi (Tabel 3.2)
├── ambil_frame_anotasi.py      # ekstrak frame untuk anotasi
├── pra_anotasi.py              # kotak awal dari detektor, wajib dikoreksi
├── hitung_dataset.py           # rekap durasi/frame/anotasi
├── rekam_respons.py            # grafik respons kendali (Gambar 4.2) + CSV trial
├── verifikasi_fungsional.py    # 5 aspek fungsional (Tabel 4.2)
├── eval_deteksi.py             # precision/recall/F1 (Tabel 4.3)
├── demo_baseline.py            # memperlihatkan alur HOG+SVM sampai TP/FP/FN
├── hitung_hasil_trial.py       # 50 CSV -> Tabel 4.4 dan 4.6
├── rekap_trial.py              # rekap trial dari JSON log (Tabel 4.4)
├── ukur_komputasi.py           # latensi/FPS/CPU/RAM (Tabel 4.5, 4.6)
└── ambil_hasil_pi.sh           # tarik data hasil uji dari Pi ke laptop

tests/                          # 201 unit test, tanpa hardware
data/                           # tidak di-track git (*), dihasilkan di perangkat
├── video/  frame/  label/      # bahan Tabel 3.2 dan 4.3
├── trial/  respons/  eval/     # keluaran skrip pengukuran
models/                         # *.onnx tidak di-track git
```

(*) `data/` sengaja diabaikan git: semua isinya keluaran skrip pengukuran dan
harus dihasilkan ulang di perangkat uji. Membawanya dari mesin lain — apalagi
dari hasil `--mock` — akan membuat angka laporan tidak sah.
