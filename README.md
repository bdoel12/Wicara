# WICARA (ꦮꦶꦕꦫ) — Jembatan Komunikasi Dua Arah Bahasa Isyarat Indonesia

Aplikasi web Full-Stack Deep Learning: **Flask + MySQL (Laragon) + MediaPipe Hands + model LSTM (kata) & MLP (huruf)**.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Server Flask + seluruh antarmuka (HTML/CSS/JS tertanam) + REST API + auto-setup MySQL |
| `train_wicara.py` | Rekam dataset dan latih model (mode `kata`, `huruf`, dan `udara`) |
| `requirements.txt` | Daftar paket Python |
| `dataset/`, `dataset_huruf/`, `dataset_udara/` | Hasil rekaman kata / huruf / goresan tulis udara |
| `model_wicara_lstm.keras` + `labels_wicara.json` | Model kata, LSTM 30×126 (`train`) |
| `model_wicara_mlp.keras` + `labels_huruf.json` | Model huruf, MLP 63 fitur (`train --mode huruf`) |
| `model_wicara_cnn.keras` + `labels_udara.json` | Model Tulis Udara, CNN 28×28×1 (`train --mode udara`) |

Nama lama `model_wicara.keras` / `model_huruf.keras` tetap dibaca jika nama baru belum ada. Semua model opsional: tanpa model, aplikasi memakai pengenal berbasis aturan / papan huruf.

## Menjalankan di Laragon

1. Buka Laragon, klik **Start All** (pastikan MySQL aktif di port 3306).
2. Buka terminal di folder ini lalu:
   ```
   pip install flask mysql-connector-python
   python app.py
   ```
3. Buka <http://127.0.0.1:5000>. Database `db_wicara` dan semua tabel dibuat otomatis
   (`users`, `kamus_isyarat`, `riwayat_terjemahan`, `password_resets`). Jika database lama sudah ada,
   kosakata baru otomatis ditambahkan tanpa menghapus data pengguna.

Tanpa model, badge di Tab 1 menampilkan **Mode Simulasi**: tombol Simulasi Gerakan Cepat dan papan huruf tetap berfungsi penuh.

## Akun pertama

Daftar lewat tab **Buat Akun**. Untuk pengembangan, akun contoh dibuat otomatis saat tabel `users` masih kosong:
`pengguna@wicara.id` / `wicara123`. **Matikan untuk deployment publik** dengan variabel `WICARA_SEED_DEMO=0`.

## Tab 1 — tiga mode kamera + layar penuh

- **Isyarat Kata:** kosakata kamus, dikenali LSTM dari 30 frame gerakan dua tangan (≥ 80%). "Nama Saya" otomatis
  menjadi "Nama saya <nama pengguna>".
- **Eja Jari A–Z:** satu huruf SIBI per frame (MLP, ≥ 85%); tahan ± 1 detik. J dan Z bergerak, jadi diinput lewat papan huruf.
- **Tulis Udara:** acungkan **telunjuk** (jari lain mengepal) dan tulis huruf di udara; ujung telunjuk menjadi pena,
  kepalkan/angkat tangan untuk berhenti. 1 detik setelah goresan terakhir, goresan dikirim ke CNN. Mouse/sentuh di
  kanvas juga bisa.
- **Perangkai Satu Kata:** huruf dari Eja Jari / Tulis Udara dirangkai; 1,5 detik tanpa huruf baru → kata terkunci ke
  kotak kalimat, dibacakan TalkBack, dan otomatis disimpan ke riwayat (mode `eja_jari` / `tulis_udara`). Saran kata
  datang dari `/api/autocomplete` (riwayat Anda → kamus isyarat → kosakata umum). Tombol **Simpan** menyimpan sisanya
  (kata isyarat, mode `isyarat_kata`).
- **Layar Penuh:** tombol di pojok kamera (Esc untuk keluar); HUD bawah menampilkan huruf yang dirangkai dan kalimat.

Riwayat memakai kolom `mode_input` (`isyarat_kata`, `eja_jari`, `tulis_udara`, `peraga_balas`). Database lama
(kolom `mode` dengan 2 nilai) dimigrasi otomatis saat `python app.py` dijalankan; datanya dipetakan, tidak dihapus.

Peraga virtual (Tab 2) memeragakan kata yang punya gerakan khusus; kata lain, termasuk 5 kosakata terbaru
(Teman, Siapa, Dimana, Suka, Sakit), dieja huruf demi huruf. Deskripsi gerakan 5 kata baru hanya panduan umum:
cocokkan dengan kamus SIBI/BISINDO resmi atau Teman Tuli sebelum dipakai publik.

## Melatih model

TensorFlow butuh **Python 3.10 – 3.12** (Python 3.13+ belum tentu didukung). Jika Python utama Bung lebih baru,
pasang Python 3.12 berdampingan dan jalankan perintah di bawah dengan `py -3.12 ...`.

```
pip install numpy opencv-python mediapipe==0.10.14 tensorflow pillow
```

**Huruf (disarankan dikerjakan duluan, datanya paling cepat):**
```
python train_wicara.py list   --mode huruf
python train_wicara.py record --mode huruf --all      # 5 rekaman x 30 frame per huruf (SPASI=rekam, N=lewati, Q=keluar)
python train_wicara.py train  --mode huruf
```
Ubah sudut, jarak, dan posisi tangan di antara rekaman. Makin banyak rekaman dan orang, makin baik.

**Tulis Udara (bisa langsung dilatih dari huruf font sintetis; rekaman sendiri menaikkan akurasi):**
```
python train_wicara.py list   --mode udara
python train_wicara.py record --mode udara --all --samples 10   # jendela gambar: seret mouse, SPASI=simpan, C=hapus, Q=keluar
python train_wicara.py train  --mode udara                      # --no-synthetic = hanya data rekaman
```
Huruf font berbeda dari tulisan tangan di udara; model dari data sintetis saja cocok untuk percobaan awal.

**Kata:**
```
python train_wicara.py list
python train_wicara.py record --all --samples 30
python train_wicara.py train --epochs 80
```

Setelah selesai, jalankan ulang `python app.py`; lencana berubah menjadi **Model LSTM Aktif** / **Model Huruf (MLP) Aktif** / **Model CNN Aktif**.
Ambang keyakinan: kata 80%, huruf 85%, tulis udara 60%. Prediksi di bawah ambang diabaikan.

Catatan kualitas: akurasi validasi dari sesi dan orang yang sama masih optimistis. Uji langsung di aplikasi,
idealnya oleh orang lain. Data satu orang hampir pasti gagal pada orang lain. Coba `train` dengan data kecil
dulu untuk memastikan TensorFlow berjalan sebelum merekam banyak.

## Lupa kata sandi

Server membuat token sekali pakai (berlaku 30 menit, hanya hash yang disimpan).
- **Lokal (tanpa SMTP):** tautan reset dicetak di jendela terminal tempat `app.py` berjalan.
- **Dengan email:** isi `WICARA_SMTP_HOST`, `_PORT`, `_USER`, `_PASSWORD`, `_FROM` dan `WICARA_BASE_URL`.

## Konfigurasi (environment variable, semua opsional)

`WICARA_DB_HOST` `WICARA_DB_PORT` `WICARA_DB_USER` `WICARA_DB_PASSWORD` `WICARA_DB_NAME`
`WICARA_SECRET_KEY` (jika kosong dibuat otomatis di `.wicara_secret`) `WICARA_SEED_DEMO`
`WICARA_HOST` `WICARA_PORT` `WICARA_BASE_URL` `WICARA_SMTP_*`

Di PowerShell: `$env:WICARA_DB_PASSWORD="passwordmu"` sebelum `python app.py`.

## Endpoint utama

`POST /api/register|login|logout` · `POST /api/password/forgot|reset` · `PUT /api/user/profile` ·
`POST /api/user/password|character` · `DELETE /api/user` · `GET|PUT /api/settings` ·
`GET /api/dictionary` · `GET|POST|DELETE /api/history` · `POST /api/predict` (kata) ·
`POST /api/predict-letter` (huruf) · `GET /api/model-status`

Nama endpoint sesuai spesifikasi (alias): `POST /api/predict/word` · `POST /api/predict/letter` ·
`POST /api/predict/airwriting` (`strokes` atau `image`) · `GET /api/autocomplete?prefix=` · `GET /api/models/status`.
Semua `POST/PUT/DELETE` wajib header `X-Requested-With: wicara`.

## Kebutuhan internet

Antarmuka memuat Tailwind, font, dan MediaPipe Hands dari CDN, jadi perangkat yang membuka aplikasi
perlu terhubung ke internet. Kamera butuh `localhost` atau HTTPS.
