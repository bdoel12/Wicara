# -*- coding: utf-8 -*-
"""
WICARA (ꦮꦶꦕꦫ) - Jembatan Komunikasi Dua Arah Bahasa Isyarat Indonesia
=====================================================================
Aplikasi web Full-Stack (Flask + MySQL Laragon + MediaPipe Hands + LSTM/MLP/CNN) dalam satu file.

Instalasi (Python 3.10 - 3.12):
    pip install flask mysql-connector-python
    pip install numpy==1.26.4 tensorflow==2.16.2 pillow  # opsional: model LSTM (kata), MLP (huruf), CNN (tulis udara)
    pip install mediapipe==0.10.14 opencv-python        # opsional, hanya untuk train_wicara.py
    (ketiga model opsional; tanpa model, aplikasi memakai pengenal berbasis aturan / papan huruf)

Menjalankan di Laragon:
    1. Klik "Start All" di Laragon (pastikan MySQL menyala di port 3306).
    2. Buka terminal di folder app.py, lalu:   python app.py
    3. Buka  http://127.0.0.1:5000   (database db_wicara & seluruh tabel dibuat otomatis).

Konfigurasi opsional lewat environment variable:
    WICARA_DB_HOST / WICARA_DB_PORT / WICARA_DB_USER / WICARA_DB_PASSWORD / WICARA_DB_NAME
    WICARA_SECRET_KEY      kunci session (jika kosong dibuat otomatis di file .wicara_secret)
    WICARA_SEED_DEMO=0     jangan buat akun demo (WAJIB dimatikan untuk deployment publik)
    WICARA_HOST / WICARA_PORT, WICARA_BASE_URL (dasar tautan reset kata sandi)
    WICARA_SMTP_HOST / _PORT / _USER / _PASSWORD / _FROM / _TLS   (pengiriman email reset)
"""
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import secrets
import smtplib
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps

try:
    import mysql.connector
    from mysql.connector import Error as MySQLError
    from mysql.connector import pooling
except ImportError:  # pragma: no cover
    sys.exit("Modul belum terpasang. Jalankan: pip install flask mysql-connector-python")

from flask import Flask, g, jsonify, make_response, render_template_string, request, session
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("wicara")

# ============================================================================
# 1. KONFIGURASI
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_CONFIG = {
    "host": os.getenv("WICARA_DB_HOST", "localhost"),
    "port": int(os.getenv("WICARA_DB_PORT", "3306")),
    "user": os.getenv("WICARA_DB_USER", "root"),
    "password": os.getenv("WICARA_DB_PASSWORD", ""),
}
DB_NAME = os.getenv("WICARA_DB_NAME", "db_wicara")
if not re.fullmatch(r"[A-Za-z0-9_]+", DB_NAME):
    sys.exit("WICARA_DB_NAME hanya boleh berisi huruf, angka, dan garis bawah.")

HOST = os.getenv("WICARA_HOST", "127.0.0.1")
PORT = int(os.getenv("WICARA_PORT", "5000"))
BASE_URL = os.getenv("WICARA_BASE_URL", "http://127.0.0.1:%d" % PORT).rstrip("/")
SEED_DEMO = os.getenv("WICARA_SEED_DEMO", "1") != "0"

SMTP_HOST = os.getenv("WICARA_SMTP_HOST", "")
SMTP_PORT = int(os.getenv("WICARA_SMTP_PORT", "587"))
SMTP_USER = os.getenv("WICARA_SMTP_USER", "")
SMTP_PASSWORD = os.getenv("WICARA_SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("WICARA_SMTP_FROM", "WICARA <no-reply@wicara.id>")
SMTP_TLS = os.getenv("WICARA_SMTP_TLS", "1") != "0"



def _first_existing(*names):
    """Nama berkas baru diutamakan; nama lama (versi sebelumnya) tetap dibaca bila ada."""
    for n in names:
        if os.path.isfile(os.path.join(BASE_DIR, n)):
            return os.path.join(BASE_DIR, n)
    return os.path.join(BASE_DIR, names[0])


MODEL_PATH = _first_existing("model_wicara_lstm.keras", "model_wicara.keras")          # LSTM kata 30x126
LABELS_PATH = os.path.join(BASE_DIR, "labels_wicara.json")
LETTER_MODEL_PATH = _first_existing("model_wicara_mlp.keras", "model_huruf.keras")     # MLP huruf 63 fitur
LETTER_LABELS_PATH = os.path.join(BASE_DIR, "labels_huruf.json")
AIR_MODEL_PATH = os.path.join(BASE_DIR, "model_wicara_cnn.keras")                       # CNN tulis udara 28x28x1
AIR_LABELS_PATH = os.path.join(BASE_DIR, "labels_udara.json")
LETTER_THRESHOLD = 0.85
AIR_THRESHOLD = 0.60
AIR_SIZE = 28
LANDMARK_VALUES = 63  # 1 tangan x 21 titik x (x, y, z)
SEQ_LEN = 30          # jumlah frame per prediksi
FEATURES = 126        # 2 tangan x 21 titik x (x, y, z)
CONF_THRESHOLD = 0.80
RESET_TTL_MIN = 30
HISTORY_LIMIT = 100

ROLES = ("Teman Tuli", "Teman Wicara", "Pendamping / Keluarga", "Umum")
CHARACTERS = ("raden", "sekar")
MODES = ("isyarat_kata", "eja_jari", "tulis_udara", "peraga_balas")
LEGACY_MODE_MAP = {"isyarat_ke_suara": "isyarat_kata", "suara_ke_isyarat": "peraga_balas"}
DEFAULT_SETTINGS = {"autoTalkback": True, "speechRate": 0.96, "signerSpeed": 1.0, "fontScale": "md"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def load_secret_key():
    env_key = os.getenv("WICARA_SECRET_KEY")
    if env_key:
        return env_key
    path = os.path.join(BASE_DIR, ".wicara_secret")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            saved = fh.read().strip()
        if saved:
            return saved
    key = secrets.token_hex(32)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(key)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return key


app = Flask(__name__)
app.secret_key = load_secret_key()
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(days=14),
    MAX_CONTENT_LENGTH=512 * 1024,
    JSON_AS_ASCII=False,
)

# ============================================================================
# 2. DATABASE MYSQL (AUTO-SETUP + SEEDING)
# ============================================================================
SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS users (
        id INT AUTO_INCREMENT PRIMARY KEY,
        nama_lengkap VARCHAR(100) NOT NULL,
        email VARCHAR(100) NOT NULL UNIQUE,
        password_hash VARCHAR(255) NOT NULL,
        peran VARCHAR(50) NOT NULL DEFAULT 'Umum',
        karakter_favorit ENUM('raden','sekar') NOT NULL DEFAULT 'raden',
        pengaturan TEXT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS kamus_isyarat (
        id INT AUTO_INCREMENT PRIMARY KEY,
        kode_label VARCHAR(50) NOT NULL UNIQUE,
        kata_tampil VARCHAR(100) NOT NULL,
        kategori VARCHAR(50) NULL,
        panduan_gerakan TEXT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS riwayat_terjemahan (
        id INT AUTO_INCREMENT PRIMARY KEY,
        user_id INT NOT NULL,
        mode_input ENUM('isyarat_kata','eja_jari','tulis_udara','peraga_balas') NOT NULL,
        kalimat TEXT NOT NULL,
        akurasi FLOAT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_riwayat_user (user_id, id),
        CONSTRAINT fk_riwayat_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS password_resets (
        id INT AUTO_INCREMENT PRIMARY KEY,
        user_id INT NOT NULL,
        token_hash CHAR(64) NOT NULL UNIQUE,
        expires_at DATETIME NOT NULL,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT fk_reset_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
]

# (kode_label, kata_tampil, kategori, panduan_gerakan)
SEED_DICTIONARY = [
    ("halo", "Halo", "Sapaan", "Angkat telapak tangan kanan terbuka sejajar bahu menghadap ke depan, lalu lambaikan pelan ke kiri dan kanan."),
    ("apa_kabar", "Apa Kabar", "Sapaan", "Angkat kedua telapak tangan terbuka di depan dada dan gerakkan membuka ke arah luar dengan ekspresi ramah."),
    ("nama_saya", "Nama Saya", "Perkenalan", "Sentuhkan ujung jari telunjuk dan jari tengah ke tengah dada dua kali, lalu arahkan telunjuk ke dada sendiri."),
    ("saya", "Saya", "Kata Ganti", "Arahkan ujung jari telunjuk tangan kanan menyentuh lembut bagian tengah dada sendiri."),
    ("kamu", "Kamu", "Kata Ganti", "Arahkan jari telunjuk tangan kanan secara sopan ke arah lawan bicara di depan."),
    ("terima_kasih", "Terima Kasih", "Sopan Santun", "Sentuhkan ujung jari tangan kanan ke dagu, lalu gerakkan telapak tangan maju ke depan sambil mengangguk hormat."),
    ("sama_sama", "Sama-sama", "Sopan Santun", "Ayunkan kedua telapak tangan terbuka secara bergantian ke depan dada dengan senyum ramah."),
    ("maaf", "Maaf", "Sopan Santun", "Tempelkan telapak tangan kanan terbuka di tengah dada dan usapkan melingkar secara perlahan."),
    ("tolong", "Tolong", "Sopan Santun", "Letakkan kepalan tangan kanan di atas telapak tangan kiri yang terbuka, lalu angkat kedua tangan sedikit ke atas."),
    ("permisi", "Permisi", "Sopan Santun", "Rapatkan kedua telapak tangan dengan sopan di depan dada disertai anggukan kepala hormat."),
    ("iya", "Iya", "Jawaban", "Kepalkan tangan kanan di depan bahu dan gerakkan turun-naik dua kali seiring anggukan kepala."),
    ("tidak", "Tidak", "Jawaban", "Buka telapak tangan kanan menghadap ke depan dan kibaskan ke kiri dan kanan disertai gelengan kepala lembut."),
    ("makan", "Makan", "Kata Kerja", "Rapatkan ujung-ujung jari tangan kanan dan gerakkan mendekati mulut sebanyak dua kali."),
    ("minum", "Minum", "Kata Kerja", "Lengkungkan tangan kanan membentuk huruf C seperti memegang gelas lalu miringkan mendekati mulut."),
    ("mau", "Mau", "Kata Kerja", "Rentangkan kedua telapak tangan terbuka ke depan lalu tarik perlahan dengan jari sedikit menekuk ke arah dada."),
    ("dan", "Dan", "Penghubung", "Pertemukan ujung ibu jari dan telunjuk kedua tangan di depan dada sebagai tanda penghubung."),
    ("bisa", "Bisa", "Kata Kerja", "Kepalkan kedua tangan di depan dada lalu gerakkan turun secara mantap bersamaan."),
    ("bagus", "Bagus", "Kata Sifat", "Kepalkan tangan kanan dengan ibu jari terangkat tegak ke atas di depan dada."),
    ("sehat", "Sehat", "Kata Sifat", "Sentuhkan ujung jari kedua tangan ke bahu lalu gerakkan mengepal mantap di depan dada."),
    ("rumah", "Rumah", "Benda", "Pertemukan ujung-ujung jari kedua tangan di atas dada membentuk segitiga menyerupai atap rumah."),
    ("belajar", "Belajar", "Kata Kerja", "Buka telapak tangan kiri seperti buku, lalu angkat jari-jari tangan kanan dari telapak menuju kening."),
    ("kerja", "Kerja", "Kata Kerja", "Kepalkan kedua tangan dan ketukkan pergelangan tangan kanan di atas punggung tangan kiri dua kali."),
    ("pagi", "Pagi", "Waktu", "Letakkan lengan kiri mendatar, lalu naikkan telapak tangan kanan perlahan seperti matahari terbit."),
    ("malam", "Malam", "Waktu", "Lengkungkan telapak tangan kanan menutupi bagian atas lengan kiri seperti matahari terbenam."),
    ("banyak", "Banyak", "Kata Sifat", "Bentangkan kedua telapak tangan terbuka lebar dari tengah dada ke arah samping sambil menggerakkan jari."),
    ("selesai", "Selesai", "Kata Kerja", "Hadapkan kedua telapak tangan terbuka ke depan dada, lalu kibaskan keluar ke samping dengan tegas tanda sesuatu telah tuntas."),
    ("bantu", "Bantu", "Kata Kerja", "Angkat kedua tangan yang saling bertumpu ke depan dada sebagai isyarat menawarkan bantuan."),
    # Kosakata tambahan. Deskripsi gerakan berikut hanya panduan umum: cocokkan dengan kamus SIBI/BISINDO resmi
    # atau Teman Tuli sebelum dipakai publik.
    ("teman", "Teman", "Kata Benda", "Kaitkan jari telunjuk kedua tangan di depan dada, lalu balik posisinya dan kaitkan lagi."),
    ("siapa", "Siapa", "Pertanyaan", "Tempelkan ibu jari di dagu dan ketukkan jari telunjuk ke arah bibir sambil mengangkat alis bertanya."),
    ("dimana", "Dimana", "Pertanyaan", "Angkat telunjuk tegak di depan bahu lalu goyangkan ke kiri dan kanan sambil mengangkat alis bertanya."),
    ("suka", "Suka", "Kata Kerja", "Sentuhkan ujung jari yang dirapatkan ke dada lalu tarik perlahan ke luar sambil tersenyum."),
    ("sakit", "Sakit", "Kata Sifat", "Tempelkan ujung jari tengah ke bagian tubuh yang sakit sambil meringis."),
]

_pool = None
_pool_lock = threading.Lock()


def get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = pooling.MySQLConnectionPool(
                pool_name="wicara_pool",
                pool_size=8,
                pool_reset_session=True,
                database=DB_NAME,
                charset="utf8mb4",
                time_zone="+00:00",
                **DB_CONFIG
            )
        return _pool


def db_all(sql, params=()):
    conn = get_pool().get_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        conn.close()


def db_one(sql, params=()):
    rows = db_all(sql, params)
    return rows[0] if rows else None


def db_exec(sql, params=()):
    """Menjalankan INSERT/UPDATE/DELETE. Mengembalikan (lastrowid, rowcount)."""
    conn = get_pool().get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        result = (cur.lastrowid, cur.rowcount)
        cur.close()
        return result
    finally:
        conn.close()


def init_database():
    """CREATE DATABASE + tabel + seeding data awal (idempotent)."""
    conn = mysql.connector.connect(charset="utf8mb4", **DB_CONFIG)
    try:
        cur = conn.cursor()
        cur.execute("CREATE DATABASE IF NOT EXISTS `%s` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci" % DB_NAME)
        cur.execute("USE `%s`" % DB_NAME)
        for ddl in SCHEMA:
            cur.execute(ddl)

        # migrasi ringan: pastikan kolom pengaturan ada pada database lama
        cur.execute("SHOW COLUMNS FROM users LIKE 'pengaturan'")
        if cur.fetchone() is None:
            cur.execute("ALTER TABLE users ADD COLUMN pengaturan TEXT NULL")

        # migrasi: kolom lama `mode` (2 nilai) -> `mode_input` (4 nilai); data lama dipetakan, bukan dibuang
        cur.execute("SHOW COLUMNS FROM riwayat_terjemahan LIKE 'mode_input'")
        if cur.fetchone() is None:
            cur.execute("SHOW COLUMNS FROM riwayat_terjemahan LIKE 'mode'")
            has_old = cur.fetchone() is not None
            cur.execute("ALTER TABLE riwayat_terjemahan ADD COLUMN mode_input "
                        "ENUM('isyarat_kata','eja_jari','tulis_udara','peraga_balas') NOT NULL DEFAULT 'isyarat_kata' AFTER user_id")
            if has_old:
                cur.execute("UPDATE riwayat_terjemahan SET mode_input = IF(mode = 'suara_ke_isyarat', 'peraga_balas', 'isyarat_kata')")
                cur.execute("ALTER TABLE riwayat_terjemahan DROP COLUMN mode")
            cur.execute("ALTER TABLE riwayat_terjemahan ALTER COLUMN mode_input DROP DEFAULT")
            logger.info("riwayat_terjemahan dimigrasi ke kolom mode_input")

        cur.execute("SELECT COUNT(*) FROM kamus_isyarat")
        before = cur.fetchone()[0]
        cur.executemany(
            "INSERT IGNORE INTO kamus_isyarat (kode_label, kata_tampil, kategori, panduan_gerakan) VALUES (%s,%s,%s,%s)",
            SEED_DICTIONARY,
        )
        cur.execute("SELECT COUNT(*) FROM kamus_isyarat")
        added = cur.fetchone()[0] - before
        if added:
            logger.info("kamus_isyarat: %d kosakata baru ditambahkan (total %d)", added, before + added)

        cur.execute("SELECT COUNT(*) FROM users")
        if SEED_DEMO and cur.fetchone()[0] == 0:
            cur.execute(
                "INSERT INTO users (nama_lengkap, email, password_hash, peran, karakter_favorit) VALUES (%s,%s,%s,%s,%s)",
                ("Dimas", "pengguna@wicara.id", generate_password_hash("wicara123"), "Teman Tuli / Teman Wicara", "raden"),
            )
            logger.warning("Akun demo dibuat: pengguna@wicara.id / wicara123  (set WICARA_SEED_DEMO=0 untuk produksi)")
        conn.commit()
        cur.close()
    finally:
        conn.close()


# ============================================================================
# 3. MODEL DEEP LEARNING (MEDIAPIPE HANDS + LSTM) DENGAN GRACEFUL FALLBACK
# ============================================================================
MODEL = None
MODEL_LABELS = []
MODEL_LOCK = threading.Lock()


def load_model():
    """Muat model_wicara.keras jika ada. Jika tidak, aplikasi berjalan di mode simulasi."""
    global MODEL, MODEL_LABELS
    MODEL, MODEL_LABELS = None, []
    if not os.path.isfile(MODEL_PATH):
        logger.warning("model_wicara.keras tidak ditemukan -> MODE SIMULASI (jalankan train_wicara.py untuk melatih model).")
        return
    if not os.path.isfile(LABELS_PATH):
        logger.warning("labels_wicara.json tidak ditemukan -> MODE SIMULASI.")
        return
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf  # impor lambat, hanya jika model tersedia

        model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABELS_PATH, "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        in_shape = tuple(model.input_shape[1:])
        out_units = int(model.output_shape[-1])
        if in_shape != (SEQ_LEN, FEATURES):
            raise ValueError("bentuk input model %s != %s" % (in_shape, (SEQ_LEN, FEATURES)))
        if not isinstance(labels, list) or len(labels) != out_units:
            raise ValueError("jumlah label (%s) != unit output model (%d)" % (len(labels) if isinstance(labels, list) else "?", out_units))
        import numpy as np
        model(np.zeros((1, SEQ_LEN, FEATURES), dtype='float32'), training=False)  # pemanasan
        MODEL, MODEL_LABELS = model, labels
        logger.info("Model LSTM aktif: %d kelas", len(labels))
    except Exception as exc:  # noqa: BLE001 - sengaja luas agar aplikasi tetap hidup
        logger.error("Gagal memuat model (%s) -> MODE SIMULASI.", exc)
        MODEL, MODEL_LABELS = None, []


LETTER_MODEL = None
LETTER_LABELS = []


def load_letter_model():
    """Muat model_huruf.keras (pengklasifikasi huruf per frame) jika ada; jika tidak, huruf pakai papan manual."""
    global LETTER_MODEL, LETTER_LABELS
    LETTER_MODEL, LETTER_LABELS = None, []
    if not (os.path.isfile(LETTER_MODEL_PATH) and os.path.isfile(LETTER_LABELS_PATH)):
        logger.warning("model_huruf.keras / labels_huruf.json tidak ditemukan -> deteksi huruf MODE SIMULASI.")
        return
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        model = tf.keras.models.load_model(LETTER_MODEL_PATH)
        with open(LETTER_LABELS_PATH, "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        if tuple(model.input_shape[1:]) != (LANDMARK_VALUES,):
            raise ValueError("bentuk input model huruf %s != %s" % (tuple(model.input_shape[1:]), (LANDMARK_VALUES,)))
        if not isinstance(labels, list) or len(labels) != int(model.output_shape[-1]):
            raise ValueError("jumlah label huruf tidak sama dengan unit output model")
        import numpy as np
        model(np.zeros((1, LANDMARK_VALUES), dtype='float32'), training=False)  # pemanasan
        LETTER_MODEL, LETTER_LABELS = model, labels
        logger.info("Model huruf aktif: %d kelas", len(labels))
    except Exception as exc:  # noqa: BLE001
        logger.error("Gagal memuat model huruf (%s) -> deteksi huruf MODE SIMULASI.", exc)
        LETTER_MODEL, LETTER_LABELS = None, []


AIR_MODEL = None
AIR_LABELS = [chr(c) for c in range(65, 91)]


def load_air_model():
    """Muat model_wicara_cnn.keras (CNN 28x28x1, huruf A-Z hasil Tulis Udara) jika ada."""
    global AIR_MODEL, AIR_LABELS
    AIR_MODEL = None
    AIR_LABELS = [chr(c) for c in range(65, 91)]
    if not os.path.isfile(AIR_MODEL_PATH):
        logger.warning("model_wicara_cnn.keras tidak ditemukan -> Tulis Udara memakai pengenal berbasis goresan.")
        return
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        model = tf.keras.models.load_model(AIR_MODEL_PATH, compile=False)
        if tuple(model.input_shape[1:]) != (AIR_SIZE, AIR_SIZE, 1):
            raise ValueError("bentuk input model CNN %s != %s" % (tuple(model.input_shape[1:]), (AIR_SIZE, AIR_SIZE, 1)))
        labels = AIR_LABELS
        if os.path.isfile(AIR_LABELS_PATH):
            with open(AIR_LABELS_PATH, "r", encoding="utf-8") as fh:
                labels = json.load(fh)
        if not isinstance(labels, list) or len(labels) != int(model.output_shape[-1]):
            raise ValueError("jumlah label udara tidak sama dengan unit output model")
        import numpy as np
        model(np.zeros((1, AIR_SIZE, AIR_SIZE, 1), dtype='float32'), training=False)  # pemanasan: tebakan pertama tidak lambat
        AIR_MODEL, AIR_LABELS = model, [str(x) for x in labels]
        logger.info("Model CNN tulis udara aktif: %d kelas", len(labels))
    except Exception as exc:  # noqa: BLE001
        logger.error("Gagal memuat model CNN (%s) -> Tulis Udara memakai pengenal berbasis goresan.", exc)
        AIR_MODEL = None


def render_strokes(strokes, size=280):
    """Goresan (koordinat bebas skala) -> citra PIL hitam-putih persegi. HARUS identik dengan train_wicara.py."""
    from PIL import Image, ImageDraw

    pts = [p for st in strokes for p in st]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0, 1e-6)
    pad = size * 0.14
    k = (size - 2 * pad) / span
    ox = (size - (x1 - x0) * k) / 2
    oy = (size - (y1 - y0) * k) / 2
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    w = max(3, int(size * 0.055))
    for st in strokes:
        xy = [(ox + (x - x0) * k, oy + (y - y0) * k) for x, y in st]
        if len(xy) == 1:
            x, y = xy[0]
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)
        else:
            d.line(xy, fill=255, width=w, joint="curve")
            for x, y in (xy[0], xy[-1]):
                d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)
    return img


def preprocess_air_image(img):
    """Citra goresan -> array (28,28,1) float 0..1 (dipusatkan, margin 15%), atau None bila kosong.
    HARUS identik dengan preprocess_air_image() di train_wicara.py."""
    import numpy as np
    from PIL import Image

    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        bg.alpha_composite(rgba)
        img = bg
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    ys, xs = np.where(gray > 40)
    if len(xs) < 8:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = int(max(h, w) * 1.3) + 2
    square = np.zeros((side, side), dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    square[oy:oy + h, ox:ox + w] = crop
    small = Image.fromarray(square).resize((AIR_SIZE, AIR_SIZE), Image.LANCZOS)
    return (np.asarray(small, dtype="float32") / 255.0).reshape(AIR_SIZE, AIR_SIZE, 1)


def predict_air(arr):
    import numpy as np

    with MODEL_LOCK:
        probs = AIR_MODEL(arr.reshape(1, AIR_SIZE, AIR_SIZE, 1), training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return AIR_LABELS[idx], float(probs[idx])


def parse_strokes(raw):
    """[[ [x,y], ... ], ...] -> list goresan bersih (maks 30 goresan x 600 titik), atau None bila tak valid."""
    if not isinstance(raw, list) or not raw or len(raw) > 30:
        return None
    out = []
    for st in raw:
        if not isinstance(st, list) or len(st) > 600:
            return None
        clean = []
        for p in st:
            if (not isinstance(p, (list, tuple)) or len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                                        or not math.isfinite(v) or abs(v) > 1e5 for v in p)):
                return None
            clean.append((float(p[0]), float(p[1])))
        if clean:
            out.append(clean)
    return out or None


def heuristic_air_letter(strokes):
    """Cadangan sederhana (BUKAN model terlatih) saat CNN belum ada: tebakan kasar dari bentuk goresan."""
    pts = [p for st in strokes for p in st]
    if len(pts) < 3:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(12.0, max_x - min_x), max(12.0, max_y - min_y)
    first, last = strokes[0][0], strokes[-1][-1]
    close = math.hypot(first[0] - last[0], first[1] - last[1]) / max(bw, bh)
    if bw / bh < 0.34:
        return "I"
    if len(strokes) >= 2 and first[1] < min_y + bh * 0.25 and last[1] > max_y - bh * 0.25:
        return "T"
    if close < 0.28 and len(strokes) == 1:
        return "O"
    if first[1] < min_y + bh * 0.3 and last[0] > max_x - bw * 0.3 and last[1] > max_y - bh * 0.3:
        return "L"
    return "B" if len(strokes) >= 2 else "S"


def decode_data_url(value):
    if not isinstance(value, str) or len(value) > 400_000:
        return None
    payload = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(base64.b64decode(payload)))
        img.load()
    except Exception:  # noqa: BLE001
        return None
    return img if img.width <= 2000 and img.height <= 2000 else None


def normalize_hand(flat):
    """63 angka mentah MediaPipe (21 titik x,y,z) -> fitur invarian posisi & ukuran tangan.
    HARUS identik dengan normalize_hand() di train_wicara.py."""
    pts = [(flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]) for i in range(21)]
    wx, wy, wz = pts[0]
    rel = [(x - wx, y - wy, z - wz) for x, y, z in pts]
    scale = max(math.sqrt(x * x + y * y + z * z) for x, y, z in rel)
    if scale < 1e-6:
        return None
    out = []
    for x, y, z in rel:
        out.extend((x / scale, y / scale, z / scale))
    return out


def predict_letter(features):
    import numpy as np

    x = np.asarray(features, dtype="float32").reshape(1, LANDMARK_VALUES)
    with MODEL_LOCK:
        probs = LETTER_MODEL(x, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return LETTER_LABELS[idx], float(probs[idx])


def parse_landmarks(raw):
    if not isinstance(raw, list) or len(raw) != LANDMARK_VALUES:
        return None
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 10:
            return None
        out.append(float(v))
    return out


def predict_lstm(seq):
    import numpy as np

    x = np.asarray(seq, dtype="float32").reshape(1, SEQ_LEN, FEATURES)
    with MODEL_LOCK:
        probs = MODEL(x, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return MODEL_LABELS[idx], float(probs[idx])


def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def _parse_frame(frame):
    hands = []
    for slot in range(2):
        chunk = frame[slot * 63:(slot + 1) * 63]
        if any(abs(v) > 1e-9 for v in chunk):
            hands.append([(chunk[i * 3], chunk[i * 3 + 1], chunk[i * 3 + 2]) for i in range(21)])
    return hands


def _finger_state(p):
    """Mengembalikan (jumlah jari tegak selain jempol, telunjuk_tegak, jempol_keluar)."""
    extended = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        extended.append(_dist(p[0], p[tip]) > _dist(p[0], p[pip]) * 1.08)
    thumb_out = _dist(p[4], p[17]) > _dist(p[3], p[17]) * 1.10
    return sum(extended), extended[0], thumb_out


def simulate_from_sequence(seq):
    """Mode simulasi berbasis aturan sederhana (BUKAN model terlatih).
    Hanya mengenali beberapa pola kasar agar alur demo webcam tetap berjalan."""
    frames = [_parse_frame(f) for f in seq]
    active = [h for h in frames if h]
    if len(active) < 12:
        return None, 0.0

    two_hands = [h for h in active if len(h) == 2]
    if len(two_hands) > len(active) / 2:
        both_open = _median([min(_finger_state(h[0])[0], _finger_state(h[1])[0]) for h in two_hands]) >= 4
        gap = _median([abs(h[0][0][0] - h[1][0][0]) for h in two_hands])
        if both_open and gap > 0.30:
            return "apa_kabar", 0.85
        if both_open and gap <= 0.15:
            return "permisi", 0.85
        return None, 0.0

    singles = [h[0] for h in active]
    states = [_finger_state(p) for p in singles]
    ext = _median([s[0] for s in states])
    index_only = _median([1 if (s[1] and s[0] == 1) else 0 for s in states]) >= 0.5
    thumb = _median([1 if s[2] else 0 for s in states]) >= 0.5
    xs = [p[0][0] for p in singles]
    ys = [p[0][1] for p in singles]
    x_range, y_range = max(xs) - min(xs), max(ys) - min(ys)

    if ext >= 4 and x_range > 0.10:
        return "halo", 0.85
    if ext == 0 and thumb and y_range < 0.06:
        return "bagus", 0.85
    if ext == 0 and y_range > 0.08:
        return "iya", 0.85
    if index_only:
        return "kamu", 0.85
    return None, 0.0


def parse_sequence(raw):
    """Validasi ketat: 30 frame x 126 angka berhingga."""
    if not isinstance(raw, list) or len(raw) != SEQ_LEN:
        return None
    out = []
    for frame in raw:
        if not isinstance(frame, list) or len(frame) != FEATURES:
            return None
        row = []
        for v in frame:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 10:
                return None
            row.append(float(v))
        out.append(row)
    return out


# ============================================================================
# 4. UTILITAS: KAMUS, PENGGUNA, KEAMANAN
# ============================================================================
_dict_cache = {"at": 0.0, "items": {}}


def get_dictionary_map():
    if time.time() - _dict_cache["at"] > 60 or not _dict_cache["items"]:
        rows = db_all("SELECT kode_label, kata_tampil, kategori, panduan_gerakan FROM kamus_isyarat ORDER BY id")
        _dict_cache["items"] = {r["kode_label"]: r for r in rows}
        _dict_cache["at"] = time.time()
    return _dict_cache["items"]


def resolve_word(kode, user):
    entry = get_dictionary_map().get(kode)
    if not entry:
        return None
    if kode == "nama_saya":
        return "Nama saya %s" % user["nama_lengkap"]
    return entry["kata_tampil"]


def iso_utc(dt):
    if not dt:
        return None
    return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def utc_now_naive():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def clean_settings(data):
    out = {}
    if not isinstance(data, dict):
        return out
    if isinstance(data.get("autoTalkback"), bool):
        out["autoTalkback"] = data["autoTalkback"]
    rate = data.get("speechRate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and 0.5 <= rate <= 1.5:
        out["speechRate"] = round(float(rate), 2)
    speed = data.get("signerSpeed")
    if isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed in (0.7, 1, 1.0, 1.4):
        out["signerSpeed"] = float(speed)
    if data.get("fontScale") in ("sm", "md", "lg", "xl"):
        out["fontScale"] = data["fontScale"]
    return out


def user_payload(row):
    settings = dict(DEFAULT_SETTINGS)
    if row.get("pengaturan"):
        try:
            settings.update(clean_settings(json.loads(row["pengaturan"])))
        except ValueError:
            pass
    return {
        "id": row["id"],
        "fullName": row["nama_lengkap"],
        "email": row["email"],
        "role": row["peran"],
        "favoriteCharacter": row["karakter_favorit"],
        "createdAt": iso_utc(row["created_at"]),
        "settings": settings,
    }


def current_user():
    if "user" in g:
        return g.user
    row = None
    uid = session.get("uid")
    if uid:
        row = db_one("SELECT * FROM users WHERE id = %s", (uid,))
        if row is None:
            session.clear()
    g.user = row
    return row


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if current_user() is None:
            return err("Sesi tidak valid. Silakan masuk kembali.", 401)
        return fn(*args, **kwargs)
    return wrapper


def err(message, status=400):
    return jsonify({"ok": False, "error": message}), status


def body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def norm_email(value):
    return str(value or "").strip().lower()[:100]


def norm_name(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


_hits = defaultdict(deque)
_fails = defaultdict(deque)


def throttled(key, limit, window):
    now = time.time()
    q = _hits[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


def locked_out(key, limit=5, window=900):
    now = time.time()
    q = _fails[key]
    while q and now - q[0] > window:
        q.popleft()
    return len(q) >= limit


DUMMY_HASH = generate_password_hash("wicara-dummy-password")


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def send_reset_email(to_addr, link):
    msg = EmailMessage()
    msg["Subject"] = "Atur Ulang Kata Sandi WICARA"
    msg["From"] = SMTP_FROM
    msg["To"] = to_addr
    msg.set_content(
        "Halo,\n\nKami menerima permintaan untuk mengatur ulang kata sandi akun WICARA Anda.\n"
        "Buka tautan berikut (berlaku %d menit, sekali pakai):\n\n%s\n\n"
        "Jika Anda tidak merasa meminta ini, abaikan email ini.\n" % (RESET_TTL_MIN, link)
    )
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as smtp:
        if SMTP_TLS:
            smtp.starttls()
        if SMTP_USER:
            smtp.login(SMTP_USER, SMTP_PASSWORD)
        smtp.send_message(msg)


# ============================================================================
# 5. HOOK GLOBAL & PENANGANAN ERROR
# ============================================================================
@app.before_request
def csrf_guard():
    # Header kustom memicu preflight CORS sehingga situs lain tidak bisa memanggil API ini.
    if request.path.startswith("/api/") and request.method in ("POST", "PUT", "DELETE"):
        if request.headers.get("X-Requested-With") != "wicara":
            return err("Permintaan tidak valid.", 403)
    return None


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self)")
    if request.path.startswith("/api/") or request.path == "/":
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(MySQLError)
def handle_db_error(exc):
    logger.exception("Kesalahan database: %s", exc)
    return err("Terjadi kesalahan pada database. Pastikan MySQL Laragon masih berjalan.", 500)


@app.errorhandler(Exception)
def handle_unexpected(exc):
    if isinstance(exc, HTTPException):
        if request.path.startswith("/api/"):
            return err(exc.description or exc.name, exc.code or 500)
        return exc
    logger.exception("Kesalahan tak terduga: %s", exc)
    if request.path.startswith("/api/"):
        return err("Terjadi kesalahan pada server.", 500)
    return "Terjadi kesalahan pada server.", 500


# ============================================================================
# 6. ROUTE HALAMAN & OTENTIKASI
# ============================================================================
@app.route("/")
def index():
    user = current_user()
    boot = {"user": user_payload(user) if user else None, "model_active": MODEL is not None,
            "letter_model_active": LETTER_MODEL is not None, "air_model_active": AIR_MODEL is not None}
    return make_response(render_template_string(PAGE_HTML, boot=boot))


@app.post("/api/register")
def api_register():
    data = body()
    name = norm_name(data.get("fullName"))
    email = norm_email(data.get("email"))
    password = str(data.get("password") or "")
    role = data.get("role") if data.get("role") in ROLES else "Umum"
    character = data.get("favoriteCharacter") if data.get("favoriteCharacter") in CHARACTERS else "raden"

    if throttled("register:%s" % request.remote_addr, 10, 3600):
        return err("Terlalu banyak percobaan pendaftaran. Coba lagi nanti.", 429)
    if not 2 <= len(name) <= 48:
        return err("Nama lengkap harus 2-48 karakter.")
    if not EMAIL_RE.match(email):
        return err("Format email tidak valid.")
    if not 6 <= len(password) <= 128:
        return err("Kata sandi minimal 6 karakter.")
    if db_one("SELECT id FROM users WHERE email = %s", (email,)):
        return err("Email ini sudah terdaftar. Silakan masuk melalui tab Masuk.", 409)

    try:
        uid, _ = db_exec(
            "INSERT INTO users (nama_lengkap, email, password_hash, peran, karakter_favorit) VALUES (%s,%s,%s,%s,%s)",
            (name, email, generate_password_hash(password), role, character),
        )
    except MySQLError as exc:
        if getattr(exc, "errno", None) == 1062:  # duplikat (balapan dua permintaan)
            return err("Email ini sudah terdaftar. Silakan masuk melalui tab Masuk.", 409)
        raise
    session.clear()
    session["uid"] = uid
    session.permanent = True
    row = db_one("SELECT * FROM users WHERE id = %s", (uid,))
    return jsonify({"ok": True, "user": user_payload(row)})


@app.post("/api/login")
def api_login():
    data = body()
    email = norm_email(data.get("email"))
    password = str(data.get("password") or "")
    key = "%s|%s" % (request.remote_addr, email)
    if locked_out(key):
        return err("Terlalu banyak percobaan gagal. Coba lagi dalam 15 menit atau gunakan Lupa kata sandi.", 429)

    row = db_one("SELECT * FROM users WHERE email = %s", (email,)) if EMAIL_RE.match(email) else None
    ok = check_password_hash(row["password_hash"] if row else DUMMY_HASH, password)
    if not (row and ok):
        _fails[key].append(time.time())
        return err("Email atau kata sandi tidak sesuai.", 401)

    _fails.pop(key, None)
    session.clear()
    session["uid"] = row["id"]
    session.permanent = True
    return jsonify({"ok": True, "user": user_payload(row)})


@app.post("/api/logout")
def api_logout():
    session.clear()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Lupa kata sandi: token acak sekali pakai (hanya hash yang disimpan), berlaku 30 menit
# ---------------------------------------------------------------------------
@app.post("/api/password/forgot")
def api_password_forgot():
    email = norm_email(body().get("email"))
    if throttled("forgot:%s" % request.remote_addr, 5, 900):
        return err("Terlalu banyak permintaan. Coba lagi beberapa menit lagi.", 429)

    via_email = bool(SMTP_HOST)
    if EMAIL_RE.match(email):
        row = db_one("SELECT id FROM users WHERE email = %s", (email,))
        if row:
            token = secrets.token_urlsafe(32)
            db_exec("DELETE FROM password_resets WHERE user_id = %s", (row["id"],))
            db_exec(
                "INSERT INTO password_resets (user_id, token_hash, expires_at) VALUES (%s,%s,%s)",
                (row["id"], hash_token(token), utc_now_naive() + timedelta(minutes=RESET_TTL_MIN)),
            )
            link = "%s/?reset=%s" % (BASE_URL, token)
            sent = False
            if via_email:
                try:
                    send_reset_email(email, link)
                    sent = True
                except Exception as exc:  # noqa: BLE001
                    logger.error("Gagal mengirim email reset: %s", exc)
            if not sent:
                logger.warning("[RESET KATA SANDI] %s -> %s", email, link)

    # Respons identik untuk email terdaftar maupun tidak (mencegah penelusuran akun).
    if via_email:
        message = "Jika email terdaftar, tautan pengaturan ulang telah dikirim. Periksa kotak masuk Anda."
    else:
        message = "Mode lokal: jika email terdaftar, tautan pengaturan ulang dicetak di jendela terminal tempat app.py berjalan."
    return jsonify({"ok": True, "message": message})


@app.post("/api/password/reset")
def api_password_reset():
    data = body()
    token = str(data.get("token") or "")
    password = str(data.get("password") or "")
    if throttled("reset:%s" % request.remote_addr, 10, 900):
        return err("Terlalu banyak percobaan. Coba lagi nanti.", 429)
    if not 6 <= len(password) <= 128:
        return err("Kata sandi baru minimal 6 karakter.")
    if not token or len(token) > 200:
        return err("Tautan reset tidak valid atau sudah kedaluwarsa.", 400)

    row = db_one(
        "SELECT id, user_id FROM password_resets WHERE token_hash = %s AND expires_at > %s",
        (hash_token(token), utc_now_naive()),
    )
    if not row:
        return err("Tautan reset tidak valid atau sudah kedaluwarsa.", 400)

    db_exec("UPDATE users SET password_hash = %s WHERE id = %s", (generate_password_hash(password), row["user_id"]))
    db_exec("DELETE FROM password_resets WHERE user_id = %s", (row["user_id"],))
    session.clear()
    return jsonify({"ok": True, "message": "Kata sandi berhasil diperbarui. Silakan masuk dengan kata sandi baru."})


# ============================================================================
# 7. ROUTE PROFIL, PENGATURAN, KAMUS & RIWAYAT
# ============================================================================
@app.post("/api/user/character")
@login_required
def api_user_character():
    character = body().get("karakter")
    if character not in CHARACTERS:
        return err("Karakter harus 'raden' atau 'sekar'.")
    db_exec("UPDATE users SET karakter_favorit = %s WHERE id = %s", (character, current_user()["id"]))
    return jsonify({"ok": True, "karakter": character})


@app.put("/api/user/profile")
@login_required
def api_user_profile():
    data = body()
    user = current_user()
    name = norm_name(data.get("fullName"))
    role = data.get("role")
    character = data.get("favoriteCharacter")
    if not 2 <= len(name) <= 48:
        return err("Nama lengkap harus 2-48 karakter.")
    # Peran bawaan akun demo ("Teman Tuli / Teman Wicara") boleh dipertahankan apa adanya.
    if role not in ROLES and role != user["peran"]:
        return err("Peran tidak valid.")
    if character not in CHARACTERS:
        return err("Karakter tidak valid.")
    db_exec(
        "UPDATE users SET nama_lengkap = %s, peran = %s, karakter_favorit = %s WHERE id = %s",
        (name, role, character, user["id"]),
    )
    row = db_one("SELECT * FROM users WHERE id = %s", (user["id"],))
    return jsonify({"ok": True, "user": user_payload(row)})


@app.post("/api/user/password")
@login_required
def api_user_password():
    data = body()
    user = current_user()
    current, new = str(data.get("current") or ""), str(data.get("new") or "")
    key = "pwchange:%s" % user["id"]
    if locked_out(key, limit=5, window=900):
        return err("Terlalu banyak percobaan. Coba lagi dalam 15 menit.", 429)
    if not check_password_hash(user["password_hash"], current):
        _fails[key].append(time.time())
        return err("Kata sandi saat ini tidak sesuai.", 400)
    if not 6 <= len(new) <= 128:
        return err("Kata sandi baru minimal 6 karakter.")
    if new == current:
        return err("Kata sandi baru harus berbeda dari yang lama.")
    db_exec("UPDATE users SET password_hash = %s WHERE id = %s", (generate_password_hash(new), user["id"]))
    _fails.pop(key, None)
    return jsonify({"ok": True})


@app.delete("/api/user")
@login_required
def api_user_delete():
    db_exec("DELETE FROM users WHERE id = %s", (current_user()["id"],))  # riwayat ikut terhapus (CASCADE)
    session.clear()
    return jsonify({"ok": True})


@app.get("/api/settings")
@login_required
def api_settings_get():
    return jsonify({"ok": True, "settings": user_payload(current_user())["settings"]})


@app.put("/api/settings")
@login_required
def api_settings_put():
    user = current_user()
    merged = user_payload(user)["settings"]
    merged.update(clean_settings(body()))
    db_exec("UPDATE users SET pengaturan = %s WHERE id = %s", (json.dumps(merged), user["id"]))
    return jsonify({"ok": True, "settings": merged})


@app.get("/api/dictionary")
def api_dictionary():
    rows = db_all("SELECT kode_label, kata_tampil, kategori, panduan_gerakan FROM kamus_isyarat ORDER BY id")
    items = [
        {"kode": r["kode_label"], "kata": r["kata_tampil"], "kategori": r["kategori"], "panduan": r["panduan_gerakan"]}
        for r in rows
    ]
    return jsonify({"ok": True, "count": len(items), "items": items})


@app.get("/api/history")
@login_required
def api_history_get():
    rows = db_all(
        "SELECT id, mode_input AS mode, kalimat, akurasi, created_at FROM riwayat_terjemahan WHERE user_id = %s ORDER BY id DESC LIMIT %s",
        (current_user()["id"], HISTORY_LIMIT),
    )
    items = [
        {"id": r["id"], "mode": r["mode"], "mode_input": r["mode"], "kalimat": r["kalimat"], "akurasi": r["akurasi"], "createdAt": iso_utc(r["created_at"])}
        for r in rows
    ]
    return jsonify({"ok": True, "items": items})


@app.post("/api/history")
@login_required
def api_history_post():
    data = body()
    uid = current_user()["id"]
    mode = data.get("mode_input") or data.get("mode")
    mode = LEGACY_MODE_MAP.get(mode, mode)  # klien lama masih boleh mengirim nama mode lama
    sentence = str(data.get("kalimat") or "").strip()
    accuracy = data.get("akurasi")
    if mode not in MODES:
        return err("Mode riwayat tidak valid.")
    if not 1 <= len(sentence) <= 500:
        return err("Kalimat harus 1-500 karakter.")
    if accuracy is not None:
        if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 100:
            return err("Akurasi harus berupa angka 0-100.")
        accuracy = float(accuracy)

    new_id, _ = db_exec(
        "INSERT INTO riwayat_terjemahan (user_id, mode_input, kalimat, akurasi) VALUES (%s,%s,%s,%s)",
        (uid, mode, sentence, accuracy),
    )
    db_exec(
        "DELETE FROM riwayat_terjemahan WHERE user_id = %s AND id NOT IN "
        "(SELECT id FROM (SELECT id FROM riwayat_terjemahan WHERE user_id = %s ORDER BY id DESC LIMIT %s) AS keep_rows)",
        (uid, uid, HISTORY_LIMIT),
    )
    return jsonify({"ok": True, "id": new_id})


@app.delete("/api/history")
@login_required
def api_history_delete():
    _, count = db_exec("DELETE FROM riwayat_terjemahan WHERE user_id = %s", (current_user()["id"],))
    return jsonify({"ok": True, "deleted": count})


# ============================================================================
# 8. ROUTE PREDIKSI ISYARAT
# ============================================================================
@app.get("/api/model-status")
@app.get("/api/models/status")
def api_model_status():
    return jsonify({"ok": True, "active": MODEL is not None, "mode": "lstm" if MODEL is not None else "simulasi",
                    "classes": len(MODEL_LABELS), "threshold": CONF_THRESHOLD,
                    "letters_active": LETTER_MODEL is not None, "letter_classes": len(LETTER_LABELS),
                    "letter_threshold": LETTER_THRESHOLD,
                    "air_active": AIR_MODEL is not None, "air_classes": len(AIR_LABELS) if AIR_MODEL is not None else 0,
                    "air_threshold": AIR_THRESHOLD})


@app.post("/api/predict")
@app.post("/api/predict/word")
@login_required
def api_predict():
    user = current_user()
    data = body()
    if throttled("predict:%s" % user["id"], 150, 60):
        return err("Terlalu banyak permintaan prediksi.", 429)

    # Jalur demo: tombol Simulasi Gerakan Cepat. Tetap lewat server agar "Nama Saya" diganti nama pengguna.
    demo = data.get("demo_word")
    if demo is not None:
        word = resolve_word(str(demo), user)
        if not word:
            return err("Kosakata demo tidak dikenal.", 404)
        return jsonify({"ok": True, "word": word, "kode": str(demo), "confidence": 0.99,
                        "accepted": True, "source": "demo", "threshold": CONF_THRESHOLD})

    seq = parse_sequence(data.get("sequence"))
    if seq is None:
        return err("Urutan harus berupa %d frame x %d angka." % (SEQ_LEN, FEATURES))

    if MODEL is not None:
        source = "lstm"
        try:
            kode, confidence = predict_lstm(seq)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inferensi gagal: %s", exc)
            return err("Inferensi model gagal.", 500)
    else:
        source = "simulasi"
        kode, confidence = simulate_from_sequence(seq)

    accepted = bool(kode) and confidence >= CONF_THRESHOLD
    word = resolve_word(kode, user) if accepted else None
    if accepted and not word:
        accepted = False
    return jsonify({"ok": True, "word": word, "kode": kode if accepted else None,
                    "confidence": round(confidence, 4), "accepted": accepted,
                    "source": source, "threshold": CONF_THRESHOLD})


@app.post("/api/predict-letter")
@app.post("/api/predict/letter")
@login_required
def api_predict_letter():
    """Pengenalan huruf isyarat per frame (satu tangan). Klien mengirim 63 angka mentah MediaPipe."""
    user = current_user()
    data = body()
    if throttled("letter:%s" % user["id"], 900, 60):
        return err("Terlalu banyak permintaan prediksi huruf.", 429)

    demo = data.get("demo_letter")
    if demo is not None:
        letter = str(demo).strip().upper()
        if not re.fullmatch(r"[A-Z]", letter):
            return err("Huruf demo tidak valid.", 400)
        return jsonify({"ok": True, "letter": letter, "confidence": 0.99, "accepted": True,
                        "source": "demo", "threshold": LETTER_THRESHOLD})

    flat = parse_landmarks(data.get("landmarks") if data.get("landmarks") is not None else data.get("keypoints"))
    if flat is None:
        return err("Landmark harus berupa %d angka (21 titik x,y,z)." % LANDMARK_VALUES)

    if LETTER_MODEL is None:
        return jsonify({"ok": True, "letter": None, "confidence": 0.0, "accepted": False,
                        "source": "simulasi", "threshold": LETTER_THRESHOLD})

    feat = normalize_hand(flat)
    if feat is None:
        return jsonify({"ok": True, "letter": None, "confidence": 0.0, "accepted": False,
                        "source": "mlp", "threshold": LETTER_THRESHOLD})
    try:
        letter, confidence = predict_letter(feat)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inferensi huruf gagal: %s", exc)
        return err("Inferensi model huruf gagal.", 500)
    accepted = confidence >= LETTER_THRESHOLD
    return jsonify({"ok": True, "letter": letter if accepted else None, "confidence": round(confidence, 4),
                    "accepted": accepted, "source": "mlp", "threshold": LETTER_THRESHOLD})


@app.post("/api/predict/airwriting")
@login_required
def api_predict_airwriting():
    """Tulis Udara: klien mengirim goresan ujung telunjuk ('strokes') dan/atau citra kanvas ('image', data URL).
    Bila model CNN ada -> CNN 28x28; bila tidak -> tebakan kasar berbasis goresan."""
    user = current_user()
    data = body()
    if throttled("air:%s" % user["id"], 120, 60):
        return err("Terlalu banyak permintaan Tulis Udara.", 429)

    strokes = parse_strokes(data.get("strokes")) if data.get("strokes") is not None else None
    if data.get("strokes") is not None and strokes is None:
        return err("Format goresan tidak valid.")
    img = decode_data_url(data.get("image")) if data.get("image") is not None else None
    if data.get("image") is not None and img is None:
        return err("Citra kanvas tidak valid.")
    if strokes is None and img is None:
        return err("Sertakan 'strokes' atau 'image' dari kanvas Tulis Udara.")

    letter, conf, source = None, 0.0, "simulasi"
    if AIR_MODEL is not None:
        try:
            if img is None:
                img = render_strokes(strokes)
            arr = preprocess_air_image(img)
            if arr is None:
                return err("Kanvas kosong.")
            letter, conf = predict_air(arr)
            source = "cnn"
        except ImportError:
            return err("Pillow belum terpasang (pip install pillow).", 500)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inferensi CNN gagal: %s", exc)
            return err("Inferensi model CNN gagal.", 500)
        accepted = bool(letter) and conf >= AIR_THRESHOLD
    else:
        if strokes is not None:
            letter = heuristic_air_letter(strokes)
        conf = 0.5 if letter else 0.0
        accepted = bool(letter)
    return jsonify({"ok": True, "letter": letter if accepted else None, "confidence": round(conf, 4),
                    "accepted": accepted, "source": source, "threshold": AIR_THRESHOLD})


COMMON_WORDS = """
AKU ADIK AYAH IBU ANAK ANDA APA AYAM ADA AKAN ALAT ALAMAT AMAN ANGKA ARTI ATAS AYO BAIK BAJU BANTU BANYAK
BAGUS BAGAIMANA BAHASA BARU BARANG BASAH BAWA BELAJAR BELI BELUM BENAR BERAPA BERITA BERSAMA BESAR BESOK
BICARA BISA BOLEH BUKA BUKAN BUKU BULAN CARA CEPAT CERITA CINTA CUACA CUKUP DAFTAR DALAM DAN DAPAT DARI
DATANG DEKAT DENGAN DENGAR DEPAN DIA DIAM DINGIN DOA DOKTER DUA DUDUK DUNIA GAJI GAMBAR GARAM GELAS HARI
HARGA HARUS HATI HIDUP HUJAN IKAN INDAH INDONESIA INGAT INI ITU IZIN JALAN JANGAN JAUH JAWAB JELAS JUGA KABAR
KAKAK KAMAR KAMI KAMU KANAN KANTOR KARENA KATA KECIL KELUAR KELUARGA KELAS KENAPA KERJA KIRI KITA KOTA KOPI
LAGI LAGU LAIN LAMA LAPAR LEBIH LIHAT LUPA MAAF MAKAN MAKANAN MALAM MALU MAMPU MANA MANDI MANIS MANUSIA
MASIH MASUK MASAK MAU MEJA MEMBACA MENULIS MEREKA MINUM MINTA MOBIL MOHON MULAI MUDAH MURID NAMA NASI NEGARA
OBAT ORANG PAGI PAKAI PANAS PANDAI PANJANG PASAR PASTI PELAN PENTING PERGI PERLU PERMISI PESAN PIKIR PINTAR
PINTU POHON PULANG RAMAI RASA RUMAH SABAR SAHABAT SAKIT SALAH SALAM SAMA SAMPAI SANGAT SAUDARA SAYA SEBENTAR
SEDIKIT SEGERA SEHAT SEKALI SEKARANG SEKOLAH SELAMAT SELESAI SEMANGAT SEMUA SENANG SIANG SIAPA SISWA SUARA
SUDAH SUKA SUSAH SUSU TADI TAHU TAKUT TAMAN TANGAN TANYA TAPI TEMAN TEMPAT TENTANG TERIMA TERLALU TIDAK TIDUR
TIGA TOKO TOLONG TUA TULI TUNGGU UANG ULANG UNTUK WAKTU WANITA WARNA YAKIN YANG
""".split()


@app.get("/api/autocomplete")
@login_required
def api_autocomplete():
    """Saran kata untuk Perangkai Huruf Otomatis: riwayat pengguna > kamus isyarat > kosakata umum."""
    prefix = re.sub(r"[^A-Z]", "", str(request.args.get("prefix") or "").upper())[:24]
    if not prefix:
        return jsonify({"ok": True, "prefix": "", "suggestions": []})
    scored = {}

    def add(word, score):
        if word.startswith(prefix) and word != prefix and 2 <= len(word) <= 24:
            scored[word] = max(scored.get(word, 0), score)

    for r in db_all("SELECT kalimat FROM riwayat_terjemahan WHERE user_id = %s ORDER BY id DESC LIMIT 200",
                    (current_user()["id"],)):
        for w in re.findall(r"[A-Za-z]+", r["kalimat"]):
            add(w.upper(), 300)
    for entry in get_dictionary_map().values():
        for w in re.findall(r"[A-Za-z]+", entry["kata_tampil"]):
            add(w.upper(), 200)
    for w in COMMON_WORDS:
        add(w, 100)
    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
    return jsonify({"ok": True, "prefix": prefix, "suggestions": [w for w, _ in ranked[:6]]})


# ============================================================================
# 9. START
# ============================================================================
def bootstrap():
    try:
        init_database()
    except MySQLError as exc:
        print("\n[GAGAL] Tidak dapat terhubung ke MySQL: %s" % exc)
        print("Pastikan Laragon sudah 'Start All' dan MySQL aktif di port %s.\n" % DB_CONFIG["port"])
        sys.exit(1)
    load_model()
    load_letter_model()
    load_air_model()
    get_dictionary_map()


if os.getenv("WICARA_SKIP_BOOTSTRAP") != "1":
    bootstrap()


# ============================================================================
# 10. ANTARMUKA (SELURUH HTML/CSS/JS DIRENDER LEWAT render_template_string)
# ============================================================================
PAGE_HTML = r'''<!DOCTYPE html>
<html lang="id" class="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>WICARA — Jembatan Bahasa Isyarat &amp; Peraga Virtual</title>

  <!-- Tipografi Editorial Jawa Modern: Playfair Display, Plus Jakarta Sans & Noto Sans Javanese -->
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Javanese:wght@500;700&family=Playfair+Display:ital,wght@0,600;0,700;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />

  <!-- Tailwind CSS & Konfigurasi Palet Keraton Jawa Modern -->
  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          fontFamily: {
            serif: ['"Playfair Display"', 'Georgia', 'serif'],
            sans: ['"Plus Jakarta Sans"', 'sans-serif'],
            javanese: ['"Noto Sans Javanese"', 'sans-serif'],
          },
          colors: {
            nila: {
              950: '#09131F',
              900: '#102033',
              850: '#0D243C',
              800: '#16385C',
              700: '#1E4A78',
              200: '#223852',
              100: '#E6EEF6',
              50:  '#F2F6FA',
            },
            prada: {
              700: '#966810',
              600: '#B8811B',
              500: '#D99B26',
              400: '#E5A93B',
              200: '#F5D68E',
              100: '#FDF4DC',
            },
            lontar: {
              bg:     '#F7F4ED',
              card:   '#FFFDF9',
              border: '#E2D8C5',
              ink:    '#142230',
              muted:  '#4E5D6E',
              ivory:  '#F3EFE6',
            }
          }
        }
      }
    };
  </script>

  <style>
    /* ==========================================================================
       1. PALET KERTAS LONTAR, MALAM KERATON & MOTIF BATIK KAWUNG GEOMETRIS
       ========================================================================== */
    :root {
      --page-bg: #F7F4ED;
      --page-ink: #142230;
    }

    .dark {
      --page-bg: #09131F;
      --page-ink: #F3EFE6;
    }

    body {
      background-color: var(--page-bg);
      color: var(--page-ink);
      overflow-x: hidden;
    }

    /* Pola Geometris Batik Kawung Tipis untuk Header & Latar Aksen */
    .kawung-pattern {
      background-image: url("data:image/svg+xml,%3Csvg width='72' height='72' viewBox='0 0 72 72' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' stroke='%230D243C' stroke-width='1' stroke-opacity='0.045'%3E%3Cellipse cx='36' cy='18' rx='10' ry='17'/%3E%3Cellipse cx='36' cy='54' rx='10' ry='17'/%3E%3Cellipse cx='18' cy='36' rx='17' ry='10'/%3E%3Cellipse cx='54' cy='36' rx='17' ry='10'/%3E%3Ccircle cx='36' cy='36' r='3' fill='%23D99B26' fill-opacity='0.05' stroke='none'/%3E%3C/g%3E%3C/svg%3E");
    }

    .dark .kawung-pattern {
      background-image: url("data:image/svg+xml,%3Csvg width='72' height='72' viewBox='0 0 72 72' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' stroke='%23E5A93B' stroke-width='1' stroke-opacity='0.05'%3E%3Cellipse cx='36' cy='18' rx='10' ry='17'/%3E%3Cellipse cx='36' cy='54' rx='10' ry='17'/%3E%3Cellipse cx='18' cy='36' rx='17' ry='10'/%3E%3Cellipse cx='54' cy='36' rx='17' ry='10'/%3E%3Ccircle cx='36' cy='36' r='3' fill='%23E5A93B' fill-opacity='0.05' stroke='none'/%3E%3C/g%3E%3C/svg%3E");
    }

    /* Animasi Transisi Layar & Panel */
    @keyframes fadeSlideUp {
      from {
        opacity: 0;
        transform: translateY(8px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    .view-enter {
      animation: fadeSlideUp 0.28s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }

    /* Animasi Gelombang Suara saat TalkBack / Mikrofon Aktif */
    @keyframes audioBarBounce {
      0%, 100% { transform: scaleY(0.32); }
      50% { transform: scaleY(1); }
    }

    .audio-bar {
      transform-origin: center;
      animation: audioBarBounce 0.65s ease-in-out infinite;
    }
    .audio-bar:nth-child(2) { animation-delay: 0.14s; }
    .audio-bar:nth-child(3) { animation-delay: 0.28s; }
    .audio-bar:nth-child(4) { animation-delay: 0.16s; }

    .mirror-feed {
      transform: scaleX(-1);
    }

    /* Dukungan sentuh presisi untuk kanvas Tulis Udara (Air Writing) di Mobile & Tablet */
    #air-writing-canvas {
      touch-action: none;
    }

    /* Mode Kamera Layar Penuh (Responsif Mobile, Tablet & Desktop) */
    body.is-camera-fullscreen {
      overflow: hidden !important;
    }

    body.is-camera-fullscreen header,
    body.is-camera-fullscreen .mobile-bottom-dock {
      display: none !important;
    }

    body.is-camera-fullscreen #view-translator {
      animation: none !important;
      transform: none !important;
    }

    .camera-fullscreen-active {
      position: fixed !important;
      inset: 0 !important;
      z-index: 90 !important;
      width: 100vw !important;
      height: 100dvh !important;
      max-width: none !important;
      border-radius: 0 !important;
      border: none !important;
      margin: 0 !important;
      padding: 0 !important;
      background-color: #09131F !important;
      overflow: hidden !important;
    }

    .camera-fullscreen-active #translator-stage {
      position: absolute !important;
      inset: 0 !important;
      width: 100% !important;
      height: 100% !important;
      aspect-ratio: auto !important;
      border: none !important;
      border-radius: 0 !important;
    }

    .camera-fullscreen-active #cam-top-controls {
      position: absolute !important;
      top: max(0.75rem, env(safe-area-inset-top)) !important;
      left: 0.75rem !important;
      right: 0.75rem !important;
      z-index: 35 !important;
      margin: 0 !important;
    }

    .camera-fullscreen-active #cam-status-pill {
      background-color: rgba(9, 19, 31, 0.82) !important;
      border-color: rgba(217, 155, 38, 0.45) !important;
      backdrop-filter: blur(10px);
    }

    .camera-fullscreen-active #cam-status-label {
      color: #F3EFE6 !important;
    }

    .camera-fullscreen-active #cam-mode-switcher {
      position: absolute !important;
      top: calc(max(0.75rem, env(safe-area-inset-top)) + 3.1rem) !important;
      left: 50% !important;
      transform: translateX(-50%) !important;
      width: min(92vw, 440px) !important;
      z-index: 35 !important;
      margin: 0 !important;
      background-color: rgba(9, 19, 31, 0.84) !important;
      border-color: rgba(217, 155, 38, 0.45) !important;
      backdrop-filter: blur(12px);
    }

    .camera-fullscreen-active #cam-mode-switcher button:not(.bg-nila-850) {
      color: #CBD5E1 !important;
    }

    .camera-fullscreen-active #panel-mode-word,
    .camera-fullscreen-active #panel-mode-spell,
    .camera-fullscreen-active #panel-mode-air {
      display: none !important;
    }

    /* Safe-area padding untuk Bilah Navigasi Bawah di Mobile */
    .mobile-bottom-dock {
      padding-bottom: max(0.5rem, env(safe-area-inset-bottom));
    }

    /* Sembunyikan scrollbar tipis pada deretan chip horizontal mobile */
    .no-scrollbar::-webkit-scrollbar {
      display: none;
    }
    .no-scrollbar {
      -ms-overflow-style: none;
      scrollbar-width: none;
    }
  </style>
  <!-- MediaPipe Hands (ekstraksi 21 titik sendi tangan di browser) -->
  <script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/hands.js" crossorigin="anonymous" defer></script>
</head>
<body class="min-h-screen flex flex-col font-sans antialiased transition-colors duration-200 selection:bg-prada-500 selection:text-nila-950">

  <!-- ==========================================================================
       1. GERBANG OTENTIKASI (MASUK & BUAT AKUN)
       ========================================================================== -->
  <section id="auth-screen" class="kawung-pattern min-h-screen flex flex-col justify-between p-4 sm:p-6">
    <!-- Bar Atas: Pengaturan Mode Terang / Gelap -->
    <div class="max-w-5xl w-full mx-auto flex justify-end">
      <button type="button" onclick="toggleTheme()" class="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-lontar-card dark:bg-nila-900 border border-lontar-border dark:border-nila-200 text-xs font-semibold text-lontar-ink dark:text-lontar-ivory hover:border-prada-500 transition-colors" aria-label="Ganti mode tampilan">
        <svg class="w-4 h-4 text-nila-850 dark:hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
        </svg>
        <svg class="w-4 h-4 text-prada-400 hidden dark:block" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="4"/>
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>
        </svg>
        <span class="dark:hidden">Mode Gelap</span>
        <span class="hidden dark:inline">Mode Terang</span>
      </button>
    </div>

    <!-- Kartu Gerbang Masuk & Daftar -->
    <div class="view-enter max-w-4xl w-full mx-auto my-auto grid grid-cols-1 lg:grid-cols-12 bg-lontar-card dark:bg-nila-900 rounded-3xl border border-lontar-border dark:border-nila-200 shadow-xl overflow-hidden">

      <!-- Kolom Kiri (5 Kolom): Identitas Budaya Keraton Jawa -->
      <div class="lg:col-span-5 bg-nila-850 text-lontar-ivory p-8 sm:p-10 flex flex-col justify-between relative overflow-hidden border-b lg:border-b-0 lg:border-r border-prada-500/30">
        <!-- Ukiran Sudut Jawa -->
        <svg class="absolute top-4 left-4 w-9 h-9 text-prada-400/60 pointer-events-none" viewBox="0 0 36 36" fill="none">
          <path d="M2 26V9C2 5.134 5.134 2 9 2H26" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
          <path d="M7 18V10C7 8.343 8.343 7 10 7H18" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.75"/>
        </svg>
        <svg class="absolute bottom-4 right-4 w-9 h-9 text-prada-400/60 pointer-events-none" viewBox="0 0 36 36" fill="none">
          <path d="M34 10V27C34 30.866 30.866 34 27 34H10" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
          <path d="M29 18V26C29 27.657 27.657 29 26 29H18" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.75"/>
        </svg>

        <div class="flex flex-col items-center text-center my-auto py-4">
          <!-- Emblem Gunungan Wayang -->
          <div class="w-24 h-28 mb-5 flex items-center justify-center">
            <svg viewBox="0 0 120 140" class="w-full h-full" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M60 8C60 8 24 44 19 85C16.5 104 26 118 39 122H81C94 118 103.5 104 101 85C96 44 60 8 60 8Z" fill="#16385C" stroke="#E5A93B" stroke-width="2" stroke-linejoin="round"/>
              <path d="M60 18C60 18 31 49 27 84C25 99 32 110 43 114H77C88 110 95 99 93 84C89 49 60 18 60 18Z" stroke="#D99B26" stroke-width="1.2" opacity="0.8"/>
              <path d="M60 28V122" stroke="#E5A93B" stroke-width="1.8" stroke-linecap="round"/>
              <path d="M60 48C50 48 44 42 44 35" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M60 48C70 48 76 42 76 35" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M60 68C45 68 38 60 38 51" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M60 68C75 68 82 60 82 51" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M60 88C43 88 34 79 34 69" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <path d="M60 88C77 88 86 79 86 69" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
              <circle cx="60" cy="26" r="3" fill="#E5A93B"/>
              <rect x="30" y="122" width="60" height="4" rx="2" fill="#D99B26"/>
              <rect x="22" y="129" width="76" height="3.5" rx="1.75" fill="#E5A93B"/>
            </svg>
          </div>

          <p class="font-javanese text-2xl text-prada-400 tracking-wider mb-1">
            ꦮꦶꦕꦫ
          </p>
          <h1 class="font-serif text-4xl font-bold tracking-tight text-white">
            WICARA
          </h1>
          <p class="text-xs uppercase tracking-[0.2em] text-prada-200 mt-1.5 font-semibold">
            Jembatan Isyarat &amp; Wicara
          </p>
        </div>

        <div class="pt-5 border-t border-prada-500/25 text-center">
          <p class="font-serif italic text-base text-lontar-ivory/95 leading-relaxed">
            "Menyambung rasa lewat gerak dan suara dalam harmoni."
          </p>
          <p class="text-xs text-slate-300/85 mt-2 leading-relaxed">
            Ruang komunikasi dua arah antara Teman Tuli, Teman Wicara, dan masyarakat umum.
          </p>
        </div>
      </div>

      <!-- Kolom Kanan (7 Kolom): Tab Masuk & Buat Akun -->
      <div class="lg:col-span-7 p-7 sm:p-10 flex flex-col justify-center">
        <!-- Switcher Tab -->
        <div id="auth-tab-switcher" class="inline-flex self-start p-1 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 mb-6" role="tablist">
          <button id="auth-tab-login" type="button" onclick="switchAuthTab('login')" role="tab" aria-selected="true" class="px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs">
            Masuk
          </button>
          <button id="auth-tab-register" type="button" onclick="switchAuthTab('register')" role="tab" aria-selected="false" class="px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white">
            Buat Akun
          </button>
        </div>

        <!-- Pesan Validasi -->
        <div id="auth-feedback" class="hidden mb-4 px-4 py-3 rounded-xl text-xs font-medium border"></div>

        <!-- FORM 1: MASUK -->
        <form id="form-login" onsubmit="handleLogin(event)" class="space-y-4">
          <div>
            <h2 class="font-serif text-3xl font-bold text-lontar-ink dark:text-lontar-ivory">
              Selamat Datang
            </h2>
            <p class="text-xs sm:text-sm text-lontar-muted dark:text-slate-300 mt-1">
              Masuk untuk mulai menerjemahkan isyarat maupun memeragakan pesan balasan.
            </p>
          </div>

          <div>
            <label for="login-email" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">
              Email
            </label>
            <input
              id="login-email"
              type="email"
              required
              placeholder="pengguna@wicara.id"
              class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
            />
          </div>

          <div>
            <label for="login-password" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">
              Kata Sandi
            </label>
            <div class="relative">
              <input
                id="login-password"
                type="password"
                required
                placeholder="Masukkan kata sandi"
                class="w-full px-4 py-3 pr-11 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
              />
              <button type="button" onclick="togglePasswordVisibility('login-password', this)" class="absolute right-3 top-1/2 -translate-y-1/2 p-1 text-lontar-muted hover:text-lontar-ink dark:text-slate-400 dark:hover:text-white" aria-label="Tampilkan kata sandi">
                <svg class="w-4 h-4 icon-eye-open" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
                  <circle cx="12" cy="12" r="3"/>
                </svg>
                <svg class="w-4 h-4 icon-eye-closed hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/>
                  <path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/>
                  <path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/>
                  <line x1="2" y1="2" x2="22" y2="22"/>
                </svg>
              </button>
            </div>
          </div>

          <div class="flex justify-end -mt-1">
            <button type="button" onclick="showForgotForm()" class="text-xs font-semibold text-prada-700 dark:text-prada-400 hover:underline">Lupa kata sandi?</button>
          </div>
          <div class="pt-1 space-y-2.5">
            <button type="submit" class="w-full py-3.5 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs flex items-center justify-center gap-2 transition-colors">
              <span>Masuk</span>
              <svg class="w-4 h-4 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M5 12h14"/>
                <path d="m12 5 7 7-7 7"/>
              </svg>
            </button>
          </div>
        </form>

        <!-- FORM 3: LUPA KATA SANDI -->
        <div id="form-forgot" class="hidden space-y-4">
          <div>
            <span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Pemulihan Akun</span>
            <h2 class="font-serif text-3xl font-bold text-lontar-ink dark:text-lontar-ivory">Lupa Kata Sandi</h2>
            <p id="forgot-subtitle" class="text-xs sm:text-sm text-lontar-muted dark:text-slate-300 mt-1">Masukkan email akun Anda untuk mengatur ulang kata sandi.</p>
          </div>

          <form id="forgot-step-1" onsubmit="handleForgotRequest(event)" class="space-y-4">
            <div>
              <label for="forgot-email" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Email Terdaftar</label>
              <input id="forgot-email" type="email" required placeholder="nama@email.com" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
            </div>
            <button type="submit" class="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs inline-flex items-center justify-center gap-2 transition-colors">Lanjutkan</button>
          </form>

          <form id="forgot-step-2" onsubmit="handleForgotReset(event)" class="hidden space-y-4">
            <div>
              <label for="forgot-new-password" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Kata Sandi Baru</label>
              <input id="forgot-new-password" type="password" required minlength="6" placeholder="Minimal 6 karakter" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
            </div>
            <div>
              <label for="forgot-confirm-password" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Ulangi Kata Sandi Baru</label>
              <input id="forgot-confirm-password" type="password" required minlength="6" placeholder="Ketik ulang kata sandi" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
            </div>
            <button type="submit" class="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs inline-flex items-center justify-center gap-2 transition-colors">Simpan Kata Sandi Baru</button>
          </form>

          <button type="button" onclick="switchAuthTab('login')" class="inline-flex items-center gap-1.5 text-xs font-semibold text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white">
            <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5"/><path d="m12 19-7-7 7-7"/></svg>
            <span>Kembali ke Masuk</span>
          </button>
        </div>

        <!-- FORM 2: BUAT AKUN -->
        <form id="form-register" onsubmit="handleRegister(event)" class="hidden space-y-3.5">
          <div>
            <h2 class="font-serif text-3xl font-bold text-lontar-ink dark:text-lontar-ivory">
              Buat Akun Baru
            </h2>
            <p class="text-xs sm:text-sm text-lontar-muted dark:text-slate-300 mt-1">
              Lengkapi data diri untuk menyesuaikan sapaan nama Anda saat berkomunikasi.
            </p>
          </div>

          <div>
            <label for="reg-fullname" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1">
              Nama Lengkap
            </label>
            <input
              id="reg-fullname"
              type="text"
              required
              maxlength="48"
              placeholder="Contoh: Bagas Santoso"
              class="w-full px-4 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
            />
          </div>

          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label for="reg-email" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1">
                Email
              </label>
              <input
                id="reg-email"
                type="email"
                required
                placeholder="nama@email.com"
                class="w-full px-4 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
              />
            </div>

            <div>
              <label for="reg-role" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1">
                Peran Pengguna
              </label>
              <select
                id="reg-role"
                class="w-full px-3.5 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
              >
                <option value="Teman Tuli">Teman Tuli</option>
                <option value="Teman Wicara">Teman Wicara</option>
                <option value="Pendamping / Keluarga">Pendamping / Keluarga</option>
                <option value="Umum">Umum</option>
              </select>
            </div>
          </div>

          <div>
            <span class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">
              Karakter Peraga Favorit
            </span>
            <div class="grid grid-cols-2 gap-2.5">
              <label class="cursor-pointer">
                <input type="radio" name="reg-character" value="raden" checked class="sr-only peer" />
                <div class="px-3.5 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 peer-checked:border-prada-500 peer-checked:bg-prada-100/70 dark:peer-checked:bg-prada-500/15 flex items-center gap-2.5 transition-colors">
                  <span class="w-7 h-7 rounded-lg bg-nila-850 text-prada-400 text-xs font-bold flex items-center justify-center shrink-0">R</span>
                  <div class="leading-tight">
                    <p class="text-xs font-bold text-lontar-ink dark:text-lontar-ivory">Raden</p>
                    <p class="text-[10px] text-lontar-muted dark:text-slate-400">Blangkon &amp; Surjan</p>
                  </div>
                </div>
              </label>

              <label class="cursor-pointer">
                <input type="radio" name="reg-character" value="sekar" class="sr-only peer" />
                <div class="px-3.5 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 peer-checked:border-prada-500 peer-checked:bg-prada-100/70 dark:peer-checked:bg-prada-500/15 flex items-center gap-2.5 transition-colors">
                  <span class="w-7 h-7 rounded-lg bg-nila-850 text-prada-400 text-xs font-bold flex items-center justify-center shrink-0">S</span>
                  <div class="leading-tight">
                    <p class="text-xs font-bold text-lontar-ink dark:text-lontar-ivory">Sekar</p>
                    <p class="text-[10px] text-lontar-muted dark:text-slate-400">Hijab &amp; Kebaya</p>
                  </div>
                </div>
              </label>
            </div>
          </div>

          <div>
            <label for="reg-password" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1">
              Kata Sandi
            </label>
            <div class="relative">
              <input
                id="reg-password"
                type="password"
                required
                minlength="6"
                placeholder="Minimal 6 karakter"
                class="w-full px-4 py-2.5 pr-11 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
              />
              <button type="button" onclick="togglePasswordVisibility('reg-password', this)" class="absolute right-3 top-1/2 -translate-y-1/2 p-1 text-lontar-muted hover:text-lontar-ink dark:text-slate-400" aria-label="Tampilkan kata sandi">
                <svg class="w-4 h-4 icon-eye-open" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
                  <circle cx="12" cy="12" r="3"/>
                </svg>
                <svg class="w-4 h-4 icon-eye-closed hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/>
                  <path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/>
                  <path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/>
                  <line x1="2" y1="2" x2="22" y2="22"/>
                </svg>
              </button>
            </div>
          </div>

          <button type="submit" class="w-full py-3.5 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs flex items-center justify-center gap-2 transition-colors mt-1">
            <span>Daftar &amp; Masuk</span>
            <svg class="w-4 h-4 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M5 12h14"/>
              <path d="m12 5 7 7-7 7"/>
            </svg>
          </button>
        </form>
      </div>

    </div>

    <div class="max-w-5xl w-full mx-auto text-center text-[11px] text-lontar-muted dark:text-slate-400 pt-3">
      WICARA — Jembatan Komunikasi Bahasa Isyarat &amp; Wicara
    </div>
  </section>

  <!-- ==========================================================================
       2. APLIKASI UTAMA WICARA (SETELAH LOGIN)
       ========================================================================== -->
  <div id="main-app-shell" class="hidden flex-1 flex flex-col">

    <!-- Header Navigasi Utama dengan Motif Kawung Tipis -->
    <header class="kawung-pattern sticky top-0 z-30 bg-lontar-card/95 dark:bg-nila-900/95 backdrop-blur-md border-b border-lontar-border dark:border-nila-200">
      <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3">
        <div class="flex flex-wrap items-center justify-between gap-3">

          <!-- Logo Gunungan + WICARA + Aksara Jawa -->
          <div class="flex items-center gap-3">
            <div class="w-10 h-10 rounded-xl bg-nila-850 border border-prada-500/60 p-1.5 flex items-center justify-center shrink-0">
              <svg viewBox="0 0 60 70" class="w-full h-full" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M30 4C30 4 12 22 9 43C7.8 53 13 60 20 62H40C47 60 52.2 53 51 43C48 22 30 4 30 4Z" fill="#16385C" stroke="#E5A93B" stroke-width="2.2"/>
                <path d="M30 14V62" stroke="#E5A93B" stroke-width="1.75" stroke-linecap="round"/>
                <path d="M30 28C23 28 19 24 19 19" stroke="#E5A93B" stroke-width="1.5" stroke-linecap="round"/>
                <path d="M30 28C37 28 41 24 41 19" stroke="#E5A93B" stroke-width="1.5" stroke-linecap="round"/>
                <path d="M30 42C21 42 16 37 16 31" stroke="#E5A93B" stroke-width="1.5" stroke-linecap="round"/>
                <path d="M30 42C39 42 44 37 44 31" stroke="#E5A93B" stroke-width="1.5" stroke-linecap="round"/>
                <path d="M14 66H46" stroke="#D99B26" stroke-width="2.2" stroke-linecap="round"/>
              </svg>
            </div>
            <div>
              <div class="flex items-center gap-2">
                <span class="font-serif text-2xl font-bold tracking-tight text-nila-850 dark:text-white leading-none">WICARA</span>
                <span class="font-javanese text-xs font-bold text-prada-700 dark:text-prada-400 bg-prada-100 dark:bg-prada-500/15 px-2 py-0.5 rounded-md border border-prada-500/35">
                  ꦮꦶꦕꦫ
                </span>
              </div>
              <p class="text-[11px] text-lontar-muted dark:text-slate-400 hidden sm:block mt-0.5">
                Komunikasi Dua Arah Bahasa Isyarat &amp; Peraga Virtual
              </p>
            </div>
          </div>

          <!-- 3 Tab Navigasi Utama -->
          <nav class="order-3 lg:order-2 w-full lg:w-auto grid grid-cols-3 gap-1 bg-lontar-bg dark:bg-nila-950 p-1 rounded-xl border border-lontar-border dark:border-nila-200" aria-label="Menu Utama">
            <button id="nav-tab-translator" type="button" onclick="switchAppTab('translator')" class="px-2.5 sm:px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs">
              Penerjemah Isyarat
            </button>
            <button id="nav-tab-avatar" type="button" onclick="switchAppTab('avatar')" class="px-2.5 sm:px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white">
              Peraga Isyarat (Balas Pesan)
            </button>
            <button id="nav-tab-dictionary" type="button" onclick="switchAppTab('dictionary')" class="px-2.5 sm:px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white inline-flex items-center justify-center gap-1.5">
              <span>Kamus &amp; Riwayat</span>
              <span id="history-count-badge" class="text-[11px] px-1.5 py-0.2 rounded-full bg-prada-500 text-nila-950 font-bold">0</span>
            </button>
          </nav>

          <!-- Profil Pengguna Aktif, Ubah Tema & Keluar -->
          <div class="order-2 lg:order-3 flex items-center gap-2">
            <div role="button" tabindex="0" onclick="switchAppTab('profile')" onkeydown="if(event.key==='Enter')switchAppTab('profile')" title="Buka profil" class="cursor-pointer flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 hover:border-prada-500 transition-colors">
              <div id="user-initial-circle" class="w-7 h-7 rounded-lg bg-nila-850 text-prada-400 text-xs font-bold flex items-center justify-center shrink-0">
                D
              </div>
              <div class="leading-tight">
                <p id="header-user-name" class="text-xs font-semibold text-lontar-ink dark:text-lontar-ivory max-w-[120px] truncate">
                  Dimas
                </p>
                <p id="header-user-role" class="text-[10px] font-medium text-prada-700 dark:text-prada-400 max-w-[130px] truncate">
                  Teman Tuli / Teman Wicara
                </p>
              </div>
            </div>

            <button type="button" onclick="switchAppTab('settings')" class="p-2.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-lontar-ink dark:text-prada-400 hover:border-prada-500 transition-colors" title="Pengaturan" aria-label="Pengaturan">
              <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            </button>

            <button type="button" onclick="toggleTheme()" class="p-2.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-lontar-ink dark:text-prada-400 hover:border-prada-500 transition-colors" title="Ganti mode tampilan" aria-label="Ganti mode tampilan">
              <svg class="w-4 h-4 dark:hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
              </svg>
              <svg class="w-4 h-4 hidden dark:block" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="4"/>
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>
              </svg>
            </button>

            <button type="button" onclick="handleLogout()" class="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl text-xs font-semibold bg-lontar-card dark:bg-nila-950 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-lontar-ink dark:text-lontar-ivory hover:text-rose-700 dark:hover:text-rose-300 border border-lontar-border dark:border-nila-200 transition-colors" title="Keluar dari akun">
              <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>
                <polyline points="16 17 21 12 16 7"/>
                <line x1="21" y1="12" x2="9" y2="12"/>
              </svg>
              <span class="hidden sm:inline">Keluar</span>
            </button>
          </div>

        </div>
      </div>
    </header>

    <!-- ========================================================================
         KONTEN UTAMA (3 TAB)
         ======================================================================== -->
    <main class="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">

      <!-- ----------------------------------------------------------------------
           TAB 1: PENERJEMAH ISYARAT (GERAKAN TANGAN KE TEKS & SUARA)
           ---------------------------------------------------------------------- -->
      <section id="view-translator" class="view-enter grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 items-start">

        <!-- Kolom Kiri (7 Kolom): Panggung Kamera 3 Mode & Panel Interaksi (Mendukung Layar Penuh) -->
        <div id="translator-camera-card" class="lg:col-span-7 bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-3.5 sm:p-5 shadow-xs transition-all">
          <!-- Bar Atas: Status Kamera + Tombol Layar Penuh + Tombol Nyalakan Kamera -->
          <div id="cam-top-controls" class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div class="flex flex-wrap items-center gap-2">
            <div id="cam-status-pill" class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200">
              <span id="cam-status-dot" class="w-2 h-2 rounded-full bg-prada-500"></span>
              <span id="cam-status-label" class="text-xs font-semibold text-lontar-ink dark:text-lontar-ivory">
                Kamera Siaga
              </span>
            </div>
              <span id="model-badge" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold border">Mode Simulasi</span>
            </div>

            <div class="flex items-center gap-2">
              <button id="btn-cam-fullscreen" type="button" onclick="toggleCameraFullscreen()" class="min-h-[40px] inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:border-prada-500 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors" title="Perbesar kamera ke layar penuh" aria-label="Perbesar kamera ke layar penuh">
                <svg id="icon-cam-expand" class="w-4 h-4 text-nila-850 dark:text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="15 3 21 3 21 9"/>
                  <polyline points="9 21 3 21 3 15"/>
                  <line x1="21" y1="3" x2="14" y2="10"/>
                  <line x1="3" y1="21" x2="10" y2="14"/>
                </svg>
                <svg id="icon-cam-compress" class="w-4 h-4 text-prada-400 hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="4 14 10 14 10 20"/>
                  <polyline points="20 10 14 10 14 4"/>
                  <line x1="14" y1="10" x2="21" y2="3"/>
                  <line x1="3" y1="21" x2="10" y2="14"/>
                </svg>
                <span id="btn-cam-fullscreen-text">Layar Penuh</span>
              </button>

              <button type="button" onclick="toggleTranslatorCamera()" class="min-h-[40px] inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 transition-colors">
                <svg class="w-4 h-4 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/>
                  <circle cx="12" cy="13" r="3"/>
                </svg>
                <span id="btn-cam-toggle-text">Nyalakan Kamera</span>
              </button>
            </div>
          </div>

          <!-- Sakelar 3 Mode Input Kamera: Isyarat Kata | Eja Jari A-Z | Tulis Udara -->
          <div id="cam-mode-switcher" class="grid grid-cols-3 gap-1 p-1 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 mb-3" role="tablist" aria-label="Mode Input Kamera">
            <button id="cam-mode-btn-word" type="button" onclick="switchCameraInputMode('word')" class="min-h-[38px] px-2 py-1.5 rounded-lg text-[11px] sm:text-xs font-bold transition-all bg-nila-850 text-white shadow-xs">
              Isyarat Kata
            </button>
            <button id="cam-mode-btn-spell" type="button" onclick="switchCameraInputMode('spell')" class="min-h-[38px] px-2 py-1.5 rounded-lg text-[11px] sm:text-xs font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white">
              Eja Jari A–Z
            </button>
            <button id="cam-mode-btn-air" type="button" onclick="switchCameraInputMode('air')" class="min-h-[38px] px-2 py-1.5 rounded-lg text-[11px] sm:text-xs font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white">
              Tulis Udara
            </button>
          </div>

          <!-- Layar Bingkai Kamera & Kanvas Tulis Udara -->
          <div id="translator-stage" class="relative w-full aspect-[4/3] sm:aspect-video rounded-2xl overflow-hidden bg-nila-950 border-2 border-nila-850 dark:border-prada-500/70">
            <video id="translator-video" autoplay playsinline muted class="hidden absolute inset-0 w-full h-full object-cover mirror-feed"></video>
            <canvas id="translator-canvas" class="absolute inset-0 w-full h-full pointer-events-none z-10"></canvas>
            <canvas id="air-writing-canvas" class="hidden absolute inset-0 w-full h-full z-20 cursor-crosshair"></canvas>

            <!-- 4 Ukiran Sudut Jawa -->
            <svg class="absolute top-2.5 left-2.5 w-8 h-8 text-prada-400/75 pointer-events-none z-20" viewBox="0 0 36 36" fill="none">
              <path d="M2 26V9C2 5.134 5.134 2 9 2H26" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="9" cy="9" r="1.8" fill="currentColor"/>
            </svg>
            <svg class="absolute top-2.5 right-2.5 w-8 h-8 text-prada-400/75 pointer-events-none z-20" viewBox="0 0 36 36" fill="none">
              <path d="M34 26V9C34 5.134 30.866 2 27 2H10" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="27" cy="9" r="1.8" fill="currentColor"/>
            </svg>
            <svg class="absolute bottom-2.5 left-2.5 w-8 h-8 text-prada-400/75 pointer-events-none z-20" viewBox="0 0 36 36" fill="none">
              <path d="M2 10V27C2 30.866 5.134 34 9 34H26" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="9" cy="27" r="1.8" fill="currentColor"/>
            </svg>
            <svg class="absolute bottom-2.5 right-2.5 w-8 h-8 text-prada-400/75 pointer-events-none z-20" viewBox="0 0 36 36" fill="none">
              <path d="M34 10V27C34 30.866 30.866 34 27 34H10" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="27" cy="27" r="1.8" fill="currentColor"/>
            </svg>

            <!-- Kartu Siaga di Tengah Layar -->
            <div id="translator-standby-card" class="absolute inset-0 flex flex-col items-center justify-center p-5 text-center pointer-events-none z-10">
              <div class="w-12 h-12 rounded-2xl bg-nila-850/90 border border-prada-500/50 flex items-center justify-center mb-2.5 text-prada-400">
                <svg class="w-6 h-6" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M18 11V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v0"/>
                  <path d="M14 10V4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v2"/>
                  <path d="M10 10.5V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v8"/>
                  <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>
                </svg>
              </div>
              <p class="font-serif text-base sm:text-lg font-bold text-white">
                Panggung Deteksi Isyarat
              </p>
              <p class="text-[11px] sm:text-xs text-slate-300 max-w-xs mt-1 leading-relaxed">
                Nyalakan kamera atau pilih simulasi gerakan, ejaan jari, maupun tulis udara di bawah.
              </p>
            </div>

            <!-- Badge Gerakan / Huruf Terdeteksi -->
            <div id="translator-active-pill" class="hidden absolute bottom-3 left-1/2 -translate-x-1/2 bg-nila-950/92 border border-prada-400/75 px-4 py-1.5 rounded-full items-center gap-2 z-20 whitespace-nowrap">
              <span class="w-2 h-2 rounded-full bg-prada-400"></span>
              <span id="translator-active-text" class="text-xs font-semibold text-prada-200">Terdeteksi: Halo</span>
            </div>

            <!-- HUD Melayang Bawah saat Kamera Layar Penuh (Tidak Menutupi Tengah Kamera) -->
            <div id="fullscreen-live-hud" class="hidden absolute bottom-3 sm:bottom-5 left-1/2 -translate-x-1/2 w-[94%] max-w-2xl bg-nila-950/90 backdrop-blur-md border border-prada-500/55 rounded-2xl px-3.5 py-3 z-30 shadow-xl space-y-2">
              <div class="flex items-center justify-between gap-2">
                <span class="text-[10px] font-bold uppercase tracking-wider text-prada-400">
                  Hasil &amp; Perangkai Kata
                </span>
                <div class="flex items-center gap-1.5">
                  <button id="fs-btn-commit-word" type="button" onclick="commitAssembledWord()" class="hidden px-2.5 py-1 rounded-lg text-[11px] font-bold bg-prada-500 text-nila-950">
                    Kunci Kata
                  </button>
                  <button type="button" onclick="speakTranslatedSentence()" class="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40">
                    Ucapkan
                  </button>
                  <button type="button" onclick="clearTranslatedSentence()" class="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-nila-900 hover:bg-rose-950 text-slate-200 border border-slate-700">
                    Hapus
                  </button>
                </div>
              </div>
              <div id="fs-hud-spelling-row" class="hidden items-center gap-1.5 text-xs font-bold text-prada-300">
                <span>Merangkai:</span>
                <span id="fs-hud-spelling-word" class="px-2 py-0.5 rounded-md bg-prada-500/20 border border-prada-400/50 text-prada-200 tracking-wider"></span>
              </div>
              <p id="fs-hud-sentence-text" class="text-xs sm:text-sm font-semibold text-white truncate">
                Belum ada kata terkunci.
              </p>
              <!-- Strip Aksi Cepat Sesuai Mode Input Aktif -->
              <div id="fs-quick-strip" class="pt-1.5 border-t border-prada-500/20 flex items-center gap-1.5 overflow-x-auto no-scrollbar">
                <!-- Diisi dinamis oleh JS -->
              </div>
            </div>
          </div>

          <!-- Panel 1: Simulasi Gerakan Kata Sehari-hari -->
          <div id="panel-mode-word" class="mt-4 pt-4 border-t border-lontar-border dark:border-nila-200">
            <div class="flex items-center justify-between gap-2 mb-2.5">
              <span class="text-[11px] font-bold uppercase tracking-wider text-lontar-muted dark:text-slate-400">
                Simulasi Gerakan Kata Sehari-hari
              </span>
              <span class="text-[11px] font-medium text-prada-700 dark:text-prada-400">
                Ketuk untuk menyusun kata
              </span>
            </div>
            <div id="quick-sign-grid" class="grid grid-cols-2 sm:grid-cols-5 gap-2">
              <!-- Diisi dinamis oleh JS -->
            </div>
          </div>

          <!-- Panel 2: Eja Jari A-Z -->
          <div id="panel-mode-spell" class="hidden mt-4 pt-4 border-t border-lontar-border dark:border-nila-200 space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span class="text-[11px] font-bold uppercase tracking-wider text-lontar-muted dark:text-slate-400">
                Papan Eja Jari Abjad A–Z
              </span>
              <span class="text-[11px] font-medium text-prada-700 dark:text-prada-400">
                Ketuk huruf untuk merangkai kata
              </span>
            </div>
            <p id="letter-live" class="text-xs text-lontar-muted dark:text-slate-300">Tahan satu huruf isyarat sekitar 1 detik di depan kamera.</p>
            <div id="fingerspell-keypad-grid" class="grid grid-cols-7 sm:grid-cols-9 gap-1.5">
              <!-- Diisi dinamis oleh JS -->
            </div>
          </div>

          <!-- Panel 3: Tulis Udara (Air Writing) -->
          <div id="panel-mode-air" class="hidden mt-4 pt-4 border-t border-lontar-border dark:border-nila-200 space-y-3">
            <div>
              <span class="text-[11px] font-bold uppercase tracking-wider text-lontar-muted dark:text-slate-400">
                Kanvas Tulis Udara (Air Writing)
              </span>
              <p class="text-xs text-lontar-muted dark:text-slate-300 mt-0.5">
                Nyalakan kamera, acungkan telunjuk (jari lain mengepal) lalu tulis huruf di udara; angkat/kepalkan tangan untuk berhenti. Mouse atau jari di layar juga bisa. Huruf dikenali otomatis setelah 1 detik.
              </p>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              <button type="button" onclick="recognizeAirWritingStroke()" class="min-h-[38px] px-3.5 py-2 rounded-xl text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 transition-colors">
                Kenali Goresan Sekarang
              </button>
              <button type="button" onclick="clearAirWritingCanvas()" class="min-h-[38px] px-3.5 py-2 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors">
                Hapus Goresan
              </button>
            </div>
          </div>
        </div>

        <!-- Kolom Kanan (5 Kolom): Perangkai Huruf Otomatis & Rangkaian Kalimat TalkBack -->
        <div class="lg:col-span-5 space-y-4 sm:space-y-5">

          <!-- Kartu 1: Perangkai Huruf Otomatis (Auto-Word Assembler) -->
          <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-4 sm:p-5 shadow-xs space-y-3">
            <div class="flex items-center justify-between gap-2">
              <div>
                <span class="text-[10px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">
                  Penyambung Ejaan
                </span>
                <h2 class="font-serif text-lg sm:text-xl font-bold text-lontar-ink dark:text-lontar-ivory">
                  Perangkai Satu Kata
                </h2>
              </div>
              <span id="assembler-timer-label" class="text-[11px] font-semibold px-2.5 py-1 rounded-full bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-lontar-muted dark:text-slate-300">
                Siaga Ejaan
              </span>
            </div>

            <!-- Bilah Hitung Mundur Pengunci Kata -->
            <div class="w-full h-1.5 rounded-full bg-lontar-bg dark:bg-nila-950 overflow-hidden border border-lontar-border/60 dark:border-nila-200/60">
              <div id="assembler-countdown-bar" class="h-full bg-prada-500 transition-all duration-75" style="width: 0%;"></div>
            </div>

            <!-- Wadah Huruf yang Sedang Dirangkai -->
            <div id="assembler-tiles-box" class="min-h-[54px] p-2.5 rounded-xl bg-lontar-bg/80 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 flex flex-wrap items-center gap-1.5">
              <span class="text-xs text-lontar-muted dark:text-slate-400 px-1">
                Huruf dari Eja Jari atau Tulis Udara akan dirangkai menjadi satu kata utuh di sini.
              </span>
            </div>

            <!-- Saran Kata Cerdas (Autocomplete) -->
            <div id="assembler-suggestions-row" class="hidden items-center gap-2 overflow-x-auto no-scrollbar pt-0.5">
              <span class="text-[11px] font-bold text-lontar-muted dark:text-slate-400 shrink-0">Saran:</span>
              <div id="assembler-suggestions-list" class="flex items-center gap-1.5"></div>
            </div>

            <!-- Tombol Kendali Perangkai Kata -->
            <div id="assembler-actions-row" class="hidden grid grid-cols-2 gap-2 pt-1">
              <button type="button" onclick="commitAssembledWord()" class="min-h-[38px] px-3 py-2 rounded-xl text-xs font-bold bg-prada-500 hover:bg-prada-400 text-nila-950 transition-colors">
                Kunci Jadi Kata
              </button>
              <button type="button" onclick="backspaceAssemblerLetter()" class="min-h-[38px] px-3 py-2 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors">
                Hapus 1 Huruf
              </button>
            </div>
          </div>

          <!-- Kartu 2: Rangkaian Kalimat & Suara Otomatis (TalkBack) -->
          <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-4 sm:p-5 shadow-xs space-y-4">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span class="text-[10px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">
                  Isyarat ke Suara
                </span>
                <h2 class="font-serif text-lg sm:text-xl font-bold text-lontar-ink dark:text-lontar-ivory">
                  Rangkaian Kalimat
                </h2>
              </div>

              <!-- Sakelar Suara Otomatis (TalkBack) -->
              <label class="inline-flex items-center gap-2 cursor-pointer select-none px-3 py-1.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200">
                <input id="switch-auto-talkback" type="checkbox" checked onchange="toggleAutoTalkback()" class="sr-only peer" />
                <div class="relative w-9 h-5 bg-slate-300 dark:bg-slate-700 rounded-full peer peer-checked:bg-prada-500 after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:after:translate-x-4"></div>
                <span class="text-[11px] font-semibold text-lontar-ink dark:text-lontar-ivory">Suara Otomatis</span>
              </label>
            </div>

            <div id="talkback-wave-badge" class="hidden items-center gap-2 px-3 py-1 rounded-full bg-prada-100 dark:bg-prada-500/15 border border-prada-500/40 w-fit">
              <div class="flex items-end gap-0.5 h-3">
                <span class="audio-bar w-0.5 h-full bg-prada-600 dark:bg-prada-400 rounded-full"></span>
                <span class="audio-bar w-0.5 h-full bg-prada-600 dark:bg-prada-400 rounded-full"></span>
                <span class="audio-bar w-0.5 h-full bg-prada-600 dark:bg-prada-400 rounded-full"></span>
                <span class="audio-bar w-0.5 h-full bg-prada-600 dark:bg-prada-400 rounded-full"></span>
              </div>
              <span class="text-[11px] font-bold text-prada-700 dark:text-prada-400">Membacakan Suara...</span>
            </div>

            <!-- Daftar Kata Terkunci -->
            <div id="translated-chips-container" class="min-h-[112px] p-3 rounded-xl bg-lontar-bg/80 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 flex flex-wrap content-start gap-2">
              <p class="text-xs sm:text-sm text-lontar-muted dark:text-slate-400 py-8 text-center w-full">
                Belum ada kata yang terkunci. Gunakan Isyarat Kata, Eja Jari, atau Tulis Udara.
              </p>
            </div>

            <!-- Pratinjau Kalimat Utuh -->
            <div id="translated-full-box" class="hidden p-3 rounded-xl bg-prada-100/70 dark:bg-prada-500/10 border border-prada-500/35">
              <span class="block text-[10px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400 mb-0.5">
                Kalimat Utuh Siap Ucap
              </span>
              <p id="translated-full-sentence" class="text-sm sm:text-base font-bold text-lontar-ink dark:text-lontar-ivory"></p>
            </div>

            <!-- Tombol Aksi Suara, Simpan & Hapus -->
            <div class="grid grid-cols-1 sm:grid-cols-12 gap-2 pt-1">
              <button type="button" onclick="speakTranslatedSentence()" class="sm:col-span-6 min-h-[42px] px-4 py-2.5 rounded-xl text-xs font-bold bg-prada-500 hover:bg-prada-400 text-nila-950 shadow-xs inline-flex items-center justify-center gap-1.5 transition-colors">
                <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>
                </svg>
                <span>Ucapkan Kalimat</span>
              </button>

              <button type="button" onclick="saveTranslationToHistory()" class="sm:col-span-3 min-h-[42px] px-3 py-2.5 rounded-xl text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 transition-colors">
                Simpan
              </button>

              <button type="button" onclick="clearTranslatedSentence()" class="sm:col-span-3 min-h-[42px] px-3 py-2.5 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-rose-50 dark:hover:bg-rose-950/40 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors">
                Hapus
              </button>
            </div>
          </div>

        </div>

      </section>

      <!-- ----------------------------------------------------------------------
           TAB 2: PERAGA ISYARAT VIRTUAL (BALAS PESAN KE TEMAN TULI)
           ---------------------------------------------------------------------- -->
      <section id="view-avatar" class="hidden grid-cols-1 lg:grid-cols-12 gap-6 items-start">

        <!-- Kolom Kiri (5 Kolom): Input Pesan Balasan (Teks / Suara / Frasa Cepat) -->
        <div class="lg:col-span-5 bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs flex flex-col justify-between space-y-5">
          <div>
            <span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">
              Komunikasi Balik ke Teman Tuli
            </span>
            <h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory mt-0.5">
              Balas Pesan dengan Gerakan
            </h2>
            <p class="text-xs text-lontar-muted dark:text-slate-300 mt-1 leading-relaxed">
              Ketik atau ucapkan balasan Anda. Peraga virtual akan menerjemahkannya menjadi gerakan bahasa isyarat serta ejaan jari huruf demi huruf.
            </p>

            <!-- Kolom Input Teks Balasan -->
            <div class="mt-4">
              <label for="reply-message-input" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">
                Pesan Balasan
              </label>
              <textarea
                id="reply-message-input"
                rows="3"
                placeholder="Ketik pesan balasan untuk diperagakan..."
                class="w-full p-4 rounded-2xl bg-lontar-bg/75 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm sm:text-base font-medium text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500 resize-none"
              ></textarea>
            </div>

            <!-- Tombol Mikrofon & Peragakan Gerakan -->
            <div class="mt-3 space-y-2.5">
              <button id="btn-voice-to-sign" type="button" onclick="toggleVoiceToSign()" class="w-full py-3 px-4 rounded-xl text-xs sm:text-sm font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-lontar-border/60 dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 inline-flex items-center justify-center gap-2 transition-colors">
                <svg class="w-4 h-4 text-nila-850 dark:text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>
                  <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
                  <line x1="12" y1="19" x2="12" y2="22"/>
                </svg>
                <span id="btn-voice-to-sign-label">Bicara (Suara ke Isyarat)</span>
              </button>

              <button type="button" onclick="startSigningFromInput()" class="w-full py-3.5 px-5 rounded-xl font-semibold text-sm bg-prada-500 hover:bg-prada-400 text-nila-950 shadow-xs inline-flex items-center justify-center gap-2 transition-colors">
                <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <polygon points="5 3 19 12 5 21 5 3"/>
                </svg>
                <span>Peragakan Gerakan</span>
              </button>
            </div>
          </div>

          <!-- Deretan Tombol Frasa Cepat -->
          <div class="pt-4 border-t border-lontar-border dark:border-nila-200">
            <p class="text-xs font-bold uppercase tracking-wider text-nila-850 dark:text-prada-400 mb-2.5">
              Frasa Cepat
            </p>
            <div id="avatar-quick-phrases" class="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <!-- Diisi dinamis oleh JS -->
            </div>
          </div>
        </div>

        <!-- Kolom Kanan (7 Kolom): Panggung Peraga Virtual Terartikulasi (Raden & Sekar) -->
        <div class="lg:col-span-7 bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-4 sm:p-6 shadow-xs flex flex-col justify-between">
          <!-- Bar Status Panggung & Pilihan Karakter Raden & Sekar dengan Potret -->
          <div class="flex flex-wrap items-center justify-between gap-2.5 mb-3">
            <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200">
              <span id="signer-status-dot" class="w-2 h-2 rounded-full bg-prada-500"></span>
              <span id="signer-status-badge" class="text-xs font-semibold text-lontar-ink dark:text-lontar-ivory">
                Peraga Virtual Siaga
              </span>
            </div>

            <!-- Pilihan Karakter Raden & Sekar Berdampingan dengan Ikon Potret -->
            <div class="flex items-center gap-2" role="group" aria-label="Pilih Karakter Peraga">
              <button id="btn-char-raden" type="button" onclick="setSignerCharacter('raden')" class="inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-nila-850 text-white border-2 border-prada-500 shadow-xs">
                <span class="w-6 h-6 rounded-full bg-[#F5EFE2] border border-[#1A1614] overflow-hidden flex items-center justify-center shrink-0">
                  <svg viewBox="0 0 40 40" class="w-full h-full">
                    <circle cx="20" cy="23" r="11" fill="#F3C6A5" stroke="#1A1614" stroke-width="2"/>
                    <path d="M9 19 C9 10 14 7 20 7 C26 7 31 10 31 19 C25 16 15 16 9 19 Z" fill="#9C6B30" stroke="#1A1614" stroke-width="2"/>
                    <circle cx="16.5" cy="22" r="1.5" fill="#1A1614"/>
                    <circle cx="23.5" cy="22" r="1.5" fill="#1A1614"/>
                    <path d="M17 27 Q20 29.5 23 27" fill="none" stroke="#1A1614" stroke-width="1.8" stroke-linecap="round"/>
                  </svg>
                </span>
                <span>Raden</span>
              </button>

              <button id="btn-char-sekar" type="button" onclick="setSignerCharacter('sekar')" class="inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-lontar-bg dark:bg-nila-950 text-lontar-ink dark:text-slate-200 border-2 border-lontar-border dark:border-nila-200 hover:border-prada-500">
                <span class="w-6 h-6 rounded-full bg-[#F5EFE2] border border-[#1A1614] overflow-hidden flex items-center justify-center shrink-0">
                  <svg viewBox="0 0 40 40" class="w-full h-full">
                    <path d="M8 22 C8 11 13 6 20 6 C27 6 32 11 32 22 C32 30 27 35 20 35 C13 35 8 30 8 22 Z" fill="#163860" stroke="#1A1614" stroke-width="2"/>
                    <circle cx="20" cy="22" r="9.5" fill="#F7D1BA" stroke="#1A1614" stroke-width="1.8"/>
                    <circle cx="27" cy="14" r="2" fill="#D99B26"/>
                    <circle cx="17" cy="21.5" r="1.4" fill="#1A1614"/>
                    <circle cx="23" cy="21.5" r="1.4" fill="#1A1614"/>
                    <path d="M17.5 26 Q20 28.5 22.5 26" fill="none" stroke="#1A1614" stroke-width="1.6" stroke-linecap="round"/>
                  </svg>
                </span>
                <span>Sekar</span>
              </button>
            </div>
          </div>

          <!-- Panggung Karakter 2D Flat Vector (Raden & Sekar — Proporsi Ramping & Lengan Mulus) -->
          <div id="signer-stage-box" class="relative w-full aspect-[4/3] rounded-2xl overflow-hidden bg-[#F5EFE2] dark:bg-nila-950 border-2 border-nila-850 dark:border-prada-500/70">
            <svg id="signer-avatar-svg" viewBox="0 0 480 360" class="w-full h-full block select-none" xmlns="http://www.w3.org/2000/svg">
              <!-- Latar Panggung Kertas Lontar Hangat -->
              <rect x="0" y="0" width="480" height="360" fill="#F5EFE2"/>

              <!-- Lengkungan Pendopo & Siluet Gunungan Wayang di Tengah Belakang -->
              <path d="M96 360 V192 C96 112 160 58 240 58 C320 58 384 112 384 192 V360" fill="#EFE7D6" stroke="#D99B26" stroke-opacity="0.28" stroke-width="1.8"/>
              <g opacity="0.24">
                <path d="M240 84 C240 84 186 148 178 224 C174 258 190 282 212 290 H268 C290 282 306 258 302 224 C294 148 240 84 240 84 Z" fill="none" stroke="#966810" stroke-width="2.2" stroke-linejoin="round"/>
                <path d="M240 112 V290" stroke="#966810" stroke-width="1.8" stroke-linecap="round"/>
                <path d="M240 164 C220 164 210 153 210 141" fill="none" stroke="#966810" stroke-width="1.8" stroke-linecap="round"/>
                <path d="M240 164 C260 164 270 153 270 141" fill="none" stroke="#966810" stroke-width="1.8" stroke-linecap="round"/>
                <path d="M240 204 C215 204 202 191 202 177" fill="none" stroke="#966810" stroke-width="1.8" stroke-linecap="round"/>
                <path d="M240 204 C265 204 278 191 278 177" fill="none" stroke="#966810" stroke-width="1.8" stroke-linecap="round"/>
              </g>

              <!-- Grup Tubuh Utama (Bernapas Lembut) -->
              <g id="rig-torso">
                <!-- Hijab Belakang Sekar (Tersembunyi saat mode Raden) -->
                <g id="sekar-hijab-back" class="hidden">
                  <path d="M192 114 C190 70 213 52 240 52 C267 52 290 70 288 114 C291 152 282 186 268 202 L212 202 C198 186 189 152 192 114 Z" fill="#163860" stroke="#1A1614" stroke-width="3" stroke-linejoin="round"/>
                </g>

                <!-- Leher Ramping -->
                <rect id="rig-neck" x="227" y="148" width="26" height="38" rx="12" fill="#F3C6A5" stroke="#1A1614" stroke-width="2.8"/>

                <!-- Badan & Bahu Ramping Proporsional (Menyempit Alami ke Pinggang) -->
                <path d="M192 362 L185 216 C186 194 199 182 220 180 L260 180 C281 182 294 194 295 216 L288 362 Z" fill="#163860" stroke="#1A1614" stroke-width="3" stroke-linejoin="round"/>

                <!-- Detail Busana 1: Surjan Raden -->
                <g id="attire-raden">
                  <!-- Kerah Tegak Surjan -->
                  <path d="M216 177 L240 191 L264 177 L262 190 L240 202 L218 190 Z" fill="#163860" stroke="#1A1614" stroke-width="2.5" stroke-linejoin="round"/>
                  <path d="M219 182 L240 195 L261 182" fill="none" stroke="#D99B26" stroke-width="2" stroke-linecap="round"/>
                  <!-- Belahan Kancing Sikepan & Lis Kuning Emas -->
                  <path d="M236 201 L225 228 L225 362" fill="none" stroke="#1A1614" stroke-width="2.5"/>
                  <path d="M240 201 L229 228 L229 362" fill="none" stroke="#D99B26" stroke-width="2"/>
                  <circle cx="234" cy="242" r="2.8" fill="#D99B26"/>
                  <circle cx="234" cy="272" r="2.8" fill="#D99B26"/>
                  <circle cx="234" cy="302" r="2.8" fill="#D99B26"/>
                </g>

                <!-- Detail Busana 2: Kebaya Kutubaru Sekar -->
                <g id="attire-sekar" class="hidden">
                  <!-- Panel Kutubaru Tengah dengan Lis Emas -->
                  <rect x="226" y="182" width="28" height="180" fill="#122D4F" stroke="#D99B26" stroke-width="2"/>
                  <line x1="240" y1="182" x2="240" y2="362" stroke="#1A1614" stroke-width="2"/>
                  <!-- Motif Bintik Emas Kebaya -->
                  <circle cx="204" cy="222" r="2.3" fill="#D99B26"/>
                  <circle cx="215" cy="244" r="2.3" fill="#D99B26"/>
                  <circle cx="201" cy="268" r="2.3" fill="#D99B26"/>
                  <circle cx="214" cy="292" r="2.3" fill="#D99B26"/>
                  <circle cx="203" cy="316" r="2.3" fill="#D99B26"/>
                  <circle cx="276" cy="222" r="2.3" fill="#D99B26"/>
                  <circle cx="265" cy="244" r="2.3" fill="#D99B26"/>
                  <circle cx="279" cy="268" r="2.3" fill="#D99B26"/>
                  <circle cx="266" cy="292" r="2.3" fill="#D99B26"/>
                  <circle cx="277" cy="316" r="2.3" fill="#D99B26"/>
                </g>

                <!-- Kain Hijab Menutup Leher & Dada Sekar (Dirender di Atas Kebaya agar Kerah Tertutup Rapi) -->
                <g id="sekar-hijab-drape" class="hidden">
                  <path d="M196 142 C194 186 210 222 240 224 C270 222 286 186 284 142 Z" fill="#163860" stroke="#1A1614" stroke-width="2.8" stroke-linejoin="round"/>
                  <path d="M210 164 C224 176 256 176 270 164" fill="none" stroke="#1A1614" stroke-width="2.4" stroke-linecap="round"/>
                  <circle cx="256" cy="169" r="4.5" fill="#D99B26" stroke="#1A1614" stroke-width="1.8"/>
                </g>

                <!-- Kepala & Ekspresi Wajah (Berporos di Pangkal Leher) -->
                <g id="rig-head" transform="translate(240, 152)">
                  <!-- Telinga & Mondolan Blangkon Raden -->
                  <g id="raden-ears-group">
                    <path d="M-36 -25 L-52 -9 L-34 -7 Z" fill="#9C6B30" stroke="#1A1614" stroke-width="2.6" stroke-linejoin="round"/>
                    <path d="M36 -25 L52 -9 L34 -7 Z" fill="#9C6B30" stroke="#1A1614" stroke-width="2.6" stroke-linejoin="round"/>
                    <ellipse cx="-40" cy="-34" rx="6.5" ry="10" fill="#F3C6A5" stroke="#1A1614" stroke-width="2.6"/>
                    <ellipse cx="40" cy="-34" rx="6.5" ry="10" fill="#F3C6A5" stroke="#1A1614" stroke-width="2.6"/>
                  </g>

                  <!-- Bingkai Hijab Luar Sekar -->
                  <g id="sekar-hijab-outer" class="hidden">
                    <path d="M-46 -40 C-47 -78 -25 -95 0 -95 C25 -95 47 -78 46 -40 C46 -11 27 11 0 11 C-27 11 -46 -11 -46 -40 Z" fill="#163860" stroke="#1A1614" stroke-width="2.8"/>
                    <!-- Ciput / Inner Hijab Gelap di Dahi -->
                    <path d="M-33 -55 C-26 -76 26 -76 33 -55 C18 -62 -18 -62 -33 -55 Z" fill="#0D223B"/>
                  </g>

                  <!-- Wajah Oval Bersih -->
                  <ellipse id="rig-face-oval" cx="0" cy="-38" rx="38" ry="42" fill="#F3C6A5" stroke="#1A1614" stroke-width="2.8"/>

                  <!-- Blangkon Jawa Raden (Lipatan Silang Rapi) -->
                  <g id="raden-blangkon">
                    <path d="M-40 -44 C-41 -76 -21 -91 0 -91 C21 -91 41 -76 40 -44 C22 -52 -22 -52 -40 -44 Z" fill="#9C6B30" stroke="#1A1614" stroke-width="2.8" stroke-linejoin="round"/>
                    <!-- Lipatan Batik Blangkon Menyilang -->
                    <path d="M-37 -52 L6 -68" fill="none" stroke="#6E471B" stroke-width="2.4" stroke-linecap="round"/>
                    <path d="M-32 -63 L14 -79" fill="none" stroke="#6E471B" stroke-width="2.2" stroke-linecap="round"/>
                    <path d="M37 -52 L-6 -68" fill="none" stroke="#6E471B" stroke-width="2.4" stroke-linecap="round"/>
                    <path d="M32 -63 L-14 -79" fill="none" stroke="#6E471B" stroke-width="2.2" stroke-linecap="round"/>
                    <!-- Wiron / Lipatan Segitiga Tengah Dahi -->
                    <path d="M-11 -49 L0 -63 L11 -49 Z" fill="#825622" stroke="#1A1614" stroke-width="2" stroke-linejoin="round"/>
                  </g>

                  <!-- Jepit Emas & Bros Dagu Sekar -->
                  <!-- Jepit Emas Sekar -->
                  <g id="sekar-hijab-accents" class="hidden">
                    <g transform="translate(28, -64) rotate(24)">
                      <line x1="-7" y1="0" x2="7" y2="0" stroke="#D99B26" stroke-width="3.2" stroke-linecap="round"/>
                      <circle cx="7" cy="0" r="3.2" fill="#D99B26" stroke="#1A1614" stroke-width="1.6"/>
                    </g>
                  </g>

                  <!-- Alis, Mata, Rona Pipi & Senyum (Tanpa Garis Hidung Kaku) -->
                  <g id="rig-face-features">
                    <!-- Rona Pipi Lembut Sekar -->
                    <g id="sekar-blush" class="hidden">
                      <ellipse cx="-22" cy="-27" rx="6.5" ry="3.6" fill="#F28B82" opacity="0.65"/>
                      <ellipse cx="22" cy="-27" rx="6.5" ry="3.6" fill="#F28B82" opacity="0.65"/>
                    </g>

                    <path id="rig-brow-r" d="M-23 -50 Q-16 -54 -9 -50" fill="none" stroke="#1A1614" stroke-width="2.8" stroke-linecap="round"/>
                    <path id="rig-brow-l" d="M9 -50 Q16 -54 23 -50" fill="none" stroke="#1A1614" stroke-width="2.8" stroke-linecap="round"/>

                    <!-- Mata Kanan & Kiri (Skala Y berubah saat berkedip) -->
                    <g id="rig-eyes" transform="translate(0, -40)">
                      <g id="sekar-lashes" class="hidden">
                        <path d="M-20 -2 L-23 -4.5" stroke="#1A1614" stroke-width="2" stroke-linecap="round"/>
                        <path d="M20 -2 L23 -4.5" stroke="#1A1614" stroke-width="2" stroke-linecap="round"/>
                      </g>
                      <ellipse cx="-15.5" cy="0" rx="4.4" ry="4.8" fill="#1A1614"/>
                      <circle cx="-14.1" cy="-1.6" r="1.5" fill="#FFFFFF"/>
                      <ellipse cx="15.5" cy="0" rx="4.4" ry="4.8" fill="#1A1614"/>
                      <circle cx="16.9" cy="-1.6" r="1.5" fill="#FFFFFF"/>
                    </g>

                    <!-- Mulut Tersenyum Ramah (Raden: Senyum Hangat, Sekar: Senyum Cerah) -->
                    <path id="rig-mouth-fill" d="" fill="#FFFFFF" stroke="none"/>
                    <path id="rig-mouth" d="M-11 -18 Q0 -10 11 -18" fill="none" stroke="#1A1614" stroke-width="2.6" stroke-linecap="round"/>
                  </g>
                </g>

                <!-- ==============================================================
                     LENGAN KIRI KARAKTER (Sisi Kanan Layar — Sendi Siku Tegas Lurus)
                     ============================================================== -->
                <g id="rig-arm-group-l">
                  <path id="rig-sleeve-outline-l" d="M 292 198 L 302 251 L 303 301" fill="none" stroke="#1A1614" stroke-width="29" stroke-linecap="round" stroke-linejoin="round"/>
                  <path id="rig-sleeve-fill-l" d="M 292 198 L 302 251 L 303 301" fill="none" stroke="#163860" stroke-width="23.4" stroke-linecap="round" stroke-linejoin="round"/>
                  <g id="rig-cuff-l" transform="translate(303, 294) rotate(-1)">
                    <rect x="-12" y="-3" width="24" height="5.5" rx="2.5" fill="#D99B26" stroke="#1A1614" stroke-width="1.6"/>
                  </g>
                  <g id="rig-hand-l" transform="translate(303, 301) rotate(-1)"></g>
                </g>

                <!-- ==============================================================
                     LENGAN KANAN KARAKTER (Sisi Kiri Layar — Sendi Siku Tegas Lurus)
                     ============================================================== -->
                <g id="rig-arm-group-r">
                  <path id="rig-sleeve-outline-r" d="M 188 198 L 178 251 L 177 301" fill="none" stroke="#1A1614" stroke-width="29" stroke-linecap="round" stroke-linejoin="round"/>
                  <path id="rig-sleeve-fill-r" d="M 188 198 L 178 251 L 177 301" fill="none" stroke="#163860" stroke-width="23.4" stroke-linecap="round" stroke-linejoin="round"/>
                  <g id="rig-cuff-r" transform="translate(177, 294) rotate(1)">
                    <rect x="-12" y="-3" width="24" height="5.5" rx="2.5" fill="#D99B26" stroke="#1A1614" stroke-width="1.6"/>
                  </g>
                  <g id="rig-hand-r" transform="translate(177, 301) rotate(1)"></g>
                </g>
              </g>
            </svg>

            <!-- 4 Ornamen Sudut Ukiran Jawa -->
            <svg class="absolute top-2.5 left-2.5 w-9 h-9 text-nila-850/75 pointer-events-none" viewBox="0 0 36 36" fill="none">
              <path d="M2 26V9C2 5.134 5.134 2 9 2H26" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
              <path d="M7 18V10C7 8.343 8.343 7 10 7H18" stroke="#D99B26" stroke-width="1.5"/>
              <circle cx="9" cy="9" r="1.8" fill="#D99B26"/>
            </svg>
            <svg class="absolute top-2.5 right-2.5 w-9 h-9 text-nila-850/75 pointer-events-none" viewBox="0 0 36 36" fill="none">
              <path d="M34 26V9C34 5.134 30.866 2 27 2H10" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
              <path d="M29 18V10C29 8.343 27.657 7 26 7H18" stroke="#D99B26" stroke-width="1.5"/>
              <circle cx="27" cy="9" r="1.8" fill="#D99B26"/>
            </svg>
            <svg class="absolute bottom-2.5 left-2.5 w-9 h-9 text-nila-850/75 pointer-events-none" viewBox="0 0 36 36" fill="none">
              <path d="M2 10V27C2 30.866 5.134 34 9 34H26" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
              <path d="M7 18V26C7 27.657 8.343 29 10 29H18" stroke="#D99B26" stroke-width="1.5"/>
              <circle cx="9" cy="27" r="1.8" fill="#D99B26"/>
            </svg>
            <svg class="absolute bottom-2.5 right-2.5 w-9 h-9 text-nila-850/75 pointer-events-none" viewBox="0 0 36 36" fill="none">
              <path d="M34 10V27C34 30.866 30.866 34 27 34H10" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
              <path d="M29 18V26C29 27.657 27.657 29 26 29H18" stroke="#D99B26" stroke-width="1.5"/>
              <circle cx="27" cy="27" r="1.8" fill="#D99B26"/>
            </svg>

            <!-- Lencana Kata / Huruf Aktif di Atas Panggung -->
            <div class="absolute top-3 left-1/2 -translate-x-1/2 bg-nila-950/90 border border-prada-400/75 px-4 py-1.5 rounded-full flex items-center gap-2 shadow-md">
              <span id="stage-active-type" class="text-[10px] font-bold uppercase tracking-wider text-prada-400">SIAGA</span>
              <span class="text-prada-500/40">|</span>
              <span id="stage-active-token" class="text-xs sm:text-sm font-bold text-white">Siap Memeragakan</span>
            </div>

            <!-- Papan Nama Karakter di Bawah Panggung (Raden / Sekar) -->
            <div class="absolute bottom-2.5 left-1/2 -translate-x-1/2 bg-prada-500 border-2 border-[#1A1614] px-5 py-1 rounded-xl shadow-xs">
              <span id="stage-character-nameplate" class="text-xs font-bold tracking-wide text-nila-950">Raden</span>
            </div>
          </div>

          <!-- Indikator Urutan Kata & Huruf (Token Chips) -->
          <div class="mt-4">
            <div class="flex items-center justify-between mb-1.5">
              <span class="text-[11px] font-bold uppercase tracking-wider text-lontar-muted dark:text-slate-400">
                Urutan Peragaan Gerakan
              </span>
              <span id="sequence-progress-label" class="text-[11px] font-semibold text-nila-850 dark:text-prada-400">
                0 / 0
              </span>
            </div>
            <div id="token-sequence-strip" class="min-h-[44px] p-2.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 flex flex-wrap gap-1.5 items-center">
              <span class="text-xs text-lontar-muted dark:text-slate-400 px-1">
                Pilih frasa cepat atau ketik kalimat lalu tekan "Peragakan Gerakan".
              </span>
            </div>
          </div>

          <!-- Kontrol Pemutaran di Bawah Panggung -->
          <div class="mt-4 flex flex-wrap items-center justify-between gap-2.5">
            <div class="flex items-center gap-2">
              <button id="btn-play-pause-signer" type="button" onclick="toggleSignerPlayPause()" class="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 transition-colors">
                <svg id="icon-play-signer" class="w-3.5 h-3.5 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polygon points="5 3 19 12 5 21 5 3"/>
                </svg>
                <svg id="icon-pause-signer" class="w-3.5 h-3.5 text-prada-400 hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <rect x="6" y="4" width="4" height="16"/>
                  <rect x="14" y="4" width="4" height="16"/>
                </svg>
                <span id="label-play-pause-signer">Putar</span>
              </button>

              <button type="button" onclick="replaySignerSequence()" class="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-lontar-border/60 dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors">
                <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="1 4 1 10 7 10"/>
                  <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/>
                </svg>
                <span>Ulangi</span>
              </button>
            </div>

            <!-- Pengaturan Kecepatan Gerakan -->
            <div class="flex items-center gap-2">
              <label for="signer-speed-select" class="text-[11px] font-semibold text-lontar-muted dark:text-slate-400">
                Kecepatan:
              </label>
              <select id="signer-speed-select" onchange="updateSignerSpeed()" class="px-2.5 py-2 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-xs font-semibold text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500">
                <option value="0.7">0.7x (Lambat)</option>
                <option value="1" selected>1.0x (Normal)</option>
                <option value="1.4">1.4x (Cepat)</option>
              </select>
            </div>
          </div>

          <!-- Panduan Gerakan Aktif -->
          <div class="mt-3 p-3.5 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200">
            <span class="text-[10px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">
              Panduan Gerakan Saat Ini
            </span>
            <p id="signer-instruction-text" class="text-xs sm:text-sm font-medium text-lontar-ink dark:text-lontar-ivory mt-0.5 leading-relaxed">
              Peraga virtual siap menampilkan kombinasi gerakan satu kata utuh dan ejaan jari A–Z.
            </p>
          </div>
        </div>

      </section>

      <!-- ----------------------------------------------------------------------
           TAB 3: KAMUS & RIWAYAT
           ---------------------------------------------------------------------- -->
      <section id="view-dictionary" class="hidden space-y-8">

        <!-- Bagian 1: Kamus Kosakata Isyarat Sehari-hari -->
        <div>
          <div class="flex flex-col sm:flex-row sm:items-end justify-between gap-3 mb-4">
            <div>
              <span class="text-xs font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">
                Panduan Gerakan Satu Kata Utuh
              </span>
              <h2 class="font-serif text-2xl sm:text-3xl font-bold text-lontar-ink dark:text-lontar-ivory">
                Kamus 25 Kosakata Isyarat Sehari-hari
              </h2>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              <input
                id="dict-filter-input"
                type="text"
                oninput="renderDictionaryList()"
                placeholder="Cari kosakata..."
                class="px-3.5 py-2 rounded-xl bg-lontar-card dark:bg-nila-900 border border-lontar-border dark:border-nila-200 text-xs font-medium text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500"
              />
            </div>
          </div>

          <div id="dictionary-cards-container" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <!-- Diisi dinamis oleh JS (25 Kartu Kosakata) -->
          </div>
        </div>

        <!-- Bagian 2: Riwayat Percakapan per Akun Pengguna -->
        <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 shadow-xs overflow-hidden">
          <div class="p-5 border-b border-lontar-border dark:border-nila-200 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">
                Riwayat Percakapan
              </h3>
              <p class="text-xs text-lontar-muted dark:text-slate-400 mt-0.5">
                Catatan terjemahan isyarat dan balasan pesan pada akun <strong id="history-account-name" class="text-lontar-ink dark:text-lontar-ivory">Dimas</strong>.
              </p>
            </div>

            <button type="button" onclick="openClearHistoryDialog()" class="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-rose-50 dark:bg-rose-950/40 hover:bg-rose-100 text-rose-700 dark:text-rose-300 border border-rose-200 dark:border-rose-800/60 transition-colors">
              <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M3 6h18"/>
                <path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/>
                <path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>
              </svg>
              <span>Hapus Riwayat</span>
            </button>
          </div>

          <div class="overflow-x-auto">
            <table class="w-full text-left border-collapse">
              <thead>
                <tr class="bg-lontar-bg/85 dark:bg-nila-950 border-b border-lontar-border dark:border-nila-200 text-[11px] font-bold uppercase tracking-wider text-lontar-muted dark:text-slate-400">
                  <th class="py-3 px-5">Waktu</th>
                  <th class="py-3 px-5">Arah Komunikasi</th>
                  <th class="py-3 px-5">Kalimat</th>
                  <th class="py-3 px-5 text-right">Aksi</th>
                </tr>
              </thead>
              <tbody id="history-rows-tbody" class="divide-y divide-lontar-border dark:divide-nila-200 text-sm">
                <!-- Diisi dinamis oleh JS -->
              </tbody>
            </table>
          </div>

          <div id="history-empty-box" class="hidden py-12 text-center px-4">
            <p class="text-sm font-medium text-lontar-muted dark:text-slate-400">
              Belum ada riwayat percakapan yang tersimpan.
            </p>
          </div>
        </div>

      </section>


      <!-- ----------------------------------------------------------------------
           HALAMAN PROFIL
           ---------------------------------------------------------------------- -->
      <section id="view-profile" class="hidden grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div class="lg:col-span-4 bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs text-center">
          <div class="kawung-pattern -m-5 sm:-m-6 mb-0 px-5 pt-8 pb-5 rounded-t-2xl border-b border-lontar-border dark:border-nila-200">
            <div id="profile-portrait" class="w-24 h-24 mx-auto rounded-2xl bg-[#F5EFE2] border-2 border-prada-500 overflow-hidden flex items-center justify-center"></div>
            <h2 id="profile-card-name" class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory mt-3">-</h2>
            <p id="profile-card-email" class="text-xs text-lontar-muted dark:text-slate-400 mt-0.5 break-all">-</p>
            <span id="profile-card-role" class="inline-block mt-2.5 text-[11px] font-bold px-3 py-1 rounded-full bg-prada-100 dark:bg-prada-500/15 text-prada-700 dark:text-prada-400 border border-prada-500/35">-</span>
          </div>
          <dl class="grid grid-cols-3 gap-2 pt-5 text-center">
            <div><dd id="profile-stat-history" class="font-serif text-2xl font-bold text-nila-850 dark:text-prada-400">0</dd><dt class="text-[10px] uppercase tracking-wider font-semibold text-lontar-muted dark:text-slate-400">Riwayat</dt></div>
            <div><dd id="profile-stat-char" class="font-serif text-2xl font-bold text-nila-850 dark:text-prada-400">Raden</dd><dt class="text-[10px] uppercase tracking-wider font-semibold text-lontar-muted dark:text-slate-400">Peraga</dt></div>
            <div><dd id="profile-stat-joined" class="text-xs font-bold text-nila-850 dark:text-prada-400 leading-tight pt-2">-</dd><dt class="text-[10px] uppercase tracking-wider font-semibold text-lontar-muted dark:text-slate-400 mt-1">Bergabung</dt></div>
          </dl>
        </div>

        <div class="lg:col-span-8 space-y-6">
          <form onsubmit="saveProfile(event)" class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-4">
            <div>
              <span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Data Diri</span>
              <h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Ubah Profil</h2>
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label for="profile-fullname" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Nama Lengkap</label>
                <input id="profile-fullname" type="text" required maxlength="48" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
              </div>
              <div>
                <label for="profile-email" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Email</label>
                <input id="profile-email" type="email" readonly class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500 opacity-70 cursor-not-allowed" />
              </div>
            </div>
            <div>
              <label for="profile-role" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Peran Pengguna</label>
              <select id="profile-role" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500">
                <option value="Teman Tuli">Teman Tuli</option>
                <option value="Teman Wicara">Teman Wicara</option>
                <option value="Pendamping / Keluarga">Pendamping / Keluarga</option>
                <option value="Umum">Umum</option>
              </select>
            </div>
            <div>
              <span class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Karakter Peraga Favorit</span>
              <div class="grid grid-cols-2 gap-2.5">
                <label class="cursor-pointer">
                  <input type="radio" name="prof-character" value="raden" class="sr-only peer" />
                  <div class="px-3.5 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 peer-checked:border-prada-500 peer-checked:bg-prada-100/70 dark:peer-checked:bg-prada-500/15 flex items-center gap-2.5 transition-colors">
                    <span class="w-7 h-7 rounded-lg bg-nila-850 text-prada-400 text-xs font-bold flex items-center justify-center shrink-0">R</span>
                    <div class="leading-tight"><p class="text-xs font-bold text-lontar-ink dark:text-lontar-ivory">Raden</p><p class="text-[10px] text-lontar-muted dark:text-slate-400">Blangkon &amp; Surjan</p></div>
                  </div>
                </label>
                <label class="cursor-pointer">
                  <input type="radio" name="prof-character" value="sekar" class="sr-only peer" />
                  <div class="px-3.5 py-2.5 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 peer-checked:border-prada-500 peer-checked:bg-prada-100/70 dark:peer-checked:bg-prada-500/15 flex items-center gap-2.5 transition-colors">
                    <span class="w-7 h-7 rounded-lg bg-nila-850 text-prada-400 text-xs font-bold flex items-center justify-center shrink-0">S</span>
                    <div class="leading-tight"><p class="text-xs font-bold text-lontar-ink dark:text-lontar-ivory">Sekar</p><p class="text-[10px] text-lontar-muted dark:text-slate-400">Hijab &amp; Kebaya</p></div>
                  </div>
                </label>
              </div>
            </div>
            <div class="flex justify-end pt-1"><button type="submit" class="py-3 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs inline-flex items-center justify-center gap-2 transition-colors">Simpan Perubahan</button></div>
          </form>

          <form onsubmit="changePassword(event)" class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-4">
            <div>
              <span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Keamanan</span>
              <h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Ganti Kata Sandi</h2>
            </div>
            <div>
              <label for="pw-current" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Kata Sandi Saat Ini</label>
              <input id="pw-current" type="password" required class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label for="pw-new" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Kata Sandi Baru</label>
                <input id="pw-new" type="password" required minlength="6" placeholder="Minimal 6 karakter" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
              </div>
              <div>
                <label for="pw-confirm" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Ulangi Kata Sandi Baru</label>
                <input id="pw-confirm" type="password" required minlength="6" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500" />
              </div>
            </div>
            <div class="flex justify-end pt-1"><button type="submit" class="py-3 px-5 rounded-xl font-semibold text-sm bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 shadow-xs inline-flex items-center justify-center gap-2 transition-colors">Perbarui Kata Sandi</button></div>
          </form>
        </div>
      </section>

      <!-- ----------------------------------------------------------------------
           HALAMAN PENGATURAN
           ---------------------------------------------------------------------- -->
      <section id="view-settings" class="hidden grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-5">
          <div><span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Tampilan</span><h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Tema &amp; Ukuran Teks</h2></div>
          <div>
            <span class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Mode Tampilan</span>
            <div class="inline-flex p-1 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200">
              <button id="set-theme-light" type="button" onclick="setThemeMode('light')" class="px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all">Terang (Lontar)</button>
              <button id="set-theme-dark" type="button" onclick="setThemeMode('dark')" class="px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all">Gelap (Keraton)</button>
            </div>
          </div>
          <div>
            <label for="set-font-scale" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Ukuran Teks Aplikasi</label>
            <select id="set-font-scale" onchange="updateSetting('fontScale', this.value)" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500">
              <option value="sm">Kecil</option>
              <option value="md">Normal</option>
              <option value="lg">Besar</option>
              <option value="xl">Sangat Besar</option>
            </select>
          </div>
        </div>

        <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-5">
          <div><span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Suara</span><h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Pembacaan Suara (TalkBack)</h2></div>
          <label class="flex items-center justify-between gap-3 px-4 py-3 rounded-xl bg-lontar-bg dark:bg-nila-950 border border-lontar-border dark:border-nila-200 cursor-pointer">
            <span>
              <span class="block text-sm font-semibold text-lontar-ink dark:text-lontar-ivory">Suara Otomatis</span>
              <span class="block text-xs text-lontar-muted dark:text-slate-400">Bacakan hasil terjemahan isyarat secara otomatis.</span>
            </span>
            <input id="set-auto-talkback" type="checkbox" onchange="updateSetting('autoTalkback', this.checked)" class="w-4 h-4 accent-nila-850 cursor-pointer shrink-0" />
          </label>
          <div>
            <div class="flex items-center justify-between mb-1.5">
              <label for="set-speech-rate" class="text-xs font-semibold text-lontar-ink dark:text-lontar-ivory">Kecepatan Suara</label>
              <span id="set-speech-rate-label" class="text-xs font-bold text-prada-700 dark:text-prada-400">1.0x</span>
            </div>
            <input id="set-speech-rate" type="range" min="0.6" max="1.4" step="0.1" oninput="updateSetting('speechRate', parseFloat(this.value))" class="w-full accent-nila-850" />
          </div>
          <button type="button" onclick="speakIndonesianSpeech('Halo, ini contoh suara WICARA')" class="py-3 px-5 rounded-xl font-semibold text-sm bg-lontar-bg dark:bg-nila-950 hover:bg-lontar-border/60 dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 inline-flex items-center justify-center gap-2 transition-colors">Dengarkan Contoh Suara</button>
        </div>

        <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-5">
          <div><span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Peraga Virtual</span><h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Kecepatan Gerakan</h2></div>
          <div>
            <label for="set-signer-speed" class="block text-xs font-semibold text-lontar-ink dark:text-lontar-ivory mb-1.5">Kecepatan Bawaan Peraga</label>
            <select id="set-signer-speed" onchange="updateSetting('signerSpeed', parseFloat(this.value))" class="w-full px-4 py-3 rounded-xl bg-lontar-bg/70 dark:bg-nila-950 border border-lontar-border dark:border-nila-200 text-sm text-lontar-ink dark:text-lontar-ivory focus:outline-none focus:ring-2 focus:ring-prada-500">
              <option value="0.7">0.7x (Lambat)</option>
              <option value="1">1.0x (Normal)</option>
              <option value="1.4">1.4x (Cepat)</option>
            </select>
            <p class="text-xs text-lontar-muted dark:text-slate-400 mt-1.5">Karakter peraga favorit diubah melalui halaman Profil.</p>
          </div>
        </div>

        <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-5 sm:p-6 shadow-xs space-y-4">
          <div><span class="text-[11px] font-bold uppercase tracking-wider text-prada-700 dark:text-prada-400">Data &amp; Akun</span><h2 class="font-serif text-2xl font-bold text-lontar-ink dark:text-lontar-ivory">Kelola Data</h2></div>
          <button type="button" onclick="exportHistory()" class="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-lontar-bg dark:bg-nila-950 hover:bg-lontar-border/60 dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 inline-flex items-center justify-center gap-2 transition-colors">Ekspor Riwayat (JSON)</button>
          <button type="button" onclick="openClearHistoryDialog()" class="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-rose-50 dark:bg-rose-950/40 hover:bg-rose-100 text-rose-700 dark:text-rose-300 border border-rose-200 dark:border-rose-800/60 inline-flex items-center justify-center gap-2 transition-colors">Hapus Semua Riwayat</button>
          <div class="pt-3 border-t border-lontar-border dark:border-nila-200">
            <p class="text-xs text-lontar-muted dark:text-slate-400 mb-2.5 leading-relaxed">Menghapus akun akan menghapus profil, pengaturan, dan seluruh riwayat secara permanen.</p>
            <button type="button" onclick="openDeleteAccountDialog()" class="w-full py-3 px-5 rounded-xl font-semibold text-sm bg-rose-50 dark:bg-rose-950/40 hover:bg-rose-100 text-rose-700 dark:text-rose-300 border border-rose-200 dark:border-rose-800/60 inline-flex items-center justify-center gap-2 transition-colors">Hapus Akun</button>
          </div>
        </div>
      </section>

    </main>
  </div>

  <!-- ==========================================================================
       MODAL KONFIRMASI HAPUS RIWAYAT
       ========================================================================== -->
  <div id="confirm-clear-modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-nila-950/75 backdrop-blur-xs p-4">
    <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 max-w-sm w-full p-6 shadow-xl">
      <h3 class="font-serif text-xl font-bold text-lontar-ink dark:text-lontar-ivory">
        Hapus Semua Riwayat?
      </h3>
      <p class="text-xs text-lontar-muted dark:text-slate-300 mt-1.5 mb-5 leading-relaxed">
        Seluruh daftar riwayat percakapan pada akun ini akan dihapus secara permanen.
      </p>
      <div class="grid grid-cols-2 gap-2.5">
        <button type="button" onclick="closeClearHistoryDialog()" class="py-2.5 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200">
          Batal
        </button>
        <button type="button" onclick="executeClearHistory()" class="py-2.5 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white">
          Hapus Riwayat
        </button>
      </div>
    </div>
  </div>

  <div id="confirm-delete-account-modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-nila-950/75 backdrop-blur-xs p-4">
    <div class="bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 max-w-sm w-full p-6 shadow-xl">
      <h3 class="font-serif text-xl font-bold text-lontar-ink dark:text-lontar-ivory">Hapus Akun Ini?</h3>
      <p class="text-xs text-lontar-muted dark:text-slate-300 mt-1.5 mb-5 leading-relaxed">Tindakan ini permanen dan tidak dapat dibatalkan. Seluruh data akun dan riwayat akan hilang.</p>
      <div class="grid grid-cols-2 gap-2.5">
        <button type="button" onclick="closeDeleteAccountDialog()" class="py-2.5 rounded-xl text-xs font-semibold bg-lontar-bg dark:bg-nila-950 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200">Batal</button>
        <button type="button" onclick="executeDeleteAccount()" class="py-2.5 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white">Hapus Akun</button>
      </div>
    </div>
  </div>

  <!-- Toast Notifikasi -->
  <div id="toast-rack" class="fixed bottom-5 right-5 z-50 flex flex-col gap-2 pointer-events-none"></div>

  <!-- ==========================================================================
       JAVASCRIPT: OTENTIKASI, PENERJEMAH ISYARAT, PERAGA VIRTUAL 60FPS & KAMUS
       ========================================================================== -->
  <script>
    const BOOT = {{ boot|tojson }};
  </script>

  <script>
    // --------------------------------------------------------------------------
    // 1. KAMUS 25 KOSAKATA ISYARAT SEHARI-HARI (GERAKAN SATU KATA UTUH)
    // --------------------------------------------------------------------------
    let SIGN_DICTIONARY = [
      {
        id: 'halo',
        title: 'Halo',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Angkat telapak tangan kanan terbuka sejajar bahu menghadap ke depan, lalu lambaikan pelan ke kiri dan kanan.',
        poseKey: 'halo'
      },
      {
        id: 'apa_kabar',
        title: 'Apa Kabar',
        hands: '2 Tangan',
        inQuickTranslator: true,
        description: 'Angkat kedua telapak tangan terbuka di depan dada dan gerakkan membuka ke arah luar dengan ekspresi ramah.',
        poseKey: 'apa_kabar'
      },
      {
        id: 'nama_saya',
        title: 'Nama Saya',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Sentuhkan ujung jari telunjuk dan jari tengah ke tengah dada dua kali, lalu arahkan telunjuk ke dada sendiri.',
        poseKey: 'nama_saya'
      },
      {
        id: 'saya',
        title: 'Saya',
        hands: '1 Tangan',
        inQuickTranslator: false,
        description: 'Arahkan ujung jari telunjuk tangan kanan menyentuh lembut bagian tengah dada sendiri.',
        poseKey: 'saya'
      },
      {
        id: 'kamu',
        title: 'Kamu',
        hands: '1 Tangan',
        inQuickTranslator: false,
        description: 'Arahkan jari telunjuk tangan kanan secara sopan ke arah lawan bicara di depan.',
        poseKey: 'kamu'
      },
      {
        id: 'terima_kasih',
        title: 'Terima Kasih',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Sentuhkan ujung jari tangan kanan ke dagu, lalu gerakkan telapak tangan maju ke depan sambil mengangguk hormat.',
        poseKey: 'terima_kasih'
      },
      {
        id: 'sama_sama',
        title: 'Sama-sama',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Ayunkan kedua telapak tangan terbuka secara bergantian ke depan dada dengan senyum ramah.',
        poseKey: 'sama_sama'
      },
      {
        id: 'maaf',
        title: 'Maaf',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Tempelkan telapak tangan kanan terbuka di tengah dada dan usapkan melingkar secara perlahan.',
        poseKey: 'maaf'
      },
      {
        id: 'tolong',
        title: 'Tolong',
        hands: '2 Tangan',
        inQuickTranslator: true,
        description: 'Letakkan kepalan tangan kanan di atas telapak tangan kiri yang terbuka, lalu angkat kedua tangan sedikit ke atas.',
        poseKey: 'tolong'
      },
      {
        id: 'permisi',
        title: 'Permisi',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Rapatkan kedua telapak tangan dengan sopan di depan dada disertai anggukan kepala hormat.',
        poseKey: 'permisi'
      },
      {
        id: 'iya',
        title: 'Iya',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Kepalkan tangan kanan di depan bahu dan gerakkan turun-naik dua kali seiring anggukan kepala.',
        poseKey: 'iya'
      },
      {
        id: 'tidak',
        title: 'Tidak',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Buka telapak tangan kanan menghadap ke depan dan kibaskan ke kiri dan kanan disertai gelengan kepala lembut.',
        poseKey: 'tidak'
      },
      {
        id: 'makan',
        title: 'Makan',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Rapatkan ujung-ujung jari tangan kanan dan gerakkan mendekati mulut sebanyak dua kali.',
        poseKey: 'makan'
      },
      {
        id: 'minum',
        title: 'Minum',
        hands: '1 Tangan',
        inQuickTranslator: true,
        description: 'Lengkungkan tangan kanan membentuk huruf C seperti memegang gelas lalu miringkan mendekati mulut.',
        poseKey: 'minum'
      },
      {
        id: 'mau',
        title: 'Mau',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Rentangkan kedua telapak tangan terbuka ke depan lalu tarik perlahan dengan jari sedikit menekuk ke arah dada.',
        poseKey: 'mau'
      },
      {
        id: 'dan',
        title: 'Dan',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Pertemukan ujung ibu jari dan telunjuk kedua tangan di depan dada sebagai tanda penghubung.',
        poseKey: 'dan'
      },
      {
        id: 'bisa',
        title: 'Bisa',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Kepalkan kedua tangan di depan dada lalu gerakkan turun secara mantap bersamaan.',
        poseKey: 'bisa'
      },
      {
        id: 'bagus',
        title: 'Bagus',
        hands: '1 Tangan',
        inQuickTranslator: false,
        description: 'Kepalkan tangan kanan dengan ibu jari terangkat tegak ke atas di depan dada.',
        poseKey: 'bagus'
      },
      {
        id: 'sehat',
        title: 'Sehat',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Sentuhkan ujung jari kedua tangan ke bahu lalu gerakkan mengepal mantap di depan dada.',
        poseKey: 'sehat'
      },
      {
        id: 'rumah',
        title: 'Rumah',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Pertemukan ujung-ujung jari kedua tangan di atas dada membentuk segitiga menyerupai atap rumah.',
        poseKey: 'rumah'
      },
      {
        id: 'belajar',
        title: 'Belajar',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Buka telapak tangan kiri seperti buku, lalu angkat jari-jari tangan kanan dari telapak menuju kening.',
        poseKey: 'belajar'
      },
      {
        id: 'kerja',
        title: 'Kerja',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Kepalkan kedua tangan dan ketukkan pergelangan tangan kanan di atas punggung tangan kiri dua kali.',
        poseKey: 'kerja'
      },
      {
        id: 'pagi',
        title: 'Pagi',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Letakkan lengan kiri mendatar, lalu naikkan telapak tangan kanan perlahan seperti matahari terbit.',
        poseKey: 'pagi'
      },
      {
        id: 'malam',
        title: 'Malam',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Lengkungkan telapak tangan kanan menutupi bagian atas lengan kiri seperti matahari terbenam.',
        poseKey: 'malam'
      },
      {
        id: 'banyak',
        title: 'Banyak',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Bentangkan kedua telapak tangan terbuka lebar dari tengah dada ke arah samping sambil menggerakkan jari.',
        poseKey: 'banyak'
      },
      {
        id: 'selesai',
        title: 'Selesai',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Hadapkan kedua telapak tangan terbuka ke depan dada, lalu kibaskan keluar ke samping dengan tegas tanda sesuatu telah tuntas.',
        poseKey: 'selesai'
      },
      {
        id: 'bantu',
        title: 'Bantu',
        hands: '2 Tangan',
        inQuickTranslator: false,
        description: 'Angkat kedua tangan yang saling bertumpu ke depan dada sebagai isyarat menawarkan bantuan.',
        poseKey: 'tolong'
      }
    ];

    // Kamus Frasa Multi-Kata & Kata Tunggal untuk Mesin Pengurai Peraga Virtual
    const MULTI_WORD_PHRASES = {
      'apa kabar': {
        label: 'Apa Kabar',
        poseKey: 'apa_kabar',
        durationMs: 1750,
        instruction: 'Membuka kedua telapak tangan di depan dada ke arah luar dengan ekspresi ramah.'
      },
      'nama saya': {
        label: 'Nama Saya',
        poseKey: 'nama_saya',
        durationMs: 1850,
        instruction: 'Menyentuhkan ujung jari telunjuk dan tengah ke dada dua kali lalu menunjuk diri sendiri.'
      },
      'terima kasih': {
        label: 'Terima Kasih',
        poseKey: 'terima_kasih',
        durationMs: 1800,
        instruction: 'Menyentuhkan ujung jari tangan kanan pada dagu lalu menggerakkannya maju ke depan disertai anggukan.'
      },
      'sama sama': {
        label: 'Sama-sama',
        poseKey: 'sama_sama',
        durationMs: 1750,
        instruction: 'Mengayunkan kedua telapak tangan terbuka ke depan secara bergantian dengan ramah.'
      },
      'sama-sama': {
        label: 'Sama-sama',
        poseKey: 'sama_sama',
        durationMs: 1750,
        instruction: 'Mengayunkan kedua telapak tangan terbuka ke depan secara bergantian dengan ramah.'
      }
    };

    const WORD_SIGN_PROFILES = {
      'halo':        { label: 'Halo',         poseKey: 'halo',         durationMs: 1700, instruction: 'Mengangkat telapak tangan kanan sejajar bahu dan melambaikannya dengan ramah.' },
      'hai':         { label: 'Hai',          poseKey: 'halo',         durationMs: 1600, instruction: 'Melambaikan telapak tangan kanan terbuka sejajar bahu.' },
      'nama':        { label: 'Nama',         poseKey: 'nama_saya',    durationMs: 1600, instruction: 'Menyentuhkan jari telunjuk dan tengah tangan kanan ke tengah dada dua kali.' },
      'saya':        { label: 'Saya',         poseKey: 'saya',         durationMs: 1450, instruction: 'Mengarahkan jari telunjuk menyentuh lembut bagian tengah dada sendiri.' },
      'aku':         { label: 'Aku',          poseKey: 'saya',         durationMs: 1450, instruction: 'Menunjuk lembut ke arah dada sendiri dengan jari telunjuk.' },
      'kamu':        { label: 'Kamu',         poseKey: 'kamu',         durationMs: 1450, instruction: 'Mengarahkan jari telunjuk secara sopan ke arah lawan bicara.' },
      'anda':        { label: 'Anda',         poseKey: 'kamu',         durationMs: 1450, instruction: 'Mengarahkan jari telunjuk dengan sopan ke arah lawan bicara.' },
      'apa':         { label: 'Apa',          poseKey: 'apa_kabar',    durationMs: 1550, instruction: 'Membuka kedua telapak tangan menghadap ke atas di depan dada.' },
      'kabar':       { label: 'Kabar',        poseKey: 'apa_kabar',    durationMs: 1550, instruction: 'Menggerakkan kedua telapak tangan terbuka ke depan dari area dada.' },
      'terima':      { label: 'Terima',       poseKey: 'terima_kasih', durationMs: 1500, instruction: 'Menyentuhkan ujung jari tangan kanan pada dagu.' },
      'kasih':       { label: 'Kasih',        poseKey: 'terima_kasih', durationMs: 1600, instruction: 'Menggerakkan telapak tangan dari dagu maju ke depan.' },
      'sama-sama':   { label: 'Sama-sama',    poseKey: 'sama_sama',    durationMs: 1750, instruction: 'Mengayunkan kedua telapak tangan terbuka secara bergantian ke depan.' },
      'kembali':     { label: 'Kembali',      poseKey: 'sama_sama',    durationMs: 1650, instruction: 'Mengayunkan kedua telapak tangan terbuka ke arah depan.' },
      'maaf':        { label: 'Maaf',         poseKey: 'maaf',         durationMs: 1800, instruction: 'Mengusapkan telapak tangan kanan secara melingkar lembut di tengah dada.' },
      'tolong':      { label: 'Tolong',       poseKey: 'tolong',       durationMs: 1750, instruction: 'Menumpukan kepalan tangan kanan di atas telapak tangan kiri dan mengangkatnya bersama.' },
      'bantu':       { label: 'Bantu',        poseKey: 'tolong',       durationMs: 1750, instruction: 'Mengangkat kedua tangan yang saling bertumpu sebagai tanda membantu.' },
      'permisi':     { label: 'Permisi',      poseKey: 'permisi',      durationMs: 1750, instruction: 'Merapatkan kedua telapak tangan di depan dada disertai anggukan sopan.' },
      'salam':       { label: 'Salam',        poseKey: 'permisi',      durationMs: 1750, instruction: 'Merapatkan kedua telapak tangan di depan dada sebagai tanda hormat.' },
      'iya':         { label: 'Iya',          poseKey: 'iya',          durationMs: 1550, instruction: 'Menggerakkan kepalan tangan kanan turun-naik dua kali seiring anggukan kepala.' },
      'ya':          { label: 'Ya',           poseKey: 'iya',          durationMs: 1550, instruction: 'Menggerakkan kepalan tangan kanan turun-naik seiring anggukan kepala.' },
      'setuju':      { label: 'Setuju',       poseKey: 'iya',          durationMs: 1600, instruction: 'Menganggukkan kepalan tangan dan kepala secara mantap.' },
      'tidak':       { label: 'Tidak',        poseKey: 'tidak',        durationMs: 1650, instruction: 'Mengibaskan telapak tangan terbuka ke kiri dan kanan disertai gelengan lembut.' },
      'bukan':       { label: 'Bukan',        poseKey: 'tidak',        durationMs: 1650, instruction: 'Mengibaskan telapak tangan terbuka ke kiri dan kanan.' },
      'jangan':      { label: 'Jangan',       poseKey: 'tidak',        durationMs: 1650, instruction: 'Menggerakkan telapak tangan terbuka menolak lembut ke samping.' },
      'makan':       { label: 'Makan',        poseKey: 'makan',        durationMs: 1650, instruction: 'Merapatkan ujung jari tangan kanan dan mendekatkannya ke mulut dua kali.' },
      'minum':       { label: 'Minum',        poseKey: 'minum',        durationMs: 1650, instruction: 'Membentuk huruf C seperti memegang gelas dan memiringkannya ke arah mulut.' },
      'mau':         { label: 'Mau',          poseKey: 'mau',          durationMs: 1650, instruction: 'Menarik kedua telapak tangan terbuka perlahan ke arah dada.' },
      'ingin':       { label: 'Ingin',        poseKey: 'mau',          durationMs: 1650, instruction: 'Menarik kedua tangan dengan jari menekuk lembut ke arah dada.' },
      'dan':         { label: 'Dan',          poseKey: 'dan',          durationMs: 1450, instruction: 'Mempertemukan ibu jari dan telunjuk kedua tangan di depan dada.' },
      'dengan':      { label: 'Dengan',       poseKey: 'dan',          durationMs: 1500, instruction: 'Menyatukan kedua tangan di depan dada sebagai tanda kebersamaan.' },
      'bisa':        { label: 'Bisa',         poseKey: 'bisa',         durationMs: 1550, instruction: 'Menggerakkan kedua tangan mengepal turun secara mantap bersamaan.' },
      'dapat':       { label: 'Dapat',        poseKey: 'bisa',         durationMs: 1550, instruction: 'Menggerakkan kedua tangan mengepal turun bersamaan.' },
      'bagus':       { label: 'Bagus',        poseKey: 'bagus',        durationMs: 1550, instruction: 'Mengangkat ibu jari tangan kanan tegak di depan dada.' },
      'baik':        { label: 'Baik',         poseKey: 'bagus',        durationMs: 1550, instruction: 'Mengangkat ibu jari dengan senyum ramah di depan dada.' },
      'sehat':       { label: 'Sehat',        poseKey: 'sehat',        durationMs: 1750, instruction: 'Menyentuhkan kedua tangan ke bahu lalu mengepal mantap di depan dada.' },
      'rumah':       { label: 'Rumah',        poseKey: 'rumah',        durationMs: 1700, instruction: 'Mempertemukan ujung jari kedua tangan membentuk atap segitiga.' },
      'pulang':      { label: 'Pulang',       poseKey: 'rumah',        durationMs: 1700, instruction: 'Membentuk atap segitiga dengan kedua tangan di depan dada.' },
      'belajar':     { label: 'Belajar',      poseKey: 'belajar',      durationMs: 1750, instruction: 'Membuka telapak tangan kiri seperti buku dan mengangkat jari tangan kanan ke kening.' },
      'kerja':       { label: 'Kerja',        poseKey: 'kerja',        durationMs: 1700, instruction: 'Mengetukkan pergelangan kepalan tangan kanan di atas tangan kiri dua kali.' },
      'bekerja':     { label: 'Bekerja',      poseKey: 'kerja',        durationMs: 1700, instruction: 'Mengetukkan kedua pergelangan tangan mengepal secara berirama.' },
      'pagi':        { label: 'Pagi',         poseKey: 'pagi',         durationMs: 1750, instruction: 'Menaikkan lengan kanan perlahan dari balik lengan kiri seperti matahari terbit.' },
      'malam':       { label: 'Malam',        poseKey: 'malam',        durationMs: 1750, instruction: 'Menurunkan telapak tangan kanan menutupi lengan kiri seperti matahari terbenam.' },
      'banyak':      { label: 'Banyak',       poseKey: 'banyak',       durationMs: 1700, instruction: 'Membentangkan kedua telapak tangan terbuka lebar dari tengah ke samping.' },
      'selesai':     { label: 'Selesai',      poseKey: 'selesai',      durationMs: 1700, instruction: 'Menghadapkan kedua telapak tangan lalu mengibaskannya keluar ke samping dengan tegas.' },
      'sudah':       { label: 'Sudah',        poseKey: 'selesai',      durationMs: 1700, instruction: 'Mengibaskan kedua telapak tangan terbuka keluar ke samping.' },
      'habis':       { label: 'Habis',        poseKey: 'selesai',      durationMs: 1700, instruction: 'Mengibaskan kedua telapak tangan terbuka keluar ke samping.' }
    };

    // Konfigurasi 5 Jari untuk Ejaan Jari Abjad Isyarat A-Z
    const ALPHABET_FINGER_PROFILES = {
      A: { fingers: [0.85, 0.05, 0.05, 0.05, 0.05], spread: 0.15, wristRot: 0,   note: 'Mengepalkan keempat jari rapat dengan ibu jari tegak di sisi telapak.' },
      B: { fingers: [0.15, 1.00, 1.00, 1.00, 1.00], spread: 0.10, wristRot: 0,   note: 'Meluruskan keempat jari rapat ke atas dan melipat ibu jari ke telapak.' },
      C: { fingers: [0.65, 0.58, 0.58, 0.58, 0.58], spread: 0.25, wristRot: -15, note: 'Melengkungkan ibu jari dan keempat jari membentuk huruf C.' },
      D: { fingers: [0.45, 1.00, 0.20, 0.20, 0.20], spread: 0.15, wristRot: 0,   note: 'Menegakkan jari telunjuk lurus sementara ujung jari lain menyentuh ibu jari.' },
      E: { fingers: [0.20, 0.32, 0.32, 0.32, 0.32], spread: 0.12, wristRot: 0,   note: 'Menekuk keempat ujung jari ke arah ibu jari di depan telapak.' },
      F: { fingers: [0.45, 0.30, 1.00, 1.00, 1.00], spread: 0.45, wristRot: 0,   note: 'Mempertemukan ujung telunjuk dengan ibu jari, tiga jari lainnya tegak.' },
      G: { fingers: [0.80, 0.95, 0.05, 0.05, 0.05], spread: 0.25, wristRot: -48, note: 'Mengarahkan jari telunjuk dan ibu jari sejajar mendatar ke samping.' },
      H: { fingers: [0.35, 0.95, 0.95, 0.05, 0.05], spread: 0.12, wristRot: -48, note: 'Meluruskan jari telunjuk dan jari tengah rapat mendatar ke samping.' },
      I: { fingers: [0.25, 0.05, 0.05, 0.05, 1.00], spread: 0.20, wristRot: 0,   note: 'Menegakkan jari kelingking lurus ke atas sementara jari lain mengepal.' },
      J: { fingers: [0.25, 0.05, 0.05, 0.05, 1.00], spread: 0.20, wristRot: 14,  note: 'Menegakkan jari kelingking dan mengayunkannya membentuk lengkung J.' },
      K: { fingers: [0.75, 1.00, 0.95, 0.05, 0.05], spread: 0.55, wristRot: 0,   note: 'Menegakkan telunjuk dan jari tengah membentuk huruf V dengan ibu jari di tengah.' },
      L: { fingers: [1.00, 1.00, 0.05, 0.05, 0.05], spread: 0.85, wristRot: 0,   note: 'Membentuk sudut siku-siku huruf L menggunakan ibu jari dan telunjuk.' },
      M: { fingers: [0.25, 0.38, 0.38, 0.38, 0.05], spread: 0.10, wristRot: 5,   note: 'Melipat tiga jari (telunjuk, tengah, manis) menumpu di atas ibu jari.' },
      N: { fingers: [0.25, 0.40, 0.40, 0.05, 0.05], spread: 0.10, wristRot: 5,   note: 'Melipat jari telunjuk dan jari tengah menumpu di atas ibu jari.' },
      O: { fingers: [0.55, 0.48, 0.48, 0.48, 0.48], spread: 0.15, wristRot: -8,  note: 'Mempertemukan semua ujung jari dengan ibu jari membentuk lingkaran O.' },
      P: { fingers: [0.70, 0.95, 0.80, 0.05, 0.05], spread: 0.45, wristRot: 45,  note: 'Mengarahkan posisi jari K condong ke bawah.' },
      Q: { fingers: [0.75, 0.95, 0.05, 0.05, 0.05], spread: 0.30, wristRot: 52,  note: 'Mengarahkan jari telunjuk dan ibu jari menunjuk ke bawah.' },
      R: { fingers: [0.25, 1.00, 0.96, 0.05, 0.05], spread: 0.04, wristRot: 0,   note: 'Menyilangkan jari tengah di belakang jari telunjuk yang tegak.' },
      S: { fingers: [0.35, 0.02, 0.02, 0.02, 0.02], spread: 0.08, wristRot: 0,   note: 'Mengepalkan seluruh jari erat dengan ibu jari melintang di depan jari.' },
      T: { fingers: [0.55, 0.35, 0.05, 0.05, 0.05], spread: 0.12, wristRot: 0,   note: 'Menyelipkan ujung ibu jari di antara lipatan jari telunjuk dan tengah.' },
      U: { fingers: [0.25, 1.00, 1.00, 0.05, 0.05], spread: 0.08, wristRot: 0,   note: 'Menegakkan jari telunjuk dan jari tengah rapat lurus ke atas.' },
      V: { fingers: [0.25, 1.00, 1.00, 0.05, 0.05], spread: 0.65, wristRot: 0,   note: 'Menegakkan jari telunjuk dan jari tengah terbuka membentuk huruf V.' },
      W: { fingers: [0.25, 1.00, 1.00, 1.00, 0.05], spread: 0.55, wristRot: 0,   note: 'Menegakkan tiga jari (telunjuk, tengah, manis) terbuka membentuk W.' },
      X: { fingers: [0.30, 0.55, 0.05, 0.05, 0.05], spread: 0.15, wristRot: -6,  note: 'Menekuk jari telunjuk membentuk kait sementara jari lainnya mengepal.' },
      Y: { fingers: [1.00, 0.05, 0.05, 0.05, 1.00], spread: 0.90, wristRot: 0,   note: 'Merentangkan ibu jari dan jari kelingking keluar membentuk huruf Y.' },
      Z: { fingers: [0.30, 1.00, 0.05, 0.05, 0.05], spread: 0.15, wristRot: 8,   note: 'Menggerakkan jari telunjuk menelusuri garis zig-zag huruf Z di udara.' }
    };

    // --------------------------------------------------------------------------
    // 2. UTILITAS: API SERVER (FLASK + MYSQL), ESCAPE HTML & CACHE RIWAYAT
    // --------------------------------------------------------------------------
    const THEME_KEY = 'wicara_ui_theme_v3';   // preferensi tema disimpan di browser; sisanya di MySQL
    const MODE_LABEL = { isyarat_kata: 'Isyarat Kata', eja_jari: 'Eja Jari A–Z', tulis_udara: 'Tulis Udara', peraga_balas: 'Balasan Peraga Isyarat',
                         isyarat_ke_suara: 'Isyarat Kata', suara_ke_isyarat: 'Balasan Peraga Isyarat' };
    let historyCache = [];

    function escapeHtml(value) {
      return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    async function api(path, options = {}) {
      const opts = {
        method: options.method || 'GET',
        headers: { 'X-Requested-With': 'wicara' },
        credentials: 'same-origin'
      };
      if (options.body !== undefined) {
        opts.headers['Content-Type'] = 'application/json';
        opts.body = JSON.stringify(options.body);
      }
      try {
        const res = await fetch(path, opts);
        let data = {};
        try { data = await res.json(); } catch (e) { /* respons bukan JSON */ }
        if (res.status === 401 && appState.user && !options.skipAuthRedirect) {
          resetToAuthScreen('Sesi berakhir. Silakan masuk kembali.');
        }
        return { ok: res.ok, status: res.status, data };
      } catch (e) {
        return { ok: false, status: 0, data: { error: 'Tidak dapat terhubung ke server WICARA.' } };
      }
    }

    // Konstanta ekstraksi tangan - HARUS sama dengan train_wicara.py
    const SEQ_LEN = 30;
    const FEATURES = 126;   // 2 tangan x 21 titik x (x, y, z)
    const HAND_CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

    // State Global Aplikasi
    let appState = {
      user: null,
      activeTab: 'translator',
      // Tab 1: Penerjemah Isyarat
      cameraOn: false,
      cameraStream: null,
      activeCamDemoPose: null,
      camDemoTimer: null,
      translatedTokens: [],
      autoTalkback: true,
      // Tab 2: Peraga Isyarat Virtual
      signerTokens: [],
      signerIndex: 0,
      signerPlaying: false,
      signerSpeed: 1.0,
      signerTokenElapsed: 0,
      lastFrameTime: 0,
      signerCharacter: 'raden',
      voiceToSignListening: false,
      speechRecognition: null,
      // Penerjemah webcam (MediaPipe Hands + prediksi server)
      translatedConf: [],
      handsInstance: null,
      trackingActive: false,
      trackBusy: false,
      frameBuffer: [],
      lastLandmarks: [],
      predictBusy: false,
      lastPredictAt: 0,
      lastAcceptedKode: null,
      lastAcceptedAt: 0,
      // Mode kamera (word | spell | air), perangkai kata otomatis, layar penuh, tulis udara
      cameraInputMode: 'word',
      cameraFullscreen: false,
      wordModelActive: false,
      letterModelActive: false,
      airModelActive: false,
      translatedSaved: [],
      spellingBuffer: [],
      spellingConfs: [],
      spellingMode: 'eja_jari',
      assemblerInterval: null,
      suggestionPrefix: '',
      suggestions: [],
      airStrokes: [],
      airCurrentStroke: null,
      airDrawingActive: false,
      airPenActive: false,
      airPenLostAt: 0,
      airAutoDetectTimer: null,
      airBusy: false,
      letterBusy: false,
      lastLetterAt: 0,
      letterCandidate: null,
      letterVotes: 0,
      lastCommittedLetter: null,
      lastCommitAt: 0,
      letterReleased: true,
      lastHandAt: 0
    };

    // --------------------------------------------------------------------------
    // 3. TEMA (MODE TERANG / GELAP) & TOAST NOTIFIKASI
    // --------------------------------------------------------------------------
    function initTheme() {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === 'dark') {
        document.documentElement.classList.add('dark');
      } else {
        document.documentElement.classList.remove('dark');
      }
    }

    function toggleTheme() {
      const isDark = document.documentElement.classList.toggle('dark');
      localStorage.setItem(THEME_KEY, isDark ? 'dark' : 'light');
      showToast(isDark ? 'Mode Gelap Keraton diaktifkan' : 'Mode Terang Kertas Lontar diaktifkan');
    }

    function showToast(message) {
      const rack = document.getElementById('toast-rack');
      const card = document.createElement('div');
      card.className = 'pointer-events-auto px-4 py-3 rounded-xl bg-nila-850 text-lontar-ivory border border-prada-500/45 shadow-lg text-xs font-medium flex items-center gap-2.5 transition-all duration-300 opacity-0 translate-y-2';
      card.innerHTML = `
        <svg class="w-4 h-4 text-prada-400 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="16" x2="12" y2="12"/>
          <line x1="12" y1="8" x2="12.01" y2="8"/>
        </svg>
        <span class="toast-msg"></span>
      `;
      card.querySelector('.toast-msg').textContent = message;
      rack.appendChild(card);
      requestAnimationFrame(() => card.classList.remove('opacity-0', 'translate-y-2'));
      setTimeout(() => {
        card.classList.add('opacity-0', 'translate-y-2');
        setTimeout(() => card.remove(), 260);
      }, 2800);
    }

    // --------------------------------------------------------------------------
    // 4. OTENTIKASI (MASUK, BUAT AKUN & KELUAR)
    // --------------------------------------------------------------------------
    function switchAuthTab(mode) {
      const btnLogin = document.getElementById('auth-tab-login');
      const btnReg = document.getElementById('auth-tab-register');
      const formLogin = document.getElementById('form-login');
      const formReg = document.getElementById('form-register');
      clearAuthFeedback();
      document.getElementById('form-forgot').classList.add('hidden');
      document.getElementById('auth-tab-switcher').classList.remove('hidden');

      if (mode === 'login') {
        btnLogin.className = 'px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs';
        btnLogin.setAttribute('aria-selected', 'true');
        btnReg.className = 'px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white';
        btnReg.setAttribute('aria-selected', 'false');
        formLogin.classList.remove('hidden');
        formReg.classList.add('hidden');
      } else {
        btnReg.className = 'px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs';
        btnReg.setAttribute('aria-selected', 'true');
        btnLogin.className = 'px-5 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white';
        btnLogin.setAttribute('aria-selected', 'false');
        formReg.classList.remove('hidden');
        formLogin.classList.add('hidden');
      }
    }

    function showAuthFeedback(text) {
      const el = document.getElementById('auth-feedback');
      el.textContent = text;
      el.className = 'mb-4 px-4 py-3 rounded-xl text-xs font-medium border bg-rose-50 dark:bg-rose-950/50 border-rose-300 dark:border-rose-800 text-rose-800 dark:text-rose-200';
      el.classList.remove('hidden');
    }

    function clearAuthFeedback() {
      document.getElementById('auth-feedback').classList.add('hidden');
    }

    function togglePasswordVisibility(inputId, btn) {
      const input = document.getElementById(inputId);
      const eyeOpen = btn.querySelector('.icon-eye-open');
      const eyeClosed = btn.querySelector('.icon-eye-closed');
      if (input.type === 'password') {
        input.type = 'text';
        eyeOpen.classList.add('hidden');
        eyeClosed.classList.remove('hidden');
      } else {
        input.type = 'password';
        eyeOpen.classList.remove('hidden');
        eyeClosed.classList.add('hidden');
      }
    }

    async function handleLogin(event) {
      event.preventDefault();
      clearAuthFeedback();
      const email = document.getElementById('login-email').value.trim();
      const password = document.getElementById('login-password').value;
      const res = await api('/api/login', { method: 'POST', body: { email, password }, skipAuthRedirect: true });
      if (!res.ok) {
        const hint = res.status === 401 ? ' Lupa kata sandi? Gunakan tautan di bawah kolom kata sandi.' : '';
        showAuthFeedback((res.data.error || 'Gagal masuk. Coba lagi.') + hint);
        return;
      }
      document.getElementById('login-password').value = '';
      await completeUserLogin(res.data.user);
    }

    async function handleRegister(event) {
      event.preventDefault();
      clearAuthFeedback();
      const fullName = document.getElementById('reg-fullname').value.trim();
      const email = document.getElementById('reg-email').value.trim();
      const role = document.getElementById('reg-role').value;
      const charRadio = document.querySelector('input[name="reg-character"]:checked');
      const favoriteCharacter = charRadio ? charRadio.value : 'raden';
      const password = document.getElementById('reg-password').value;

      if (fullName.length < 2) {
        showAuthFeedback('Nama lengkap minimal 2 karakter.');
        return;
      }
      const res = await api('/api/register', {
        method: 'POST',
        body: { fullName, email, role, favoriteCharacter, password },
        skipAuthRedirect: true
      });
      if (!res.ok) {
        showAuthFeedback(res.data.error || 'Pendaftaran gagal. Coba lagi.');
        return;
      }
      document.getElementById('reg-password').value = '';
      await completeUserLogin(res.data.user);
    }

    async function completeUserLogin(userObj, opts = {}) {
      appState.user = {
        id: userObj.id,
        fullName: userObj.fullName,
        email: userObj.email,
        role: userObj.role,
        favoriteCharacter: userObj.favoriteCharacter || 'raden',
        createdAt: userObj.createdAt || null
      };
      appSettings = { ...DEFAULT_SETTINGS, ...(userObj.settings || {}) };

      refreshHeaderUser();
      setSignerCharacter(appState.user.favoriteCharacter, true);
      applySettings();
      syncSettingsUI();

      document.getElementById('auth-screen').classList.add('hidden');
      document.getElementById('main-app-shell').classList.remove('hidden');

      appState.translatedTokens = [];
      appState.translatedConf = [];
      appState.translatedSaved = [];
      renderTranslatedSentence();
      renderAvatarQuickPhrases();
      switchAppTab('translator');
      resizeAllCanvases();

      await Promise.all([refreshHistory(), loadDictionaryFromServer()]);
      renderProfilePage();
      if (!opts.silent) showToast(`Selamat datang, ${appState.user.fullName}`);
    }

    function resetToAuthScreen(message) {
      if (appState.cameraOn) toggleTranslatorCamera();
      if (appState.voiceToSignListening && appState.speechRecognition) {
        appState.speechRecognition.stop();
      }
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      appState.signerPlaying = false;
      appState.signerTokens = [];
      appState.user = null;
      historyCache = [];
      document.documentElement.style.fontSize = '';

      document.getElementById('main-app-shell').classList.add('hidden');
      document.getElementById('auth-screen').classList.remove('hidden');
      switchAuthTab('login');
      if (message) showToast(message);
    }

    async function handleLogout() {
      await api('/api/logout', { method: 'POST', skipAuthRedirect: true });
      resetToAuthScreen('Anda telah keluar dari akun');
    }

    // --------------------------------------------------------------------------
    // 5. NAVIGASI 3 TAB UTAMA
    // --------------------------------------------------------------------------
    function switchAppTab(tabKey) {
      appState.activeTab = tabKey;

      const tabs = {
        translator: { view: 'view-translator', btn: 'nav-tab-translator', display: 'grid' },
        avatar:     { view: 'view-avatar',     btn: 'nav-tab-avatar',     display: 'grid' },
        dictionary: { view: 'view-dictionary', btn: 'nav-tab-dictionary', display: 'block' },
        profile:    { view: 'view-profile',    btn: null,                 display: 'grid' },
        settings:   { view: 'view-settings',   btn: null,                 display: 'grid' }
      };

      Object.entries(tabs).forEach(([key, cfg]) => {
        const viewEl = document.getElementById(cfg.view);
        const btnEl = cfg.btn ? document.getElementById(cfg.btn) : null;
        const isDict = key === 'dictionary';
        const extra = isDict ? ' inline-flex items-center justify-center gap-1.5' : '';

        if (key === tabKey) {
          viewEl.classList.remove('hidden');
          if (cfg.display === 'grid') viewEl.classList.add('grid');
          viewEl.classList.remove('view-enter');
          void viewEl.offsetWidth;
          viewEl.classList.add('view-enter');
          if (btnEl) btnEl.className = 'px-2.5 sm:px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs' + extra;
        } else {
          viewEl.classList.add('hidden');
          viewEl.classList.remove('grid');
          if (btnEl) btnEl.className = 'px-2.5 sm:px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white' + extra;
        }
      });

      resizeAllCanvases();
      if (tabKey === 'dictionary') {
        renderDictionaryList();
        renderHistoryRows();
      }
      if (tabKey === 'profile') renderProfilePage();
      if (tabKey === 'settings') syncSettingsUI();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    function resizeAllCanvases() {
      const stage = document.getElementById('translator-stage');
      const tCanvas = document.getElementById('translator-canvas');
      const aCanvas = document.getElementById('air-writing-canvas');
      if (!stage) return;
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        if (tCanvas) {
          tCanvas.width = Math.round(rect.width);
          tCanvas.height = Math.round(rect.height);
        }
        if (aCanvas) {
          aCanvas.width = Math.round(rect.width);
          aCanvas.height = Math.round(rect.height);
          if (appState.cameraInputMode === 'air') redrawAirWritingCanvas();
        }
      }
    }

    // --------------------------------------------------------------------------
    // 6. TAB 1: PENERJEMAH ISYARAT (KAMERA, TITIK SENDI JARI & TALKBACK)
    // --------------------------------------------------------------------------
    function renderQuickSignButtons() {
      const grid = document.getElementById('quick-sign-grid');
      if (!grid) return;
      grid.innerHTML = '';

      SIGN_DICTIONARY.filter(item => item.inQuickTranslator).forEach(item => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.onclick = () => triggerQuickSignDemo(item);
        btn.className = 'text-left px-3 py-2.5 rounded-xl bg-lontar-bg dark:bg-nila-950 hover:bg-nila-850 hover:text-white dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors flex flex-col justify-between gap-1';
        btn.innerHTML = `
          <span class="text-xs font-bold leading-tight">${escapeHtml(item.title)}</span>
          <span class="text-[10px] font-medium text-prada-700 dark:text-prada-400">${escapeHtml(item.hands)}</span>
        `;
        grid.appendChild(btn);
      });
    }

    async function triggerQuickSignDemo(item) {
      let phrase = item.title;
      let confidence = 1;
      const res = await api('/api/predict', { method: 'POST', body: { demo_word: item.id } });
      if (res.ok && res.data.word) {
        phrase = res.data.word;
        confidence = res.data.confidence || 1;
      } else if (item.id === 'nama_saya' && appState.user) {
        phrase = `Nama saya ${appState.user.fullName}`;
      }
      acceptTranslatedWord(phrase, confidence, { demoPose: item.poseKey });
    }

    function showActivePill(text, ms, demoPose) {
      clearTimeout(appState.camDemoTimer);
      appState.activeCamDemoPose = demoPose || null;
      const standby = document.getElementById('translator-standby-card');
      const pill = document.getElementById('translator-active-pill');
      if (standby) standby.classList.add('hidden');
      if (pill) {
        pill.classList.remove('hidden');
        pill.classList.add('flex');
        document.getElementById('translator-active-text').textContent = text;
      }
      appState.camDemoTimer = setTimeout(() => {
        appState.activeCamDemoPose = null;
        if (pill) {
          pill.classList.add('hidden');
          pill.classList.remove('flex');
        }
        if (standby && !appState.cameraOn && appState.cameraInputMode !== 'air') standby.classList.remove('hidden');
      }, ms || 1700);
    }

    // Satu pintu masuk untuk semua kata yang masuk ke kotak kalimat (kata isyarat, kata hasil ejaan, kata tulis udara).
    function acceptTranslatedWord(phrase, confidence, opts = {}) {
      showActivePill(`Terdeteksi: ${phrase}`, 2400, opts.demoPose);

      appState.translatedTokens.push(phrase);
      appState.translatedConf.push(confidence);
      appState.translatedSaved.push(!!opts.autoSave);
      renderTranslatedSentence();

      if (appState.autoTalkback) {
        speakIndonesianSpeech(phrase);
      }
      if (opts.autoSave) {
        const pct = Math.max(0, Math.min(100, Math.round((confidence || 1) * 1000) / 10));
        addHistoryRecord(opts.mode || 'isyarat_kata', phrase, pct);
      }
    }

    function setModelBadge(wordActive) {
      if (typeof wordActive === 'boolean') appState.wordModelActive = wordActive;
      const el = document.getElementById('model-badge');
      if (!el) return;
      const m = appState.cameraInputMode;
      const info = {
        word: { on: appState.wordModelActive, onText: 'Model LSTM Aktif', offText: 'Mode Simulasi',
                onTip: 'Prediksi isyarat memakai model LSTM terlatih.',
                offTip: 'Model LSTM belum tersedia. Webcam hanya mengenali beberapa pola kasar; gunakan Simulasi Gerakan.' },
        spell: { on: appState.letterModelActive, onText: 'Model Huruf (MLP) Aktif', offText: 'Huruf: Mode Simulasi',
                 onTip: 'Huruf dikenali oleh model MLP terlatih.',
                 offTip: 'Model huruf belum dilatih. Gunakan papan huruf, atau latih: python train_wicara.py train --mode huruf' },
        air: { on: appState.airModelActive, onText: 'Model CNN Aktif', offText: 'Tulis Udara: Pengenal Goresan',
               onTip: 'Huruf tulis udara dikenali oleh model CNN terlatih.',
               offTip: 'Model CNN belum dilatih; memakai tebakan kasar dari bentuk goresan. Latih: python train_wicara.py train --mode udara' }
      }[m];
      if (info.on) {
        el.className = 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold border bg-emerald-50 dark:bg-emerald-950/40 border-emerald-300 dark:border-emerald-800 text-emerald-800 dark:text-emerald-200';
        el.textContent = info.onText;
        el.title = info.onTip;
      } else {
        el.className = 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold border bg-prada-100 dark:bg-prada-500/15 border-prada-500/35 text-prada-700 dark:text-prada-400';
        el.textContent = info.offText;
        el.title = info.offTip;
      }
    }

    // --------------------------------------------------------------------------
    // 3 MODE KAMERA: Isyarat Kata (LSTM) | Eja Jari A-Z (MLP) | Tulis Udara (CNN)
    // --------------------------------------------------------------------------
    function switchCameraInputMode(mode) {
      if (!['word', 'spell', 'air'].includes(mode)) mode = 'word';
      appState.cameraInputMode = mode;
      ['word', 'spell', 'air'].forEach(m => {
        const btn = document.getElementById(`cam-mode-btn-${m}`);
        const panel = document.getElementById(`panel-mode-${m}`);
        if (btn) {
          btn.className = m === mode
            ? 'min-h-[38px] px-2 py-1.5 rounded-lg text-[11px] sm:text-xs font-bold transition-all bg-nila-850 text-white shadow-xs'
            : 'min-h-[38px] px-2 py-1.5 rounded-lg text-[11px] sm:text-xs font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white';
        }
        if (panel) panel.classList.toggle('hidden', m !== mode);
      });

      appState.frameBuffer = [];
      appState.letterCandidate = null;
      appState.letterVotes = 0;
      appState.lastHandAt = performance.now();
      appState.airPenActive = false;
      appState.airCurrentStroke = null;

      const airCanvas = document.getElementById('air-writing-canvas');
      const standby = document.getElementById('translator-standby-card');
      if (mode === 'air') {
        if (airCanvas) airCanvas.classList.remove('hidden');
        if (standby) standby.classList.add('hidden');
        resizeAllCanvases();
        redrawAirWritingCanvas();
      } else {
        if (airCanvas) airCanvas.classList.add('hidden');
        if (!appState.cameraOn && !appState.activeCamDemoPose && standby) standby.classList.remove('hidden');
      }
      setModelBadge();
      syncFullscreenLiveHud();
    }

    function toggleCameraFullscreen(forceState = null) {
      const card = document.getElementById('translator-camera-card');
      const expandIcon = document.getElementById('icon-cam-expand');
      const compressIcon = document.getElementById('icon-cam-compress');
      const btnText = document.getElementById('btn-cam-fullscreen-text');
      const fsHud = document.getElementById('fullscreen-live-hud');
      const pill = document.getElementById('translator-active-pill');
      if (!card) return;
      const next = typeof forceState === 'boolean' ? forceState : !appState.cameraFullscreen;
      appState.cameraFullscreen = next;

      if (next) {
        document.body.classList.add('is-camera-fullscreen');
        card.classList.add('camera-fullscreen-active');
        if (expandIcon) expandIcon.classList.add('hidden');
        if (compressIcon) compressIcon.classList.remove('hidden');
        if (btnText) btnText.textContent = 'Keluar Layar Penuh';
        if (fsHud) fsHud.classList.remove('hidden');
        if (pill) { pill.classList.remove('bottom-3'); pill.classList.add('top-28'); }
        if (document.documentElement.requestFullscreen && !document.fullscreenElement) {
          document.documentElement.requestFullscreen().catch(() => {});
        }
      } else {
        document.body.classList.remove('is-camera-fullscreen');
        card.classList.remove('camera-fullscreen-active');
        if (expandIcon) expandIcon.classList.remove('hidden');
        if (compressIcon) compressIcon.classList.add('hidden');
        if (btnText) btnText.textContent = 'Layar Penuh';
        if (fsHud) fsHud.classList.add('hidden');
        if (pill) { pill.classList.add('bottom-3'); pill.classList.remove('top-28'); }
        if (document.fullscreenElement && document.exitFullscreen) {
          document.exitFullscreen().catch(() => {});
        }
      }
      syncFullscreenLiveHud();
      setTimeout(resizeAllCanvases, 60);
    }

    function syncFullscreenLiveHud() {
      const spellRow = document.getElementById('fs-hud-spelling-row');
      const spellWord = document.getElementById('fs-hud-spelling-word');
      const commitBtn = document.getElementById('fs-btn-commit-word');
      const sentenceText = document.getElementById('fs-hud-sentence-text');
      const quickStrip = document.getElementById('fs-quick-strip');
      if (!spellRow || !sentenceText) return;

      const hasBuf = appState.spellingBuffer.length > 0;
      spellRow.classList.toggle('hidden', !hasBuf);
      spellRow.classList.toggle('flex', hasBuf);
      if (spellWord) spellWord.textContent = appState.spellingBuffer.join(' - ');
      if (commitBtn) commitBtn.classList.toggle('hidden', !hasBuf);
      sentenceText.textContent = appState.translatedTokens.length ? appState.translatedTokens.join(' ') : 'Belum ada kata terkunci.';

      if (!quickStrip) return;
      quickStrip.innerHTML = '';
      const mk = (label, cls, fn) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.onclick = fn;
        b.className = cls;
        b.textContent = label;
        quickStrip.appendChild(b);
      };
      if (appState.cameraInputMode === 'word') {
        SIGN_DICTIONARY.filter(item => item.inQuickTranslator).forEach(item => mk(item.title,
          'px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-nila-850 hover:bg-nila-800 text-lontar-ivory border border-prada-500/35 shrink-0',
          () => triggerQuickSignDemo(item)));
      } else if (appState.cameraInputMode === 'spell') {
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').forEach(ch => mk(ch,
          'w-7 h-7 rounded-lg text-[11px] font-bold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/35 shrink-0',
          () => pushSpelledLetter(ch, 'Eja Jari', 1, 'eja_jari')));
      } else {
        mk('Kenali Huruf', 'px-2.5 py-1 rounded-lg text-[11px] font-bold bg-prada-500 text-nila-950 shrink-0', () => recognizeAirWritingStroke());
        mk('Hapus Goresan', 'px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-nila-850 text-white border border-prada-500/35 shrink-0', () => clearAirWritingCanvas());
      }
    }

    function renderFingerspellKeypad() {
      const grid = document.getElementById('fingerspell-keypad-grid');
      if (!grid) return;
      grid.innerHTML = '';
      'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').forEach(ch => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.onclick = () => pushSpelledLetter(ch, 'Eja Jari', 1, 'eja_jari');
        btn.className = 'min-h-[38px] rounded-xl bg-lontar-bg dark:bg-nila-950 hover:bg-nila-850 hover:text-white dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 text-xs font-bold transition-colors';
        btn.textContent = ch;
        grid.appendChild(btn);
      });
    }

    function setLetterLive(text) {
      const el = document.getElementById('letter-live');
      if (el) el.textContent = text;
    }

    // --------------------------------------------------------------------------
    // PERANGKAI HURUF OTOMATIS: huruf -> kata (1,5 dtk tanpa huruf baru) -> kalimat + suara + riwayat
    // --------------------------------------------------------------------------
    function pushSpelledLetter(letter, sourceLabel, confidence, mode) {
      const ch = String(letter || '').toUpperCase().replace(/[^A-Z]/g, '').slice(0, 1);
      if (!ch) return;
      if (appState.spellingBuffer.length >= 24) {
        showToast('Satu kata maksimal 24 huruf.');
        return;
      }
      appState.spellingBuffer.push(ch);
      appState.spellingConfs.push(typeof confidence === 'number' ? confidence : 1);
      appState.spellingMode = mode === 'tulis_udara' ? 'tulis_udara' : 'eja_jari';
      showActivePill(`${sourceLabel || 'Eja Jari'}: Huruf ${ch}`, 1400, null);
      renderAssemblerUI();
      startAssemblerAutoCommitTimer();
    }

    function startAssemblerAutoCommitTimer() {
      clearInterval(appState.assemblerInterval);
      const totalMs = 1500;
      const stepMs = 50;
      let elapsed = 0;
      const bar = document.getElementById('assembler-countdown-bar');
      const label = document.getElementById('assembler-timer-label');
      if (bar) bar.style.width = '100%';
      if (label) label.textContent = 'Mengunci dalam 1.5 dtk...';
      appState.assemblerInterval = setInterval(() => {
        elapsed += stepMs;
        const remain = Math.max(0, 1 - elapsed / totalMs);
        if (bar) bar.style.width = `${(remain * 100).toFixed(0)}%`;
        if (label) label.textContent = `Mengunci dalam ${(Math.max(0, totalMs - elapsed) / 1000).toFixed(1)} dtk...`;
        if (elapsed >= totalMs) {
          clearInterval(appState.assemblerInterval);
          commitAssembledWord();
        }
      }, stepMs);
    }

    function backspaceAssemblerLetter() {
      if (!appState.spellingBuffer.length) return;
      appState.spellingBuffer.pop();
      appState.spellingConfs.pop();
      if (!appState.spellingBuffer.length) {
        clearInterval(appState.assemblerInterval);
        renderAssemblerUI();
      } else {
        renderAssemblerUI();
        startAssemblerAutoCommitTimer();
      }
    }

    function applyAutocompleteWord(fullWord) {
      clearInterval(appState.assemblerInterval);
      const have = appState.spellingBuffer.length;
      appState.spellingBuffer = fullWord.split('');
      while (appState.spellingConfs.length < appState.spellingBuffer.length) appState.spellingConfs.push(1);
      appState.spellingConfs.length = appState.spellingBuffer.length;
      commitAssembledWord();
    }

    function commitAssembledWord() {
      clearInterval(appState.assemblerInterval);
      if (!appState.spellingBuffer.length) return;
      const raw = appState.spellingBuffer.join('');
      const confs = appState.spellingConfs;
      const avg = confs.length ? confs.reduce((x, y) => x + y, 0) / confs.length : 1;
      const mode = appState.spellingMode;
      appState.spellingBuffer = [];
      appState.spellingConfs = [];
      appState.suggestions = [];
      appState.suggestionPrefix = '';
      renderAssemblerUI();
      const word = raw.charAt(0) + raw.slice(1).toLowerCase();
      acceptTranslatedWord(word, avg, { mode, autoSave: true });
    }

    async function loadSuggestions(prefix) {
      const res = await api(`/api/autocomplete?prefix=${encodeURIComponent(prefix)}`);
      if (!res.ok || appState.spellingBuffer.join('') !== prefix) return;
      appState.suggestionPrefix = prefix;
      appState.suggestions = res.data.suggestions || [];
      renderSuggestionRow();
    }

    function renderSuggestionRow() {
      const row = document.getElementById('assembler-suggestions-row');
      const list = document.getElementById('assembler-suggestions-list');
      if (!row || !list) return;
      const prefix = appState.spellingBuffer.join('');
      const items = appState.suggestionPrefix === prefix ? appState.suggestions.slice(0, 4) : [];
      row.classList.toggle('hidden', items.length === 0);
      row.classList.toggle('flex', items.length > 0);
      list.innerHTML = '';
      items.forEach(word => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.onclick = () => applyAutocompleteWord(word);
        btn.className = 'min-h-[30px] px-2.5 py-1 rounded-lg text-[11px] font-bold bg-nila-850 hover:bg-nila-800 text-prada-300 border border-prada-500/40 shrink-0 transition-colors';
        btn.textContent = word;
        list.appendChild(btn);
      });
    }

    function renderAssemblerUI() {
      const tilesBox = document.getElementById('assembler-tiles-box');
      const actionsRow = document.getElementById('assembler-actions-row');
      const bar = document.getElementById('assembler-countdown-bar');
      const label = document.getElementById('assembler-timer-label');
      syncFullscreenLiveHud();
      if (!tilesBox) return;

      if (!appState.spellingBuffer.length) {
        tilesBox.innerHTML = `
          <span class="text-xs text-lontar-muted dark:text-slate-400 px-1">
            Huruf dari Eja Jari atau Tulis Udara akan dirangkai menjadi satu kata utuh di sini.
          </span>`;
        if (actionsRow) actionsRow.classList.add('hidden');
        renderSuggestionRow();
        if (bar) bar.style.width = '0%';
        if (label) label.textContent = 'Siaga Ejaan';
        return;
      }

      tilesBox.innerHTML = '';
      appState.spellingBuffer.forEach(ch => {
        const tile = document.createElement('span');
        tile.className = 'w-8 h-9 rounded-lg bg-prada-500 text-nila-950 border border-nila-950/25 font-bold text-sm flex items-center justify-center shadow-2xs';
        tile.textContent = ch;
        tilesBox.appendChild(tile);
      });
      const preview = document.createElement('span');
      preview.className = 'ml-auto text-xs font-bold text-nila-850 dark:text-prada-300 px-2';
      preview.textContent = `= ${appState.spellingBuffer.join('')}`;
      tilesBox.appendChild(preview);
      if (actionsRow) actionsRow.classList.remove('hidden');
      renderSuggestionRow();
      loadSuggestions(appState.spellingBuffer.join(''));
    }

    // --------------------------------------------------------------------------
    // EJA JARI (MLP): huruf per frame lewat /api/predict/letter, 5 suara berturut-turut = 1 huruf
    // --------------------------------------------------------------------------
    function handleLetterFrame(lms) {
      const now = performance.now();
      if (!lms.length) {
        appState.letterCandidate = null;
        appState.letterVotes = 0;
        appState.letterReleased = true;
        return;
      }
      appState.lastHandAt = now;
      if (appState.letterBusy || now - appState.lastLetterAt < 140) return;

      const flat = [];
      lms[0].forEach(p => {
        flat.push(Math.round(p.x * 1e5) / 1e5, Math.round(p.y * 1e5) / 1e5, Math.round(p.z * 1e5) / 1e5);
      });
      appState.letterBusy = true;
      appState.lastLetterAt = now;

      api('/api/predict/letter', { method: 'POST', body: { landmarks: flat } }).then(res => {
        appState.letterBusy = false;
        if (!res.ok || appState.cameraInputMode !== 'spell') return;
        const d = res.data;
        const active = d.source !== 'simulasi';
        if (active !== appState.letterModelActive) {
          appState.letterModelActive = active;
          setModelBadge();
        }
        if (!active) {
          setLetterLive('Model huruf belum dilatih. Gunakan papan huruf di bawah.');
          return;
        }
        if (!d.accepted || !d.letter) {
          appState.letterCandidate = null;
          appState.letterVotes = 0;
          setLetterLive('Tahan satu huruf isyarat sekitar 1 detik di depan kamera.');
          return;
        }
        setLetterLive(`Terbaca: ${d.letter} (${Math.round(d.confidence * 100)}%)`);
        if (d.letter === appState.letterCandidate) {
          appState.letterVotes += 1;
        } else {
          appState.letterCandidate = d.letter;
          appState.letterVotes = 1;
        }
        if (appState.letterVotes >= 5) {
          const t = performance.now();
          const sameAsLast = d.letter === appState.lastCommittedLetter;
          const canRepeat = appState.letterReleased || t - appState.lastCommitAt > 1800;
          if (!sameAsLast || canRepeat) {
            pushSpelledLetter(d.letter, 'Eja Jari', d.confidence, 'eja_jari');
            appState.lastCommittedLetter = d.letter;
            appState.lastCommitAt = t;
            appState.letterReleased = false;
            appState.letterVotes = 0;
          }
        }
      });
    }

    // --------------------------------------------------------------------------
    // TULIS UDARA (CNN): ujung telunjuk dari MediaPipe = pena; mouse/sentuh sebagai cadangan
    // --------------------------------------------------------------------------
    function airPenPoint(lm) {
      const canvas = document.getElementById('air-writing-canvas');
      const video = document.getElementById('translator-video');
      const w = canvas.width, h = canvas.height;
      const vw = video.videoWidth || w, vh = video.videoHeight || h;
      const scale = Math.max(w / vw, h / vh);
      const dw = vw * scale, dh = vh * scale;
      const ox = (w - dw) / 2, oy = (h - dh) / 2;
      return { x: w - (ox + lm.x * dw), y: oy + lm.y * dh };  // video dicerminkan lewat CSS
    }

    // Pose "menunjuk": telunjuk lurus, jari tengah/manis/kelingking menekuk (tak bergantung arah tangan).
    function isPointingPose(hand) {
      const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
      const wr = hand[0];
      const ext = (tip, pip) => d(hand[tip], wr) > d(hand[pip], wr) * 1.08;
      return ext(8, 6) && !ext(12, 10) && !ext(16, 14) && !ext(20, 18);
    }

    function handleAirFrame(lms) {
      const now = performance.now();
      const canvas = document.getElementById('air-writing-canvas');
      if (!canvas || canvas.width === 0) return;
      const pointing = lms.length > 0 && isPointingPose(lms[0]);
      if (pointing) {
        appState.airPenLostAt = 0;
        const pt = airPenPoint(lms[0][8]);
        if (!appState.airPenActive) {
          clearTimeout(appState.airAutoDetectTimer);
          appState.airPenActive = true;
          appState.airCurrentStroke = [pt];
          appState.airStrokes.push(appState.airCurrentStroke);
        } else {
          const last = appState.airCurrentStroke[appState.airCurrentStroke.length - 1];
          const sm = { x: last.x * 0.45 + pt.x * 0.55, y: last.y * 0.45 + pt.y * 0.55 };
          if (Math.hypot(sm.x - last.x, sm.y - last.y) > 1.5) appState.airCurrentStroke.push(sm);
        }
        redrawAirWritingCanvas(appState.airCurrentStroke[appState.airCurrentStroke.length - 1]);
      } else if (appState.airPenActive) {
        if (!appState.airPenLostAt) appState.airPenLostAt = now;
        if (now - appState.airPenLostAt > 250) endAirPenStroke();
      }
    }

    function endAirPenStroke() {
      appState.airPenActive = false;
      appState.airPenLostAt = 0;
      const cur = appState.airCurrentStroke;
      appState.airCurrentStroke = null;
      if (cur && cur.length < 3) {   // titik nyasar saat pose berganti
        const i = appState.airStrokes.indexOf(cur);
        if (i >= 0) appState.airStrokes.splice(i, 1);
      }
      redrawAirWritingCanvas();
      scheduleAirAutoDetect();
    }

    function scheduleAirAutoDetect() {
      clearTimeout(appState.airAutoDetectTimer);
      if (appState.airStrokes.flat().length < 4) return;
      appState.airAutoDetectTimer = setTimeout(() => {
        if (!appState.airDrawingActive && !appState.airPenActive && appState.airStrokes.length > 0) {
          recognizeAirWritingStroke();
        }
      }, 1000);   // 1 detik setelah goresan terakhir selesai
    }

    function initAirWritingEvents() {
      const canvas = document.getElementById('air-writing-canvas');
      if (!canvas) return;
      const getPos = (e) => {
        const rect = canvas.getBoundingClientRect();
        const cx = e.touches ? e.touches[0].clientX : e.clientX;
        const cy = e.touches ? e.touches[0].clientY : e.clientY;
        return { x: ((cx - rect.left) / rect.width) * canvas.width, y: ((cy - rect.top) / rect.height) * canvas.height };
      };
      const onStart = (e) => {
        if (appState.cameraInputMode !== 'air') return;
        e.preventDefault();
        clearTimeout(appState.airAutoDetectTimer);
        appState.airDrawingActive = true;
        const pt = getPos(e);
        appState.airCurrentStroke = [pt];
        appState.airStrokes.push(appState.airCurrentStroke);
        redrawAirWritingCanvas(pt);
      };
      const onMove = (e) => {
        if (!appState.airDrawingActive || appState.cameraInputMode !== 'air') return;
        e.preventDefault();
        const pt = getPos(e);
        appState.airCurrentStroke.push(pt);
        redrawAirWritingCanvas(pt);
      };
      const onEnd = (e) => {
        if (!appState.airDrawingActive) return;
        if (e && e.cancelable) e.preventDefault();
        appState.airDrawingActive = false;
        appState.airCurrentStroke = null;
        redrawAirWritingCanvas();
        scheduleAirAutoDetect();
      };
      canvas.addEventListener('mousedown', onStart);
      canvas.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onEnd);
      canvas.addEventListener('touchstart', onStart, { passive: false });
      canvas.addEventListener('touchmove', onMove, { passive: false });
      canvas.addEventListener('touchend', onEnd, { passive: false });
    }

    function clearAirWritingCanvas() {
      clearTimeout(appState.airAutoDetectTimer);
      appState.airStrokes = [];
      appState.airCurrentStroke = null;
      appState.airPenActive = false;
      redrawAirWritingCanvas();
    }

    function redrawAirWritingCanvas(cursorPt = null) {
      const canvas = document.getElementById('air-writing-canvas');
      if (!canvas || canvas.width === 0) return;
      const ctx = canvas.getContext('2d');
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const boxW = Math.min(w * 0.62, 240);
      const boxH = Math.min(h * 0.72, 220);
      const bx = (w - boxW) / 2, by = (h - boxH) / 2;
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = 'rgba(229, 169, 59, 0.35)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx, by, boxW, boxH);
      ctx.restore();

      if (appState.airStrokes.length === 0) {
        ctx.fillStyle = 'rgba(245, 214, 142, 0.85)';
        ctx.font = '600 12px "Plus Jakarta Sans", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Tulis huruf di udara (telunjuk) atau goreskan di layar', w / 2, by + boxH / 2);
        return;
      }
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      appState.airStrokes.forEach(stroke => {
        if (stroke.length < 2) return;
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (let i = 1; i < stroke.length; i++) ctx.lineTo(stroke[i].x, stroke[i].y);
        ctx.strokeStyle = 'rgba(217, 155, 38, 0.35)';
        ctx.lineWidth = 12;
        ctx.stroke();
        ctx.strokeStyle = '#F5D68E';
        ctx.lineWidth = 5;
        ctx.stroke();
      });
      if (cursorPt) {
        ctx.beginPath();
        ctx.arc(cursorPt.x, cursorPt.y, 9, 0, Math.PI * 2);
        ctx.fillStyle = '#D99B26';
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }

    async function recognizeAirWritingStroke() {
      if (appState.airBusy) return;
      clearTimeout(appState.airAutoDetectTimer);
      const strokes = appState.airStrokes.filter(st => st.length >= 1);
      if (strokes.flat().length < 3) {
        showToast('Goreskan bentuk huruf di layar terlebih dahulu');
        return;
      }
      const payload = strokes.map(st => {
        const step = Math.max(1, Math.ceil(st.length / 300));
        const out = [];
        for (let i = 0; i < st.length; i += step) out.push([Math.round(st[i].x * 10) / 10, Math.round(st[i].y * 10) / 10]);
        return out;
      });
      appState.airBusy = true;
      const res = await api('/api/predict/airwriting', { method: 'POST', body: { strokes: payload } });
      appState.airBusy = false;
      if (!res.ok) {
        showToast(res.data.error || 'Gagal mengenali goresan');
        return;
      }
      const d = res.data;
      const cnn = d.source === 'cnn';
      if (cnn !== appState.airModelActive) {
        appState.airModelActive = cnn;
        setModelBadge();
      }
      clearAirWritingCanvas();
      if (!d.accepted || !d.letter) {
        showToast('Huruf kurang jelas, coba tulis lagi');
        return;
      }
      pushSpelledLetter(d.letter, 'Tulis Udara', d.confidence, 'tulis_udara');
    }

    // Vektor 126 fitur per frame: tangan diurutkan dari kiri ke kanan berdasarkan posisi pergelangan,
    // dipadatkan ke slot 0 jika hanya ada satu tangan. Logika yang sama dipakai di train_wicara.py.
    function handsToVector(multiHandLandmarks) {
      const vec = new Array(FEATURES).fill(0);
      if (!multiHandLandmarks || multiHandLandmarks.length === 0) return vec;
      const hands = multiHandLandmarks.slice().sort((a, b) => a[0].x - b[0].x).slice(0, 2);
      hands.forEach((lm, slot) => {
        lm.forEach((p, i) => {
          const o = slot * 63 + i * 3;
          vec[o] = Math.round(p.x * 1e5) / 1e5;
          vec[o + 1] = Math.round(p.y * 1e5) / 1e5;
          vec[o + 2] = Math.round(p.z * 1e5) / 1e5;
        });
      });
      return vec;
    }

    function startHandTracking() {
      if (typeof Hands === 'undefined') {
        showToast('MediaPipe belum termuat (periksa koneksi internet). Gunakan Simulasi Gerakan Cepat.');
        return;
      }
      try {
        const hands = new Hands({
          locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`
        });
        hands.setOptions({ maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.6, minTrackingConfidence: 0.5 });
        hands.onResults(onHandResults);
        appState.handsInstance = hands;
        appState.frameBuffer = [];
        appState.lastLandmarks = [];
        appState.trackBusy = false;
        appState.lastHandAt = performance.now();
        appState.trackingActive = true;
        requestAnimationFrame(trackFrameLoop);
      } catch (e) {
        showToast('Pelacakan tangan gagal dimulai. Gunakan Simulasi Gerakan Cepat.');
      }
    }

    async function trackFrameLoop() {
      if (!appState.trackingActive) return;
      const video = document.getElementById('translator-video');
      if (video.readyState >= 2 && !appState.trackBusy && appState.handsInstance) {
        appState.trackBusy = true;
        try { await appState.handsInstance.send({ image: video }); } catch (e) { /* abaikan frame gagal */ }
        appState.trackBusy = false;
      }
      requestAnimationFrame(trackFrameLoop);
    }

    function stopHandTracking() {
      appState.trackingActive = false;
      const inst = appState.handsInstance;
      appState.handsInstance = null;
      if (inst) { try { inst.close(); } catch (e) { /* abaikan */ } }
      appState.frameBuffer = [];
      appState.lastLandmarks = [];
      appState.airPenActive = false;
    }

    function onHandResults(results) {
      if (!appState.trackingActive) return;
      const lms = results.multiHandLandmarks || [];
      appState.lastLandmarks = lms;
      if (appState.cameraInputMode === 'spell') {
        handleLetterFrame(lms);
        return;
      }
      if (appState.cameraInputMode === 'air') {
        handleAirFrame(lms);
        return;
      }
      appState.frameBuffer.push(handsToVector(lms));
      if (appState.frameBuffer.length > SEQ_LEN) appState.frameBuffer.shift();
      maybePredict();
    }

    async function maybePredict() {
      const buf = appState.frameBuffer;
      const now = performance.now();
      if (buf.length < SEQ_LEN || appState.predictBusy || now - appState.lastPredictAt < 1000) return;
      const withHands = buf.filter(v => v.some(x => x !== 0)).length;
      if (withHands < SEQ_LEN * 0.5) return;   // jangan prediksi saat tangan hampir tidak terlihat

      appState.predictBusy = true;
      appState.lastPredictAt = now;
      const res = await api('/api/predict', { method: 'POST', body: { sequence: buf.slice() } });
      appState.predictBusy = false;
      if (!res.ok) return;

      setModelBadge(res.data.source === 'lstm');
      const d = res.data;
      if (d.accepted && d.word) {
        const t = performance.now();
        if (d.kode !== appState.lastAcceptedKode || t - appState.lastAcceptedAt > 3000) {
          appState.lastAcceptedKode = d.kode;
          appState.lastAcceptedAt = t;
          acceptTranslatedWord(d.word, d.confidence, {});
        }
      }
    }

    function renderTranslatedSentence() {
      const chipsBox = document.getElementById('translated-chips-container');
      const fullBox = document.getElementById('translated-full-box');
      const fullText = document.getElementById('translated-full-sentence');

      syncFullscreenLiveHud();
      if (!chipsBox) return;

      if (appState.translatedTokens.length === 0) {
        chipsBox.innerHTML = `
          <p class="text-xs sm:text-sm text-lontar-muted dark:text-slate-400 py-10 text-center w-full">
            Belum ada kata yang terkunci. Gunakan Isyarat Kata, Eja Jari, atau Tulis Udara.
          </p>`;
        fullBox.classList.add('hidden');
        fullText.textContent = '';
        return;
      }

      chipsBox.innerHTML = '';
      appState.translatedTokens.forEach((word, idx) => {
        const chip = document.createElement('span');
        chip.className = 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-nila-850 text-white border border-prada-500/45 text-xs sm:text-sm font-semibold';
        chip.innerHTML = `
          <span>${escapeHtml(word)}</span>
          <button type="button" onclick="removeTranslatedToken(${idx})" class="text-prada-300 hover:text-white ml-0.5" aria-label="Hapus kata">
            <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <line x1="18" y1="6" x2="6" y2="18"/>
              <line x1="6" y1="6" x2="18" y2="18"/>
            </svg>
          </button>
        `;
        chipsBox.appendChild(chip);
      });

      fullBox.classList.remove('hidden');
      fullText.textContent = appState.translatedTokens.join(' ');
    }

    function removeTranslatedToken(index) {
      appState.translatedTokens.splice(index, 1);
      appState.translatedConf.splice(index, 1);
      appState.translatedSaved.splice(index, 1);
      renderTranslatedSentence();
    }

    function clearTranslatedSentence() {
      appState.translatedTokens = [];
      appState.translatedConf = [];
      appState.translatedSaved = [];
      renderTranslatedSentence();
      showToast('Rangkaian kalimat telah dibersihkan');
    }

    function toggleAutoTalkback() {
      appState.autoTalkback = document.getElementById('switch-auto-talkback').checked;
      appSettings.autoTalkback = appState.autoTalkback;
      persistSettings();
      syncSettingsUI();
      showToast(appState.autoTalkback ? 'Suara Otomatis (TalkBack) aktif' : 'Suara Otomatis (TalkBack) dimatikan');
    }

    function speakIndonesianSpeech(text) {
      if (!text || !('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'id-ID';
      utter.rate = appSettings.speechRate;

      const badge = document.getElementById('talkback-wave-badge');
      utter.onstart = () => {
        if (badge) {
          badge.classList.remove('hidden');
          badge.classList.add('inline-flex');
        }
      };
      utter.onend = utter.onerror = () => {
        if (badge) {
          badge.classList.add('hidden');
          badge.classList.remove('inline-flex');
        }
      };
      window.speechSynthesis.speak(utter);
    }

    function speakTranslatedSentence() {
      if (appState.translatedTokens.length === 0) {
        showToast('Belum ada kalimat untuk diucapkan');
        return;
      }
      speakIndonesianSpeech(appState.translatedTokens.join(' '));
    }

    // Kata hasil Eja Jari / Tulis Udara sudah tersimpan otomatis; tombol ini menyimpan sisanya (kata isyarat).
    async function saveTranslationToHistory() {
      const idx = [];
      appState.translatedTokens.forEach((_, i) => { if (!appState.translatedSaved[i]) idx.push(i); });
      if (appState.translatedTokens.length === 0) {
        showToast('Belum ada kalimat untuk disimpan');
        return;
      }
      if (idx.length === 0) {
        showToast('Semua kata sudah tersimpan otomatis ke Riwayat');
        return;
      }
      const sentence = idx.map(i => appState.translatedTokens[i]).join(' ');
      const confs = idx.map(i => appState.translatedConf[i]).filter(v => typeof v === 'number');
      const accuracy = confs.length ? (confs.reduce((x, y) => x + y, 0) / confs.length) * 100 : null;
      const res = await api('/api/history', {
        method: 'POST',
        body: { mode_input: 'isyarat_kata', kalimat: sentence, akurasi: accuracy }
      });
      if (res.ok) {
        idx.forEach(i => { appState.translatedSaved[i] = true; });
        await refreshHistory();
        showToast('Kalimat berhasil disimpan ke Riwayat');
      } else {
        showToast(res.data.error || 'Gagal menyimpan riwayat');
      }
    }

    async function toggleTranslatorCamera() {
      const video = document.getElementById('translator-video');
      const btnText = document.getElementById('btn-cam-toggle-text');
      const statusDot = document.getElementById('cam-status-dot');
      const statusLabel = document.getElementById('cam-status-label');
      const standbyCard = document.getElementById('translator-standby-card');

      if (appState.cameraOn) {
        stopHandTracking();
        if (appState.cameraStream) {
          appState.cameraStream.getTracks().forEach(t => t.stop());
          appState.cameraStream = null;
        }
        appState.cameraOn = false;
        video.classList.add('hidden');
        btnText.textContent = 'Nyalakan Kamera';
        statusDot.className = 'w-2 h-2 rounded-full bg-prada-500';
        statusLabel.textContent = 'Kamera Siaga';
        if (!appState.activeCamDemoPose && appState.cameraInputMode !== 'air') standbyCard.classList.remove('hidden');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
        appState.cameraStream = stream;
        appState.cameraOn = true;
        video.srcObject = stream;
        video.classList.remove('hidden');
        standbyCard.classList.add('hidden');
        btnText.textContent = 'Matikan Kamera';
        statusDot.className = 'w-2 h-2 rounded-full bg-emerald-500';
        statusLabel.textContent = 'Kamera Aktif';
        showToast('Kamera siap menangkap gerakan tangan');
        startHandTracking();
      } catch (err) {
        showToast('Akses kamera tidak tersedia. Gunakan Simulasi Gerakan Cepat di bawah layar');
      }
    }

    function renderTranslatorCanvas(now) {
      if (appState.activeTab !== 'translator') return;
      const canvas = document.getElementById('translator-canvas');
      if (!canvas) return;
      if (canvas.width === 0) resizeAllCanvases();

      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      if (!appState.cameraOn) {
        ctx.strokeStyle = 'rgba(229, 169, 59, 0.12)';
        ctx.lineWidth = 1;
        const step = 36;
        for (let x = 0; x < w; x += step) {
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, h);
          ctx.stroke();
        }
        for (let y = 0; y < h; y += step) {
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(w, y);
          ctx.stroke();
        }
      }

      // Kerangka tangan NYATA dari MediaPipe (video dicerminkan lewat CSS, jadi x dibalik)
      if (appState.cameraOn && appState.lastLandmarks && appState.lastLandmarks.length) {
        const video = document.getElementById('translator-video');
        const vw = video.videoWidth || w;
        const vh = video.videoHeight || h;
        const scale = Math.max(w / vw, h / vh);
        const dw = vw * scale;
        const dh = vh * scale;
        const ox = (w - dw) / 2;
        const oy = (h - dh) / 2;
        const pt = (lm) => ({ x: w - (ox + lm.x * dw), y: oy + lm.y * dh });

        appState.lastLandmarks.forEach(hand => {
          ctx.strokeStyle = '#E5A93B';
          ctx.lineWidth = 2.4;
          HAND_CONNECTIONS.forEach(([i, j]) => {
            const a = pt(hand[i]);
            const b = pt(hand[j]);
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          });
          hand.forEach(lm => {
            const p = pt(lm);
            ctx.beginPath();
            ctx.arc(p.x, p.y, 3.6, 0, Math.PI * 2);
            ctx.fillStyle = '#38BDF8';
            ctx.fill();
            ctx.strokeStyle = '#09131F';
            ctx.lineWidth = 1.1;
            ctx.stroke();
          });
        });
      }

      // Kerangka simulasi saat tombol Simulasi Gerakan Cepat ditekan
      if (appState.activeCamDemoPose) {
        const t = now / 1000;
        const cx = w * 0.5 + Math.sin(t * 5) * 18;
        const cy = h * 0.56 + Math.cos(t * 4) * 10;

        const wrist = { x: cx, y: cy + 52 };
        const fingerTips = [
          { x: cx - 54, y: cy + 8 + Math.sin(t * 6) * 5 },
          { x: cx - 32, y: cy - 52 + Math.cos(t * 6) * 6 },
          { x: cx - 8,  y: cy - 62 + Math.sin(t * 6) * 6 },
          { x: cx + 16, y: cy - 56 + Math.cos(t * 6) * 6 },
          { x: cx + 38, y: cy - 42 + Math.sin(t * 6) * 6 }
        ];

        ctx.strokeStyle = '#E5A93B';
        ctx.lineWidth = 2.4;

        fingerTips.forEach(tip => {
          const mid1 = { x: wrist.x + (tip.x - wrist.x) * 0.38, y: wrist.y + (tip.y - wrist.y) * 0.38 };
          const mid2 = { x: wrist.x + (tip.x - wrist.x) * 0.72, y: wrist.y + (tip.y - wrist.y) * 0.72 };

          ctx.beginPath();
          ctx.moveTo(wrist.x, wrist.y);
          ctx.lineTo(mid1.x, mid1.y);
          ctx.lineTo(mid2.x, mid2.y);
          ctx.lineTo(tip.x, tip.y);
          ctx.stroke();

          [mid1, mid2, tip].forEach(pt => {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
            ctx.fillStyle = '#38BDF8';
            ctx.fill();
            ctx.strokeStyle = '#09131F';
            ctx.lineWidth = 1.2;
            ctx.stroke();
          });
        });

        ctx.beginPath();
        ctx.arc(wrist.x, wrist.y, 6, 0, Math.PI * 2);
        ctx.fillStyle = '#F59E0B';
        ctx.fill();
      }
    }

    // --------------------------------------------------------------------------
    // 7. TAB 2: PERAGA ISYARAT VIRTUAL (TOKENIZER KATA UTUH + EJAAN JARI + SVG RIG)
    // --------------------------------------------------------------------------
    function setSignerCharacter(charKey, silent = false) {
      const normalized = charKey === 'sekar' ? 'sekar' : 'raden';
      appState.signerCharacter = normalized;
      const isSekar = normalized === 'sekar';

      const btnRaden = document.getElementById('btn-char-raden');
      const btnSekar = document.getElementById('btn-char-sekar');
      if (btnRaden && btnSekar) {
        if (isSekar) {
          btnSekar.className = 'inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-nila-850 text-white border-2 border-prada-500 shadow-xs';
          btnRaden.className = 'inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-lontar-bg dark:bg-nila-950 text-lontar-ink dark:text-slate-200 border-2 border-lontar-border dark:border-nila-200 hover:border-prada-500';
        } else {
          btnRaden.className = 'inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-nila-850 text-white border-2 border-prada-500 shadow-xs';
          btnSekar.className = 'inline-flex items-center gap-2 pl-1.5 pr-3.5 py-1 rounded-full text-xs font-bold transition-all bg-lontar-bg dark:bg-nila-950 text-lontar-ink dark:text-slate-200 border-2 border-lontar-border dark:border-nila-200 hover:border-prada-500';
        }
      }

      // Toggle Layer Busana & Atribut Kepala Raden vs Sekar
      document.getElementById('attire-raden').classList.toggle('hidden', isSekar);
      document.getElementById('raden-ears-group').classList.toggle('hidden', isSekar);
      document.getElementById('raden-blangkon').classList.toggle('hidden', isSekar);

      document.getElementById('attire-sekar').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-hijab-back').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-hijab-drape').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-hijab-outer').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-hijab-accents').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-blush').classList.toggle('hidden', !isSekar);
      document.getElementById('sekar-lashes').classList.toggle('hidden', !isSekar);
      document.getElementById('rig-neck').classList.toggle('hidden', isSekar);

      // Warna kulit hangat Raden (#F3C6A5) vs Sekar (#F7D1BA)
      const skinColor = isSekar ? '#F7D1BA' : '#F3C6A5';
      document.getElementById('rig-neck').setAttribute('fill', skinColor);
      document.getElementById('rig-face-oval').setAttribute('fill', skinColor);

      const plate = document.getElementById('stage-character-nameplate');
      if (plate) plate.textContent = isSekar ? 'Sekar' : 'Raden';

      if (!silent) {
        showToast(`Karakter peraga diganti ke ${isSekar ? 'Sekar' : 'Raden'}`);
        if (appState.user) {
          appState.user.favoriteCharacter = normalized;
          api('/api/user/character', { method: 'POST', body: { karakter: normalized } });
        }
      }
    }

    function renderAvatarQuickPhrases() {
      const container = document.getElementById('avatar-quick-phrases');
      if (!container) return;
      container.innerHTML = '';

      const userName = appState.user ? appState.user.fullName : 'Dimas';
      const quickPhrases = [
        'Halo apa kabar',
        `Nama saya ${userName}`,
        'Terima kasih banyak',
        'Maaf tolong bantu',
        'Mau makan dan minum',
        'Permisi sama-sama'
      ];

      quickPhrases.forEach(phrase => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.onclick = () => {
          document.getElementById('reply-message-input').value = phrase;
          startSigningFromInput();
        };
        btn.className = 'text-left px-3.5 py-2.5 rounded-xl bg-lontar-bg dark:bg-nila-950 hover:bg-nila-850 hover:text-white dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 text-xs font-semibold transition-colors flex items-center justify-between gap-2';
        btn.innerHTML = `
          <span class="truncate">${escapeHtml(phrase)}</span>
          <svg class="w-3.5 h-3.5 text-prada-600 dark:text-prada-400 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="5 3 19 12 5 21 5 3"/>
          </svg>
        `;
        container.appendChild(btn);
      });
    }

    function toggleVoiceToSign() {
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      const btn = document.getElementById('btn-voice-to-sign');
      const label = document.getElementById('btn-voice-to-sign-label');

      if (appState.voiceToSignListening && appState.speechRecognition) {
        appState.speechRecognition.stop();
        return;
      }

      if (!SpeechRec) {
        showToast('Fitur mikrofon suara tidak didukung browser ini — silakan ketik pesan pada kolom di atas');
        return;
      }

      const rec = new SpeechRec();
      rec.lang = 'id-ID';
      rec.interimResults = true;
      rec.continuous = false;
      appState.speechRecognition = rec;

      rec.onstart = () => {
        appState.voiceToSignListening = true;
        label.textContent = 'Mendengarkan... (Ketuk untuk selesai)';
        btn.classList.add('border-prada-500', 'bg-prada-100', 'dark:bg-prada-500/15');
      };

      rec.onresult = (event) => {
        let transcript = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          transcript += event.results[i][0].transcript;
        }
        document.getElementById('reply-message-input').value = transcript;
      };

      rec.onerror = () => {
        appState.voiceToSignListening = false;
        label.textContent = 'Bicara (Suara ke Isyarat)';
        btn.classList.remove('border-prada-500', 'bg-prada-100', 'dark:bg-prada-500/15');
        showToast('Suara tidak tertangkap. Silakan coba lagi atau ketik pesan balasan.');
      };

      rec.onend = () => {
        appState.voiceToSignListening = false;
        label.textContent = 'Bicara (Suara ke Isyarat)';
        btn.classList.remove('border-prada-500', 'bg-prada-100', 'dark:bg-prada-500/15');
        if (document.getElementById('reply-message-input').value.trim()) {
          startSigningFromInput();
        }
      };

      rec.start();
    }

    // Tokenizer: Mengutamakan frasa & gerakan satu kata utuh (25+ kosakata), lalu ejaan jari A-Z untuk nama/kata khusus
    function tokenizeTextToSignSequence(rawText) {
      const cleaned = rawText
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();

      if (!cleaned) return [];

      const words = cleaned.split(' ');
      const tokens = [];
      let i = 0;

      while (i < words.length) {
        // Cek gabungan 2 kata (misal: "apa kabar", "nama saya", "terima kasih", "sama sama")
        if (i + 1 < words.length) {
          const pair = `${words[i]} ${words[i + 1]}`;
          if (MULTI_WORD_PHRASES[pair]) {
            const mp = MULTI_WORD_PHRASES[pair];
            tokens.push({
              kind: 'word',
              display: mp.label,
              poseKey: mp.poseKey,
              durationMs: mp.durationMs,
              instruction: mp.instruction
            });
            i += 2;
            continue;
          }
        }

        const word = words[i];
        if (WORD_SIGN_PROFILES[word]) {
          const prof = WORD_SIGN_PROFILES[word];
          tokens.push({
            kind: 'word',
            display: prof.label,
            poseKey: prof.poseKey,
            durationMs: prof.durationMs,
            instruction: prof.instruction
          });
        } else {
          // Ejaan Jari A-Z untuk nama orang (misal "Bung") atau kata di luar kamus
          const letters = word.toUpperCase().replace(/[^A-Z]/g, '').split('');
          letters.forEach((ch, idx) => {
            const fp = ALPHABET_FINGER_PROFILES[ch] || ALPHABET_FINGER_PROFILES.A;
            tokens.push({
              kind: 'letter',
              display: ch,
              parentWord: word.toUpperCase(),
              letterIndex: idx + 1,
              letterTotal: letters.length,
              letterChar: ch,
              durationMs: 1050,
              instruction: `Ejaan: ${letters.join('-')} — Huruf ${ch}: ${fp.note}`
            });
          });
        }
        i += 1;
      }

      return tokens;
    }

    function startSigningFromInput(skipHistorySave = false) {
      const inputEl = document.getElementById('reply-message-input');
      const rawText = inputEl.value.trim();
      if (!rawText) {
        showToast('Ketik atau ucapkan pesan balasan terlebih dahulu');
        return;
      }

      const sequence = tokenizeTextToSignSequence(rawText);
      if (sequence.length === 0) {
        showToast('Masukkan huruf atau kata yang valid untuk diperagakan');
        return;
      }

      if (!skipHistorySave) {
        addHistoryRecord('peraga_balas', rawText);
      }

      appState.signerTokens = sequence;
      appState.signerIndex = 0;
      appState.signerTokenElapsed = 0;
      appState.signerPlaying = true;
      updateSignerPlaybackUI();
    }

    function toggleSignerPlayPause() {
      if (appState.signerTokens.length === 0) {
        startSigningFromInput();
        return;
      }
      if (!appState.signerPlaying && appState.signerIndex >= appState.signerTokens.length - 1 && appState.signerTokenElapsed >= appState.signerTokens[appState.signerIndex].durationMs) {
        appState.signerIndex = 0;
        appState.signerTokenElapsed = 0;
      }
      appState.signerPlaying = !appState.signerPlaying;
      updateSignerPlaybackUI();
    }

    function replaySignerSequence() {
      if (appState.signerTokens.length === 0) {
        startSigningFromInput();
        return;
      }
      appState.signerIndex = 0;
      appState.signerTokenElapsed = 0;
      appState.signerPlaying = true;
      updateSignerPlaybackUI();
    }

    function updateSignerSpeed() {
      appState.signerSpeed = parseFloat(document.getElementById('signer-speed-select').value || '1');
      appSettings.signerSpeed = appState.signerSpeed;
      persistSettings();
      syncSettingsUI();
    }

    function updateSignerPlaybackUI() {
      const playIcon = document.getElementById('icon-play-signer');
      const pauseIcon = document.getElementById('icon-pause-signer');
      const playLabel = document.getElementById('label-play-pause-signer');
      const statusBadge = document.getElementById('signer-status-badge');
      const statusDot = document.getElementById('signer-status-dot');
      const stageType = document.getElementById('stage-active-type');
      const stageToken = document.getElementById('stage-active-token');
      const instructionEl = document.getElementById('signer-instruction-text');
      const progressEl = document.getElementById('sequence-progress-label');

      if (appState.signerPlaying) {
        playIcon.classList.add('hidden');
        pauseIcon.classList.remove('hidden');
        playLabel.textContent = 'Jeda';
        statusBadge.textContent = 'Sedang Memeragakan';
        statusDot.className = 'w-2 h-2 rounded-full bg-emerald-500';
      } else {
        playIcon.classList.remove('hidden');
        pauseIcon.classList.add('hidden');
        playLabel.textContent = 'Putar';
        statusBadge.textContent = appState.signerTokens.length > 0 ? 'Jeda / Selesai' : 'Peraga Virtual Siaga';
        statusDot.className = 'w-2 h-2 rounded-full bg-prada-500';
      }

      const total = appState.signerTokens.length;
      if (total > 0) {
        const current = appState.signerTokens[appState.signerIndex];
        progressEl.textContent = `${appState.signerIndex + 1} / ${total}`;
        if (current.kind === 'word') {
          stageType.textContent = 'KATA UTUH';
          stageToken.textContent = current.display;
        } else {
          stageType.textContent = `EJAAN: ${current.parentWord.split('').join('-')}`;
          stageToken.textContent = `Huruf ${current.display}`;
        }
        instructionEl.textContent = current.instruction;
      } else {
        progressEl.textContent = '0 / 0';
        stageType.textContent = 'SIAGA';
        stageToken.textContent = 'Siap Memeragakan';
      }

      renderTokenSequenceStrip();
    }

    function renderTokenSequenceStrip() {
      const strip = document.getElementById('token-sequence-strip');
      if (appState.signerTokens.length === 0) {
        strip.innerHTML = `
          <span class="text-xs text-lontar-muted dark:text-slate-400 px-1">
            Pilih frasa cepat atau ketik kalimat lalu tekan "Peragakan Gerakan".
          </span>`;
        return;
      }

      strip.innerHTML = '';
      appState.signerTokens.forEach((tok, idx) => {
        const isCurrent = idx === appState.signerIndex;
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.onclick = () => {
          appState.signerIndex = idx;
          appState.signerTokenElapsed = 0;
          appState.signerPlaying = true;
          updateSignerPlaybackUI();
        };

        if (isCurrent) {
          chip.className = 'px-3 py-1 rounded-lg text-xs font-bold bg-prada-500 text-nila-950 ring-2 ring-prada-400/70 shadow-xs transition-all';
        } else if (idx < appState.signerIndex) {
          chip.className = 'px-2.5 py-1 rounded-lg text-xs font-semibold bg-nila-850/85 text-prada-200 border border-prada-500/30 transition-all';
        } else {
          chip.className = 'px-2.5 py-1 rounded-lg text-xs font-medium bg-lontar-card dark:bg-nila-900 text-lontar-muted dark:text-slate-300 border border-lontar-border dark:border-nila-200 transition-all';
        }

        chip.textContent = tok.kind === 'letter' ? `Ejaan: ${tok.display}` : tok.display;
        strip.appendChild(chip);
      });
    }

    // --------------------------------------------------------------------------
    // 8. KINEMATIKA HIERARKIS SVG & TANGAN 5 JARI TERARTIKULASI (60 FPS)
    // --------------------------------------------------------------------------
    // Catatan sudut SVG: 0 deg = lengan lurus ke bawah (+Y), +deg = searah jarum jam (ke kiri layar / keluar bahu kanan karakter)
    let rigState = {
      rShoulder: 11,  rElbow: -10, rWrist: -6,
      rFingers: [0.35, 0.30, 0.32, 0.30, 0.28], rSpread: 0.12,
      lShoulder: -11, lElbow: 10,  lWrist: 6,
      lFingers: [0.35, 0.30, 0.32, 0.30, 0.28], lSpread: 0.12,
      headPitch: 0, headYaw: 0, headTilt: 0,
      smile: 0.55, browRaise: 0
    };

    function lerpVal(a, b, alpha) {
      return a + (b - a) * alpha;
    }

    function computeRigTargetAngles(token, progress, timeSec) {
      const waveOsc   = Math.sin(progress * Math.PI * 4);
      const doubleTap = Math.sin(progress * Math.PI * 3);
      const smoothEnv = Math.sin(Math.min(1, progress) * Math.PI);

      // Pose Istirahat Alami: Kedua lengan menggantung rileks di luar sisi pinggang yang ramping
      const rest = {
        rShoulder: 11,  rElbow: -10, rWrist: -6,
        rFingers: [0.35, 0.30, 0.32, 0.30, 0.28], rSpread: 0.12,
        lShoulder: -11, lElbow: 10,  lWrist: 6,
        lFingers: [0.35, 0.30, 0.32, 0.30, 0.28], lSpread: 0.12,
        headPitch: 0, headYaw: 0, headTilt: Math.sin(timeSec * 1.3) * 1.2,
        smile: 0.55, browRaise: 0
      };

      if (!token) return rest;

      // Mode Ejaan Jari Abjad A-Z (Untuk nama orang / kata khusus)
      if (token.kind === 'letter') {
        const ch = token.letterChar || 'A';
        const fp = ALPHABET_FINGER_PROFILES[ch] || ALPHABET_FINGER_PROFILES.A;
        const extraShoulder = ch === 'J' ? Math.sin(progress * Math.PI * 2) * 10 : 0;
        const extraElbow = ch === 'Z' ? Math.sin(progress * Math.PI * 3) * 14 : 0;

        return {
          ...rest,
          rShoulder: 68 + extraShoulder,
          rElbow: 88 + extraElbow,
          rWrist: fp.wristRot,
          rFingers: [...fp.fingers],
          rSpread: fp.spread,
          headTilt: -2,
          smile: 0.62
        };
      }

      // Mode Gerakan Satu Kata Utuh (25+ Kosakata)
      const pk = token.poseKey;
      if (pk === 'halo') {
        return {
          ...rest,
          rShoulder: 86 + waveOsc * 6,
          rElbow: 74 + waveOsc * 16,
          rWrist: waveOsc * 14,
          rFingers: [1, 1, 1, 1, 1],
          rSpread: 0.75,
          headTilt: 3.5,
          smile: 0.92
        };
      }
      if (pk === 'apa_kabar') {
        return {
          ...rest,
          rShoulder: 44 + smoothEnv * 14,
          rElbow: 96,
          rWrist: 18,
          rFingers: [0.95, 1, 1, 1, 1],
          rSpread: 0.65,
          lShoulder: -44 - smoothEnv * 14,
          lElbow: -96,
          lWrist: -18,
          lFingers: [0.95, 1, 1, 1, 1],
          lSpread: 0.65,
          browRaise: 0.7,
          headTilt: 3,
          smile: 0.85
        };
      }
      if (pk === 'nama_saya') {
        // Sentuh dada 2x lalu tunjuk diri
        const phase2 = progress > 0.55;
        return {
          ...rest,
          rShoulder: 28,
          rElbow: -124 - Math.abs(doubleTap) * 8,
          rWrist: -15,
          rFingers: phase2 ? [0.2, 1, 0.05, 0.05, 0.05] : [0.25, 1, 1, 0.05, 0.05],
          rSpread: 0.12,
          headPitch: 3.5,
          smile: 0.78
        };
      }
      if (pk === 'saya') {
        return {
          ...rest,
          rShoulder: 26,
          rElbow: -126 - smoothEnv * 6,
          rWrist: -18,
          rFingers: [0.2, 1, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          headPitch: 4,
          smile: 0.75
        };
      }
      if (pk === 'kamu') {
        return {
          ...rest,
          rShoulder: 46,
          rElbow: 64 + smoothEnv * 12,
          rWrist: 12,
          rFingers: [0.25, 1, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          smile: 0.75
        };
      }
      if (pk === 'terima_kasih') {
        // Dari dagu maju ke depan disertai anggukan hormat
        return {
          ...rest,
          rShoulder: 52 - progress * 14,
          rElbow: 112 - progress * 48,
          rWrist: 10 + progress * 15,
          rFingers: [0.9, 1, 1, 1, 1],
          rSpread: 0.4,
          headPitch: smoothEnv * 7,
          smile: 0.95
        };
      }
      if (pk === 'sama_sama') {
        const alt = Math.sin(progress * Math.PI * 3);
        return {
          ...rest,
          rShoulder: 36 + alt * 8,
          rElbow: 88 - alt * 18,
          rWrist: 14,
          rFingers: [0.95, 1, 1, 1, 1],
          rSpread: 0.45,
          lShoulder: -36 + alt * 8,
          lElbow: -88 - alt * 18,
          lWrist: -14,
          lFingers: [0.95, 1, 1, 1, 1],
          lSpread: 0.45,
          smile: 0.88
        };
      }
      if (pk === 'maaf') {
        const circle = Math.sin(progress * Math.PI * 4) * 9;
        return {
          ...rest,
          rShoulder: 30 + circle * 0.5,
          rElbow: -124 + circle,
          rWrist: -12,
          rFingers: [0.85, 1, 1, 1, 1],
          rSpread: 0.18,
          headPitch: 5,
          headTilt: -3,
          browRaise: -0.25,
          smile: 0.42
        };
      }
      if (pk === 'tolong') {
        const lift = Math.abs(Math.sin(progress * Math.PI * 2)) * 10;
        return {
          ...rest,
          rShoulder: 28,
          rElbow: -108 - lift,
          rWrist: -10,
          rFingers: [0.4, 0.05, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          lShoulder: -28,
          lElbow: 102 + lift,
          lWrist: 22,
          lFingers: [0.95, 1, 1, 1, 1],
          lSpread: 0.35,
          headPitch: 3.5,
          smile: 0.72
        };
      }
      if (pk === 'permisi') {
        return {
          ...rest,
          rShoulder: 32,
          rElbow: -116,
          rWrist: -18,
          rFingers: [0.9, 1, 1, 1, 1],
          rSpread: 0.1,
          lShoulder: -32,
          lElbow: 116,
          lWrist: 18,
          lFingers: [0.9, 1, 1, 1, 1],
          lSpread: 0.1,
          headPitch: smoothEnv * 7,
          smile: 0.86
        };
      }
      if (pk === 'iya') {
        const nod = Math.sin(progress * Math.PI * 4);
        return {
          ...rest,
          rShoulder: 62,
          rElbow: 86 + nod * 14,
          rWrist: nod * 18,
          rFingers: [0.35, 0.04, 0.04, 0.04, 0.04],
          rSpread: 0.1,
          headPitch: nod * 6.5,
          smile: 0.85
        };
      }
      if (pk === 'tidak') {
        const shake = Math.sin(progress * Math.PI * 4);
        return {
          ...rest,
          rShoulder: 56 + shake * 10,
          rElbow: 88,
          rWrist: shake * 22,
          rFingers: [1, 1, 1, 1, 1],
          rSpread: 0.65,
          headYaw: shake * 8,
          smile: 0.35
        };
      }
      if (pk === 'makan') {
        const toMouth = Math.abs(doubleTap);
        return {
          ...rest,
          rShoulder: 46,
          rElbow: 108 + toMouth * 18,
          rWrist: -16,
          rFingers: [0.55, 0.45, 0.45, 0.45, 0.45],
          rSpread: 0.1,
          smile: 0.78
        };
      }
      if (pk === 'minum') {
        return {
          ...rest,
          rShoulder: 52,
          rElbow: 104 + smoothEnv * 18,
          rWrist: -24 - smoothEnv * 16,
          rFingers: [0.65, 0.58, 0.58, 0.58, 0.58],
          rSpread: 0.2,
          headPitch: -smoothEnv * 4,
          smile: 0.76
        };
      }
      if (pk === 'mau') {
        return {
          ...rest,
          rShoulder: 38 - smoothEnv * 10,
          rElbow: 88 + smoothEnv * 24,
          rWrist: 12,
          rFingers: [0.7, 0.68, 0.68, 0.68, 0.68],
          rSpread: 0.4,
          lShoulder: -38 + smoothEnv * 10,
          lElbow: -88 - smoothEnv * 24,
          lWrist: -12,
          lFingers: [0.7, 0.68, 0.68, 0.68, 0.68],
          lSpread: 0.4,
          smile: 0.8
        };
      }
      if (pk === 'dan') {
        return {
          ...rest,
          rShoulder: 30,
          rElbow: -102,
          rWrist: 0,
          rFingers: [0.55, 0.52, 0.9, 0.9, 0.9],
          rSpread: 0.35,
          lShoulder: -30,
          lElbow: 102,
          lWrist: 0,
          lFingers: [0.55, 0.52, 0.9, 0.9, 0.9],
          lSpread: 0.35,
          smile: 0.68
        };
      }
      if (pk === 'bisa') {
        const down = smoothEnv * 24;
        return {
          ...rest,
          rShoulder: 42 - down * 0.4,
          rElbow: 94 - down,
          rWrist: 0,
          rFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          lShoulder: -42 + down * 0.4,
          lElbow: -94 + down,
          lWrist: 0,
          lFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          lSpread: 0.1,
          headPitch: smoothEnv * 4,
          smile: 0.85
        };
      }
      if (pk === 'bagus') {
        return {
          ...rest,
          rShoulder: 46,
          rElbow: 92 + smoothEnv * 8,
          rWrist: 0,
          rFingers: [1.0, 0.05, 0.05, 0.05, 0.05],
          rSpread: 0.15,
          smile: 0.94
        };
      }
      if (pk === 'sehat') {
        const moveIn = Math.min(1, progress * 1.4);
        return {
          ...rest,
          rShoulder: 48 - moveIn * 16,
          rElbow: 124 - moveIn * 36,
          rWrist: 0,
          rFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          lShoulder: -48 + moveIn * 16,
          lElbow: -124 + moveIn * 36,
          lWrist: 0,
          lFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          lSpread: 0.1,
          smile: 0.9
        };
      }
      if (pk === 'rumah') {
        return {
          ...rest,
          rShoulder: 46,
          rElbow: -128,
          rWrist: -26,
          rFingers: [0.85, 1, 1, 1, 1],
          rSpread: 0.15,
          lShoulder: -46,
          lElbow: 128,
          lWrist: 26,
          lFingers: [0.85, 1, 1, 1, 1],
          lSpread: 0.15,
          smile: 0.82
        };
      }
      if (pk === 'belajar') {
        return {
          ...rest,
          rShoulder: 54,
          rElbow: 112 + smoothEnv * 14,
          rWrist: -12,
          rFingers: [0.85, 1, 1, 1, 1],
          rSpread: 0.4,
          lShoulder: -32,
          lElbow: 96,
          lWrist: 20,
          lFingers: [0.95, 1, 1, 1, 1],
          lSpread: 0.25,
          headPitch: 3,
          smile: 0.82
        };
      }
      if (pk === 'kerja') {
        const tap = Math.abs(doubleTap) * 14;
        return {
          ...rest,
          rShoulder: 30,
          rElbow: -106 - tap,
          rWrist: 0,
          rFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          rSpread: 0.1,
          lShoulder: -30,
          lElbow: 100,
          lWrist: 0,
          lFingers: [0.35, 0.05, 0.05, 0.05, 0.05],
          lSpread: 0.1,
          smile: 0.78
        };
      }
      if (pk === 'pagi') {
        return {
          ...rest,
          rShoulder: 38 + smoothEnv * 28,
          rElbow: 68 + smoothEnv * 34,
          rWrist: 0,
          rFingers: [0.95, 1, 1, 1, 1],
          rSpread: 0.45,
          lShoulder: -28,
          lElbow: 92,
          lWrist: 12,
          lFingers: [0.9, 1, 1, 1, 1],
          lSpread: 0.2,
          smile: 0.9
        };
      }
      if (pk === 'malam') {
        return {
          ...rest,
          rShoulder: 34,
          rElbow: -102 - smoothEnv * 12,
          rWrist: 16,
          rFingers: [0.85, 0.9, 0.9, 0.9, 0.9],
          rSpread: 0.2,
          lShoulder: -28,
          lElbow: 92,
          lWrist: 12,
          lFingers: [0.9, 1, 1, 1, 1],
          lSpread: 0.2,
          smile: 0.76
        };
      }
      if (pk === 'selesai') {
        const sweep = smoothEnv * 22;
        return {
          ...rest,
          rShoulder: 40 + sweep,
          rElbow: 92,
          rWrist: 14,
          rFingers: [0.95, 1, 1, 1, 1],
          rSpread: 0.5,
          lShoulder: -40 - sweep,
          lElbow: -92,
          lWrist: -14,
          lFingers: [0.95, 1, 1, 1, 1],
          lSpread: 0.5,
          browRaise: 0.2,
          smile: 0.8
        };
      }
      if (pk === 'banyak') {
        return {
          ...rest,
          rShoulder: 42 + smoothEnv * 24,
          rElbow: 86,
          rWrist: 10,
          rFingers: [1, 1, 1, 1, 1],
          rSpread: 0.85,
          lShoulder: -42 - smoothEnv * 24,
          lElbow: -86,
          lWrist: -10,
          lFingers: [1, 1, 1, 1, 1],
          lSpread: 0.85,
          browRaise: 0.45,
          smile: 0.84
        };
      }

      return rest;
    }

    // Membangun Markup SVG Tangan 5 Jari Terartikulasi (Gaya 2D Flat Vector Bersih & Natural)
    function buildArticulatedHandMarkup(fingers, spread, isLeftSide) {
      const mirror = isLeftSide ? 'scale(-1, 1)' : '';
      const skinFill = appState.signerCharacter === 'sekar' ? '#F7D1BA' : '#F3C6A5';
      const bentFill = appState.signerCharacter === 'sekar' ? '#E4B79C' : '#DFA883';

      // Jika semua jari dalam posisi rileks/istirahat, gambar tangan rileks membulat (tidak seperti garpu)
      const avgFingerExt = (fingers[1] + fingers[2] + fingers[3] + fingers[4]) / 4;
      if (avgFingerExt < 0.36 && fingers[0] < 0.45) {
        return `
          <g transform="${mirror}">
            <!-- Ibu jari rileks di sisi dalam -->
            <rect x="-11.5" y="6" width="5.5" height="12" rx="2.75" transform="rotate(14 -9 6)" fill="${skinFill}" stroke="#1A1614" stroke-width="2.2"/>
            <!-- Telapak & jemari rileks membulat alami -->
            <path d="M-9 0 H8 C11 0 12 3 12 7 V17 C12 23 7 26 0 26 C-7 26 -11 23 -11 17 V6 C-11 2 -10 0 -9 0 Z" fill="${skinFill}" stroke="#1A1614" stroke-width="2.4" stroke-linejoin="round"/>
            <line x1="-4" y1="18" x2="-4" y2="24" stroke="#1A1614" stroke-width="1.6" stroke-linecap="round"/>
            <line x1="1" y1="18" x2="1" y2="25" stroke="#1A1614" stroke-width="1.6" stroke-linecap="round"/>
            <line x1="6" y1="18" x2="6" y2="24" stroke="#1A1614" stroke-width="1.6" stroke-linecap="round"/>
          </g>`;
      }

      const fOffsets = [-7.8, -2.6, 2.6, 7.8];
      const fLengths = [17, 20, 18.5, 15];
      const fWidths  = [4.6, 4.8, 4.6, 4.3];

      let fingersSvg = '';
      for (let i = 0; i < 4; i++) {
        const ext = fingers[i + 1];
        const bx = fOffsets[i];
        const splay = (i - 1.5) * 6.5 * spread;
        const len = fLengths[i] * (0.35 + 0.65 * ext);
        const wid = fWidths[i];
        const fill = ext < 0.35 ? bentFill : skinFill;
        fingersSvg += `
          <g transform="translate(${bx.toFixed(1)}, 17) rotate(${splay.toFixed(1)})">
            <rect x="${(-wid / 2).toFixed(1)}" y="0" width="${wid.toFixed(1)}" height="${len.toFixed(1)}" rx="${(wid / 2).toFixed(1)}" fill="${fill}" stroke="#1A1614" stroke-width="2.1"/>
          </g>`;
      }

      const thumbExt = fingers[0];
      const thumbAngle = 32 + spread * 18 - (1 - thumbExt) * 34;
      const thumbLen = 15 * (0.45 + 0.55 * thumbExt);

      return `
        <g transform="${mirror}">
          <!-- Ibu Jari -->
          <g transform="translate(-9.5, 7) rotate(${thumbAngle.toFixed(1)})">
            <rect x="-2.5" y="0" width="5" height="${thumbLen.toFixed(1)}" rx="2.5" fill="${skinFill}" stroke="#1A1614" stroke-width="2.1"/>
          </g>
          <!-- Telapak Tangan -->
          <rect x="-10.5" y="0" width="21" height="20" rx="8" fill="${skinFill}" stroke="#1A1614" stroke-width="2.3"/>
          <!-- Empat Jari -->
          ${fingersSvg}
        </g>`;
    }

    // Menghitung koordinat sendi Siku (E) & Pergelangan (W) dari Bahu (S) agar lengan melengkung mulus tanpa sambungan patah
    function computeArmJointPositions(sx, sy, shoulderDeg, elbowDeg, upperLen, foreLen) {
      const a1 = (shoulderDeg * Math.PI) / 180;
      const ex = sx - upperLen * Math.sin(a1);
      const ey = sy + upperLen * Math.cos(a1);

      const totalDeg = shoulderDeg + elbowDeg;
      const a2 = (totalDeg * Math.PI) / 180;
      const wx = ex - foreLen * Math.sin(a2);
      const wy = ey + foreLen * Math.cos(a2);

      // Titik manset sedikit sebelum pergelangan
      const cx = ex - (foreLen - 7) * Math.sin(a2);
      const cy = ey + (foreLen - 7) * Math.cos(a2);

      return { ex, ey, wx, wy, cx, cy, totalDeg };
    }

    function renderVirtualSignerCharacter(now) {
      if (appState.activeTab !== 'avatar') return;

      const dt = appState.lastFrameTime ? Math.min(80, now - appState.lastFrameTime) : 16;
      appState.lastFrameTime = now;
      const timeSec = now / 1000;

      if (appState.signerPlaying && appState.signerTokens.length > 0) {
        const curTok = appState.signerTokens[appState.signerIndex];
        appState.signerTokenElapsed += dt * appState.signerSpeed;
        if (appState.signerTokenElapsed >= curTok.durationMs) {
          if (appState.signerIndex < appState.signerTokens.length - 1) {
            appState.signerIndex += 1;
            appState.signerTokenElapsed = 0;
            updateSignerPlaybackUI();
          } else {
            appState.signerPlaying = false;
            updateSignerPlaybackUI();
          }
        }
      }

      const activeToken = appState.signerTokens.length > 0 ? appState.signerTokens[appState.signerIndex] : null;
      const progress = activeToken ? Math.min(1, appState.signerTokenElapsed / activeToken.durationMs) : 0;
      const target = computeRigTargetAngles(activeToken, progress, timeSec);

      const alpha = 0.16;
      rigState.rShoulder = lerpVal(rigState.rShoulder, target.rShoulder, alpha);
      rigState.rElbow    = lerpVal(rigState.rElbow,    target.rElbow,    alpha);
      rigState.rWrist    = lerpVal(rigState.rWrist,    target.rWrist,    alpha);
      rigState.rSpread   = lerpVal(rigState.rSpread,   target.rSpread,   alpha);
      rigState.lShoulder = lerpVal(rigState.lShoulder, target.lShoulder, alpha);
      rigState.lElbow    = lerpVal(rigState.lElbow,    target.lElbow,    alpha);
      rigState.lWrist    = lerpVal(rigState.lWrist,    target.lWrist,    alpha);
      rigState.lSpread   = lerpVal(rigState.lSpread,   target.lSpread,   alpha);
      rigState.headPitch = lerpVal(rigState.headPitch, target.headPitch, alpha);
      rigState.headYaw   = lerpVal(rigState.headYaw,   target.headYaw,   alpha);
      rigState.headTilt  = lerpVal(rigState.headTilt,  target.headTilt,  alpha);
      rigState.smile     = lerpVal(rigState.smile,     target.smile,     alpha);
      rigState.browRaise = lerpVal(rigState.browRaise, target.browRaise, alpha);

      for (let i = 0; i < 5; i++) {
        rigState.rFingers[i] = lerpVal(rigState.rFingers[i], target.rFingers[i], alpha);
        rigState.lFingers[i] = lerpVal(rigState.lFingers[i], target.lFingers[i], alpha);
      }

      // Terapkan Transformasi Hierarkis SVG
      const breathY = Math.sin(timeSec * 2.1) * 1.6;
      const torsoEl = document.getElementById('rig-torso');
      if (torsoEl) torsoEl.setAttribute('transform', `translate(0, ${breathY.toFixed(2)})`);

      const headEl = document.getElementById('rig-head');
      if (headEl) {
        const hy = 152 + rigState.headPitch * 0.65;
        const hx = 240 + rigState.headYaw * 0.45;
        headEl.setAttribute('transform', `translate(${hx.toFixed(1)}, ${hy.toFixed(1)}) rotate(${rigState.headTilt.toFixed(2)})`);
      }

      const featuresEl = document.getElementById('rig-face-features');
      if (featuresEl) {
        featuresEl.setAttribute('transform', `translate(${(rigState.headYaw * 0.55).toFixed(1)}, ${(rigState.headPitch * 0.45).toFixed(1)})`);
      }

      const eyesEl = document.getElementById('rig-eyes');
      if (eyesEl) {
        const blinkPhase = timeSec % 3.6;
        const eyeScaleY = blinkPhase > 3.46 ? 0.12 : 1.0;
        eyesEl.setAttribute('transform', `translate(0, -40) scale(1, ${eyeScaleY})`);
      }

      const mouthEl = document.getElementById('rig-mouth');
      const mouthFillEl = document.getElementById('rig-mouth-fill');
      if (mouthEl && mouthFillEl) {
        const curve = -18 + rigState.smile * 11;
        mouthEl.setAttribute('d', `M-11 -18 Q0 ${curve.toFixed(1)} 11 -18`);
        if (appState.signerCharacter === 'sekar' && rigState.smile > 0.5) {
          mouthFillEl.setAttribute('d', `M-10 -18 Q0 ${curve.toFixed(1)} 10 -18 Z`);
        } else {
          mouthFillEl.setAttribute('d', '');
        }
      }

      const browR = document.getElementById('rig-brow-r');
      const browL = document.getElementById('rig-brow-l');
      if (browR && browL) {
        const by = -50 - rigState.browRaise * 3.5;
        browR.setAttribute('d', `M-23 ${by.toFixed(1)} Q-16 ${(by - 4).toFixed(1)} -9 ${by.toFixed(1)}`);
        browL.setAttribute('d', `M9 ${by.toFixed(1)} Q16 ${(by - 4).toFixed(1)} 23 ${by.toFixed(1)}`);
      }

      // Lengan Kanan Karakter (Sisi Kiri Layar — Dua Segmen Lurus dengan Sudut Siku Tegas)
      const rightArm = computeArmJointPositions(188, 198, rigState.rShoulder, rigState.rElbow, 54, 50);
      const rPathStr = `M 188 198 L ${rightArm.ex.toFixed(1)} ${rightArm.ey.toFixed(1)} L ${rightArm.wx.toFixed(1)} ${rightArm.wy.toFixed(1)}`;
      document.getElementById('rig-sleeve-outline-r').setAttribute('d', rPathStr);
      document.getElementById('rig-sleeve-fill-r').setAttribute('d', rPathStr);
      document.getElementById('rig-cuff-r').setAttribute('transform', `translate(${rightArm.cx.toFixed(1)}, ${rightArm.cy.toFixed(1)}) rotate(${rightArm.totalDeg.toFixed(2)})`);
      const handR = document.getElementById('rig-hand-r');
      handR.setAttribute('transform', `translate(${rightArm.wx.toFixed(1)}, ${rightArm.wy.toFixed(1)}) rotate(${(rightArm.totalDeg + rigState.rWrist).toFixed(2)})`);
      handR.innerHTML = buildArticulatedHandMarkup(rigState.rFingers, rigState.rSpread, false);

      // Lengan Kiri Karakter (Sisi Kanan Layar — Dua Segmen Lurus dengan Sudut Siku Tegas)
      const leftArm = computeArmJointPositions(292, 198, rigState.lShoulder, rigState.lElbow, 54, 50);
      const lPathStr = `M 292 198 L ${leftArm.ex.toFixed(1)} ${leftArm.ey.toFixed(1)} L ${leftArm.wx.toFixed(1)} ${leftArm.wy.toFixed(1)}`;
      document.getElementById('rig-sleeve-outline-l').setAttribute('d', lPathStr);
      document.getElementById('rig-sleeve-fill-l').setAttribute('d', lPathStr);
      document.getElementById('rig-cuff-l').setAttribute('transform', `translate(${leftArm.cx.toFixed(1)}, ${leftArm.cy.toFixed(1)}) rotate(${leftArm.totalDeg.toFixed(2)})`);
      const handL = document.getElementById('rig-hand-l');
      handL.setAttribute('transform', `translate(${leftArm.wx.toFixed(1)}, ${leftArm.wy.toFixed(1)}) rotate(${(leftArm.totalDeg + rigState.lWrist).toFixed(2)})`);
      handL.innerHTML = buildArticulatedHandMarkup(rigState.lFingers, rigState.lSpread, true);
    }

    // --------------------------------------------------------------------------
    // 9. TAB 3: KAMUS 25 KOSAKATA & RIWAYAT PERCAKAPAN PER AKUN
    // --------------------------------------------------------------------------
    function renderDictionaryList() {
      const container = document.getElementById('dictionary-cards-container');
      const filterInput = document.getElementById('dict-filter-input');
      if (!container) return;

      const query = filterInput ? filterInput.value.trim().toLowerCase() : '';
      const filtered = SIGN_DICTIONARY.filter(item =>
        item.title.toLowerCase().includes(query) ||
        (item.description || '').toLowerCase().includes(query) ||
        (item.category || '').toLowerCase().includes(query)
      );

      container.innerHTML = '';
      if (filtered.length === 0) {
        container.innerHTML = `
          <div class="col-span-full py-10 text-center text-xs sm:text-sm text-lontar-muted dark:text-slate-400">
            Kosakata tidak ditemukan untuk kata kunci "${escapeHtml(filterInput.value)}".
          </div>`;
        return;
      }

      filtered.forEach(item => {
        const card = document.createElement('div');
        card.className = 'bg-lontar-card dark:bg-nila-900 rounded-2xl border border-lontar-border dark:border-nila-200 p-4 flex flex-col justify-between shadow-xs';
        const badges = [item.hands, item.category].filter(Boolean).map(label => `
              <span class="text-[10px] font-bold uppercase tracking-wider px-2.5 py-0.5 rounded-full bg-prada-100 dark:bg-prada-500/15 text-prada-700 dark:text-prada-400 border border-prada-500/35">
                ${escapeHtml(label)}
              </span>`).join('');
        card.innerHTML = `
          <div>
            <div class="flex flex-wrap items-center gap-1.5 mb-2">${badges}</div>
            <h3 class="font-serif text-lg font-bold text-lontar-ink dark:text-lontar-ivory">
              ${escapeHtml(item.title)}
            </h3>
            <p class="text-xs text-lontar-muted dark:text-slate-300 mt-1.5 leading-relaxed">
              ${escapeHtml(item.description)}
            </p>
          </div>
          <button type="button" data-id="${escapeHtml(item.id)}" onclick="previewDictionaryItemInAvatar(this.getAttribute('data-id'))" class="mt-4 w-full py-2 px-3 rounded-xl text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 inline-flex items-center justify-center gap-1.5 transition-colors">
            <svg class="w-3.5 h-3.5 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="5 3 19 12 5 21 5 3"/>
            </svg>
            <span>Lihat Peragaan</span>
          </button>
        `;
        container.appendChild(card);
      });
    }

    async function loadDictionaryFromServer() {
      const res = await api('/api/dictionary', { skipAuthRedirect: true });
      if (!res.ok || !Array.isArray(res.data.items) || res.data.items.length === 0) return;
      const localById = Object.fromEntries(SIGN_DICTIONARY.map(d => [d.id, d]));
      SIGN_DICTIONARY = res.data.items.map(row => {
        const meta = localById[row.kode] || {};
        return {
          id: row.kode,
          title: row.kata,
          category: row.kategori || '',
          description: row.panduan || '',
          hands: meta.hands || '',
          inQuickTranslator: !!meta.inQuickTranslator,
          poseKey: meta.poseKey || row.kode
        };
      });
      renderQuickSignButtons();
      renderDictionaryList();
    }

    function previewDictionaryItemInAvatar(itemId) {
      const item = SIGN_DICTIONARY.find(d => d.id === itemId);
      if (!item) return;
      switchAppTab('avatar');
      document.getElementById('reply-message-input').value = item.title;
      startSigningFromInput(true);
    }

    async function refreshHistory() {
      const res = await api('/api/history');
      historyCache = res.ok ? (res.data.items || []) : [];
      updateHistoryCountBadge();
      if (appState.activeTab === 'dictionary') renderHistoryRows();
    }

    async function addHistoryRecord(mode, sentence, accuracy = null) {
      if (!appState.user) return;
      const res = await api('/api/history', { method: 'POST', body: { mode_input: mode, kalimat: sentence, akurasi: accuracy } });
      if (res.ok) {
        await refreshHistory();
      } else {
        showToast(res.data.error || 'Gagal menyimpan riwayat');
      }
    }

    function updateHistoryCountBadge() {
      const count = historyCache.length;
      document.getElementById('history-count-badge').textContent = count;
      const ps = document.getElementById('profile-stat-history');
      if (ps) ps.textContent = count;
    }

    function renderHistoryRows() {
      if (!appState.user) return;
      const tbody = document.getElementById('history-rows-tbody');
      const emptyBox = document.getElementById('history-empty-box');

      tbody.innerHTML = '';
      if (historyCache.length === 0) {
        emptyBox.classList.remove('hidden');
        return;
      }

      emptyBox.classList.add('hidden');
      historyCache.forEach(item => {
        const tr = document.createElement('tr');
        tr.className = 'hover:bg-lontar-bg/55 dark:hover:bg-nila-950/60 transition-colors';
        const when = item.createdAt
          ? new Date(item.createdAt).toLocaleString('id-ID', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
          : '-';
        const direction = MODE_LABEL[item.mode] || item.mode;
        const safeSentence = escapeHtml(item.kalimat);

        tr.innerHTML = `
          <td class="py-3.5 px-5 text-xs text-lontar-muted dark:text-slate-400 whitespace-nowrap">${escapeHtml(when)}</td>
          <td class="py-3.5 px-5 whitespace-nowrap">
            <span class="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-prada-100 dark:bg-prada-500/15 text-prada-700 dark:text-prada-400 border border-prada-500/35">
              ${escapeHtml(direction)}
            </span>
          </td>
          <td class="py-3.5 px-5 font-medium text-lontar-ink dark:text-lontar-ivory">${safeSentence}</td>
          <td class="py-3.5 px-5 text-right whitespace-nowrap">
            <div class="inline-flex items-center gap-1.5">
              <button type="button" data-sentence="${safeSentence}" onclick="speakIndonesianSpeech(this.getAttribute('data-sentence'))" class="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-lontar-bg dark:bg-nila-950 hover:bg-lontar-border/60 dark:hover:bg-nila-800 text-lontar-ink dark:text-lontar-ivory border border-lontar-border dark:border-nila-200 transition-colors">
                <svg class="w-3.5 h-3.5 text-nila-850 dark:text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
                </svg>
                <span>Ucapkan Ulang</span>
              </button>

              <button type="button" data-sentence="${safeSentence}" onclick="replayHistoryInAvatar(this.getAttribute('data-sentence'))" class="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-nila-850 hover:bg-nila-800 text-white border border-prada-500/40 transition-colors">
                <svg class="w-3.5 h-3.5 text-prada-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                  <polygon points="5 3 19 12 5 21 5 3"/>
                </svg>
                <span>Peragakan Ulang</span>
              </button>
            </div>
          </td>
        `;
        tbody.appendChild(tr);
      });
    }

    function replayHistoryInAvatar(sentence) {
      switchAppTab('avatar');
      document.getElementById('reply-message-input').value = sentence;
      startSigningFromInput(true);
    }

    function openClearHistoryDialog() {
      const modal = document.getElementById('confirm-clear-modal');
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }

    function closeClearHistoryDialog() {
      const modal = document.getElementById('confirm-clear-modal');
      modal.classList.add('hidden');
      modal.classList.remove('flex');
    }

    async function executeClearHistory() {
      if (!appState.user) return;
      const res = await api('/api/history', { method: 'DELETE' });
      closeClearHistoryDialog();
      if (!res.ok) { showToast(res.data.error || 'Gagal menghapus riwayat'); return; }
      await refreshHistory();
      renderHistoryRows();
      showToast('Riwayat percakapan telah dihapus');
    }

    // --------------------------------------------------------------------------
    // 10. LOOP ANIMASI UTAMA & INISIALISASI HALAMAN
    // --------------------------------------------------------------------------
    // --------------------------------------------------------------------------
    // 9b. LUPA KATA SANDI
    // --------------------------------------------------------------------------
    let forgotResetToken = null;

    function showAuthSuccess(text) {
      const el = document.getElementById('auth-feedback');
      el.textContent = text;
      el.className = 'mb-4 px-4 py-3 rounded-xl text-xs font-medium border bg-emerald-50 dark:bg-emerald-950/40 border-emerald-300 dark:border-emerald-800 text-emerald-800 dark:text-emerald-200';
      el.classList.remove('hidden');
    }

    function showForgotForm() {
      clearAuthFeedback();
      forgotResetToken = null;
      document.getElementById('form-login').classList.add('hidden');
      document.getElementById('form-register').classList.add('hidden');
      document.getElementById('auth-tab-switcher').classList.add('hidden');
      document.getElementById('form-forgot').classList.remove('hidden');
      document.getElementById('forgot-step-1').classList.remove('hidden');
      document.getElementById('forgot-step-2').classList.add('hidden');
      document.getElementById('forgot-subtitle').textContent = 'Masukkan email akun Anda. Tautan pengaturan ulang akan dikirim.';
      document.getElementById('forgot-email').value = document.getElementById('login-email').value || '';
    }

    function openResetStep(token) {
      forgotResetToken = token;
      clearAuthFeedback();
      document.getElementById('form-login').classList.add('hidden');
      document.getElementById('form-register').classList.add('hidden');
      document.getElementById('auth-tab-switcher').classList.add('hidden');
      document.getElementById('form-forgot').classList.remove('hidden');
      document.getElementById('forgot-step-1').classList.add('hidden');
      document.getElementById('forgot-step-2').classList.remove('hidden');
      document.getElementById('forgot-subtitle').textContent = 'Buat kata sandi baru untuk akun Anda.';
    }

    async function handleForgotRequest(event) {
      event.preventDefault();
      clearAuthFeedback();
      const email = document.getElementById('forgot-email').value.trim();
      const res = await api('/api/password/forgot', { method: 'POST', body: { email }, skipAuthRedirect: true });
      if (!res.ok) {
        showAuthFeedback(res.data.error || 'Permintaan gagal. Coba lagi.');
        return;
      }
      showAuthSuccess(res.data.message);
    }

    async function handleForgotReset(event) {
      event.preventDefault();
      clearAuthFeedback();
      const pw = document.getElementById('forgot-new-password').value;
      const pw2 = document.getElementById('forgot-confirm-password').value;
      if (pw.length < 6) { showAuthFeedback('Kata sandi baru minimal 6 karakter.'); return; }
      if (pw !== pw2) { showAuthFeedback('Konfirmasi kata sandi tidak sama.'); return; }

      const res = await api('/api/password/reset', {
        method: 'POST',
        body: { token: forgotResetToken, password: pw },
        skipAuthRedirect: true
      });
      if (!res.ok) { showAuthFeedback(res.data.error || 'Gagal mengatur ulang kata sandi.'); return; }

      document.getElementById('forgot-new-password').value = '';
      document.getElementById('forgot-confirm-password').value = '';
      forgotResetToken = null;
      history.replaceState(null, '', location.pathname);
      switchAuthTab('login');
      document.getElementById('login-password').value = '';
      showAuthSuccess(res.data.message);
    }

    // --------------------------------------------------------------------------
    // 9c. PENGATURAN PER AKUN
    // --------------------------------------------------------------------------
    const FONT_SCALES = { sm: '14px', md: '16px', lg: '18px', xl: '20px' };
    const DEFAULT_SETTINGS = { autoTalkback: true, speechRate: 0.96, signerSpeed: 1, fontScale: 'md' };
    let appSettings = { ...DEFAULT_SETTINGS };

    let settingsSaveTimer = null;
    function persistSettings() {
      if (!appState.user) return;
      clearTimeout(settingsSaveTimer);
      settingsSaveTimer = setTimeout(() => {
        api('/api/settings', { method: 'PUT', body: appSettings });
      }, 500);
    }

    function applySettings() {
      appState.autoTalkback = !!appSettings.autoTalkback;
      appState.signerSpeed = appSettings.signerSpeed;
      document.documentElement.style.fontSize = FONT_SCALES[appSettings.fontScale] || '16px';
      const tb = document.getElementById('switch-auto-talkback');
      if (tb) tb.checked = appState.autoTalkback;
      const sp = document.getElementById('signer-speed-select');
      if (sp) sp.value = String(appSettings.signerSpeed);
    }

    function updateSetting(key, value) {
      appSettings[key] = value;
      applySettings();
      persistSettings();
      syncSettingsUI();
    }

    function syncSettingsUI() {
      const on = 'px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-nila-850 text-white shadow-xs';
      const off = 'px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all text-lontar-muted dark:text-slate-300 hover:text-lontar-ink dark:hover:text-white';
      const isDark = document.documentElement.classList.contains('dark');
      const bl = document.getElementById('set-theme-light');
      const bd = document.getElementById('set-theme-dark');
      if (bl && bd) { bl.className = isDark ? off : on; bd.className = isDark ? on : off; }

      const set = (id, fn) => { const el = document.getElementById(id); if (el) fn(el); };
      set('set-font-scale', el => el.value = appSettings.fontScale);
      set('set-auto-talkback', el => el.checked = !!appSettings.autoTalkback);
      set('set-speech-rate', el => el.value = appSettings.speechRate);
      set('set-speech-rate-label', el => el.textContent = Number(appSettings.speechRate).toFixed(1) + 'x');
      set('set-signer-speed', el => el.value = String(appSettings.signerSpeed));
    }

    function setThemeMode(mode) {
      const isDark = mode === 'dark';
      document.documentElement.classList.toggle('dark', isDark);
      localStorage.setItem(THEME_KEY, isDark ? 'dark' : 'light');
      syncSettingsUI();
    }

    function exportHistory() {
      if (!appState.user) return;
      if (historyCache.length === 0) { showToast('Belum ada riwayat untuk diekspor'); return; }
      const rows = historyCache.map(r => ({ waktu: r.createdAt, mode: r.mode, kalimat: r.kalimat, akurasi: r.akurasi }));
      const blob = new Blob([JSON.stringify(rows, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'riwayat-wicara.json';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      showToast('Riwayat berhasil diekspor');
    }

    function openDeleteAccountDialog() {
      const m = document.getElementById('confirm-delete-account-modal');
      m.classList.remove('hidden'); m.classList.add('flex');
    }
    function closeDeleteAccountDialog() {
      const m = document.getElementById('confirm-delete-account-modal');
      m.classList.add('hidden'); m.classList.remove('flex');
    }
    async function executeDeleteAccount() {
      if (!appState.user) return;
      const res = await api('/api/user', { method: 'DELETE' });
      closeDeleteAccountDialog();
      if (!res.ok) { showToast(res.data.error || 'Gagal menghapus akun'); return; }
      resetToAuthScreen('Akun telah dihapus');
    }

    // --------------------------------------------------------------------------
    // 9d. PROFIL PENGGUNA
    // --------------------------------------------------------------------------
    const PORTRAITS = {
      raden: `<svg viewBox="0 0 40 40" class="w-full h-full"><circle cx="20" cy="23" r="11" fill="#F3C6A5" stroke="#1A1614" stroke-width="2"/><path d="M9 19 C9 10 14 7 20 7 C26 7 31 10 31 19 C25 16 15 16 9 19 Z" fill="#9C6B30" stroke="#1A1614" stroke-width="2"/><circle cx="16.5" cy="22" r="1.5" fill="#1A1614"/><circle cx="23.5" cy="22" r="1.5" fill="#1A1614"/><path d="M17 27 Q20 29.5 23 27" fill="none" stroke="#1A1614" stroke-width="1.8" stroke-linecap="round"/></svg>`,
      sekar: `<svg viewBox="0 0 40 40" class="w-full h-full"><path d="M8 22 C8 11 13 6 20 6 C27 6 32 11 32 22 C32 30 27 35 20 35 C13 35 8 30 8 22 Z" fill="#163860" stroke="#1A1614" stroke-width="2"/><circle cx="20" cy="22" r="9.5" fill="#F7D1BA" stroke="#1A1614" stroke-width="1.8"/><circle cx="27" cy="14" r="2" fill="#D99B26"/><circle cx="17" cy="21.5" r="1.4" fill="#1A1614"/><circle cx="23" cy="21.5" r="1.4" fill="#1A1614"/><path d="M17.5 26 Q20 28.5 22.5 26" fill="none" stroke="#1A1614" stroke-width="1.6" stroke-linecap="round"/></svg>`
    };

    function refreshHeaderUser() {
      const u = appState.user;
      if (!u) return;
      document.getElementById('header-user-name').textContent = u.fullName;
      document.getElementById('header-user-role').textContent = u.role;
      document.getElementById('user-initial-circle').textContent = u.fullName.charAt(0).toUpperCase();
      document.getElementById('history-account-name').textContent = u.fullName;
    }

    function renderProfilePage() {
      const u = appState.user;
      if (!u) return;
      const char = u.favoriteCharacter === 'sekar' ? 'sekar' : 'raden';

      document.getElementById('profile-portrait').innerHTML = PORTRAITS[char];
      document.getElementById('profile-card-name').textContent = u.fullName;
      document.getElementById('profile-card-email').textContent = u.email;
      document.getElementById('profile-card-role').textContent = u.role;
      document.getElementById('profile-stat-history').textContent = historyCache.length;
      document.getElementById('profile-stat-char').textContent = char === 'sekar' ? 'Sekar' : 'Raden';
      document.getElementById('profile-stat-joined').textContent = u.createdAt
        ? new Date(u.createdAt).toLocaleDateString('id-ID', { day: 'numeric', month: 'short', year: 'numeric' })
        : '-';

      document.getElementById('profile-fullname').value = u.fullName;
      document.getElementById('profile-email').value = u.email;
      const roleSel = document.getElementById('profile-role');
      if (!Array.from(roleSel.options).some(o => o.value === u.role)) {
        const opt = document.createElement('option');
        opt.value = u.role;
        opt.textContent = u.role;
        roleSel.appendChild(opt);
      }
      roleSel.value = u.role;
      document.querySelectorAll('input[name="prof-character"]').forEach(r => { r.checked = r.value === char; });
    }

    async function saveProfile(event) {
      event.preventDefault();
      const fullName = document.getElementById('profile-fullname').value.trim();
      const role = document.getElementById('profile-role').value;
      const charRadio = document.querySelector('input[name="prof-character"]:checked');
      const favoriteCharacter = charRadio ? charRadio.value : 'raden';
      if (fullName.length < 2) { showToast('Nama lengkap minimal 2 karakter'); return; }

      const res = await api('/api/user/profile', { method: 'PUT', body: { fullName, role, favoriteCharacter } });
      if (!res.ok) { showToast(res.data.error || 'Gagal menyimpan profil'); return; }

      const u = res.data.user;
      appState.user = { ...appState.user, fullName: u.fullName, role: u.role, favoriteCharacter: u.favoriteCharacter };
      setSignerCharacter(u.favoriteCharacter, true);
      refreshHeaderUser();
      renderAvatarQuickPhrases();
      renderProfilePage();
      showToast('Profil berhasil diperbarui');
    }

    async function changePassword(event) {
      event.preventDefault();
      const cur = document.getElementById('pw-current').value;
      const nw = document.getElementById('pw-new').value;
      const cf = document.getElementById('pw-confirm').value;
      if (nw.length < 6) { showToast('Kata sandi baru minimal 6 karakter'); return; }
      if (nw !== cf) { showToast('Konfirmasi kata sandi baru tidak sama'); return; }

      const res = await api('/api/user/password', { method: 'POST', body: { current: cur, new: nw } });
      if (!res.ok) { showToast(res.data.error || 'Gagal memperbarui kata sandi'); return; }
      ['pw-current', 'pw-new', 'pw-confirm'].forEach(id => { document.getElementById(id).value = ''; });
      showToast('Kata sandi berhasil diperbarui');
    }

    function masterAnimationLoop(now) {
      renderTranslatorCanvas(now);
      renderVirtualSignerCharacter(now);
      requestAnimationFrame(masterAnimationLoop);
    }

    window.addEventListener('resize', resizeAllCanvases);

    window.addEventListener('load', async () => {
      initTheme();
      renderQuickSignButtons();
      renderDictionaryList();
      appState.letterModelActive = !!BOOT.letter_model_active;
      appState.airModelActive = !!BOOT.air_model_active;
      renderFingerspellKeypad();
      initAirWritingEvents();
      switchCameraInputMode('word');
      setModelBadge(!!BOOT.model_active);
      document.addEventListener('fullscreenchange', () => {
        if (!document.fullscreenElement && appState.cameraFullscreen) toggleCameraFullscreen(false);
      });
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && appState.cameraFullscreen) toggleCameraFullscreen(false);
      });

      const resetToken = new URLSearchParams(location.search).get('reset');
      if (BOOT.user) {
        if (resetToken) history.replaceState(null, '', location.pathname);
        await completeUserLogin(BOOT.user, { silent: true });
      } else if (resetToken) {
        openResetStep(resetToken);
      }

      requestAnimationFrame(masterAnimationLoop);
    });
  </script>
</body>
</html>'''


if __name__ == "__main__":
    print("WICARA berjalan di http://%s:%d  (mode model: %s)" % (HOST, PORT, "LSTM" if MODEL is not None else "SIMULASI"))
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
