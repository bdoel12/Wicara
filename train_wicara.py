#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WICARA - perekam dataset & pelatih model (kata = LSTM, huruf = MLP, tulis udara = CNN)
=========================================================================================
Tiga model terpisah yang dibaca app.py:

  MODE KATA  (gerakan, LSTM 30 frame x 126 fitur)
      dataset/<kode_label>/*.npy  ->  model_wicara_lstm.keras + labels_wicara.json
  MODE HURUF (ejaan jari SIBI, pose diam satu tangan, MLP 63 fitur per frame)
      dataset_huruf/<HURUF>/*.npy ->  model_wicara_mlp.keras + labels_huruf.json
  MODE UDARA (Tulis Udara A-Z, CNN citra 28x28x1 dari goresan)
      dataset_udara/<HURUF>/*.json (goresan hasil rekaman mouse) + huruf font sintetis
                                  ->  model_wicara_cnn.keras + labels_udara.json

Instalasi (Python 3.10 - 3.12 disarankan untuk TensorFlow):
    pip install numpy opencv-python mediapipe==0.10.14 tensorflow

Contoh alur MODE HURUF (disarankan dikerjakan duluan, datanya paling cepat):
    python train_wicara.py list   --mode huruf
    python train_wicara.py record --mode huruf --all          # 5 rekaman x 30 frame per huruf
    python train_wicara.py train  --mode huruf

Contoh alur MODE UDARA (bisa langsung dilatih dari huruf sintetis, rekaman sendiri menaikkan akurasi):
    pip install pillow
    python train_wicara.py record --mode udara --all --samples 10   # jendela gambar: seret mouse, SPASI=simpan, C=hapus
    python train_wicara.py train  --mode udara                      # tambah --no-synthetic untuk data rekaman saja

Contoh alur MODE KATA:
    python train_wicara.py list
    python train_wicara.py record --label halo --samples 30
    python train_wicara.py record --all --samples 20
    python train_wicara.py train --epochs 80

Catatan huruf: model hanya mengenali 24 huruf berpose diam. J dan Z di SIBI bergerak sehingga
pose awalnya sama dengan I dan D; keduanya diinput lewat papan huruf di aplikasi.
Saat merekam: variasikan sudut, jarak, dan posisi tangan di antara rekaman,
dan jika bisa libatkan lebih dari satu orang. Data satu orang hampir pasti gagal pada orang lain.

Aturan fitur kata (HARUS sama dengan handsToVector() di app.py):
    126 angka/frame = 2 tangan x 21 titik x (x,y,z); tangan diurutkan kiri->kanan menurut x pergelangan;
    satu tangan mengisi slot pertama, slot kosong 0; frame TIDAK dicerminkan saat diproses.
Aturan fitur huruf (HARUS sama dengan normalize_hand() di app.py):
    63 angka mentah satu tangan dikurangi titik pergelangan lalu dibagi jarak terjauh.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

SEQ_LEN = 30
FEATURES = 126
LANDMARK_VALUES = 63
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- mode kata ---
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "model_wicara_lstm.keras")
LABELS_PATH = os.path.join(BASE_DIR, "labels_wicara.json")
# kode_label sama persis dengan tabel kamus_isyarat di app.py
DEFAULT_LABELS = [
    "halo", "apa_kabar", "nama_saya", "saya", "kamu", "terima_kasih", "sama_sama", "maaf",
    "tolong", "permisi", "iya", "tidak", "makan", "minum", "mau", "dan", "bisa", "bagus",
    "sehat", "rumah", "belajar", "kerja", "pagi", "malam", "banyak", "selesai", "bantu",
    "teman", "siapa", "dimana", "suka", "sakit",
]
MIN_SAMPLES_PER_CLASS = 10

# --- mode huruf ---
LETTER_DATASET_DIR = os.path.join(BASE_DIR, "dataset_huruf")
LETTER_MODEL_PATH = os.path.join(BASE_DIR, "model_wicara_mlp.keras")
LETTER_LABELS_PATH = os.path.join(BASE_DIR, "labels_huruf.json")
LETTER_LABELS = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]  # tanpa J dan Z (bergerak)
BURST_FRAMES = 30
# --- mode udara ---
AIR_DATASET_DIR = os.path.join(BASE_DIR, "dataset_udara")
AIR_MODEL_PATH = os.path.join(BASE_DIR, "model_wicara_cnn.keras")
AIR_LABELS_PATH = os.path.join(BASE_DIR, "labels_udara.json")
AIR_LABELS = [chr(c) for c in range(65, 91)]
AIR_SIZE = 28
MIN_VALID_FRAMES = 20
MIN_BURSTS_PER_LETTER = 3


# ---------------------------------------------------------------------------
# Ekstraksi fitur
# ---------------------------------------------------------------------------
def hands_to_vector(multi_hand_landmarks):
    """Fitur mode kata: 126 angka (2 tangan)."""
    vec = np.zeros(FEATURES, dtype=np.float32)
    if not multi_hand_landmarks:
        return vec
    hands = []
    for hand in multi_hand_landmarks:
        pts = [(lm.x, lm.y, lm.z) for lm in hand.landmark]
        hands.append(pts)
    hands.sort(key=lambda pts: pts[0][0])  # urut kiri -> kanan menurut x pergelangan
    for slot, pts in enumerate(hands[:2]):
        for i, (x, y, z) in enumerate(pts):
            o = slot * 63 + i * 3
            vec[o], vec[o + 1], vec[o + 2] = x, y, z
    return vec


def normalize_hand(flat):
    """Fitur mode huruf: 63 angka mentah -> invarian posisi & ukuran. Identik dengan app.py."""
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


def first_hand_flat(multi_hand_landmarks):
    if not multi_hand_landmarks:
        return None
    flat = []
    for lm in multi_hand_landmarks[0].landmark:
        flat.extend((lm.x, lm.y, lm.z))
    return flat


def kata_dir(label):
    return os.path.join(DATASET_DIR, label)


def huruf_dir(label):
    return os.path.join(LETTER_DATASET_DIR, label)


def count_files(directory):
    if not os.path.isdir(directory):
        return 0
    return len([f for f in os.listdir(directory) if f.endswith(".npy")])


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------
def cmd_list(args):
    if args.mode == "udara":
        return cmd_list_udara(args)
    if args.mode == "huruf":
        print("%-8s %-10s %s" % ("HURUF", "REKAMAN", "FRAME"))
        total_bursts = total_frames = 0
        for label in LETTER_LABELS:
            d = huruf_dir(label)
            n, frames = 0, 0
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.endswith(".npy"):
                        n += 1
                        frames += np.load(os.path.join(d, f)).shape[0]
            total_bursts += n
            total_frames += frames
            flag = "" if n >= MIN_BURSTS_PER_LETTER else "   <- kurang (minimal %d rekaman)" % MIN_BURSTS_PER_LETTER
            print("%-8s %-10d %d%s" % (label, n, frames, flag))
        print("Total: %d rekaman, %d frame" % (total_bursts, total_frames))
        return
    print("%-14s %s" % ("LABEL", "SAMPEL"))
    total = 0
    for label in DEFAULT_LABELS:
        n = count_files(kata_dir(label))
        total += n
        flag = "" if n >= MIN_SAMPLES_PER_CLASS else "   <- kurang (minimal %d)" % MIN_SAMPLES_PER_CLASS
        print("%-14s %d%s" % (label, n, flag))
    print("Total: %d sampel" % total)


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------
def cmd_record(args):
    if args.mode == "udara":
        return cmd_record_udara(args)
    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        sys.exit("Jalankan dulu: pip install opencv-python mediapipe==0.10.14")

    letter_mode = args.mode == "huruf"
    universe = LETTER_LABELS if letter_mode else DEFAULT_LABELS
    target = args.samples if args.samples is not None else (5 if letter_mode else 30)

    if args.all:
        labels = list(universe)
    elif args.label:
        labels = [args.label.upper() if letter_mode else args.label]
    else:
        sys.exit("Gunakan --label <kode> atau --all")
    for lb in labels:
        if lb not in universe and not args.allow_custom:
            sys.exit("Label '%s' tidak ada di daftar. Tambahkan --allow-custom jika memang sengaja." % lb)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Kamera tidak dapat dibuka (indeks %d)." % args.camera)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1 if letter_mode else 2, model_complexity=1,
                           min_detection_confidence=0.6, min_tracking_confidence=0.5)
    win = "WICARA - Rekam Dataset (%s)" % args.mode
    quit_all = False

    def show(frame, lines, color=(60, 200, 255)):
        view = cv2.flip(frame, 1)  # cermin hanya untuk tampilan
        for i, text in enumerate(lines):
            cv2.putText(view, text, (16, 32 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.imshow(win, view)

    seq_len = BURST_FRAMES if letter_mode else SEQ_LEN
    try:
        for label in labels:
            if quit_all:
                break
            out_dir = huruf_dir(label) if letter_mode else kata_dir(label)
            os.makedirs(out_dir, exist_ok=True)
            done = count_files(out_dir)
            while done < target and not quit_all:
                hint = "ubah sudut/jarak tangan sedikit tiap rekaman" if letter_mode else "lakukan gerakan penuh"
                while True:  # tunggu SPASI
                    ok, frame = cap.read()
                    if not ok:
                        sys.exit("Gagal membaca kamera.")
                    show(frame, ["%s: %s  (%d/%d)" % ("Huruf" if letter_mode else "Kata", label, done, target),
                                 "SPASI = rekam  N = lewati  Q = keluar", hint])
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_all = True
                        break
                    if key == ord("n"):
                        done = target
                        break
                    if key == ord(" "):
                        break
                if quit_all or done >= target:
                    continue

                t0 = time.time()
                while time.time() - t0 < args.countdown:  # hitung mundur
                    ok, frame = cap.read()
                    if not ok:
                        break
                    show(frame, ["Bersiap: %s" % label, "Mulai dalam %.1f" % (args.countdown - (time.time() - t0))],
                         (0, 200, 255))
                    cv2.waitKey(1)

                seq, with_hands = [], 0
                while len(seq) < seq_len:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # TIDAK dicerminkan
                    if letter_mode:
                        flat = first_hand_flat(res.multi_hand_landmarks)
                        feat = normalize_hand(flat) if flat else None
                        if feat is not None:
                            with_hands += 1
                            seq.append(np.asarray(feat, dtype=np.float32))
                        else:
                            seq.append(None)
                    else:
                        vec = hands_to_vector(res.multi_hand_landmarks)
                        if np.any(vec != 0):
                            with_hands += 1
                        seq.append(vec)
                    if res.multi_hand_landmarks:
                        for hl in res.multi_hand_landmarks:
                            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                    show(frame, ["MEREKAM %s  %d/%d" % (label, len(seq), seq_len)], (0, 0, 255))
                    cv2.waitKey(1)

                min_ok = MIN_VALID_FRAMES if letter_mode else seq_len * 0.6
                if len(seq) < seq_len or with_hands < min_ok:
                    print("[dibuang] tangan hanya terdeteksi di %d/%d frame - ulangi." % (with_hands, seq_len))
                    continue
                if letter_mode:
                    arr = np.stack([v for v in seq if v is not None]).astype(np.float32)
                else:
                    arr = np.stack(seq).astype(np.float32)
                np.save(os.path.join(out_dir, "%s_%d.npy" % (label, int(time.time() * 1000))), arr)
                done += 1
                print("[tersimpan] %s %d/%d (%d frame)" % (label, done, target, arr.shape[0]))
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
    cmd_list(args)


# ---------------------------------------------------------------------------
# train - mode kata (LSTM)
# ---------------------------------------------------------------------------
def load_dataset():
    labels, xs, ys = [], [], []
    for label in DEFAULT_LABELS:
        d = kata_dir(label)
        if not os.path.isdir(d):
            continue
        samples = []
        for f in sorted(x for x in os.listdir(d) if x.endswith(".npy")):
            arr = np.load(os.path.join(d, f))
            if arr.shape == (SEQ_LEN, FEATURES):
                samples.append(arr.astype(np.float32))
            else:
                print("[lewati] %s/%s bentuk %s" % (label, f, arr.shape))
        if len(samples) < MIN_SAMPLES_PER_CLASS:
            if samples:
                print("[lewati kelas] %s hanya %d sampel (minimal %d)" % (label, len(samples), MIN_SAMPLES_PER_CLASS))
            continue
        idx = len(labels)
        labels.append(label)
        xs.extend(samples)
        ys.extend([idx] * len(samples))
    if len(labels) < 2:
        sys.exit("Butuh minimal 2 kelas dengan >= %d sampel. Jalankan 'record' dulu." % MIN_SAMPLES_PER_CLASS)
    return np.stack(xs), np.array(ys, dtype=np.int64), labels


def augment(seq, rng):
    """Variasi acak: peregangan waktu, skala, geser, dan derau - hanya pada titik tangan yang ada."""
    out = seq.copy()
    factor = rng.uniform(0.8, 1.25)
    new_len = max(8, int(round(SEQ_LEN * factor)))
    src = np.linspace(0, SEQ_LEN - 1, new_len)
    resampled = np.stack([np.interp(src, np.arange(SEQ_LEN), out[:, k]) for k in range(FEATURES)], axis=1)
    if new_len >= SEQ_LEN:
        start = (new_len - SEQ_LEN) // 2
        out = resampled[start:start + SEQ_LEN]
    else:
        out = np.zeros_like(seq)
        out[:new_len] = resampled
    mask = out != 0

    scale = rng.uniform(0.9, 1.1)
    dx, dy = rng.uniform(-0.05, 0.05, size=2)
    xy = np.zeros(FEATURES, dtype=bool)
    xy[0::3] = True
    xy[1::3] = True
    shifted = (out - 0.5) * scale + 0.5
    shifted[:, 0::3] += dx
    shifted[:, 1::3] += dy
    out = np.where(mask & xy, shifted, out)
    out = out + rng.normal(0, 0.004, size=out.shape).astype(np.float32) * mask
    return out.astype(np.float32)


def split_train_val(x, y, val_ratio, rng):
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.array(train_idx), np.array(val_idx)


def import_tf():
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        from tensorflow.keras import layers
        return tf, layers
    except ImportError:
        sys.exit("Jalankan dulu: pip install numpy tensorflow  (TensorFlow butuh Python 3.10 - 3.12)")


def train_kata(args):
    tf, layers = import_tf()
    rng = np.random.default_rng(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    x, y, labels = load_dataset()
    print("Kelas (%d): %s" % (len(labels), ", ".join(labels)))
    print("Total sampel asli: %d" % len(x))

    tr_idx, va_idx = split_train_val(x, y, 0.2, rng)
    x_tr, y_tr, x_va, y_va = x[tr_idx], y[tr_idx], x[va_idx], y[va_idx]

    aug_x, aug_y = [x_tr], [y_tr]
    for _ in range(args.augment):
        aug_x.append(np.stack([augment(s, rng) for s in x_tr]))
        aug_y.append(y_tr)
    x_tr, y_tr = np.concatenate(aug_x), np.concatenate(aug_y)
    print("Latih: %d (setelah augmentasi x%d) | Validasi: %d (murni)" % (len(x_tr), args.augment + 1, len(x_va)))

    model = tf.keras.Sequential([
        layers.Input(shape=(SEQ_LEN, FEATURES)),
        layers.Masking(mask_value=0.0),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(128),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
              batch_size=args.batch, shuffle=True, callbacks=callbacks, verbose=2)
    report_and_save(model, x_va, y_va, labels, MODEL_PATH, LABELS_PATH, 0.8, "app.py menolak prediksi < 80%")


def report_and_save(model, x_va, y_va, labels, model_path, labels_path, threshold, note):
    pred = model.predict(x_va, verbose=0).argmax(axis=1)
    acc = float((pred == y_va).mean())
    print("\nAkurasi validasi: %.1f%% (%d sampel)" % (acc * 100, len(x_va)))
    for c, name in enumerate(labels):
        m = y_va == c
        if m.any():
            print("  %-14s %5.1f%%  (%d sampel)" % (name, float((pred[m] == c).mean()) * 100, int(m.sum())))
    if acc < threshold:
        print("\n[PERINGATAN] Akurasi < %d%%: %s. Tambah data dan variasi lalu latih ulang." % (int(threshold * 100), note))
    if len(x_va) < 5 * len(labels):
        print("[CATATAN] Set validasi kecil - angka akurasi masih kasar.")
    model.save(model_path)
    with open(labels_path, "w", encoding="utf-8") as fh:
        json.dump(labels, fh, ensure_ascii=False)
    print("\nTersimpan: %s dan %s\nJalankan ulang app.py agar model dibaca." % (model_path, labels_path))


# ---------------------------------------------------------------------------
# train - mode huruf (MLP per frame)
# ---------------------------------------------------------------------------
def load_letter_bursts():
    """Mengembalikan {indeks_kelas: [array (n,63), ...]} dan daftar label yang cukup datanya."""
    labels, bursts = [], {}
    for label in LETTER_LABELS:
        d = huruf_dir(label)
        if not os.path.isdir(d):
            continue
        items = []
        for f in sorted(x for x in os.listdir(d) if x.endswith(".npy")):
            arr = np.load(os.path.join(d, f))
            if arr.ndim == 2 and arr.shape[1] == LANDMARK_VALUES and arr.shape[0] >= 5:
                items.append(arr.astype(np.float32))
            else:
                print("[lewati] %s/%s bentuk %s" % (label, f, arr.shape))
        if len(items) < MIN_BURSTS_PER_LETTER:
            if items:
                print("[lewati huruf] %s hanya %d rekaman (minimal %d)" % (label, len(items), MIN_BURSTS_PER_LETTER))
            continue
        bursts[len(labels)] = items
        labels.append(label)
    if len(labels) < 2:
        sys.exit("Butuh minimal 2 huruf dengan >= %d rekaman. Jalankan 'record --mode huruf' dulu." % MIN_BURSTS_PER_LETTER)
    return bursts, labels


def augment_letter(frames, rng):
    """frames (n,63) ternormalisasi -> variasi: cermin (tangan kiri/kanan), rotasi bidang gambar, derau."""
    pts = frames.reshape(-1, 21, 3).copy()
    flip = rng.random(len(pts)) < 0.5
    pts[flip, :, 0] *= -1.0
    ang = np.deg2rad(rng.uniform(-15, 15, size=len(pts)))
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x, y = pts[:, :, 0].copy(), pts[:, :, 1].copy()
    pts[:, :, 0] = x * c - y * s
    pts[:, :, 1] = x * s + y * c
    pts *= rng.uniform(0.95, 1.05, size=(len(pts), 1, 1))
    pts += rng.normal(0, 0.015, size=pts.shape)
    return pts.reshape(-1, LANDMARK_VALUES).astype(np.float32)


def train_huruf(args):
    tf, layers = import_tf()
    rng = np.random.default_rng(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    bursts, labels = load_letter_bursts()
    print("Huruf (%d): %s" % (len(labels), " ".join(labels)))

    x_tr, y_tr, x_va, y_va = [], [], [], []
    for cls, items in bursts.items():
        order = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * 0.2)))   # validasi dipisah PER REKAMAN agar tidak bocor antar frame
        for rank, bi in enumerate(order):
            target_x, target_y = (x_va, y_va) if rank < n_val else (x_tr, y_tr)
            target_x.append(items[bi])
            target_y.extend([cls] * len(items[bi]))
    x_tr, x_va = np.concatenate(x_tr), np.concatenate(x_va)
    y_tr, y_va = np.array(y_tr, dtype=np.int64), np.array(y_va, dtype=np.int64)

    aug_x, aug_y = [x_tr], [y_tr]
    for _ in range(args.augment):
        aug_x.append(augment_letter(x_tr, rng))
        aug_y.append(y_tr)
    x_tr, y_tr = np.concatenate(aug_x), np.concatenate(aug_y)
    print("Latih: %d frame (augmentasi x%d) | Validasi: %d frame dari rekaman terpisah" % (len(x_tr), args.augment + 1, len(x_va)))

    model = tf.keras.Sequential([
        layers.Input(shape=(LANDMARK_VALUES,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
              batch_size=args.batch, shuffle=True, callbacks=callbacks, verbose=2)
    report_and_save(model, x_va, y_va, labels, LETTER_MODEL_PATH, LETTER_LABELS_PATH, 0.85,
                    "app.py hanya menerima huruf dengan keyakinan >= 85%")
    print("Catatan: validasi dari sesi dan orang yang sama masih optimistis; uji langsung di aplikasi, "
          "idealnya dengan orang lain.")



# ---------------------------------------------------------------------------
# mode udara (CNN 28x28x1): pra-proses HARUS identik dengan render_strokes()/preprocess_air_image() di app.py
# ---------------------------------------------------------------------------
def render_strokes(strokes, size=280):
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


def air_dir(label):
    return os.path.join(AIR_DATASET_DIR, label)


def cmd_list_udara(args):
    print("Dataset tulis udara (%s)" % AIR_DATASET_DIR)
    total = 0
    for ch in AIR_LABELS:
        d = air_dir(ch)
        n = len([f for f in os.listdir(d) if f.endswith(".json")]) if os.path.isdir(d) else 0
        total += n
        print("  %s : %3d goresan" % (ch, n))
    print("Total %d rekaman. Huruf sintetis dari font ditambahkan otomatis saat 'train --mode udara'." % total)


def cmd_record_udara(args):
    try:
        import cv2
    except ImportError:
        sys.exit("Jalankan dulu: pip install opencv-python")
    labels = AIR_LABELS if args.all else [str(args.label or "").upper()]
    if not args.all and (len(labels[0]) != 1 or labels[0] not in AIR_LABELS):
        sys.exit("Pakai --label A..Z atau --all")
    target = args.samples or 10
    size = 420
    state = {"strokes": [], "cur": None}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["cur"] = [[x, y]]
            state["strokes"].append(state["cur"])
        elif event == cv2.EVENT_MOUSEMOVE and state["cur"] is not None:
            state["cur"].append([x, y])
        elif event == cv2.EVENT_LBUTTONUP:
            state["cur"] = None

    cv2.namedWindow("WICARA udara")
    cv2.setMouseCallback("WICARA udara", on_mouse)
    for ch in labels:
        os.makedirs(air_dir(ch), exist_ok=True)
        have = len([f for f in os.listdir(air_dir(ch)) if f.endswith(".json")])
        while have < target:
            canvas = np.zeros((size, size, 3), dtype=np.uint8)
            for st in state["strokes"]:
                for a, b in zip(st, st[1:]):
                    cv2.line(canvas, tuple(a), tuple(b), (255, 255, 255), 8)
            cv2.putText(canvas, "Tulis huruf %s (%d/%d)  SPASI=simpan  C=hapus  Q=keluar" % (ch, have, target),
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 200, 255), 1)
            cv2.imshow("WICARA udara", canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord("c"):
                state["strokes"], state["cur"] = [], None
            if key == 32 and sum(len(s) for s in state["strokes"]) >= 4:
                name = "%s_%d.json" % (int(time.time() * 1000), have)
                with open(os.path.join(air_dir(ch), name), "w") as fh:
                    json.dump(state["strokes"], fh)
                state["strokes"], state["cur"] = [], None
                have += 1
    cv2.destroyAllWindows()
    print("Selesai merekam.")


def _find_font_paths():
    import glob
    cands = []
    for pat in ("/usr/share/fonts/**/*.ttf", "/usr/local/share/fonts/**/*.ttf", "C:/Windows/Fonts/*.ttf",
                "/System/Library/Fonts/**/*.ttf", "/Library/Fonts/**/*.ttf"):
        cands += glob.glob(pat, recursive=True)
    keep = [c for c in cands if not any(b in os.path.basename(c).lower() for b in ("symbol", "dingbat", "emoji", "wingding", "webdings", "icon"))]
    return sorted(keep)[:40]


def synthetic_air_samples(rng, per_letter):
    """Huruf dari font sistem + variasi rotasi/geser/ketebalan. Mengembalikan (X, y, group)."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    fonts = []
    for path in _find_font_paths():
        try:
            fonts.append(ImageFont.truetype(path, 200))
        except Exception:  # noqa: BLE001
            pass
    if not fonts:
        try:
            fonts = [ImageFont.load_default(size=200)]
        except TypeError:
            sys.exit("Tidak ada font. Pasang font TrueType atau Pillow >= 10.1, atau rekam data sendiri (--no-synthetic).")
    print("Font sintetis: %d" % len(fonts))
    xs, ys, groups = [], [], []
    gid = 0
    for ci, ch in enumerate(AIR_LABELS):
        for fi, font in enumerate(fonts):
            base = Image.new("L", (280, 280), 0)
            ImageDraw.Draw(base).text((140, 140), ch, fill=255, font=font, anchor="mm")
            gid += 1
            for _ in range(max(1, per_letter // len(fonts))):
                im = base.rotate(float(rng.uniform(-14, 14)), resample=Image.BICUBIC)
                sh = float(rng.uniform(-0.2, 0.2))
                im = im.transform(im.size, Image.AFFINE, (1, sh, -sh * 140, 0, 1, 0), resample=Image.BICUBIC)
                sx, sy = float(rng.uniform(0.8, 1.15)), float(rng.uniform(0.8, 1.15))
                im = im.transform(im.size, Image.AFFINE, (1 / sx, 0, 140 - 140 / sx, 0, 1 / sy, 140 - 140 / sy), resample=Image.BICUBIC)
                im = im.filter(ImageFilter.MaxFilter(int(rng.choice([1, 3, 3, 5]))))   # goresan tebal-tipis
                arr = preprocess_air_image(im)
                if arr is not None:
                    xs.append(arr); ys.append(ci); groups.append(("syn", gid))
    return xs, ys, groups


def real_air_samples(rng, augment):
    xs, ys, groups = [], [], []
    for ci, ch in enumerate(AIR_LABELS):
        d = air_dir(ch)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            try:
                strokes = json.load(open(os.path.join(d, f)))
                strokes = [[(float(x), float(y)) for x, y in st] for st in strokes if st]
            except Exception:  # noqa: BLE001
                continue
            if not strokes:
                continue
            for k in range(augment + 1):
                st = strokes
                if k:  # rotasi kecil + skala + jitter
                    a = math.radians(rng.uniform(-12, 12))
                    ca, sa = math.cos(a), math.sin(a)
                    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
                    st = [[((x * ca - y * sa) * sx + rng.normal(0, 1.2), (x * sa + y * ca) * sy + rng.normal(0, 1.2)) for x, y in s_] for s_ in strokes]
                arr = preprocess_air_image(render_strokes(st))
                if arr is not None:
                    xs.append(arr); ys.append(ci); groups.append(("real", f"{ch}/{f}"))
    return xs, ys, groups


def train_udara(args):
    tf, layers = import_tf()
    try:
        import PIL  # noqa: F401
    except ImportError:
        sys.exit("Jalankan dulu: pip install pillow")
    rng = np.random.default_rng(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    xs, ys, groups = real_air_samples(rng, args.augment)
    n_real = len(xs)
    if not args.no_synthetic:
        sx, sy, sg = synthetic_air_samples(rng, 40)
        xs += sx; ys += sy; groups += sg
    if len(xs) < 100:
        sys.exit("Data terlalu sedikit (%d). Rekam dulu atau jangan pakai --no-synthetic." % len(xs))
    print("Sampel: %d (rekaman nyata+augmentasi: %d, sintetis: %d)" % (len(xs), n_real, len(xs) - n_real))
    x = np.stack(xs).astype("float32"); y = np.array(ys, dtype=np.int64)

    # validasi dipisah PER SUMBER (satu rekaman / satu font-huruf) agar variasi augmentasi tidak bocor
    uniq = sorted(set(groups), key=str)
    rng.shuffle(uniq)
    val_groups = set(uniq[: max(1, int(len(uniq) * 0.2))])
    is_val = np.array([g in val_groups for g in groups])
    x_tr, y_tr, x_va, y_va = x[~is_val], y[~is_val], x[is_val], y[is_val]
    print("Latih: %d | Validasi: %d (sumber terpisah)" % (len(x_tr), len(x_va)))

    model = tf.keras.Sequential([
        layers.Input(shape=(AIR_SIZE, AIR_SIZE, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(AIR_LABELS), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs, batch_size=max(args.batch, 64),
              shuffle=True, callbacks=callbacks, verbose=2)
    report_and_save(model, x_va, y_va, AIR_LABELS, AIR_MODEL_PATH, AIR_LABELS_PATH, 0.8,
                    "app.py menerima huruf udara dengan keyakinan >= 60%")
    print("Catatan: huruf sintetis dari font berbeda dengan tulisan tangan di udara; rekam data sendiri untuk hasil terbaik.")


def cmd_train(args):
    if args.mode == "udara":
        train_udara(args)
    elif args.mode == "huruf":
        train_huruf(args)
    else:
        train_kata(args)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="WICARA - rekam dataset & latih model (kata: LSTM, huruf: MLP, udara: CNN)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_mode(p):
        p.add_argument("--mode", choices=["kata", "huruf", "udara"], default="kata",
                       help="kata = gerakan (LSTM), huruf = ejaan jari SIBI (MLP), udara = tulis udara (CNN)")

    ls = sub.add_parser("list", help="tampilkan jumlah data")
    add_mode(ls)
    ls.set_defaults(func=cmd_list)

    rec = sub.add_parser("record", help="rekam dataset dari webcam")
    add_mode(rec)
    rec.add_argument("--label", help="kode kata (mis. halo) atau huruf (mis. A)")
    rec.add_argument("--all", action="store_true", help="rekam semua label berurutan")
    rec.add_argument("--samples", type=int, default=None, help="target per label (kata: 30, huruf: 5 rekaman)")
    rec.add_argument("--countdown", type=float, default=2.0, help="detik hitung mundur")
    rec.add_argument("--camera", type=int, default=0, help="indeks kamera")
    rec.add_argument("--allow-custom", action="store_true", help="izinkan label di luar daftar")
    rec.set_defaults(func=cmd_record)

    tr = sub.add_parser("train", help="latih model dari data yang sudah direkam")
    add_mode(tr)
    tr.add_argument("--epochs", type=int, default=80)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--augment", type=int, default=5, help="jumlah salinan augmentasi")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--no-synthetic", action="store_true", help="mode udara: jangan tambahkan huruf font sintetis")
    tr.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
