# Paket P13 — CoTracker3: Perbaikan Status Keterlihatan dengan Uji Balik

Repositori kode proyek akhir Mata Kuliah **Deep Learning S1 — Kelas A (CIF61346)**, Universitas Brawijaya.

## Tim Penulis
- Muhammad Dzaky Dzulfahmy Waluyo (`245150207111015`)
- Bastian Nevan Baruch (`245150207111011`)
- Ben Jason Maruli Ritonga (`245150200111004`)

## Struktur Berkas
- `fb_visibility.py` — Modul perbaikan status keterlihatan berbasis konsistensi maju–mundur (*forward–backward check*) yang terpisah dan dapat diaktifkan/dinonaktifkan (`enable_fb_check=True/False`) serta mendukung 3 mode pembandingan (`baseline`, `one_frame`, `two_consecutive`) menggunakan lintasan balik yang identik.
- `eval_tapvid_davis.py` — Skrip evaluasi reprodusibel pada dataset **TAP-Vid DAVIS** dengan pembagian deterministik subset validasi (10 video, `seed=42`) dan subset uji (20 video, disimpan untuk Tahap 3), menghitung **Average Jaccard (AJ)**, **Occlusion Accuracy (OA)**, $\delta^{\text{vis}}_{\text{avg}}$, serta **biaya inferensi**.
- `P13_CoTracker3_Tahap2.ipynb` — Notebook Google Colab Pro siap jalankan (*Run All*).

## Cara Menjalankan (Google Colab Pro / Linux GPU)

### 1. Klon Repositori Resmi CoTracker3 & Pasang Dependensi
```bash
git clone https://github.com/facebookresearch/co-tracker.git
cd co-tracker
pip install -e .
pip install matplotlib imageio imageio-ffmpeg einops timm
git rev-parse HEAD
```

### 2. Verifikasi Baseline Awal (`demo.py`)
```bash
cd co-tracker
python demo.py --grid_size 10
```

### 3. Unduh Dataset TAP-Vid DAVIS
```bash
wget https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip
unzip -o tapvid_davis.zip -d data
```

### 4. Jalankan Evaluasi Tahap 2 (Subset Validasi — Kalibrasi Ambang)
```bash
python eval_tapvid_davis.py \
  --davis_pkl data/tapvid_davis/tapvid_davis.pkl \
  --split val \
  --val_count 10 \
  --seed 42 \
  --thresholds 3,5,8,10,12,16 \
  --cotracker_repo co-tracker \
  --output_dir outputs_tahap2
```

### 5. (Tahap 3) Evaluasi Akhir pada Subset Uji Terpisah
```bash
python eval_tapvid_davis.py \
  --davis_pkl data/tapvid_davis/tapvid_davis.pkl \
  --split test \
  --val_count 10 \
  --seed 42 \
  --thresholds <AMBANG_TERBAIK_VALIDASI> \
  --cotracker_repo co-tracker \
  --output_dir outputs_tahap3
```
