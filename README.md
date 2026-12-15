# P13: Perbaikan Prediksi Status Keterlihatan pada CoTracker3 Menggunakan Uji Balik Dua Bingkai Berturut-turut

Proyek Akhir Deep Learning S1 — Kelas A (`CIF61346`), Fakultas Ilmu Komputer Universitas Brawijaya, Semester Ganjil 2026/2027, **Kelompok 11**:
- **Muhammad Dzaky Dzulfahmy Waluyo** (`245150207111015`)
- **Bastian Nevan Baruch** (`245150207111011`)
- **Ben Jason Maruli Ritonga** (`245150200111004`)

Repositori sumber model: [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker) (commit terverifikasi: `82e02e8`, bobot resmi: `cotracker3_offline` / `scaled_offline.pth`).

---

## Struktur Berkas Kode Akhir

- `fb_visibility.py` — Modul *toggleable* pasca-inferensi (tanpa mengubah bobot maupun koordinat lintasan maju):
  - Ekstraksi skor kontinu `vis_prob` dan `conf_prob` yang 100% identik dengan `CoTrackerPredictor` resmi (`vis_prob > 0.90`).
  - Pemilihan titik jangkar: `last_visible` (jangkar lama), `stable_segment` (jangkar stabil berbasis kestabilan *visibility*, *confidence*, dan gerak lokal), serta `oracle_gt_fwd` & `oracle_gt_coords` (diagnostik batas atas berbasis anotasi GT).
  - Uji balik selektif (`select_uncertain_tracks` + `run_backward_from_anchors`) dan mekanisme *gating/abstention* (`two_consecutive_gated`) berbasis galat pulang ke kueri $d_{t_q}$ dan bukti lokal `vis * conf`.
  - Pembanding murah: kalibrasi ambang bawaan (`threshold_vis` dan `threshold_vis_conf`, biaya 1,00×).
- `eval_tapvid_davis.py` — Skrip evaluasi Tahap 2 asli (dipertahankan untuk kompatibilitas dan verifikasi awal).
- `run_p13_experiments.py` — Skrip eksperimen penuh **Revisi Tahap 2 (10 video validasi)** + **Evaluasi Final Tahap 3 (20 video uji terpisah)** dengan `seed=42`, audit lokasi jangkar per *track*, pembanding murah, uji balik selektif, diagnostik *oracle*, bootstrap berpasangan 10.000 *resample* per video (95% CI), dan pemecahan kondisi oklusi (singkat, panjang, *reappearance*).
- `generate_figures.py` — Skrip pembuat seluruh 4 grafik publikasi (300 DPI) langsung dari keluaran JSON/CSV eksperimen.
- `P13_CoTracker3_Tahap3_Colab.ipynb` — Notebook Google Colab (GPU T4) siap jalan untuk reproduksi cepat.
- `outputs_tahap3/` — Keluaran terverifikasi dari pengujian akhir (`p13_full_results.json`, `test_summary.csv`, `val_anchor_audit_tau5.csv`, `val_anchor_audit_tau16.csv`, `test_case_traces.json`, dan `fig1`–`fig4`).

---

## Petunjuk Mengulang Eksperimen (Reproduksi)

### 1. Lingkungan & Instalasi Dependensi

Disarankan menggunakan Python 3.12 dengan GPU CUDA (telah diverifikasi pada NVIDIA GeForce RTX 4060 Laptop GPU 8 GB VRAM, Python `3.12.13`, PyTorch `2.14.1+cu126`, CUDA `12.6`, serta kompatibel dengan Google Colab GPU T4).

```bash
# 1. Buat virtual environment dan pasang PyTorch CUDA
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/Colab: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. Kloning repositori resmi facebookresearch/co-tracker (commit 82e02e8)
git clone https://github.com/facebookresearch/co-tracker.git
cd co-tracker
git checkout 82e02e8
pip install -e .
cd ..

# 3. Pasang pustaka pendukung
pip install matplotlib pillow numpy scipy pandas imageio einops timm hydra-core tqdm
```

### 2. Unduh Dataset TAP-Vid DAVIS

```bash
mkdir -p data/tapvid_davis
curl -L "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip" -o data/tapvid_davis/tapvid_davis.zip
python -c "import zipfile; zipfile.ZipFile('data/tapvid_davis/tapvid_davis.zip').extractall('data/tapvid_davis')"
```

### 3. Verifikasi Baseline Awal (`demo.py`)

```bash
python co-tracker/demo.py --grid_size 10 --video_path co-tracker/assets/apple.mp4
```

### 4. Jalankan Eksperimen Lengkap (Revisi Tahap 2 Validasi 10 Video + Evaluasi Tahap 3 Uji 20 Video)

```bash
python run_p13_experiments.py \
  --davis_pkl data/tapvid_davis/tapvid_davis/tapvid_davis.pkl \
  --cotracker_repo co-tracker \
  --output_dir outputs_tahap3 \
  --val_count 10 \
  --seed 42
```

Perintah di atas otomatis:
1. Membagi 30 video TAP-Vid DAVIS secara deterministik (`seed=42`) menjadi 10 video validasi dan 20 video uji tanpa kebocoran data.
2. Menjalankan audit jangkar per *track* pada 10 video validasi (`val_anchor_audit_tau5.csv` & `val_anchor_audit_tau16.csv`).
3. Mengkalibrasi dan mengunci seluruh ambang (pembanding murah `vis > 0,70` & `vis*conf > 0,70`, ambang jarak $\tau = 16$ px, serta *gating* selektif $\tau = 5$ px, $d_{t_q} \le 2$ px, `vis*conf < 0,85`) sepenuhnya dari validasi.
4. Mengevaluasi seluruh 13 konfigurasi metode pada 20 video uji terpisah lengkap dengan 10.000 bootstrap per video (95% CI), biaya inferensi per video, dan pemecahan kondisi oklusi.

### 5. Hasilkan Grafik Paper (300 DPI)

```bash
python generate_figures.py
```

Seluruh grafik (`fig1_anchor_audit_val.png`, `fig2_test_comparison_cost.png`, `fig3_occlusion_regimes.png`, `fig4_qualitative_cases.png`) akan tersimpan pada `outputs_tahap3/`.
