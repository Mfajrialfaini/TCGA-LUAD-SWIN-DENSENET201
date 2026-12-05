# TCGA-LUAD-SWIN-DENSENET201

Prediksi status mutasi **EGFR** (Mutant vs Wildtype) dari *whole slide image* (WSI) adenokarsinoma paru **TCGA-LUAD**,
membandingkan **Swin Transformer (Swin-T)** dan **DenseNet201** sebagai pengekstraksi fitur, dengan agregator
*multiple instance learning* **ABMIL** dan **CLAM-SB**.

> DOI Zenodo: `https://doi.org/10.5281/zenodo.XXXXXXX` (diisi setelah release dibuat)

## Ringkasan hasil

Evaluasi: 5-fold cross-validation tingkat pasien × 3 seed (42, 43, 44), lalu satu kali uji pada 40 WSI independen.
Nilai adalah rerata ± SD antar-seed.

| Model | AUROC training | AUROC val fold | AUROC OOF | AUROC uji | Sensitivitas uji | Spesifisitas uji |
|---|---|---|---|---|---|---|
| Swin-T + ABMIL | 0,938 ± 0,058 | 0,699 ± 0,034 | 0,669 ± 0,019 | **0,843 ± 0,007** | 0,767 ± 0,231 | 0,744 ± 0,278 |
| Swin-T + CLAM-SB | 0,977 ± 0,030 | 0,695 ± 0,012 | 0,670 ± 0,015 | 0,832 ± 0,052 | 0,800 ± 0,100 | 0,733 ± 0,058 |
| DenseNet201 + ABMIL | 0,964 ± 0,016 | 0,735 ± 0,027 | 0,708 ± 0,027 | 0,682 ± 0,049 | 0,233 ± 0,058 | 0,889 ± 0,051 |

Keterangan: *training* = model final memprediksi ulang 160 WSI latih (indikator overfitting); *val fold* = rerata AUROC validasi
tiap fold; *OOF* = prediksi 5 fold digabung; *uji* = model final pada 40 WSI independen.

Selisih Swin-T + ABMIL terhadap CLAM-SB dan DenseNet201 **belum signifikan secara statistik** pada 40 WSI uji
(DeLong p = 0,474 dan 0,258; CI 95% ΔAUROC memuat 0). Hasil lengkap lima skenario ada di `result/Hasil_5_Skenario_v3.xlsx`.

## Data

| Subset | WSI | Mutant | Wildtype |
|---|---|---|---|
| Latih/validasi (5-fold CV) | 160 | 40 | 120 |
| Uji independen | 40 | 10 | 30 |

Total sekitar 11,55 juta patch 224×224. Pemisahan dilakukan per pasien dan terstratifikasi menurut label, sehingga tidak ada
kebocoran data antar subset. WSI diunduh dari **GDC Data Portal (proyek TCGA-LUAD)**; label mutasi EGFR berasal dari **cBioPortal** (studi `luad_tcga_pan_can_atlas_2018`), disimpan pada `Label EGFR.xlsx`. Berkas WSI, patch, dan fitur tidak
disertakan di repositori ini karena ukurannya sangat besar; gunakan skrip `src/download_wsi_luad.py` untuk mengunduhnya.

## Alur pipeline

```
WSI (.svs) → deteksi jaringan → patch 224×224 → normalisasi Macenko → fitur beku (Swin-T 768-d / DenseNet201 1920-d)
           → agregator MIL (ABMIL / CLAM-SB) → probabilitas Mutant → evaluasi 5 skenario
```

| Langkah | Berkas | Keterangan |
|---|---|---|
| 1 | `src/download_wsi_luad.py` | Mengunduh WSI TCGA-LUAD dan menyiapkan `labels.csv` |
| 2 | `src/read_labels_luad.py` | Membaca dan merangkum label mutasi EGFR |
| 3 | `src/split_dataset_luad.py` | Split latih/uji per pasien, stratified (`split.csv`, seed 42, rasio 80:20) |
| 4 | `src/tissue_detection_luad.py` | Deteksi jaringan pada thumbnail WSI |
| 5 | `src/patch_extraction_luad.py` | Ekstraksi patch 224×224 dari area jaringan |
| 6 | `src/macenko_luad.py` | Normalisasi warna Macenko (referensi dipilih dari slide latih saja) |
| 7 | *(ekstraksi fitur Swin-T dan DenseNet201 → `.h5` per WSI)* | Fitur beku, dibaca langsung oleh notebook |
| 8 | `notebook/TCGA_LUAD_5_Skenario_Pengujian_v3.ipynb` | Pelatihan MIL, 5 skenario pengujian, ekspor `Hasil_5_Skenario_v3.xlsx` |

Semua skrip di `src/` membaca lokasi data dari variabel lingkungan `TCGA_BASE` (bawaan `/workspace/TCGA-LUAD`):

```bash
export TCGA_BASE=/path/ke/TCGA-LUAD
python src/tissue_detection_luad.py
python src/patch_extraction_luad.py
python src/macenko_luad.py
```

Notebook dijalankan di Google Colab dengan data pada Google Drive (`/content/drive/MyDrive/TCGA-LUAD-WSI`).

## Lima skenario pengujian

1. **Model utama:** Swin-T + ABMIL vs Swin-T + CLAM-SB
2. **Backbone:** Swin-T terbaik vs DenseNet201 (agregator sama)
3. **Hyperparameter:** learning rate, optimizer, batch size
4. **Efisiensi komputasi:** parameter, GFLOPs, waktu inferensi, memori GPU (NVIDIA A100 80GB)
5. **Uji signifikansi:** bootstrap 95% CI, DeLong, McNemar

Konfigurasi utama: AdamW (LR puncak 2e-4, weight decay 1e-4, warm-up 5 epoch), batch size 1, maksimum 50 epoch,
early stopping patience 10, hidden dim 512, attention dim 128, dropout 0,25, ambang klasifikasi 0,5.
Model final dilatih ulang pada seluruh 160 WSI latih lalu diuji satu kali pada 40 WSI uji.

## Instalasi

```bash
pip install -r requirements.txt
# OpenSlide (Ubuntu/Debian):
sudo apt-get install openslide-tools
```

## Reprodusibilitas

Seed tetap (42, 43, 44) untuk pembagian fold dan inisialisasi model. Operasi GPU tidak diatur sepenuhnya deterministik,
sehingga hasil dapat berbeda tipis antar perangkat keras atau versi PyTorch.

## Cara mengutip

Gunakan tombol **Cite this repository** di GitHub (berkas `CITATION.cff`) atau DOI Zenodo di atas.
Mohon kutip juga sumber data: The Cancer Genome Atlas Research Network, proyek TCGA-LUAD, melalui GDC Data Portal.

## Lisensi

Kode dirilis di bawah lisensi MIT (lihat `LICENSE`). Data TCGA tunduk pada ketentuan penggunaan data GDC/NCI.
