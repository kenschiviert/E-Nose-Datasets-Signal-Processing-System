# E-Nose Signal Processing Project

Proyek ini memproses delapan dataset electronic nose untuk analisis sinyal, filter digital, transformasi frekuensi, ekstraksi fitur, validasi model, visualisasi, dashboard, dan laporan teknis. Dokumentasi dalam bahasa Inggris dan istilah teknis mengikuti README serta implementasi Python/Rust proyek.

## Ringkasan

- Dataset mentah disimpan di `Datasets/` dan tidak dimodifikasi.
- Pembacaan data menghasilkan rekaman terunifikasi dengan format CSV.
- Implementasi DSP Python berada di `python/enose_sps/dsp.py`.
- Operasi tertentu tersedia melalui backend Rust/PyO3.
- Project aktif saat ini adalah **P3: Mixed Explosives**.
- Hasil P3 mencakup preprocessing, filter, convolution, FFT/Welch/STFT, feature extraction, dan stratified cross-validation.

## Status Pengolahan

| Komponen | Status |
|---|---|
| P1–P8 | Semua dataset telah dipetakan ke loader dan diekspor sebagai unified CSV. |
| P3 | Analisis sinyal, fitur, model, evaluasi, dan visualisasi P3 tersedia. |
| P1, P2, P4–P8 | Belum memiliki pipeline evaluasi lengkap yang setara dengan P3. |
| P4 | Tabel workbook masih ditandai sebagai unresolved; label dan sampling interval belum terverifikasi. |
| P8 | Timestamp tidak seragam dan memerlukan resampling sebelum FFT/PSD/STFT. |
| Dashboard | PySide6/QML tersedia dan dapat memuat unified CSV serta menampilkan ringkasan P3. |
| Laporan | Laporan LaTeX P3 tersedia dalam bahasa Indonesia. |

## Dataset

| ID | Dataset | Rekaman teramati | Bentuk data utama |
|---|---|---:|---|
| P1 | Beef cuts | 12 | Workbook dengan 12 sheet; 11 kanal sensor. |
| P2 | Pork adulteration | 420 | CSV, 10 kanal; 60 atau 120 baris per rekaman. |
| P3 | Mixed explosives | 420 | HDF5, 6 kanal MOX dan temperatur. |
| P4 | Polymer vapour array | 1 tabel | Workbook 3800 × 56; struktur cycle/label belum terverifikasi. |
| P5 | Staircase thermal modulation | 99 | Matriks data 99 × 450; label 11 kelas. |
| P6 | Calibration chemicals | 419 | 419 file TXT, 46 kanal sensor numerik. |
| P7 | NH3/H2 mixture | 35 | CSV dengan 10 feature, `Gas A`, `Gas B`, dan label. |
| P8 | Fruit/vegetable quality | 276 seri produk-sensor | 40 CSV; timestamps tidak seragam. |

Hitungan rekaman P6 berbeda dari angka 418 pada dokumen awal; implementasi mempertahankan 419 file yang benar-benar ditemukan dan melaporkannya sebagai mismatch. P2 juga mempertahankan 120 baris pada file S010/S090 meskipun PDF menyebut 60.

## Memulai

Buat dan aktifkan environment Python lokal:

```powershell
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install maturin scikit-learn PySide6
```

Build backend Rust/PyO3:

```powershell
cd rust/enose-dsp
maturin develop --release
cd ..\..
```

Ekspor unified CSV dari semua dataset:

```powershell
python scripts/export_unified.py
```

Menjalankan evaluasi P3:

```powershell
python scripts/make_results.py
```

Menjalankan seluruh workflow yang tersedia:

```powershell
python run_all.py
```

Menjalankan dashboard:

```powershell
$env:QT_QPA_PLATFORM = "windows"
python python/gui/app.py
```

Menjalankan tes:

```powershell
python -m pytest -q
```

## Struktur Output

```text
results/
├── data/                 Unified CSV P1–P8 dan manifest
├── data/P3/             Accuracy dan confusion matrix P3
├── figures/             Gambar PDF dan PNG Gnuplot
└── metrics.json          Metrik P3 terukur

report/
├── main.tex             Sumber laporan utama
├── main.pdf             Hasil kompilasi 7 halaman
├── numbers.tex          Macro angka yang dibuat dari metrics.json
├── sections/            Bagian laporan
└── refs.bib             Referensi bibliografi

gnuplot/                  Script plot PDF/PNG
python/enose_sps/         Loader, DSP, fitur, pipeline, evaluasi, backend
python/gui/app.py         Dashboard PySide6
qml/                      Tampilan dashboard QML
rust/enose-dsp/           Backend DSP Rust/PyO3
```

## Konfigurasi

Parameter aktif ada di [config.yaml](config.yaml):

- Project aktif: P3
- Random seed: 42
- Sampling P3: 1 Hz
- Baseline: 10 sampel pertama
- Median kernel: 5
- Savitzky-Golay: window 5, polyorder 2
- Butterworth: order 4, cutoff 0.03 Hz
- Waktu observasi: 10, 20, 30, 60, 120, 300 detik
- Validasi: outer 5-fold dan inner 3-fold
- Kanal temperatur dikeluarkan dari fitur utama P3

## Implementasi P3

Klasifikasi P3 membandingkan k-NN dan LDA pada fitur time-domain serta DFT. Evaluasi menggunakan stratified outer 5-fold dan inner 3-fold untuk pemilihan parameter. Scaling dipasang di dalam pipeline training. Tau kompensasi dihitung dari data training. Setiap T diproses dengan pemotongan data sebelum filtering dan ekstraksi fitur.

Hasil P3 terukur dari `metrics.json`:

- Akurasi terbaik: 67.86 ± 2.79%
- Waktu observasi: 300 detik
- Fitur: DFT
- Model: LDA
- Kompensasi dinamis: tidak digunakan
- Akurasi baseline mayoritas: 57.86%

Nilai tersebut bukan target referensi modul dan merupakan hasil code yang dapat direproduksi.

## Dashboard

Dashboard menyediakan:

- Membuka unified CSV
- Pemilihan kanal
- Backend Python/Rust
- Baseline dan pilihan filter
- Zero-phase switch
- Window spektrum
- Waktu observasi
- Panel time-domain, spectrum, filter response, fitur, dan ringkasan validasi

## Batas dan Catatan

- P4 membutuhkan pemetaan 47 cycle/80-point response yang belum terverifikasi.
- P8 tidak boleh langsung diberi FFT sebelum resampling dan normalisasi sumbu waktu.
- P6 memiliki timestamp duplikat, lompat, dan mundur pada beberapa rekaman.
- P7 satuan waktu belum terverifikasi.
- P2 memiliki panjang rekaman campuran sehingga perbandingan ukuran sinyal harus memerhatikan 60 dan 120 sampel.
- Validasi P3 berbasis stratifikasi rekaman karena metadata unit eksperimen belum tersedia.

