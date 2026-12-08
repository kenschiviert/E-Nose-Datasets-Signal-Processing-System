# Inventaris Data (Fase 0)

**Tanggal pemeriksaan:** 2026-12-08  
**Lokasi data:** `Datasets/Datasets/`  
**Kebijakan:** seluruh pemeriksaan membaca file saja; isi `Datasets/` tidak diubah.

## Ringkasan per dataset

| ID README | Dataset/folder yang ditemukan | File data dan bentuk teramati | Temuan dan hal yang belum terverifikasi |
|---|---|---|---|
| P1 | Dataset for electronic nose from various beef cuts | 1 workbook; 12 sheet, masing-masing 2.221 baris termasuk header dan 14 kolom (2.220 baris data). Kolom: `Minute`, `TVC`, `Label`, dan 11 kanal MQ. | PDF mengonfirmasi waktu dalam menit, interval 1 menit, dan label 1–4 = excellent/good/acceptable/spoiled. Cocok dengan README: 12 rekaman, N=2.220, Ts=60 s. |
| P2 | The dataset for pork adulteration from electronic nose system | 420 CSV data, tujuh kode kelas dengan 60 file per kelas; 10 kolom tanpa header (8 sensor MQ, suhu, kelembapan). 300 file memiliki 60 baris dan 120 file memiliki 120 baris. | PDF menyatakan 60 baris per file, tetapi semua file S010 dan S090 aktual berisi 120 baris. PDF juga menyebut 15–20 menit untuk pengambilan data per sampel, sehingga Ts=2 s belum terverifikasi. Jangan memangkas baris ekstra tanpa penjelasan sumber. Folder `__MACOSX` dikecualikan. |
| P3 | Mixed explosives dataset | HDF5 `dataset_1` berbentuk `(420, 7, 300)`, `float64`; label teks 420 baris: `Explosives` 243 dan `No_explosives` 177. | PDF mengonfirmasi 6 MOX + 1 kanal temperatur, masing-masing 300 sampel pada 1 Hz. Label dan array sejajar; temperatur adalah kanal indeks 0 menurut contoh indeks HDF5 di PDF. Audit nilai menemukan 0 NaN/Inf dan nilai sensor berupa integer. |
| P4 | Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation | 1 workbook; sheet `Raw Data`, 3.800 baris data × 56 kolom setelah dua baris header. Header menunjukkan 8 grup `IDA` × 7 sensor. | PDF menjelaskan 2.016 respons, 80 titik per respons dengan interval 30 s, empat analyte dan sembilan konsentrasi. Tidak cocok dengan bentuk workbook 8 × 7 × 3.800 atau angka 47 siklus di README; relasi antara IDA, respons, label, dan baris belum dapat dipetakan dengan aman. |
| P5 | Staircase thermal modulation artificial OB dataset | `data.xlsx`: 99 × 450; `label.xlsx`: 99 × 1. Label mencakup kelas 1–11, masing-masing 9 baris. 450 nilai = 30 sensor × 15 tegangan pemanas. | PDF mengonfirmasi tegangan 2,6–5,4 V dengan langkah 0,2 V. Sumbu ini bukan waktu; pemrosesan frekuensi waktu tidak berlaku. |
| P6 | Calibration chemicals selection for electronic noses based on Silhouette coefficient | 419 file TXT di `data/dataset/`: 210 pada `jiaozhdf`, 209 pada `jiaozhun`; median 1.454 baris per file. Setiap baris memiliki 56 field; kode dataset lokal membaca field 5–50 sebagai 46 kanal sensor. | Berbeda dari angka 418 rekaman di README. Nama file memetakan 14 analyte; ada 30 file per analyte kecuali `yisuanyizhi` (29). Timestamp per baris umumnya berjarak 1 s, tetapi ditemukan 334 interval 0 s, 34 interval 2 s dan satu mundur 122 s. Audit 609.374 baris menemukan 0 nilai sensor non-finite. Unit sensor dan arti dua folder perlu dokumentasi tambahan. |
| P7 | NH3H2 Gas mixture dataset for Electronic Nose system | 1 CSV dengan header dan 52.535 baris data; 13 kolom (`feature 1`–`feature 10`, `Gas A`, `Gas B`, `Label`). Terdapat 35 label, masing-masing 1.501 baris dan satu pasangan konsentrasi gas. | PDF membedakan tugas klasifikasi (`Label`) dan regresi (`Gas A`, `Gas B`). Waktu pengukuran tidak tersedia, sehingga sampel tidak boleh dianggap berurutan sebagai sinyal time-series. |
| P8 | MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables | 40 CSV, total 18.174 baris; dapat dikelompokkan menjadi 276 seri produk×sensor (69 ID produk × 4 sensor), panjang 2–163 dan median 59. Header bervariasi: 37 file memakai `label`, 2 tidak memiliki target, 1 memakai `level`. | PDF mengonfirmasi tiga sensor gas dan AS7263 NIR. Ada 620 baris tanpa target (field hilang/kosong); 104 baris lain menggunakan field `level` dan tidak otomatis disamakan dengan `label`. Target `label`: `Fresh` 1.127, `Intermediate fresh` 1.891, `Intermediate Fresh` 31, `Rotten` 2.578, `Ripe` 9.662, `Unripe` 2.161. Timestamp tidak seragam; DFT hanya setelah resampling yang terdokumentasi, bukan pada urutan mentah. |

Hitungan file di atas mengecualikan file AppleDouble `._*` dan isi `__MACOSX`; arsip ZIP dan dokumen PDF tetap tercatat dalam hitungan file mentah tetapi tidak dihitung sebagai rekaman. File ZIP yang menduplikasi data tidak diekstrak.

## Lingkungan

| Komponen | Status |
|---|---|
| Python global | 3.14.3 (memenuhi syarat README Python 3.10+) |
| Paket global NumPy / SciPy / pandas / matplotlib / openpyxl | 2.5.1 / 1.18.1 / 3.0.3 / 3.11.2 / 3.1.5 |
| Virtual environment `.venv` | Dibuat; NumPy 2.5.5, h5py 3.16.0, pypdf 7.3.0 |
| Rust / Cargo | 1.93.1 / 1.93.1 |
| Gnuplot | Tidak ditemukan |
| LaTeX (`pdflatex`, `xelatex`, `latexmk`) | Tidak ditemukan |
| Maturin | Tidak ditemukan |
| Paket Python `scikit-learn`, `pytest`, `PySide6` | Belum dipasang di `.venv` |
| Pembaca PDF/HDF5 | `pypdf` dan `h5py` dipasang di `.venv`; dokumentasi/HDF5 berhasil diperiksa |

Workbook diperiksa menggunakan `openpyxl`; PDF dan isi HDF5 diperiksa dengan paket yang hanya dipasang di `.venv`. Tidak ada file data mentah yang diubah. Folder proyek belum memiliki implementasi `sps-enose` atau kerangka kode yang disebutkan dalam README.

## Keputusan sebelum Fase 1

1. Konfirmasi mismatch yang tercatat, khususnya 419 vs 418 pada P6 dan 724 label kosong pada P8. Nilai mentah tidak akan dikoreksi diam-diam.
2. README menetapkan `ACTIVE_PROJECT=P3`, sementara permintaan menyebut pengolahan delapan dataset. Tentukan apakah Fase 1 membangun loader untuk P3 saja sesuai alur fase README, atau loader untuk seluruh P1–P8. Pemrosesan semua dataset juga memerlukan spesifikasi per-dataset yang belum tersedia untuk sebagian format.
3. Persetujuan diperlukan untuk melanjutkan setelah inventaris ini ditinjau. Tool yang belum tersedia dilaporkan sebelum instalasi, sesuai README.