# Aplikasi Android - Deteksi Penyakit Daun Tomat

Aplikasi ini memilih foto daun tomat (galeri atau kamera), lalu menampilkan **prediksi penyakit** dan
**bounding box** daun. Model: ConvNeXt-Tiny (klasifikasi 10 kelas + regresi bounding box), dijalankan
offline di HP memakai ONNX Runtime.

Kelas: bacterial_spot, early_blight, healthy, late_blight, leaf_mold, mosaic_virus, septoria_spot,
spotted_spider_mites, target_spot, yellow_leaf_curl.

## Build APK di GitHub (tanpa Android Studio)

1. Ekstrak zip ini, lalu buat repository baru di github.com (boleh private).
2. Upload **seluruh isi** folder ke repository:
   - Lewat web: *Add file -> Upload files*, seret semua file dan folder.
     Model sudah dipecah menjadi file <= 20 MB (`app/src/main/assets/model.onnx.part00`, `part01`)
     karena upload web dibatasi 25 MB per file.
   - Folder `.github/workflows/build-apk.yml` kadang tidak ikut terseret (folder berawalan titik).
     Cek di repo; jika tidak ada: *Add file -> Create new file*, ketik nama
     `.github/workflows/build-apk.yml`, lalu tempel isi file tersebut.
   - Atau lewat git: `git init && git add . && git commit -m init && git branch -M main &&
     git remote add origin <URL> && git push -u origin main`.
3. Buka tab **Actions** -> workflow **Build APK** (jalan otomatis setelah push ke `main`/`master`;
   atau klik *Run workflow*). Tunggu sampai hijau (sekitar 5-10 menit pertama).
4. Buka run yang selesai -> bagian **Artifacts** -> unduh `tomato-leaf-debug-apk`, ekstrak,
   ambil `app-debug.apk`.
5. Kirim ke HP dan install (aktifkan "Install dari sumber tidak dikenal"). APK ini ditandatangani
   dengan debug key, cukup untuk pemakaian pribadi; bukan untuk Play Store.

Jika build gagal, buka log langkah yang merah di tab Actions dan kirimkan pesan error-nya.

## Model di dalam aplikasi

Model berasal dari training **100 epoch tanpa early stopping** (128 px, dilatih dari nol tanpa bobot
pretrained). Checkpoint yang dipakai adalah epoch 46 (akurasi validasi tertinggi). Hasil, termasuk versi
int8 yang berjalan di HP (prediksinya identik dengan versi PyTorch):

| | Akurasi | Mean IoU bbox |
|---|---|---|
| Validasi (200 foto) | 0,635 | 0,855 |
| Test (100 foto) | 0,630 | 0,855 |

Model overfitting (akurasi train 1,00), sehingga akurasinya masih terbatas. Grafik, confusion matrix,
laporan per kelas, dan foto ber-bounding-box ada di folder `results/`. Untuk akurasi lebih tinggi, latih
ulang di GPU dengan bobot pretrained dan 224 px (lihat bawah).

## Mengganti dengan model hasil training final

```
pip install -r ml/requirements.txt
python ml/export_onnx.py --ckpt runs/convnext_tiny_tomato/best.pt
```
Perintah ini menimpa `model.onnx.part*` dan `labels.txt` di `app/src/main/assets`.
Commit dan push file-file itu; workflow akan membangun APK baru. Ukuran input dibaca otomatis dari
model, jadi model 224 px juga bisa dipakai tanpa mengubah kode.

## Struktur

- `app/` - proyek Android (Kotlin, `Classifier.kt` = inferensi, `MainActivity.kt` = UI)
- `results/` - grafik training, confusion matrix, laporan, dan foto validasi ber-bounding-box
- `ml/` - skrip training (`train_convnext_tomato.py`) dan ekspor ONNX (`export_onnx.py`)
- `.github/workflows/build-apk.yml` - build APK otomatis
