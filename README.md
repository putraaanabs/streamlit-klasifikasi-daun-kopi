# Klasifikasi Gangguan Daun Kopi

Aplikasi Streamlit untuk meninjau tiga skor gangguan daun kopi dari satu foto RGB menggunakan EfficientNet-B4. Skor sigmoid dibaca per label dengan ambang 0,5, sehingga satu foto dapat memperoleh beberapa prediksi positif.

## Menjalankan aplikasi

1. Klon repo dan masuk ke foldernya dengan Python 3.11.
2. Instal dependensi dengan `python -m pip install -r requirements.txt`. Jika lingkungan Anaconda eksperimen sudah memuat dependensi yang dibutuhkan, gunakan lingkungan tersebut.
3. Siapkan `best_model.pt` dari eksperimen EfficientNet-B4 seed 2026. Letakkan di sebelah `app_kopi.py` atau atur variabel lingkungan `KOPI_CHECKPOINT` ke path checkpoint.
4. Jalankan `python -m streamlit run app_kopi.py` lalu buka alamat lokal yang muncul.

Checkpoint dan citra penelitian disimpan secara lokal. Untuk pemuatan, checkpoint perlu memuat bobot model dan metadata label, resolusi input, warna padding, normalisasi, dan ambang prediksi. Aplikasi membaca checkpoint dengan `weights_only=True`.

## Penggunaan

Unggah foto satu daun, pilih **Analisis foto**, lalu tinjau skor pengorok daun, karat daun, dan bercak daun Phoma. Buka **Lihat citra yang masuk ke model** untuk memeriksa hasil resize dan padding.

## Streamlit Community Cloud

Pilih repo ini, branch `main`, dan `app_kopi.py` sebagai main file. Gunakan Python 3.12 dan dependensi PyTorch CPU. Aplikasi memerlukan checkpoint saat pengguna memilih Analisis foto.
