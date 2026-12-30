# Topic Modeling Hoaks Komdigi — Deployment Streamlit (Anggota 3)

Final Project NLP untuk menemukan tema laten pada 1.535 artikel klarifikasi
hoaks Komdigi menggunakan LDA dan NMF. Repository ini berisi aplikasi
Streamlit hasil kerja Anggota 3 (Deployment & Application).

Aplikasi online: https://topic-modeling-hoaks-komdigi-final.streamlit.app/

## Hasil utama

- Dokumen: 1.535
- Kosakata akhir: 2.327
- Jumlah topik final: 7
- Coherence c_v LDA: 0,5653
- Coherence c_v NMF: 0,7991
- Coherence bukan akurasi atau persen.

## Struktur repository

```text
.
├── app.py
├── requirements.txt
├── data/
│   └── dataset_hoaks_komdigi.csv
├── models/
│   ├── dictionary_hoaks.dict
│   ├── lda_hoaks_k7.model (+ .expElogbeta.npy, .id2word, .state)
│   ├── nmf_hoaks_k7.joblib
│   ├── tfidf_vectorizer_hoaks.joblib
│   ├── pyldavis_lda_k7.html
│   ├── metrics.json
│   ├── evaluasi_jumlah_topik.csv
│   ├── topik_lda_nmf.csv
│   └── distribusi_topik_dokumen.csv
└── src/
    ├── __init__.py
    └── preprocessing.py
```

Dataset hasil preprocessing dan notebook pelatihan model ada pada bagian
Anggota 1 dan Anggota 2; repository ini hanya memuat file yang dibutuhkan
aplikasi untuk berjalan.

## Tampilan aplikasi

Aplikasi memakai tampilan satu halaman panjang dengan sidebar
"Alur Topic Modeling":

1. Tahap 1 Pembacaan Dataset & Konfigurasi Kolom, termasuk panel
   Pengaturan Dataset untuk file unggahan (pemisah kolom koma/titik
   koma/tab/otomatis dan encoding UTF-8/Latin-1/otomatis).
2. Tahap 2 Text Preprocessing dengan checkbox per unsur cleansing
   (HTML, URL, mention, hashtag, angka, tanda baca, emoji, case folding,
   slang, stopwords, stemming).
3. Tahap 3 Representasi Numerik BoW dan TF-IDF.
4. Tahap 5 Pemodelan Topik LDA/NMF, panel hasil penelitian, tab topik,
   visualisasi pyLDAvis, dan simulasi latih ulang.
5. Tahap 4 Export ke Jupyter Notebook (.ipynb).

Panel hasil penelitian selalu menampilkan coherence model final
(LDA 0,5653; NMF 0,7991), sedangkan coherence simulasi latih ulang berubah
mengikuti dataset dan pengaturan yang dipilih.

## Menjalankan aplikasi lokal

Gunakan Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Di Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Streamlit Community Cloud

1. `app.py` dan `requirements.txt` berada di root repository.
2. Branch: `main`.
3. Main file path: `app.py`.
4. Pada Advanced settings, pilih Python 3.12 sebelum deploy
   (gensim tidak dapat dibangun pada Python 3.14).
5. Setelah deploy, buka aplikasi sampai seluruh tahap tampil.

## Catatan metodologi

- LDA memakai Bag of Words.
- NMF memakai TF-IDF.
- Preprocessing model final memakai stopword Bahasa Indonesia Sastrawi
  dan stopword templat Komdigi.
- Stemming tidak dipakai pada model final agar kata kunci mudah
  diinterpretasikan.
- Aplikasi ini menemukan tema laten artikel klarifikasi hoaks; aplikasi
  tidak menentukan suatu teks hoaks atau bukan.
