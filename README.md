# Topic Modeling Hoaks Komdigi

Final Project NLP untuk menemukan tema laten pada 1.535 artikel klarifikasi hoaks Komdigi menggunakan LDA dan NMF.

## Hasil utama

- Dokumen: 1.535
- Kosakata akhir: 2.327
- Jumlah topik final: 7
- Coherence c_v LDA: 0,5653
- Coherence c_v NMF: 0,7991
- Coherence bukan akurasi atau persen.

## Struktur proyek

```text
.
├── app.py
├── train_model.py
├── requirements.txt
├── data/
│   └── dataset_hoaks_komdigi.csv
├── docs/
│   ├── checklist-pengumpulan-dan-presentasi.md
│   └── laporan-final-project.md
├── models/
│   ├── dictionary_hoaks.dict
│   ├── lda_hoaks_k7.model
│   ├── nmf_hoaks_k7.joblib
│   ├── tfidf_vectorizer_hoaks.joblib
│   ├── pyldavis_lda_k7.html
│   ├── metrics.json
│   ├── evaluasi_jumlah_topik.csv
│   ├── topik_lda_nmf.csv
│   └── distribusi_topik_dokumen.csv
├── notebook/
│   └── topic_modeling_hoaks_komdigi_dari_nol.ipynb
├── presentasi/
│   ├── naskah-presentasi-dan-tanya-jawab.md
│   └── slide-topic-modeling-hoaks-komdigi.pptx
└── src/
    └── preprocessing.py
```

## Tampilan aplikasi

Aplikasi memakai tampilan satu halaman panjang seperti versi sebelumnya:
Tahap 1 Pembacaan Dataset, Tahap 2 Text Preprocessing, Tahap 3 Representasi
Numerik BoW dan TF-IDF, Tahap 5 Pemodelan Topik, lalu Tahap 4 Export
Notebook. Sidebar berjudul Alur Topic Modeling. Isi model dan coherence
tetap memakai hasil Final Project dari nol.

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

## Melatih ulang model

```bash
python train_model.py
```

Skrip akan membaca teks mentah, melakukan preprocessing, mengevaluasi K=5 sampai K=10, melatih model final K=7, dan memperbarui artefak di folder `models/`.

## Deploy Streamlit Community Cloud

1. Unggah isi folder proyek ke repository GitHub, dengan `app.py` dan `requirements.txt` di root repository.
2. Buat aplikasi Streamlit dari repository tersebut.
3. Branch: `main`.
4. Main file path: `app.py`.
5. Pada Advanced settings, pilih Python 3.12 sebelum deploy.
6. Setelah deploy, buka aplikasi sampai seluruh tab tampil dan simpan tautannya untuk pengumpulan.

## Catatan metodologi

- LDA memakai Bag of Words.
- NMF memakai TF-IDF.
- Preprocessing memakai stopword Bahasa Indonesia Sastrawi dan stopword templat Komdigi.
- Stemming tidak dipakai pada model final agar kata kunci mudah diinterpretasikan.
- Pemetaan teks baru hanya menunjukkan kedekatan tema, bukan menentukan hoaks atau bukan.
