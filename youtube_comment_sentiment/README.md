# 💬 Sikap Publik terhadap AI yang Menggantikan Pekerjaan (Komentar YouTube)

Proyek Data Mining (Kelompok 9, TI-3C, Politeknik Negeri Semarang) untuk menjawab dua pertanyaan:
1. Bagaimana sebaran sikap publik (positif, negatif, perlu ditinjau) terhadap isu AI yang menggantikan pekerjaan berdasarkan komentar YouTube?
2. Kombinasi fitur (e5-large dan TF-IDF) dan algoritma klasifikasi (SVM linear, Naive Bayes, Logistic Regression, KNN, *fine-tuning* XLM-RoBERTa, serta ensemble) mana yang paling seimbang antara performa, *good fit*, dan *robustness* untuk mengotomatisasi deteksi sikap publik?

---

## 🗺️ Alur Proyek

```
📥 Scraping 6 video → 🧹 Pembersihan → 🏷️ Pelabelan (manusia + Claude) → 🤖 13 model → ⚖️ Perbandingan → 📊 Evaluasi
   4.458 komentar      3.935 komentar      3 label                        5-fold CV     3 kriteria     data uji
```

| Tahap | Folder | Notebook | Isi |
|---|---|---|---|
| 1. Persiapan data dan pelabelan (Bab 1–5) | [`Data_Preparation/`](Data_Preparation/) | `data_preparation_labeling.ipynb` | memahami data, membersihkan komentar, EDA, dan memberi label sikap |
| 2. Klasifikasi, perbandingan model, dan evaluasi (Bab 6–15) | [`Classification/`](Classification/) | `classification_modeling.ipynb` | mengubah teks jadi angka, melatih dan membandingkan 13 model (termasuk 4 ensemble), memperkuat representasi dengan embedding berbasis LLM (Bab 14), lalu menguji model akhir |

Setiap folder punya README sendiri yang menjelaskan langkahnya secara lebih detail.

---

## 🎯 Hasil Singkat

**Jawaban rumusan masalah 1 (sebaran sikap publik):**
- 4.458 komentar dari 6 video YouTube dibersihkan menjadi **3.935 komentar**, lalu diberi label oleh manusia (449) dan Claude Opus 5.5 (3.486). Kecocokan label Claude dengan manusia: **kappa 0,506** (sedang) pada 99 label uji buta awal. Pada 300 label buta tambahan dari Rafa dan Roi, label Claude sama dengan label manusia pada **82%** komentar.
- Sebaran label: perlu ditinjau 59,5%, negatif 23,8%, dan positif 16,6%.
- Dari 1.593 komentar yang bersikap jelas, **58,9% khawatir atau menolak** dan 41,1% optimis.

**Jawaban rumusan masalah 2 (model paling seimbang):**
- 9 kombinasi fitur dan algoritma, ditambah 4 ensemble, dibandingkan secara adil: semua model memakai **5-fold CV yang sama**, **semua diseimbangkan** (class weight, SMOTE, atau bobot di *loss*), dan **tanpa kebocoran data** (TF-IDF dan SMOTE ada di dalam *pipeline*).
- Fitur **e5-large lebih baik daripada TF-IDF** pada SVM, Logistic Regression, dan Naive Bayes.
- **Tahap pertama:** di antara 13 model awal, **SVM linear + e5-large** paling seimbang (macro-F1 CV 0,648, selisih latih–CV 0,102, lintas video 0,586, uji 0,640).
- **Model akhir (Bab 14): SVM linear + Qwen3-Embedding-4B**, dengan macro-F1 CV **0,736**, selisih latih–CV 0,106, lintas video **0,656**, dan **macro-F1 uji 0,718** (akurasi 0,770). Model ini lebih baik secara signifikan daripada SVM + e5 di data uji (McNemar p = 0,001), tanpa pelatihan ulang dan cukup satu model embedding. Untuk komentar dari video baru, gambaran realistisnya sekitar 0,66.
- *Fine-tune* e5-large (CV 0,696) dan ensemble peluang (CV hingga 0,724, uji hingga 0,734) juga lebih baik daripada SVM + e5, tetapi tidak melampaui Qwen3-4B menurut CV dan jauh lebih berat.
- **Ensemble 4 embedding** (*SVM + e5 + e5-instruct + bge-m3 + Qwen3*) mencapai skor tertinggi (macro-F1 CV 0,679, lintas video 0,616, data uji 0,655), tetapi keunggulannya di data uji tidak signifikan (McNemar p = 0,75) dan butuh 4 model embedding, sehingga SVM + e5 tetap dipilih. Ensemble beda algoritma (voting dan stacking) tidak melampaui SVM + e5.
- **Menambah 300 label manual tidak mengubah skor model** (53 label berubah; macro-F1 uji 0,640 → 0,638), sehingga dataset tetap memakai label lama.

---

## ▶️ Cara Menjalankan

- `data_preparation_labeling.ipynb` bisa dijalankan di **Google Colab** maupun **Antigravity**.
- `classification_modeling.ipynb` dijalankan di **Google Colab dengan GPU**, karena melatih XLM-RoBERTa dan menyimpan hasilnya ke Google Drive.
- Dataset diambil langsung dari folder [`datasets/`](../datasets/) di GitHub, jadi tidak perlu upload file. Nama akun pada data mentah sudah diganti kode untuk menjaga privasi.
