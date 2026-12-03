# 🤖 Klasifikasi Sikap Publik terhadap AI yang Menggantikan Pekerjaan

> Folder ini berisi notebook untuk **membandingkan, melatih, dan menguji model** yang menebak sikap sebuah komentar YouTube: **positif**, **negatif**, atau **perlu ditinjau**.

📓 Notebook utama: [`classification_modeling.ipynb`](classification_modeling.ipynb)
📦 Data yang dipakai: [`datasets/youtube_comments_label_final.csv`](../../datasets/youtube_comments_label_final.csv) (3.935 komentar berlabel, hasil notebook [Data Preparation](../Data_Preparation/))

---

## 💡 Ringkasan Singkat

- **Pertanyaan:** model mana yang paling bisa diandalkan untuk menebak sikap komentar YouTube secara otomatis?
- **Yang dibandingkan:** 13 model awal, yaitu 4 algoritma (SVM, Naive Bayes, Logistic Regression, KNN) × 2 cara mengubah teks jadi angka (e5-large dan TF-IDF), 1 model *deep learning* (XLM-RoBERTa), dan 4 ensemble; lalu di Bab 14 ditambah embedding yang lebih besar (Qwen3-Embedding-4B), *fine-tune* e5-large, ensemble peluang, dan atur ambang.
- **Jawaban:** **SVM linear + Qwen3-Embedding-4B** sebagai model akhir (Bab 14). Performanya tertinggi menurut CV, tetap *good fit*, paling stabil di video baru di antara model tunggal, dan cukup memakai 1 model embedding tanpa pelatihan ulang.
- **Nilai akhir di data uji:** macro-F1 **0,718** dan akurasi **0,770**, lebih baik secara signifikan daripada model tahap pertama SVM + e5 (macro-F1 0,640; McNemar p = 0,001).
- **Temuan tahap pertama:** ensemble 4 embedding (*SVM + e5 + e5-instruct + bge-m3 + Qwen3*) mencapai skor tertinggi (macro-F1 CV 0,679, data uji 0,655), tetapi keunggulannya di data uji tidak signifikan (McNemar p = 0,75). Mengganti 300 label Claude dengan label manual Rafa dan Roi juga tidak menaikkan skor (macro-F1 uji 0,640 → 0,638).

---

## 🗺️ Alur Notebook

```
📄 Data berlabel → 🧹 Text preprocessing → ✂️ Pembagian data → 🔢 e5-large & TF-IDF
→ 🤖 9 model (5-fold CV) → 🎯 Bayesian Search → 🧩 4 ensemble → ⚖️ Perbandingan 13 model → 📊 Evaluasi di data uji
→ 🚀 Representasi lanjutan (Qwen3-Embedding-4B, fine-tuning, ensemble peluang) → 🏁 Model akhir
```

| Bab | Tahap | Isi |
|---|---|---|
| 1 | Import Library | library dikelompokkan per bab, semua sumber acak dikunci dengan angka 42 |
| 6 | Text Preprocessing | case folding, removing, stopword (kata negasi tetap disimpan), tokenizing, dan stemming (Sastrawi & Porter), khusus untuk TF-IDF |
| 7 | Pembagian Data | 80% data latih (3.141) dan 20% data uji (786), *stratified* |
| 8 | Ekstraksi Fitur | embedding **e5-large** (1.024 angka per komentar) dan **TF-IDF** (bobot kata) |
| 9 | Klasifikasi | 4 algoritma × 2 fitur dengan pengaturan standar, dinilai dengan 5-fold CV. Model TF-IDF memakai *pipeline*, dan Naive Bayes serta KNN diseimbangkan dengan SMOTE |
| 10 | Optimasi dan Ensemble | Bayesian Search (Optuna, 50 percobaan per model) untuk kedelapan model, lalu 4 ensemble (10.3): 2 beda algoritma pada fitur e5, dan 2 beda embedding (e5-large, e5-large-instruct, bge-m3, Qwen3-Embedding-0.6B) |
| 11 | Deep Learning | *fine-tuning* **XLM-RoBERTa-large** dengan 5-fold CV yang sama |
| 12 | Perbandingan Model | performa, good fit, robustness (uji lintas video), grafik, uji McNemar, dan model terpilih |
| 13 | Evaluasi di Data Uji | laporan model akhir, confusion matrix, rentang bootstrap, skor per bahasa, skor pada label manusia, contoh kesalahan, menyimpan model, perbandingan dengan ensemble terbaik (13.7), dan percobaan +300 label manual (13.8) |
| 14 | Representasi Lanjutan | Qwen3-Embedding-4B (sendiri dan sebagai embedding kelima), *fine-tune* e5-large, ensemble peluang, atur ambang, tiga kriteria, dan analisis model akhir baru di data uji |
| 15 | Kesimpulan | jawaban rumusan masalah, makna untuk otomatisasi, keterbatasan, dan saran |

---

## 📚 Istilah Penting (Versi Sederhana)

| Istilah | Artinya |
|---|---|
| **e5-large** | model yang sudah dilatih dari jutaan kalimat, untuk mengubah komentar menjadi 1.024 angka sesuai **maknanya**. Komentar yang maknanya mirip punya angka yang mirip |
| **TF-IDF** | cara mengubah komentar menjadi angka berdasarkan **kata-katanya**. Kata yang jarang muncul diberi nilai lebih tinggi |
| **Data latih / data uji** | data latih untuk belajar; data uji disimpan sampai akhir untuk menilai model secara jujur |
| **5-fold cross-validation (CV)** | data latih dibagi 5 bagian. Model belajar dari 4 bagian lalu menebak 1 bagian sisanya, bergiliran 5 kali. Seperti 5 kali *try out* sebelum ujian akhir |
| **Macro-F1** | ukuran utama: rata-rata F1 dari ketiga label, setiap label dianggap sama penting |
| **Class weight** | label yang jumlahnya sedikit diberi bobot kesalahan lebih besar saat model belajar |
| **SMOTE** | membuat data sintetis untuk label yang jumlahnya sedikit, sampai jumlah ketiga label sama |
| **Pipeline** | rangkaian langkah (misalnya TF-IDF → SMOTE → model) yang selalu dijalankan bersama, supaya TF-IDF dan SMOTE hanya belajar dari data latih di setiap fold |
| **Bayesian Search** | cara mencari pengaturan terbaik model. Setiap percobaan berikutnya dipilih berdasarkan hasil percobaan sebelumnya |
| **Uji McNemar** | uji statistik untuk mengecek apakah perbedaan dua model nyata atau hanya kebetulan |
| **Ensemble** | menggabungkan beberapa model atau beberapa fitur menjadi satu model. *Voting*: setiap model memberi suara. *Stacking*: model lain belajar cara menggabungkan tebakan. *Gabungan fitur*: beberapa embedding ditempel menjadi satu vektor |

---

## ⚖️ Supaya Perbandingannya Adil

1. **Data uji hanya dipakai setelah model dipilih**, di Bab 13. Pemilihan model di Bab 9–12 hanya memakai data latih. Perbandingan dengan ensemble (13.7) dan percobaan label manual (13.8) dijalankan setelah model akhir ditetapkan, sehingga tidak memengaruhi pemilihan model.
2. **Semua model memakai 5 fold CV yang sama persis**, termasuk XLM-RoBERTa.
3. **Semua model diseimbangkan**, karena labelnya tidak seimbang (perlu ditinjau 59,5%, negatif 23,8%, positif 16,6%):

| Model | Cara menyeimbangkan |
|---|---|
| SVM linear, Logistic Regression | `class_weight="balanced"` |
| Naive Bayes, KNN | SMOTE (karena tidak punya `class_weight`) |
| XLM-RoBERTa | bobot label `balanced` di *loss* |

4. **Tidak ada kebocoran data (*data leakage*).** TF-IDF dan SMOTE dimasukkan ke dalam *pipeline*, sehingga keduanya hanya belajar dari data latih di setiap fold.

---

## 🏆 Cara Memilih Model

Model dipilih berdasarkan tiga kriteria dari rumusan masalah:

| Kriteria | Ukuran | Artinya |
|---|---|---|
| **Performa** | macro-F1 5-fold CV | seberapa bagus model menebak komentar yang belum pernah dilihat |
| **Good fit** | selisih macro-F1 latih dan CV | makin kecil, makin sedikit model menghafal data latih |
| **Robustness** | macro-F1 lintas video | model dilatih dengan 5 video lalu diuji di 1 video yang belum pernah dilihat, bergiliran untuk keenam video |

**Hasil perbandingan (setelah Bayesian Search):**

| Model | Jenis | Macro-F1 CV | Selisih latih–CV | Lintas video |
|---|---|---|---|---|
| SVM + e5 + e5-instruct + bge-m3 + Qwen3 | ensemble (gabungan fitur) | **0,679** | 0,118 | **0,616** |
| Soft voting LR (e5, e5-instruct, bge-m3, Qwen3) | ensemble (beda embedding) | 0,664 | **0,060** | 0,608 |
| **SVM linear + e5 (model akhir)** | class weight | 0,648 | 0,102 | 0,586 |
| Voting SVM + LR + NB (e5) | ensemble (beda algoritma) | 0,647 | 0,102 | 0,578 |
| Logistic Regression + e5 | class weight | 0,645 | 0,120 | 0,583 |
| XLM-RoBERTa-large | bobot di *loss* | 0,635 | 0,141 | 0,562 |
| Stacking SVM + LR + NB (e5) | ensemble (beda algoritma) | 0,635 | 0,105 | 0,569 |
| Naive Bayes + e5 | SMOTE | 0,592 | 0,039 | 0,510 |
| Logistic Regression + TF-IDF | class weight | 0,579 | 0,380 | 0,472 |
| SVM linear + TF-IDF | class weight | 0,570 | 0,422 | 0,452 |
| Naive Bayes + TF-IDF | SMOTE | 0,524 | 0,444 | 0,338 |
| KNN + TF-IDF | SMOTE | 0,476 | 0,522 | 0,361 |
| KNN + e5 | SMOTE | 0,470 | 0,530 | 0,353 |

**Yang bisa dibaca dari tabel:**
- **Di antara model tunggal, SVM + e5 unggul di ketiga kriteria sekaligus.**
- **Menggabungkan embedding lebih berguna daripada menggabungkan algoritma.** Dua ensemble beda embedding berada di posisi teratas, sedangkan voting dan stacking SVM + LR + NB pada fitur e5 yang sama tidak melampaui SVM + e5.
- **e5-large lebih baik daripada TF-IDF** pada SVM, Logistic Regression, dan Naive Bayes. Model TF-IDF lebih banyak menghafal dan lemah di video baru.
- **Model yang lebih rumit tidak selalu lebih baik.** XLM-RoBERTa butuh GPU dan waktu latih jauh lebih lama, tetapi tidak melampaui SVM + e5.
- **SMOTE tidak membantu.** Naive Bayes dan KNN dengan SMOTE tetap paling rendah, karena data sintetis di ruang berdimensi tinggi tidak mirip komentar asli.
- **Uji McNemar:** SVM + e5 lebih sering benar secara signifikan daripada semua model tunggal (p < 0,001), termasuk Logistic Regression + e5 (166 vs 94 komentar). Satu-satunya model yang lebih sering benar daripada SVM + e5 adalah ensemble gabungan fitur (212 vs 145, p < 0,001). Soft voting setara (p = 0,26).

**Kenapa tahap pertama memilih SVM + e5, bukan ensemble gabungan fitur?**
1. **Lebih sederhana untuk otomatisasi.** SVM + e5 hanya butuh 1 model embedding, sedangkan ensemble butuh 4 model embedding yang semuanya harus dijalankan untuk setiap komentar baru.
2. **Keunggulan ensemble tidak terbukti di data uji** (macro-F1 0,655 vs 0,640, McNemar p = 0,75), hampir seluruhnya berasal dari komentar berbahasa Inggris, dan tidak terlihat pada komentar berlabel manusia (0,600 vs 0,612).

---

## 🚀 Representasi Lanjutan dan Model Akhir (Bab 14)

Analisis kesalahan dan *learning curve* menunjukkan bahwa keterbatasan utama SVM + e5 ada pada representasi teks. Karena itu, empat cara memperkuat representasi diuji dengan data dan label yang sama. Semua pilihan memakai 5-fold CV yang sama di data latih; data uji dipakai sekali di akhir.

| Model | CV | Selisih latih–CV | Lintas video | Uji | F1 neg / tinjau / pos | McNemar uji vs SVM + e5 |
|---|---|---|---|---|---|---|
| **SVM + Qwen3-Embedding-4B (model akhir)** | **0,736** | 0,106 | 0,656 | 0,718 | 0,702 / 0,844 / 0,607 | 101 vs 59, **p = 0,001** |
| SVM + gabungan 5 embedding (4 lama + Qwen3-4B) | 0,727 | 0,135 | **0,672** | 0,713 | 0,701 / 0,848 / 0,590 | 82 vs 42, p < 0,001 |
| Ensemble peluang: fine-tune e5 + gabungan 5 embedding | 0,724 | – | – | **0,734** | 0,740 / 0,860 / 0,602 | 88 vs 29, p < 0,001 |
| Ensemble peluang: fine-tune e5 + gabungan 4 embedding | 0,703 | – | – | 0,723 | 0,723 / 0,854 / 0,591 | 81 vs 31, p < 0,001 |
| Fine-tune e5-large (256 token) | 0,696 | – | – | 0,713 | 0,708 / 0,837 / 0,593 | 90 vs 53, p = 0,002 |
| SVM + gabungan 4 embedding (Bab 10.3) | 0,678 | 0,119 | 0,616 | 0,655 | 0,628 / 0,827 / 0,511 | 45 vs 41, p = 0,75 |
| SVM + e5 (tahap pertama) | 0,648 | 0,102 | 0,586 | 0,640 | 0,608 / 0,828 / 0,485 | – |

*"–" = tidak dihitung: model fine-tune tidak diuji lintas video karena butuh 6 pelatihan tambahan. Mengatur ambang keputusan tiap kelas tidak membantu dan tidak dicantumkan.*

**Kenapa SVM + Qwen3-Embedding-4B dipilih:**
1. **Performa tertinggi menurut CV** (0,736). Data uji tidak dipakai untuk memilih.
2. **Tetap *good fit*:** selisih latih–CV 0,106, hampir sama dengan SVM + e5 (0,102). Gabungan 5 embedding lebih banyak menghafal (0,135).
3. **Lebih *robust*:** lintas video naik dari 0,586 menjadi 0,656 dan lebih tinggi di 5 dari 6 video.
4. **Lebih baik secara signifikan di data uji** (McNemar p = 0,001); rentang bootstrap 95%-nya (0,683–0,750) tidak tumpang tindih dengan SVM + e5 (0,603–0,676).
5. **Sederhana:** satu model embedding tanpa pelatihan ulang. Ensemble peluang punya skor uji tertinggi (0,734), tetapi CV-nya lebih rendah, sehingga tidak dipilih.

**Model akhir: SVM linear + Qwen3-Embedding-4B** (`C = 1,850`, `class_weight="balanced"`), dengan instruksi tugas di depan setiap komentar. Hasil rinci model akhir di data uji (Bab 14.10):

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Negatif (188) | 0,702 | 0,702 | 0,702 |
| Perlu ditinjau (467) | 0,852 | 0,837 | 0,844 |
| Positif (131) | 0,590 | 0,626 | 0,607 |
| **Macro / akurasi** | **0,715** | **0,722** | **0,718 / 0,770** |

| Kelompok uji | SVM + e5 | **SVM + Qwen3-4B** |
|---|---|---|
| Bahasa Indonesia (276) | 0,659 | **0,724** |
| Bahasa Inggris (510) | 0,618 | **0,709** |
| Label Claude (696) | 0,644 | **0,737** |
| Label manusia (90) | **0,612** | 0,582 |

- **Stabil:** pada 30 pembagian acak, macro-F1 uji SVM + Qwen3-4B 0,726 ± 0,016 (min 0,697, maks 0,767) dan selalu lebih tinggi daripada SVM + e5 (0,648 ± 0,020) di 30 dari 30 pembagian.
- Salah tebak antara sikap yang berlawanan (negatif ↔ positif) berkurang dari 65 menjadi 37 komentar, dan tebakan positif yang benar naik dari 64 menjadi 82.
- Pada 90 komentar berlabel manusia, skornya sedikit lebih rendah daripada SVM + e5. Jumlahnya kecil, tetapi sebagian kenaikan kemungkinan berasal dari makin miripnya model dengan cara Claude melabeli (lihat Keterbatasan).

---

## 🎯 Hasil Model Tahap Pertama (SVM + e5, Bab 13)

**Model tahap pertama: SVM linear + e5-large** (`C = 0,584`, `class_weight="balanced"`), terpilih di antara 13 model awal sebelum Bab 14.

| Metrik di data uji (786 komentar) | Nilai |
|---|---|
| Macro-F1 | **0,640** |
| Akurasi | **0,716** |
| Rentang bootstrap 95% (macro-F1) | 0,603–0,676 |
| F1 negatif / perlu ditinjau / positif | 0,608 / 0,828 / 0,485 |

| Analisis tambahan | Macro-F1 |
|---|---|
| Komentar berbahasa Indonesia (276) | 0,659 |
| Komentar berbahasa Inggris (510) | 0,618 |
| Komentar berlabel manusia (90) | 0,612 |
| Komentar berlabel Claude (696) | 0,644 |

**Perbandingan dengan ensemble terbaik di data uji (Bab 13.7):**

| Ukuran | SVM + e5 (model akhir) | SVM + e5 + e5-instruct + bge-m3 + Qwen3 |
|---|---|---|
| Macro-F1 | 0,640 | **0,655** |
| Akurasi | 0,716 | **0,721** |
| Rentang bootstrap 95% | 0,603–0,676 | 0,618–0,688 |
| F1 negatif / perlu ditinjau / positif | 0,608 / **0,828** / 0,485 | **0,628** / 0,827 / **0,511** |
| Macro-F1 bahasa Indonesia / Inggris | **0,659** / 0,618 | 0,653 / **0,647** |
| Macro-F1 label manusia / label Claude | **0,612** / 0,644 | 0,600 / **0,663** |
| McNemar data uji | 41 komentar unggul | 45 komentar unggul (p = 0,75, tidak signifikan) |

**Percobaan +300 label manual (Bab 13.8).** 300 komentar berlabel Claude dilabeli ulang secara buta oleh Rafa (150) dan Roi (150). Label manusia sama dengan label Claude pada 247 komentar (82%), jadi hanya **53 label yang berubah**. Jika label itu dipakai untuk melatih model:

| Ukuran | SVM + e5 (lama → baru) | Ensemble (lama → baru) |
|---|---|---|
| Macro-F1 CV | 0,648 → 0,642 | 0,679 → 0,671 |
| Lintas video | 0,586 → 0,575 | 0,616 → 0,611 |
| Macro-F1 uji | 0,640 → 0,638 | 0,655 → 0,653 |

Semua perubahan kecil dan masih di dalam rentang bootstrap, sehingga **dataset tetap memakai label lama**. Manfaat 300 label manual adalah sebagai uji validasi kualitas label Claude, bukan untuk menaikkan skor model.

**Artinya:**
- Skor data uji (0,640) **hampir sama dengan skor CV** (0,648), jadi pemilihan model bisa dipercaya dan bukan kebetulan.
- Untuk komentar dari **video baru**, gambaran realistisnya sekitar **0,59** (uji lintas video).
- **Label "perlu ditinjau" paling mudah dikenali** (F1 0,828), sedangkan **positif paling sulit** (F1 0,485).
- Kesalahan terbanyak terjadi pada **sindiran dan sikap yang tersirat**, terutama di batas antara "perlu ditinjau" dan sikap yang jelas.

---

## 📊 Visualisasi di Notebook

| Bab | Grafik | Yang terlihat |
|---|---|---|
| 6.1 | diagram lingkaran sebaran label, 10 komentar dengan *likes* terbanyak per label | perlu ditinjau 59,5%; komentar terpopuler kebanyakan sindiran |
| 12.3 | performa dan robustness setiap model (batang) | dua ensemble beda embedding tertinggi, lalu SVM + e5; model TF-IDF dan KNN paling rendah di video baru |
| 12.3 | good fit setiap model (batang) | model TF-IDF dan KNN paling banyak menghafal |
| 13.1 | confusion matrix model akhir | label positif paling sulit; kesalahan terbanyak di sekitar "perlu ditinjau" |
| 13.2 | sebaran macro-F1 dari 1.000 kali bootstrap | skor uji berada di tengah sebaran, bukan kebetulan |
| 13.7 | confusion matrix SVM + e5 dan ensemble berdampingan | ensemble lebih banyak menemukan komentar bersikap, tetapi lebih sering salah pada "perlu ditinjau" |

---

## 📁 Isi Folder

| Berkas | Isi |
|---|---|
| `classification_modeling.ipynb` | notebook utama: Bab 1 dan 6–15 |
| `model_svm_qwen3_embedding_4b.pkl` | model akhir (SVM + Qwen3-Embedding-4B), **dibuat oleh notebook** (Bab 14.10) |
| `model_svm_e5_large.pkl` | model tahap pertama (SVM + e5), **dibuat oleh notebook** (Bab 13.6) |
| `hasil_xlm_cv/` | tebakan XLM-RoBERTa dari run terakhir: `fold_0–4.csv` (5-fold CV, Bab 11) dan `video_0–5.csv` (uji lintas video, Bab 12.2), disalin dari Google Drive. Penjelasan kolom dan cara memakainya ada di [`hasil_xlm_cv/README.md`](hasil_xlm_cv/README.md) |

Saat dijalankan, notebook menyimpan tebakan XLM-RoBERTa untuk setiap fold dan setiap video di Google Drive (`MyDrive/hasil_xlm_cv`), sehingga notebook bisa dijalankan ulang tanpa melatih XLM-RoBERTa dari awal. Supaya angka XLM-RoBERTa sama persis dengan hasil di README ini, salin isi folder `hasil_xlm_cv/` ke `MyDrive/hasil_xlm_cv` sebelum menjalankan notebook. Jika folder itu kosong, XLM-RoBERTa dilatih ulang dan hasilnya bisa sedikit berbeda (lihat Keterbatasan).

---

## 🧪 Cara Memakai Model Akhir

`model_svm_qwen3_embedding_4b.pkl` hanya berisi model SVM. Komentar baru harus diubah dulu menjadi angka dengan **Qwen3-Embedding-4B**, dengan cara yang sama seperti saat pelatihan: instruksi tugas yang sama dan `normalize_embeddings=True`. Butuh GPU dengan memori sekitar 8 GB.

```python
import joblib
from sentence_transformers import SentenceTransformer

TUGAS = ("Classify the stance of a YouTube comment toward artificial intelligence replacing human jobs "
         "as positive, negative, or unclear")
qwen = SentenceTransformer("Qwen/Qwen3-Embedding-4B", model_kwargs={"torch_dtype": "float16"})
qwen.max_seq_length = 512
svm = joblib.load("model_svm_qwen3_embedding_4b.pkl")

komentar = ["Takut banget kerjaan gue diambil AI", "AI cuma alat, yang penting kita terus belajar"]
angka = qwen.encode(komentar, prompt=f"Instruct: {TUGAS}\nQuery: ", normalize_embeddings=True)
print(svm.predict(angka))
```

Model tahap pertama (`model_svm_e5_large.pkl`) dipakai dengan e5-large: setiap komentar diberi awalan `"query: "` lalu diubah dengan `SentenceTransformer("intfloat/multilingual-e5-large")` dan `normalize_embeddings=True`.

Hasilnya berupa label untuk setiap komentar: `positif`, `negatif`, atau `perlu ditinjau`.

Model disimpan dengan scikit-learn di Google Colab. Jika muncul peringatan versi saat `joblib.load`, gunakan versi scikit-learn yang sama dengan Colab.

---

## ▶️ Cara Menjalankan

1. Buka notebook di **Google Colab** dengan runtime **GPU**, lalu pilih *Runtime → Run all*. Dataset diambil langsung dari GitHub, jadi tidak perlu upload file (butuh koneksi internet).
2. Saat diminta, izinkan akses **Google Drive**. Drive dipakai untuk menyimpan hasil XLM-RoBERTa.
3. Bagian yang paling lama:
   - stemming: sekitar 2–3 menit
   - embedding e5-large: sekitar 1–2 menit (saat pertama kali, model sekitar 2 GB diunduh dulu)
   - Bayesian Search: sekitar 15–40 menit, karena TF-IDF dan SMOTE dijalankan ulang di setiap fold
   - embedding tambahan untuk ensemble (e5-large-instruct, bge-m3, Qwen3): sekitar 5–10 menit, termasuk mengunduh model (total sekitar 5 GB)
   - ensemble dan percobaan label manual (Bab 10.3, 12, 13.7, 13.8): sekitar 10–15 menit
   - XLM-RoBERTa: sekitar 5 menit per pelatihan, atau sekitar 1 jam untuk 5-fold CV dan uji lintas video jika belum ada hasil tersimpan di Drive
   - Bab 14 (representasi lanjutan): sekitar 10–15 menit jika embedding dan hasil *fine-tune* sudah tersimpan di `MyDrive/classification_peningkatan`; jika belum, sekitar 2–2,5 jam di GPU T4 (Qwen3-Embedding-4B dan *fine-tune* e5-large). Bab 14 berdiri sendiri, jadi bisa dijalankan tanpa menjalankan ulang Bab 1–13
4. Qwen3-Embedding butuh `transformers` versi 4.51 ke atas. Jika muncul error saat memuatnya, jalankan `%pip install -U transformers`, lalu *Restart session* dan jalankan ulang dari awal.
5. Label manual tambahan untuk Bab 13.8 dibaca langsung dari [`datasets/label_manual_tambahan/`](../../datasets/label_manual_tambahan/) di GitHub.

---

## ⚠️ Keterbatasan

- Sekitar 89% label dibuat oleh AI (Claude Opus 5.5), dengan kecocokan sedang terhadap manusia (kappa 0,506). Pada 90 komentar uji berlabel manusia, model mencapai macro-F1 0,612.
- Setiap komentar berlabel manual hanya dilabeli satu orang, sehingga kesepakatan antarpelabel manusia belum diukur.
- Data hanya dari 6 video, dengan dua video berbahasa Indonesia.
- XLM-RoBERTa tidak dioptimasi dengan Bayesian Search karena keterbatasan komputasi.
- Pada ensemble, hanya gabungan fitur yang dicari pengaturannya dengan Bayesian Search. Soft voting memakai pengaturan standar (`C=1`), dan ensemble beda algoritma memakai pengaturan terbaik setiap anggotanya.
- Hasil *fine-tuning* XLM-RoBERTa sedikit bervariasi antar-run meskipun *seed* sudah dikunci (42), karena perhitungan GPU (fp16) tidak sepenuhnya deterministik dan versi *library* di Google Colab bisa berubah. Run sebelumnya menghasilkan macro-F1 CV 0,632 dan lintas video 0,558, sedangkan run terakhir 0,635 dan 0,562. Perbedaan ini kecil dan tidak mengubah urutan model maupun kesimpulan.
- Uji McNemar dihitung dari tebakan cross-validation, sehingga sedikit kurang ketat daripada uji pada satu data uji yang sama.
- Di Bab 14, Bayesian Search untuk Qwen3-4B dan gabungan 5 embedding memakai 30 percobaan, dan model *fine-tune* serta ensemble peluang tidak diuji lintas video.
- Pada 90 komentar uji berlabel manusia, model akhir mencapai macro-F1 0,582, lebih rendah daripada pada label Claude (0,737) dan sedikit di bawah SVM + e5 (0,612).
- Model akhir dipilih setelah membandingkan banyak kandidat. Data uji tidak dipakai untuk memilih, dan keunggulan Qwen3-4B cukup besar (CV +0,088, McNemar uji p = 0,001), sehingga kecil kemungkinan keunggulannya hanya kebetulan.
