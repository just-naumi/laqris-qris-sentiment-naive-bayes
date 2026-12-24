# Klasifikasi Sentimen Feedback Pengguna QRIS Menggunakan Multinomial Naïve Bayes (BoW vs TF-IDF) pada Sistem LaQris

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-MultinomialNB-C8102E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Telkom University](https://img.shields.io/badge/Universitas%20Telkom-Kecerdasan%20Buatan-C8102E?style=flat-square)](https://telkomuniversity.ac.id/)

Repositori ini berisi implementasi lengkap **Tugas Besar Kecerdasan Buatan (`ACK3BAB3`)** untuk mengklasifikasikan sentimen *feedback* pengguna **QRIS** ke dalam tiga kelas (**`POSITIVE`**, **`NEUTRAL`**, dan **`NEGATIVE`**) menggunakan algoritma **Multinomial Naïve Bayes** dengan perbandingan metode ekstraksi fitur **Bag of Words (BoW)** dan **TF-IDF**, sebagai informasi pendukung evaluasi reputasi *merchant* pada sistem **LaQris**. Repositori ini juga menyertakan **aplikasi web demo lokal (`demo_app/`)** untuk mendemonstrasikan alur input *feedback* dan perhitungan prediksi secara interaktif.

---

## Identitas Akademik & Kelompok

- **Mata Kuliah:** Kecerdasan Buatan (`ACK3BAB3` — 3 SKS)
- **Dosen Pengampu:** Dr. Budhi Irawan, S.Si., M.T.
- **Kelas:** `BS1TK-48-REG-06`
- **Program Studi:** Teknik Komputer, Fakultas Teknik Elektro, Universitas Telkom, Bandung (2026/2027)

| No | Nama Mahasiswa | NIM | Kontribusi Utama |
| :-: | :--- | :---: | :--- |
| 1 | **Abdurrahman Al Ghifari** | `101032430032` | Penyusunan dataset seimbang (80:20), perancangan tahapan pra-pemrosesan teks, serta dasar teori dan metodologi. |
| 2 | **M Naufa Hazmi** | `101032430001` | Implementasi *pipeline* Multinomial Naïve Bayes (BoW & TF-IDF) di Jupyter Notebook, evaluasi metrik & 5-Fold CV, serta simulasi reputasi *merchant* LaQris. |
| 3 | **Aksama Widi Nugraha** | `101032400164` | Analisis hasil pengujian, *error analysis*, penyusunan kesimpulan, serta tata letak laporan dan daftar pustaka. |

---

## Latar Belakang & Tujuan

Perkembangan transaksi menggunakan **Quick Response Code Indonesian Standard (QRIS)** menghasilkan banyak tanggapan (*feedback*) pengguna dalam bentuk teks bebas, mulai dari kelancaran transaksi, kesesuaian identitas *merchant*, pungutan biaya tambahan, hingga laporan stiker QRIS palsu. Dalam ekosistem **LaQris**, *feedback* tersebut perlu dikelompokkan secara otomatis agar dapat dimanfaatkan sebagai informasi terstruktur pendukung evaluasi reputasi *merchant*.

**Tujuan utama proyek ini:**
1. Menerapkan tahapan pra-pemrosesan teks (*case folding*, *cleaning*, tokenisasi, dan *stopword removal* dengan mempertahankan kata negasi).
2. Mengimplementasikan **Multinomial Naïve Bayes** (*Laplace smoothing* $\alpha = 1$) menggunakan Python untuk klasifikasi 3 kelas sentimen.
3. Membandingkan kinerja ekstraksi fitur **Bag of Words (BoW)** dan **TF-IDF** berdasarkan *accuracy*, *precision*, *recall*, *F1-score*, serta *Stratified 5-Fold Cross Validation*.
4. Mensimulasikan agregasi hasil klasifikasi menjadi **Indeks Sentimen Reputasi *Merchant*** pada LaQris.

---

## Struktur Repositori

```text
laqris-qris-sentiment-naive-bayes/
├── dataset/
│   ├── data_latih_80persen.csv                 # 3.426 sampel data latih (1.142 per kelas)
│   └── data_uji_komentar_pendek_20persen.csv   # 858 sampel data uji komentar pendek (286 per kelas)
├── demo_app/                                   # Aplikasi web demo lokal (Python stdlib + Scikit-learn)
│   ├── app.py                                  # Server HTTP lokal & endpoint prediksi Multinomial NB
│   ├── index.html                              # Antarmuka smartphone LaQris & panel analisis akademik
│   └── run_demo.bat                            # Pintasan menjalankan demo di Windows
├── assets/                                     # 7 grafik asli notebook (*_ipynb.png) & 2 tangkapan layar demo
│   ├── distribusi_dataset_80_20_ipynb.png            # Visualisasi pembagian dataset 80:20
│   ├── likelihood_kata_kunci_ipynb.png               # Visualisasi likelihood P(w|C) kata kunci dominan
│   ├── confusion_matrix_bow_ipynb.png                # Confusion Matrix BoW + Multinomial NB
│   ├── confusion_matrix_tfidf_ipynb.png              # Confusion Matrix TF-IDF + Multinomial NB
│   ├── perbandingan_bow_tfidf_cv_ipynb.png           # Perbandingan metrik uji vs 5-Fold CV
│   ├── recall_per_kelas_ipynb.png                    # Perbandingan recall per kelas BoW vs TF-IDF
│   ├── simulasi_reputasi_merchant_ipynb.png          # Grafik simulasi Indeks Sentimen Reputasi LaQris
│   ├── demo_aplikasi_form.png                        # Tangkapan layar tampilan form smartphone LaQris
│   └── demo_aplikasi_prediksi.png                    # Tangkapan layar hasil prediksi & rincian Teorema Bayes
├── klasifikasi_sentimen_qris_naive_bayes.ipynb # Notebook utama (sudah disertai output eksekusi)
├── requirements.txt                            # Daftar dependensi Python
├── .gitignore
└── README.md
```

---

## Dataset (Seimbang 80 : 20)

Dataset merupakan **dataset sintetis** *feedback* pengguna QRIS statis berjumlah **4.284 sampel** yang telah diseimbangkan tepat **1.428 sampel per kelas** (`POSITIVE`, `NEUTRAL`, `NEGATIVE`). Pembagian dilakukan dengan proporsi **80% data latih : 20% data uji**:

| Kelas Sentimen | Data Latih (`80%`) | Data Uji (`20%`) | Total |
| :--- | :---: | :---: | :---: |
| **`POSITIVE`** | 1.142 | 286 | 1.428 |
| **`NEUTRAL`** | 1.142 | 286 | 1.428 |
| **`NEGATIVE`** | 1.142 | 286 | 1.428 |
| **Jumlah** | **3.426** | **858** | **4.284** |

- **Data Latih (`dataset/data_latih_80persen.csv`):** 3.426 sampel berupa kalimat detail yang memuat skenario transaksi, nama *merchant*, dan aplikasi pembayaran.
- **Data Uji (`dataset/data_uji_komentar_pendek_20persen.csv`):** 858 sampel komentar pendek bervariasi (`SHORT-POS`, `SHORT-NEU`, `SHORT-NEG`). Perbedaan gaya bahasa ini sengaja dirancang untuk menguji **kemampuan generalisasi model** dan mencegah *overfitting*.

![Distribusi Dataset Seimbang 80:20](assets/distribusi_dataset_80_20_ipynb.png)

---

## Metodologi & Alur Sistem

```text
Load Dataset (80:20)
   → Pra-pemrosesan Teks (Case Folding, Cleaning, Tokenisasi, Stopword Removal)
   → Ekstraksi Fitur (Skenario 1: BoW  |  Skenario 2: TF-IDF)
   → Pelatihan Multinomial Naïve Bayes (Laplace Smoothing, α = 1,0)
   → Evaluasi (Confusion Matrix 3×3, Accuracy, Precision, Recall, Macro F1, 5-Fold CV)
   → Simulasi Prediksi & Indeks Sentimen Reputasi Merchant LaQris
```

### 1. Pra-pemrosesan Teks
| Kelas & ID | Teks Asli (Ringkasan) | Perubahan Token | Hasil Akhir (`clean_text`) |
| :--- | :--- | :---: | :--- |
| **`POSITIVE`** (`FB-07191`) | Proses pembayaran QRIS statis berlangsung sangat cepat tanpa kendala apapun di pintu masuk toko Soto Ayam Lamongan Cak Har... aplikasi LinkAja. | `30 → 27` | `proses pembayaran qris statis berlangsung sangat cepat tanpa kendala apapun pintu masuk toko soto ayam lamongan cak har ... aplikasi linkaja` |
| **`NEUTRAL`** (`FB-07670`) | Saya tadi bayar belanjaan pakai barcode QRIS tapi lupa melihat detail layarnya karena terburu-buru pergi, tolong bantu verifikasi... | `23 → 19` | `tadi bayar belanjaan pakai barcode qris lupa melihat detail layarnya terburu buru pergi tolong bantu verifikasi apakah transaksi aman` |
| **`NEGATIVE`** (`FB-03202`) | Kenapa bayar pakai QRIS di Martabak Bangka 88 ada biaya ekstra? Bukannya merchant dilarang membebankan biaya transaksi kepada pembeli? | `18 → 16` | `kenapa bayar pakai qris martabak bangka biaya ekstra bukannya merchant dilarang membebankan biaya transaksi kepada pembeli` |

> **Catatan:** Kata negasi dan penanda sentimen (`tidak`, `bukan`, `belum`, `jangan`, `gagal`) tidak dimasukkan ke daftar *stopword* (64 kata) sehingga tetap dipertahankan.

### 2. Ekstraksi Fitur (`|V| = 542` kata unik)
Vectorizer hanya di-*fit* pada data latih untuk mencegah *data leakage*, menghasilkan matriks berukuran **`3.426 × 542`** (latih) dan **`858 × 542`** (uji).

| Dokumen (Data Latih) | `"qris"` (BoW / TF-IDF) | `"lancar"` (BoW / TF-IDF) | `"lupa"` (BoW / TF-IDF) |
| :--- | :---: | :---: | :---: |
| `Doc-1 (POSITIVE)` | `2 / 0,1059` | `0 / 0,0000` | `0 / 0,0000` |
| `Doc-2 (NEUTRAL)` | `1 / 0,0666` | `0 / 0,0000` | `1 / 0,2840` |
| `Doc-3 (NEUTRAL)` | `1 / 0,0666` | `0 / 0,0000` | `1 / 0,2840` |
| `Doc-4 (POSITIVE)` | `2 / 0,1430` | `1 / 0,2790` | `0 / 0,0000` |
| `Doc-5 (POSITIVE)` | `2 / 0,1375` | `1 / 0,2683` | `0 / 0,0000` |

### 3. Pelatihan Multinomial Naïve Bayes ($\alpha = 1,0$)
- **Probabilitas Awal (*Prior*):** $P(C) = \frac{1.142}{3.426} = 0,3333$ (seragam untuk ketiga kelas).
- **Parameter *Laplace Smoothing* ($N_C + \alpha|V|$, $|V| = 542$):**
  - `NEGATIVE`: $20.978 + 542 = 21.520$
  - `NEUTRAL`: $24.400 + 542 = 24.942$
  - `POSITIVE`: $25.000 + 542 = 25.542$

![Likelihood P(w|C) Kata Kunci Dominan](assets/likelihood_kata_kunci_ipynb.png)

**Contoh *Trace* Perhitungan Teorema Bayes (`SHORT-NEG-142`):**
> `clean_text`: `"mencurigakan scan qris toko berkah malah mengarah wallet pribadi"` (Label Aktual: **`NEGATIVE`**)

| Kelas (`C`) | $\log P(Y \mid C)$ | $\log P(C)$ | Skor Log | Posterior $P(C \mid Y)$ |
| :--- | :---: | :---: | :---: | :---: |
| **`NEGATIVE`** | `-36,3008` | `-1,0986` | **`-37,3994`** | **`100,00%`** |
| `NEUTRAL` | `-49,6859` | `-1,0986` | `-50,7845` | `0,00%` |
| `POSITIVE` | `-49,1115` | `-1,0986` | `-50,2102` | `0,00%` |

---

## Hasil Pengujian & Perbandingan

> **Catatan Autentisitas Gambar:** Seluruh 7 gambar grafik evaluasi (`*_ipynb.png`) pada `README.md` ini dan di folder `assets/` merupakan **output asli yang dihasilkan langsung oleh `klasifikasi_sentimen_qris_naive_bayes.ipynb`** (`plt.savefig(...)`, tanpa editan eksternal). Ketika notebook dijalankan ulang (*Run All*), seluruh grafik tersebut akan ter-generate ulang secara identik. Adapun dua gambar `demo_aplikasi_*.png` merupakan tangkapan layar asli dari aplikasi web demo lokal (`demo_app/`).

### Skenario 1 — Bag of Words (BoW) + Multinomial Naïve Bayes
- **Accuracy:** **`81,12%`** (`696` benar, `162` salah dari `858` data uji)
- **Macro Avg:** Precision **`0,8235`** · Recall **`0,8112`** · F1-Score **`0,8109`**

| Kelas | TP | FP | FN | TN | Precision | Recall | F1-Score | Support |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: |
| `POSITIVE` | 216 | 57 | 70 | 515 | 0,7912 | 0,7552 | 0,7728 | 286 |
| `NEUTRAL` | 215 | 16 | 71 | 556 | 0,9307 | 0,7517 | 0,8317 | 286 |
| `NEGATIVE` | 265 | 89 | 21 | 483 | 0,7486 | 0,9266 | 0,8281 | 286 |

![Confusion Matrix BoW + Multinomial NB](assets/confusion_matrix_bow_ipynb.png)

### Skenario 2 — TF-IDF + Multinomial Naïve Bayes
- **Accuracy:** **`82,05%`** (`704` benar, `154` salah dari `858` data uji — **`+8` prediksi benar dibanding BoW**)
- **Macro Avg:** Precision **`0,8344`** · Recall **`0,8205`** · F1-Score **`0,8208`**

| Kelas | TP | FP | FN | TN | Precision | Recall | F1-Score | Support |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: |
| `POSITIVE` | 232 | 65 | 54 | 507 | 0,7811 | 0,8112 | 0,7959 | 286 |
| `NEUTRAL` | 212 | 10 | 74 | 562 | 0,9550 | 0,7413 | 0,8346 | 286 |
| `NEGATIVE` | 260 | 79 | 26 | 493 | 0,7670 | 0,9091 | 0,8320 | 286 |

![Confusion Matrix TF-IDF + Multinomial NB](assets/confusion_matrix_tfidf_ipynb.png)

### Ringkasan Perbandingan BoW vs TF-IDF & 5-Fold Cross Validation

| Metrik | BoW + MNB | TF-IDF + MNB |
| :--- | :---: | :---: |
| **Accuracy (Data Uji)** | `0,8112` (`81,12%`) | **`0,8205` (`82,05%`)** |
| **Macro Precision (Data Uji)** | `0,8235` | **`0,8344`** |
| **Macro Recall (Data Uji)** | `0,8112` | **`0,8205`** |
| **Macro F1-Score (Data Uji)** | `0,8109` | **`0,8208`** |
| **Macro F1 5-Fold CV (Data Latih)** | `1,0000` | `1,0000` |

![Perbandingan Kinerja BoW vs TF-IDF dan 5-Fold CV](assets/perbandingan_bow_tfidf_cv_ipynb.png)

![Perbandingan Recall per Kelas BoW vs TF-IDF](assets/recall_per_kelas_ipynb.png)

> **Temuan Utama:**
> 1. **TF-IDF unggul tipis** di seluruh metrik data uji (`+0,93` poin % *accuracy*, `+0,0099` *macro F1*) terutama karena peningkatan *recall* kelas `POSITIVE` dari `75,52%` menjadi `81,12%` (`+5,60` poin %).
> 2. **Gap 5-Fold CV (~18 poin):** Skor CV `1,0000` pada data latih dibanding `0,81–0,82` pada data uji komentar pendek menunjukkan bahwa data latih sintetis sangat teratur, sehingga pengujian pada komentar pendek lebih mencerminkan kemampuan generalisasi nyata.

---

## Analisis Kesalahan (*Error Analysis*)

Contoh 5 komentar pendek yang salah diprediksi oleh model **BoW + MNB** (dari `162` kesalahan):

| ID | Teks Feedback (Data Uji) | Label Asli | Prediksi | Penyebab Utama |
| :--- | :--- | :---: | :---: | :--- |
| `SHORT-NEU-095` | Antrean ramai jadi tidak sempat periksa nama penerima QRIS. | `NEUTRAL` | `NEGATIVE` | Kata `tidak` & `nama` dominan di keluhan |
| `SHORT-NEU-042` | Saya kurang memperhatikan nama merchant pas scan QRIS di Bakso Pak Kumis. | `NEUTRAL` | `NEGATIVE` | Kata `kurang` & `nama merchant` |
| `SHORT-NEG-051` | Kasir Apotek Sehat minta biaya tambahan Rp2.000 kalau bayar QRIS. | `NEGATIVE` | `POSITIVE` | Kata `kasir` sering muncul pada kelas positif |
| `SHORT-POS-199` | Mantap, nama merchant di layar cocok dengan plang Bakso Pak Kumis. | `POSITIVE` | `NEGATIVE` | Asumsi *unigram* gagal bedakan `nama cocok` vs `nama beda` |
| `SHORT-NEU-180` | Aplikasi langsung saya tutup setelah bayar, belum sempat lihat nama toko. | `NEUTRAL` | `POSITIVE` | Kata `langsung` & `bayar` dominan di kelas positif |

---

## Simulasi Pemanfaatan pada Sistem LaQris

### 1. Prediksi Feedback Baru (Model BoW + MNB)
| Feedback Baru | Prediksi | Probabilitas Posterior |
| :--- | :---: | :---: |
| *"Transaksi QRIS lancar jaya, nama merchant sesuai dengan plang toko dan kasir ramah."* | **`POSITIVE`** | `94,23%` |
| *"Hati-hati stiker QRIS di kasir ditempel stiker palsu, nama penerima beda jauh!"* | **`NEGATIVE`** | `100,00%` |
| *"Tadi sudah scan tapi saya lupa lihat detail konfirmasi pembayarannya, tolong dicek ya."* | **`NEUTRAL`** | `100,00%` |

### 2. Indeks Sentimen Reputasi Merchant
$$\text{Indeks Sentimen} = \frac{n_{\text{positif}} + 0{,}5 \times n_{\text{netral}}}{n_{\text{total}}} \times 100\%$$

Ambang status heuristik:
- `≥ 75%` → **`TERPERCAYA (AMAN)`**
- `45% – < 75%` → **`PERLU PENINJAUAN`**
- `< 45%` → **`BERISIKO TINGGI (WASPADA)`**

![Simulasi Indeks Sentimen Reputasi Merchant LaQris](assets/simulasi_reputasi_merchant_ipynb.png)

> Indeks ini berfungsi sebagai **salah satu sinyal pendukung evaluasi reputasi *merchant*** pada LaQris, bukan satu-satunya penentu keputusan pemblokiran.

---

## Demo Aplikasi Web Lokal (`demo_app/`)

Untuk mempermudah demonstrasi saat presentasi tugas besar, repositori ini menyediakan aplikasi web interaktif lokal pada folder **`demo_app/`** yang menjalankan model **Multinomial Naïve Bayes (`α = 1,0`)** murni menggunakan *library* standar Python (`ThreadingHTTPServer`) dan `scikit-learn` (tanpa instalasi *framework* web tambahan dan tanpa IndoBERT).

### Fitur Utama Demo
- **Replika Layar Smartphone LaQris:** Mengadaptasi tampilan halaman *feedback* LaQris asli (`Berikan Feedback` → `Hasil Analisis`), dilengkapi pilihan *merchant*, detail transaksi (NMID, kota, ID transaksi, status validitas), kolom ulasan, dan skenario uji cepat di luar bingkai layar ponsel.
- **Panel Analisis Akademik:** Menyajikan perbandingan probabilitas posterior **TF-IDF + MNB** vs **BoW + MNB**, interpretasi singkat, tabel tahapan pra-pemrosesan (*case folding*, *cleaning*, tokenisasi, *stopword removal*), tabel rincian perhitungan Teorema Bayes (`log P(Y|C)`, `log P(C)`, skor log total, posterior), serta daftar kata kunci yang cocok pada kosakata data latih.
- **Tab Evaluasi & Reputasi Merchant:** Menampilkan metrik pengujian 858 data uji, *Confusion Matrix* 3×3 kedua model, serta simulasi pembaruan langsung **Indeks Sentimen Reputasi Merchant** beserta riwayat ulasan dan tombol reset simulasi.
- **Deteksi Otomatis Lokasi Dataset:** `demo_app/app.py` otomatis membaca dataset dari `dataset/data_latih_80persen.csv` dan `dataset/data_uji_komentar_pendek_20persen.csv` (maupun `qris_train_80pct.csv` dan `qris_test_short_20pct.csv` apabila dijalankan dari folder tugas lokal).

| Tampilan Form Smartphone LaQris | Tampilan Hasil Analisis & Rincian Teorema Bayes |
| :---: | :---: |
| ![Tampilan Form Smartphone LaQris](assets/demo_aplikasi_form.png) | ![Tampilan Hasil Prediksi Demo LaQris](assets/demo_aplikasi_prediksi.png) |

---

## Cara Menjalankan Proyek

### A. Menjalankan Demo Aplikasi Web Lokal (`demo_app/`)
Pastikan dependensi pada `requirements.txt` telah terpasang (`pip install -r requirements.txt`), kemudian jalankan salah satu cara berikut:
```bash
# Menggunakan perintah Python (Linux/macOS/Windows)
python demo_app/app.py
```
Atau pada Windows, klik dua kali berkas **`demo_app/run_demo.bat`**. Server akan memilih port lokal yang tersedia secara otomatis (utama: **`http://127.0.0.1:5055`**) dan membuka browser.

### B. Menjalankan di Lokal (Jupyter / VS Code)
```bash
git clone https://github.com/just-naumi/laqris-qris-sentiment-naive-bayes.git
cd laqris-qris-sentiment-naive-bayes
pip install -r requirements.txt
jupyter notebook klasifikasi_sentimen_qris_naive_bayes.ipynb
```
Setelah terbuka, klik **Run All** — notebook akan otomatis membaca dataset dari folder `dataset/`, menampilkan seluruh tabel & grafik inline, serta menyimpan ulang ke-7 grafik PNG ke dalam folder `assets/`.

### C. Menjalankan di Google Colab
1. Upload `klasifikasi_sentimen_qris_naive_bayes.ipynb` ke Google Colab.
2. Buat folder `dataset/` pada panel Files Colab, lalu upload `data_latih_80persen.csv` dan `data_uji_komentar_pendek_20persen.csv` ke dalamnya.
3. Pilih menu **Runtime → Run all**.

---

## Keterbatasan & Saran Pengembangan

- **Keterbatasan:** Dataset bersifat sintetis, pra-pemrosesan belum memakai *stemming* atau normalisasi kata tidak baku (*slang/typo*), fitur masih terbatas pada *unigram*, dan simulasi reputasi masih menggunakan BoW dengan ambang batas heuristik.
- **Saran selanjutnya:** Menguji pada data *feedback* QRIS riil, menambahkan *stemming* (Sastrawi) & normalisasi teks, mengeksplorasi fitur *N-grams* (bigram/trigram), menjadikan **TF-IDF** sebagai model default simulasi, serta membandingkan dengan *Logistic Regression*, *SVM*, atau *IndoBERT*.

---

## Referensi Utama

1. Bank Indonesia, *"Quick Response Code Indonesian Standard (QRIS)"*, [Online].
2. P. Widyantara *et al.*, *"Analisis Sentimen pada Teks Berbahasa Bali Menggunakan Metode Multinomial Naive Bayes dengan TF-IDF dan BoW"*, JNATIA, vol. 2, no. 1, 2023.
3. A. Gerliandeva, Y. Chrisnanto, dan H. Ashaury, *"Optimasi Klasifikasi Sentimen pada Komentar Online menggunakan Multinomial Naïve Bayes dan Ekstraksi Fitur TF-IDF serta N-grams"*, Jurnal Pekommas, vol. 9, no. 2, 2024.
4. A. McCallum dan K. Nigam, *"A Comparison of Event Models for Naive Bayes Text Classification"*, AAAI-98 Workshop, 1998.
5. Scikit-learn Documentation (`CountVectorizer`, `TfidfVectorizer`, `MultinomialNB`, dan `metrics`).
6. S. Bird, E. Klein, dan E. Loper, *Natural Language Processing with Python*, O'Reilly Media, 2009.
