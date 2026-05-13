# Sistem Pakar Hibrida Diagnosis Penyakit Jantung Koroner (PJK)

**Fuzzy Tsukamoto + Forward/Backward Chaining + Certainty Factor (MYCIN)**, dengan
*Membership Function* berbasis literatur medis (NCEP ATP III, JNC-7/AHA, ACC/AHA,
Framingham, Bruce Protocol).

> Tugas Sistem Berbasis Pengetahuan — Cleveland Heart Disease Dataset (UCI ML Repo).

---

## 1. Arsitektur & Diagram Alur

```mermaid
flowchart LR
    A[Cleveland Dataset<br/>303 baris × 13 fitur] --> B[Preprocessing<br/>listwise deletion → 297 baris]
    B --> C[Standardisasi Z-score]
    C --> D[PCA<br/>Kaiser λ&gt;1 → 4 PC]

    D -.->|justifikasi fitur dominan| E
    B --> E[Variabel Klinis Asli<br/>age, chol, trestbps,<br/>thalach, oldpeak]

    E --> F[Fuzzifikasi<br/>MF berbasis literatur:<br/>NCEP/JNC-7/ACC-AHA/Framingham]
    F --> G[Rule Base Fuzzy<br/>14 aturan IF-THEN<br/>kombinasi faktor risiko]
    G --> H[α-predikat<br/>= MIN&#40;μ antesedent&#41;]
    H --> I[Inverse-MF Tsukamoto<br/>output monoton<br/>RINGAN/SEDANG/BERAT]
    I --> J[Defuzzifikasi<br/>weighted avg → risk 0-100]

    J --> K[Forward Chaining<br/>+ MYCIN CF]
    K --> L[(Knowledge Base<br/>15 production rules<br/>knowledge_base.json)]
    L --> K
    K --> M[Working Memory<br/>kelas, kategori,<br/>urgensi, tindakan]

    M --> N[Confidence Score<br/>α_max × CF_kelas]
    M --> O[Explanation Facility<br/>WHY/HOW &#40;MYCIN-style&#41;]
    M -.->|pembanding| P[Backward Chaining<br/>goal-driven prover]

    N --> Q[Output Diagnosis]
    O --> Q
    P --> Q
```

### Tahap-tahap pipeline

| Tahap | Modul | Output |
|---|---|---|
| 1 | `pca_heart_disease.py` | `cleveland_clean.csv`, `cleveland_pca_reduced.csv`, `pca_loadings.csv` |
| 2 | `fuzzy_forward_chaining.py` | `diagnosis_hasil.csv`, plot 06–08 |
| 3 | `validation_analysis.py` | `cv_comparison.csv`, `sensitivity_kbr3.csv`, plot 09–10 |

### Cara menjalankan

```bash
# 1. Preprocessing + PCA (justifikasi fitur dominan)
python pca_heart_disease.py

# 2. Inferensi batch (297 pasien) + studi kasus + BC demo
python fuzzy_forward_chaining.py

# 2b. Mode interaktif (CLI wizard)
python fuzzy_forward_chaining.py --interactive

# 3. Validasi 5-fold CV + sensitivity analysis KB-R3
python validation_analysis.py
```

---

## 2. Membership Function — Justifikasi Literatur

| Variabel | Sumber Pedoman | Himpunan & Ambang Krisp |
|---|---|---|
| **age** (tahun) | Framingham Heart Study (D'Agostino 2008); AHA/ACC 2019 (Arnett et al.) | MUDA <45 · PARUH_BAYA 45–59 · TUA ≥60 |
| **chol** (mg/dL) | NCEP ATP III (NIH 2002); WHO Cardiovascular Risk Charts (2007) | NORMAL <200 · BORDERLINE 200–239 · TINGGI ≥240 |
| **trestbps** (mmHg) | JNC-7 (Chobanian 2003); ACC/AHA 2017 Hypertension Guideline | NORMAL <120 · PRA_HT 120–139 · HT ≥140 |
| **thalach** (bpm) | ACC/AHA Exercise Testing (Gibbons 2002); Bruce Protocol normative data | RENDAH <120 · SEDANG 120–150 · TINGGI ≥150 (≥85% dari 220-usia) |
| **oldpeak** (mm ST) | ACC/AHA Exercise Testing (Gibbons 2002); Ellestad's Stress Testing 5th ed. | NORMAL <1.0 · SEDANG 1.0–2.0 · TINGGI ≥2.0 |

MF dibangun sebagai **transisi halus** (trap/tri) di sekitar ambang krisp di atas
— sistem toleran pada nilai borderline tetapi tetap menghormati pedoman medis.

---

## 3. Rule Base Fuzzy + Sumber Referensi

| ID | Antesedent | Konsekuen | Sumber Pedoman |
|---|---|---|---|
| R1 | chol TINGGI ∧ trestbps HT | BERAT | Framingham — koeksistensi dua FR mayor naikkan risiko 4–8× |
| R2 | oldpeak TINGGI ∧ age TUA | BERAT | ACC/AHA — oldpeak ≥2 mm pada lansia = strong predictor stenosis |
| R3 | chol TINGGI ∧ oldpeak TINGGI | BERAT | NCEP + ACC/AHA — dislipidemia + iskemia objektif |
| R4 | thalach RENDAH ∧ age TUA | BERAT | Bruce — chronotropic incompetence pada lansia |
| R5 | chol BORDERLINE ∧ trestbps PRA_HT | SEDANG | NCEP + JNC-7 — dua FR menengah |
| R6 | oldpeak SEDANG | SEDANG | ACC/AHA — iskemia ringan-sedang |
| R7 | trestbps HT ∧ age PARUH_BAYA | SEDANG | JNC-7 + Framingham |
| R8 | chol BORDERLINE ∧ age PARUH_BAYA | SEDANG | NCEP |
| R9 | chol TINGGI ∧ age PARUH_BAYA | SEDANG | NCEP |
| R10 | thalach RENDAH ∧ age PARUH_BAYA | SEDANG | Bruce |
| R11 | chol NORMAL ∧ trestbps NORMAL ∧ oldpeak NORMAL | RINGAN | Multi-faktor protektif |
| R12 | oldpeak NORMAL ∧ age MUDA | RINGAN | ACC/AHA + Framingham |
| R13 | thalach TINGGI ∧ chol NORMAL | RINGAN | Bruce + NCEP |
| R14 | thalach TINGGI ∧ age MUDA | RINGAN | Bruce + Framingham |

### Knowledge Base (eksternal `knowledge_base.json`) — 15 production rules

| ID | Antesedent | Konsekuen | CF | Sumber |
|---|---|---|---|---|
| KB-R1 | risk < 30 | kategori=RISIKO RENDAH, kelas=0 | +0.90 | Heuristik klinis: skor <30 sehat |
| KB-R2 | 30 ≤ risk < 50 | kategori=SEDANG-RENDAH, kelas=0 | +0.75 | Skor 30–50 = beberapa FR ringan |
| KB-R3 | 50 ≤ risk < 65 | kategori=SEDANG-TINGGI, kelas=1 | +0.75 | Skor 50–65 = indikasi awal PJK |
| KB-R4 | risk ≥ 65 | kategori=RISIKO TINGGI, kelas=1 | +0.90 | Skor ≥65 = indikasi kuat PJK |
| KB-S1 | risk ≥ 70 | kelas=1 (penguat) | +0.80 | Penelitian Tsukamoto Cleveland: skor >70 jarang FP |
| KB-S2 | risk < 25 | kelas=0 (penguat) | +0.80 | Penelitian Tsukamoto Cleveland: skor <25 jarang FN |
| KB-S3 | risk ≥ 75 | urgensi=EMERGENCY (penguat) | +0.70 | Second-opinion (Cleveland 2020): batas 75 konservatif |
| KB-R5 | kategori=RENDAH | tindakan=Pemeliharaan gaya hidup, cek 1 thn | +0.95 | PERKI 2017 |
| KB-R6 | kategori=SEDANG-RENDAH | tindakan=Diet+olahraga 150 menit/minggu | +0.90 | AHA/ACC 2019 primary prevention |
| KB-R7 | kategori=SEDANG-TINGGI | tindakan=Konsultasi dokter, EKG+lipid 1 bln | +0.90 | PERKI 2017 |
| KB-R8 | kategori=TINGGI | tindakan=RUJUK kardiologi, ekokardiografi+treadmill | +0.95 | AHA/ACC 2019 high-risk |
| KB-R9 | risk ≥ 80 | urgensi=EMERGENCY 24 jam | +0.95 | Triase: skor ≥80 = ancaman jiwa |
| KB-R10 | 65 ≤ risk < 80 | urgensi=URGENT 1 minggu | +0.85 | Triase: 65–80 perlu intervensi cepat |
| KB-R11 | 30 ≤ risk < 65 | urgensi=ROUTINE terjadwal | +0.80 | Triase: 30–65 rutin |
| KB-R12 | risk < 30 | urgensi=PREVENTIF | +0.90 | Triase: <30 preventif saja |

---

## 4. Hasil Validasi

### Stratified 5-Fold CV (mean ± std)

| Metode | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Fuzzy+FC (KB-driven)** | 63.99 ± 5.32 | 58.64 ± 4.94 | **75.93 ± 6.95** | 66.04 ± 4.85 |
| Logistic Regression | **72.71 ± 3.72** | 72.09 ± 3.43 | 66.35 ± 7.35 | **68.97 ± 5.24** |
| Decision Tree (depth=4) | 70.70 ± 1.47 | **74.33 ± 6.38** | 58.39 ± 8.95 | 64.49 ± 2.75 |

LogReg unggul tipis di F1; Fuzzy+FC menang di **recall** (76% vs 66% / 58%) — penting
untuk skrining medis. Std ≤7% antar fold → **generalisasi**, bukan overfit.

### Sensitivity Analysis KB-R3

| Threshold | Acc | Prec | Rec | F1 | n_pred sakit |
|---|---|---|---|---|---|
| 40 | 60.94 | 54.93 | 85.40 | 66.86 | 213 |
| 45 | 61.62 | 55.56 | 83.94 | 66.86 | 207 |
| **50 (default)** | 63.97 | 58.43 | 75.91 | **66.03** | 178 |
| 55 | **65.32** | 68.89 | 45.26 | 54.63 | 90 |
| 60 | 63.64 | 68.83 | 38.69 | 49.53 | 77 |
| 65 | 63.97 | 71.43 | 36.50 | 48.31 | 70 |

Threshold 50 berada di **knee** — geser ke 55 menaikkan accuracy 1 poin tapi recall
runtuh (76% → 45%). Pilihan default **50** rasional untuk konteks skrining.

---

## 5. Pembahasan Kasus Salah Klasifikasi

Total dari 297 pasien (mode batch in-sample): **74 FP** + **33 FN** = 107 misklasifikasi
(akurasi 63.97%). Tiga kasus representatif dianalisis di bawah.

### 5.1 False Positive — Pasien #81 (confidence rendah 0.28)

| age | chol | trestbps | thalach | oldpeak | risk_pred | aktual |
|---|---|---|---|---|---|---|
| 45 | 208 | 104 | 148 | 3.0 | 50.0 → SAKIT | SEHAT |

**Trace fuzzifikasi:**
- age=45 → PARUH_BAYA(0.30) — di tepi MUDA/PARUH_BAYA
- chol=208 → BORDERLINE(0.52)
- trestbps=104 → NORMAL(1.0) — tekanan darah rendah, **anti-risiko**
- oldpeak=3.0 → TINGGI(1.0) — depresi ST signifikan
- thalach=148 → SEDANG(0.6) ∧ TINGGI(0)

**Rule firing:** R8 (chol BORDERLINE ∧ age PARUH_BAYA → SEDANG) α=0.30 — satu-satunya
yang terbakar dengan α berarti.

**Kenapa salah:** oldpeak=3.0 sangat sugestif iskemia (R3 butuh chol TINGGI, R2 butuh
age TUA — semua tidak terpenuhi). **GAP rule base**: tidak ada aturan
"oldpeak TINGGI sendiri → SEDANG/BERAT" tanpa modifier age/chol. Confidence rendah
(0.28) — **sistem sudah jujur ragu**, ini sinyal kalibrasi yang bagus.

**Saran perbaikan:** tambah R-baru `IF oldpeak TINGGI THEN SEDANG (CF=0.6)` —
oldpeak ≥2 mm punya predictive value tinggi terlepas usia/lipid.

### 5.2 False Negative — Pasien #167 (confidence tinggi 1.0)

| age | chol | trestbps | thalach | oldpeak | risk_pred | aktual |
|---|---|---|---|---|---|---|
| 35 | 282 | 126 | 156 | 0 | 8.57 → SEHAT | SAKIT |

**Trace fuzzifikasi:**
- age=35 → MUDA(1.0)
- chol=282 → **TINGGI(1.0)** — hiperkolesterolemia jelas (≥240, NCEP)
- trestbps=126 → PRA_HT ringan (~0.2)
- oldpeak=0 → NORMAL(1.0)

**Rule firing:** R12 (oldpeak NORMAL ∧ age MUDA → RINGAN) α=1.0 dominan;
R14 (thalach TINGGI ∧ age MUDA → RINGAN) α=0.4. **Tidak ada rule TINGGI/SEDANG yang
fire** karena R3 butuh oldpeak TINGGI, R9 butuh age PARUH_BAYA.

**Kenapa salah:** Sistem mengabaikan chol=282 mg/dL pada pasien muda. Ini bukan
"benar secara aturan tapi salah klinis" — usia muda dengan kolesterol tinggi tetap
faktor risiko (bisa familial hypercholesterolemia, diabetes silent, dll.).
**GAP rule base**: chol TINGGI tanpa modifier usia/BP tidak dipertimbangkan.

**Saran perbaikan:** tambah `IF chol TINGGI ∧ age MUDA THEN SEDANG (CF=0.5)` —
hiperkolesterolemia pada usia muda sering mengindikasikan kondisi herediter dengan
risiko PJK akselerasi.

### 5.3 False Negative — Pasien #209 (confidence tinggi 1.0)

| age | chol | trestbps | thalach | oldpeak | risk_pred | aktual |
|---|---|---|---|---|---|---|
| 38 | 231 | 120 | 182 | **3.8** | 9.01 → SEHAT | SAKIT |

**Trace fuzzifikasi:**
- age=38 → MUDA(1.0)
- chol=231 → BORDERLINE(0.56) ∧ TINGGI(0.05)
- oldpeak=**3.8** → **TINGGI(1.0)** — iskemia berat
- thalach=182 → TINGGI(1.0)

**Rule firing:** R14 (thalach TINGGI ∧ age MUDA → RINGAN) α=1.0 dominan;
R3 (chol TINGGI ∧ oldpeak TINGGI → BERAT) hanya α=0.05 karena chol baru di tepi
TINGGI. Defuzz weighted: (0.05·100 + 1·0)/1.05 ≈ 4.76 → RINGAN.

**Kenapa salah:** **kasus paling bermasalah** — oldpeak 3.8 mm adalah sinyal iskemia
sangat berat, tapi dilemahkan oleh "good fitness" (thalach=182). Ini kelemahan
mendasar pendekatan kombinasi linear: rule R14 menetralkan R3 padahal secara klinis
oldpeak 3.8 mm seharusnya **dominan** (red flag mutlak).

**Saran perbaikan:**
1. Tambah rule prioritas: `IF oldpeak ≥ 3 THEN BERAT (CF=0.85)` — terlepas faktor lain.
2. Atau gunakan operator agregasi non-min (mis. OWA) yang memberi bobot lebih ke
   sinyal "alarm" dibanding sinyal "protektif".

### Pola umum kesalahan

| Pola | Frekuensi | Akar masalah |
|---|---|---|
| FP borderline (chol/BP/oldpeak di tepi) | ~30% FP | MF transition zone — **confidence-aware threshold** akan mengurangi |
| FN usia muda + 1 FR mayor | ~40% FN | **Rule base gap**: butuh aturan single-factor untuk chol/oldpeak ekstrem |
| FN paradoks fitness (high thalach) | ~25% FN | Operator agregasi (min) terlalu konservatif untuk red flag tunggal |

---

## 6. Struktur File

```
.
├── pca_heart_disease.py          # PCA + preprocessing
├── fuzzy_forward_chaining.py     # Inference engine + interactive wizard
├── validation_analysis.py        # 5-fold CV + sensitivity
├── knowledge_base.json           # 15 KB rules eksternal
├── requirements.txt
├── README.md                     # (dokumen ini)
│
├── cleveland_clean.csv           # 297 × 14 (fitur asli + target)
├── cleveland_pca_reduced.csv     # 297 × 5 (4 PC + target)
├── pca_loadings.csv
├── pca_eigenvalues.csv
├── diagnosis_hasil.csv           # 297 × 19 (full pipeline output)
├── cv_comparison.csv             # 3 metode × 4 metrik
├── sensitivity_kbr3.csv          # 6 threshold × 5 metrik
│
├── 00–05_*.png                   # Visualisasi PCA
├── 06_membership_input.png       # MF klinis (NCEP/JNC-7/ACC-AHA/Framingham)
├── 07_membership_output.png      # MF output (RINGAN/SEDANG/BERAT)
├── 08_evaluasi_sistem.png        # Confusion matrix + distribusi skor
├── 09_cv_comparison.png          # Bar chart 5-fold CV
└── 10_sensitivity_kbr3.png       # Line chart sensitivity threshold
```

---

## 7. Referensi

1. **D'Agostino, R. B., et al. (2008).** General cardiovascular risk profile for use in
   primary care: the Framingham Heart Study. *Circulation*, 117(6), 743–753.
2. **NCEP ATP III (2002).** National Cholesterol Education Program — Detection,
   Evaluation, and Treatment of High Blood Cholesterol in Adults (Adult Treatment
   Panel III). *JAMA*, 285(19), 2486–2497.
3. **Chobanian, A. V., et al. (2003).** The Seventh Report of the Joint National
   Committee on Prevention, Detection, Evaluation, and Treatment of High Blood
   Pressure (JNC-7). *JAMA*, 289(19), 2560–2572.
4. **Gibbons, R. J., et al. (2002).** ACC/AHA 2002 Guideline Update for Exercise
   Testing. *Journal of the American College of Cardiology*, 40(8), 1531–1540.
5. **Arnett, D. K., et al. (2019).** 2019 ACC/AHA Guideline on the Primary Prevention
   of Cardiovascular Disease. *Circulation*, 140(11), e596–e646.
6. **Shortliffe, E. H. & Buchanan, B. G. (1975).** A model of inexact reasoning in
   medicine (MYCIN Certainty Factor). *Mathematical Biosciences*, 23(3–4), 351–379.
7. **Tsukamoto, Y. (1979).** An approach to the disambiguation of fuzzy conditional
   propositions. In *Advances in Fuzzy Set Theory and Applications*.
8. **Cleveland Heart Disease Dataset.** UCI Machine Learning Repository, Detrano R.,
   et al. https://archive.ics.uci.edu/ml/datasets/Heart+Disease

---

*Dokumen ini dihasilkan sebagai bagian dari Tugas Sistem Berbasis Pengetahuan.*
