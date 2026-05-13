# -*- coding: utf-8 -*-
"""
Sistem Pakar Hibrida: Fuzzy Tsukamoto + Forward Chaining + MYCIN-CF
Diagnosis Penyakit Jantung Koroner (PJK) dari hasil PCA Cleveland Dataset.

Arsitektur (Knowledge Engineering):
    INFERENCE ENGINE  →  fuzzy_forward_chaining.py  (file ini)
    KNOWLEDGE BASE    →  knowledge_base.json        (eksternal, dapat diedit pakar)
    WORKING MEMORY    →  dict in-memory + trace explanation (WHY/HOW)
    UNCERTAINTY       →  Certainty Factor (CF) ala MYCIN

Pipeline:
    PCA (PC1..PC5) → Fuzzy Tsukamoto (inferensi skor risiko)
                  → Forward Chaining + CF combination
                  → Diagnosis + Rekomendasi + Penjelasan (WHY/HOW)

Cara menjalankan:
    1. pastikan sudah menjalankan: python pca_heart_disease.py
       (menghasilkan cleveland_pca_reduced.csv & pca_loadings.csv)
    2. pip install -r requirements.txt
    3. python fuzzy_forward_chaining.py
"""

import sys
import io
import os
import json
import argparse

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

# Mode runtime: --interactive (CLI wizard), --no-batch (skip pipeline 297 pasien),
# --bc-demo (jalankan demo Backward Chaining)
_argparser = argparse.ArgumentParser(add_help=False)
_argparser.add_argument('--interactive', action='store_true',
                        help='Mode interaktif: input gejala via CLI wizard')
_argparser.add_argument('--no-batch', action='store_true',
                        help='Lewati pipeline batch 297 pasien (untuk uji cepat)')
_argparser.add_argument('--bc-demo', action='store_true', default=True,
                        help='Tampilkan demo Backward Chaining (default: ON)')
RUN_MODE, _ = _argparser.parse_known_args()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
sns.set_style('whitegrid')

print('=' * 70)
print('SISTEM PAKAR HIBRIDA: FUZZY TSUKAMOTO + FORWARD CHAINING')
print('Diagnosis Penyakit Jantung Koroner (PJK)')
print('=' * 70)

# =====================================================================
# TAHAP 1: LOAD HASIL PCA
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 1: LOAD HASIL PCA')
print('=' * 70)

PCA_FILE = 'cleveland_pca_reduced.csv'
LOADINGS_FILE = 'pca_loadings.csv'
CLEAN_FILE = 'cleveland_clean.csv'

for f in (PCA_FILE, LOADINGS_FILE, CLEAN_FILE):
    if not os.path.exists(f):
        print(f'\n[ERROR] File "{f}" tidak ditemukan!')
        print('        Jalankan dulu: python pca_heart_disease.py')
        sys.exit(1)

df_pca = pd.read_csv(PCA_FILE)
loadings = pd.read_csv(LOADINGS_FILE, index_col=0)
df_clinical = pd.read_csv(CLEAN_FILE)

pc_columns = [c for c in df_pca.columns if c.startswith('PC')]
n_components = len(pc_columns)

print(f'\nDataset PCA        : {df_pca.shape[0]} pasien × {n_components} PC '
      f'(varians terjelaskan tertinggi)')
print(f'Dataset klinis     : {df_clinical.shape[0]} pasien × '
      f'{df_clinical.shape[1]-1} fitur asli (untuk fuzzifikasi knowledge-driven)')
print(f'\nCatatan arsitektur:')
print(f'  • PCA tetap dipakai sebagai justifikasi awal (mengonfirmasi fitur dominan).')
print(f'  • Fuzzifikasi sekarang KNOWLEDGE-DRIVEN: berbasis ambang klinis')
print(f'    (NCEP ATP III, JNC-7/AHA, ACC/AHA, Framingham), bukan persentil data.')

X_pca = df_pca[pc_columns].values
y_true = df_pca['target'].values

# Sanity check — urutan baris harus identik
assert len(df_pca) == len(df_clinical), \
    'Mismatch: cleveland_pca_reduced.csv vs cleveland_clean.csv. Jalankan ulang pca_heart_disease.py.'

# =====================================================================
# TAHAP 2: DEFINISI MEMBERSHIP FUNCTION — KNOWLEDGE-DRIVEN (LITERATUR MEDIS)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 2: FUZZIFIKASI BERBASIS AMBANG KLINIS (KNOWLEDGE-DRIVEN)')
print('=' * 70)

print('\nIMPROVISASI v2 — JUSTIFIKASI MF BERBASIS LITERATUR MEDIS:')
print('  Pendekatan lama menghitung batas MF dari persentil distribusi data')
print('  (p10/p30/p50/p70/p90) — pragmatis tetapi DATA-DRIVEN dan lemah secara')
print('  knowledge: batas berubah tergantung sampel dan tidak merefleksikan')
print('  ambang klinis yang divalidasi pakar.')
print()
print('  Sistem ini sekarang menggunakan AMBANG KLINIS dari pedoman medis')
print('  internasional (NCEP ATP III, JNC-7/AHA, ACC/AHA, Framingham). Ini')
print('  menggeser sistem dari data-driven → KNOWLEDGE-DRIVEN, sesuai roh SBP:')
print('  pengetahuan pakar dieksplisitkan dalam basis aturan.')

# ---------------------------------------------------------------------
# REFERENSI LITERATUR MEDIS UNTUK TIAP VARIABEL KLINIS
# ---------------------------------------------------------------------
CLINICAL_LITERATURE = {
    'age': {
        'sumber': "Framingham Heart Study (D'Agostino et al., 2008); "
                  "AHA/ACC 2019 Primary Prevention Guideline (Arnett et al.)",
        'rasional': 'Risiko PJK meningkat tajam mulai usia ≥45 thn (pria) dan '
                    '≥55 thn (wanita); usia ≥60-65 termasuk risiko tinggi absolut. '
                    'Transisi MF dirancang di sekitar 45 dan 60 thn.'
    },
    'chol': {
        'sumber': 'NCEP ATP III (NIH, 2002); WHO Cardiovascular Risk Charts (2007)',
        'rasional': 'Total kolesterol serum (mg/dL): <200 = desirable (NORMAL); '
                    '200-239 = borderline high; ≥240 = high. Ambang ini dipakai '
                    'global untuk diagnosis dislipidemia.'
    },
    'trestbps': {
        'sumber': 'JNC-7 (Chobanian et al., 2003); ACC/AHA 2017 Hypertension Guideline',
        'rasional': 'Tekanan darah sistolik istirahat (mmHg): <120 optimal; '
                    '120-139 elevated/prehipertensi; ≥140 hipertensi stadium ≥1. '
                    'HT adalah faktor risiko independen utama PJK.'
    },
    'thalach': {
        'sumber': 'ACC/AHA Exercise Testing Guideline (Gibbons et al., 2002); '
                  'Bruce Protocol normative data',
        'rasional': 'Detak jantung maksimum saat stress test (bpm). Gagal '
                    'mencapai ≥85% prediksi (220-usia) = chronotropic '
                    'incompetence, prediktor PJK. Untuk Cleveland (rerata 54 thn) '
                    'ambang ~120/150 bpm dipakai. Sifat: thalach TINGGI = PROTEKTIF.'
    },
    'oldpeak': {
        'sumber': 'ACC/AHA Exercise Testing Guideline (Gibbons et al., 2002); '
                  "Ellestad's Stress Testing 5th ed.",
        'rasional': 'Depresi segmen ST saat exercise (mm): <1.0 = normal; '
                    '1.0-2.0 horizontal/downsloping = sugestif iskemia; '
                    '≥2.0 = sangat sugestif PJK obstruktif. Magnitudo depresi ST '
                    'berkorelasi dgn derajat stenosis koroner.'
    },
}

print('\n--- Literatur Medis yang Mendasari MF ---')
for var, info in CLINICAL_LITERATURE.items():
    print(f'\n  [{var}]')
    print(f'    Sumber  : {info["sumber"]}')
    print(f'    Rasional: {info["rasional"]}')

# ---------------------------------------------------------------------
# FUNGSI UMUM: Triangular & Trapezoidal MF
# ---------------------------------------------------------------------
def trimf(x, a, b, c):
    """Triangular MF: naik a→b, turun b→c.

    Cabang degenerate:
      • a == b : tidak ada slope kiri → left = 1 untuk x ≥ b, else 0
      • c == b : tidak ada slope kanan → right = 1 untuk x ≤ b, else 0
    """
    if b == a:
        left = 1.0 if x >= b else 0.0
    else:
        left = (x - a) / (b - a)
    if c == b:
        right = 1.0 if x <= b else 0.0
    else:
        right = (c - x) / (c - b)
    return max(0.0, min(left, right))

def trapmf(x, a, b, c, d):
    """Trapezoidal MF: naik a→b, plateau b→c, turun c→d.

    Cabang degenerate:
      • a == b : tidak ada slope kiri (jump dari 0 ke 1 di x=a) → left = 1 utk x ≥ a, else 0
      • c == d : tidak ada slope kanan (jump dari 1 ke 0 di x=d) → right = 1 utk x ≤ c, else 0
    """
    if b == a:
        left = 1.0 if x >= a else 0.0
    else:
        left = (x - a) / (b - a)
    if d == c:
        right = 1.0 if x <= c else 0.0
    else:
        right = (d - x) / (d - c)
    return max(0.0, min(left, 1.0, right))

def fuzzify(x, mf_params):
    """Hitung derajat keanggotaan x pada tiap himpunan fuzzy."""
    result = {}
    for label, params in mf_params.items():
        if params[0] == 'tri':
            result[label] = trimf(x, *params[1:])
        else:
            result[label] = trapmf(x, *params[1:])
    return result

# ---------------------------------------------------------------------
# AMBANG KRISP DARI LITERATUR — sumber utk batas tiap MF
# ---------------------------------------------------------------------
# Ambang dirancang sebagai TRANSISI HALUS di sekitar threshold klinis crisp
# (mis. chol 200/240) sehingga sistem TOLERAN pada nilai di perbatasan
# (ciri khas fuzzy logic) sambil tetap MENGHORMATI ambang medis.
CLINICAL_MF = {
    'age': {
        # Framingham/AHA: muda <45, paruh baya 45-59, tua ≥60
        'MUDA':       ('trap', 0,  0,  40, 50),
        'PARUH_BAYA': ('tri',  42, 52, 62),
        'TUA':        ('trap', 55, 65, 120, 120),
    },
    'chol': {
        # NCEP ATP III: <200 desirable, 200-239 borderline, ≥240 high
        'NORMAL':     ('trap', 0,   0,   190, 210),
        'BORDERLINE': ('tri',  195, 220, 245),
        'TINGGI':     ('trap', 230, 250, 700, 700),
    },
    'trestbps': {
        # JNC-7 / AHA 2017: <120 normal, 120-139 elevated, ≥140 hipertensi
        'NORMAL': ('trap', 0,   0,   115, 125),
        'PRA_HT': ('tri',  118, 130, 142),
        'HT':     ('trap', 135, 145, 250, 250),
    },
    'thalach': {
        # 220-usia rule, ~85% threshold (untuk usia 54: 0.85*166 ≈ 141)
        # Catatan: thalach TINGGI = PROTEKTIF (kapasitas aerob baik)
        'RENDAH': ('trap', 60,  60,  110, 130),
        'SEDANG': ('tri',  120, 140, 160),
        'TINGGI': ('trap', 150, 165, 220, 220),
    },
    'oldpeak': {
        # ACC/AHA: <1mm normal, 1-2mm sugestif iskemia, >2mm sangat sugestif PJK
        'NORMAL': ('trap', -1,  -1,  0.8, 1.2),
        'SEDANG': ('tri',  0.9, 1.5, 2.2),
        'TINGGI': ('trap', 1.8, 2.2, 8,   8),
    },
}

CLINICAL_FEATURES = list(CLINICAL_MF.keys())

print('\n--- Parameter Membership Function Klinis ---')
print(f'{"Variabel":<10} {"Set":<11} {"Tipe":<6} {"Ambang (a,b,c[,d])":<28} Sumber')
print('-' * 95)
for feat in CLINICAL_FEATURES:
    src_short = CLINICAL_LITERATURE[feat]['sumber'].split(';')[0].strip()
    if len(src_short) > 35:
        src_short = src_short[:32] + '...'
    for label, p in CLINICAL_MF[feat].items():
        pts = ', '.join(f'{v:6.1f}' for v in p[1:])
        print(f'  {feat:<8} {label:<11} {p[0]:<6} ({pts})    {src_short}')

# Visualisasi MF klinis pada skala satuan asli + anotasi ambang literatur
feat_xrange = {
    'age': (20, 90), 'chol': (100, 450), 'trestbps': (80, 220),
    'thalach': (60, 220), 'oldpeak': (-0.5, 7),
}
feat_unit = {'age': 'tahun', 'chol': 'mg/dL', 'trestbps': 'mmHg',
             'thalach': 'bpm', 'oldpeak': 'mm'}
# Ambang krispnya untuk garis vertikal anotasi
feat_thresholds = {
    'age': [(45, 'AHA cutoff'), (60, 'Risiko tinggi')],
    'chol': [(200, 'NCEP: borderline'), (240, 'NCEP: high')],
    'trestbps': [(120, 'JNC-7: elevated'), (140, 'JNC-7: hipertensi')],
    'thalach': [(120, '85% pred. (low)'), (150, 'Normal upper')],
    'oldpeak': [(1.0, 'ACC/AHA: iskemia'), (2.0, 'ACC/AHA: signif.')],
}
colors_mf = {
    'MUDA': '#3b82f6', 'NORMAL': '#3b82f6', 'RENDAH': '#3b82f6',
    'PARUH_BAYA': '#fbbf24', 'BORDERLINE': '#fbbf24',
    'PRA_HT': '#fbbf24', 'SEDANG': '#fbbf24',
    'TUA': '#ef4444', 'TINGGI': '#ef4444', 'HT': '#ef4444',
}

n_feat = len(CLINICAL_FEATURES)
fig, axes = plt.subplots(1, n_feat, figsize=(4.5 * n_feat, 4.5))
if n_feat == 1:
    axes = [axes]
for ax, feat in zip(axes, CLINICAL_FEATURES):
    xmin, xmax = feat_xrange[feat]
    xs = np.linspace(xmin, xmax, 400)
    for label in CLINICAL_MF[feat]:
        ys = [fuzzify(x, CLINICAL_MF[feat])[label] for x in xs]
        ax.plot(xs, ys, color=colors_mf.get(label, '#888'), linewidth=2, label=label)
        ax.fill_between(xs, ys, alpha=0.15, color=colors_mf.get(label, '#888'))
    # Anotasi ambang literatur (garis putus-putus)
    for thr, lbl in feat_thresholds[feat]:
        ax.axvline(thr, color='black', linestyle=':', linewidth=1.0, alpha=0.6)
        ax.text(thr, 1.08, str(thr), ha='center', va='bottom',
                fontsize=7, color='black')
    src_short = CLINICAL_LITERATURE[feat]['sumber'].split(';')[0][:35]
    ax.set_title(f'MF Klinis: {feat}\n[{src_short}]',
                 fontweight='bold', fontsize=9)
    ax.set_xlabel(f'{feat} ({feat_unit[feat]})')
    ax.set_ylabel('μ(x)')
    ax.set_ylim(-0.05, 1.20)
    ax.legend(fontsize=8, loc='center right')

plt.tight_layout()
plt.savefig('06_membership_input.png', dpi=150, bbox_inches='tight')
plt.show()
print('\n[✓] MF klinis (knowledge-driven) tersimpan: 06_membership_input.png')
print('    Garis titik vertikal = ambang krisps dari pedoman medis')

# =====================================================================
# TAHAP 3: MEMBERSHIP FUNCTION OUTPUT (RISIKO PJK)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 3: MEMBERSHIP FUNCTION OUTPUT (RISIKO PJK)')
print('=' * 70)

print('\nOutput Tsukamoto = nilai crisp risiko skala 0-100.')
print('Himpunan output dengan MF MONOTON (syarat Tsukamoto):')
print('  • RINGAN  : monoton turun  (0-50)   → semakin kecil nilai = semakin RINGAN')
print('  • SEDANG  : segitiga       (25-75)  → puncak di nilai 50')
print('  • BERAT   : monoton naik   (50-100) → semakin besar nilai = semakin BERAT')

def mf_out_ringan(z):
    if z <= 0:   return 1.0
    if z >= 50:  return 0.0
    return (50 - z) / 50.0

def mf_out_sedang(z):
    if z <= 25 or z >= 75: return 0.0
    if z <= 50:  return (z - 25) / 25.0
    return (75 - z) / 25.0

def mf_out_berat(z):
    if z <= 50:  return 0.0
    if z >= 100: return 1.0
    return (z - 50) / 50.0

# Inverse MF (untuk Tsukamoto: cari z saat μ=α)
def inv_ringan(alpha):  # turun 0→50
    return 50 - 50 * alpha

def inv_sedang(alpha):  # ambil titik tengah (rata kiri-kanan)
    z_left  = 25 + 25 * alpha
    z_right = 75 - 25 * alpha
    return (z_left + z_right) / 2.0

def inv_berat(alpha):   # naik 50→100
    return 50 + 50 * alpha

zs = np.linspace(0, 100, 400)
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(zs, [mf_out_ringan(z) for z in zs], color='#3b82f6', linewidth=2.5, label='RINGAN (turun)')
ax.plot(zs, [mf_out_sedang(z) for z in zs], color='#fbbf24', linewidth=2.5, label='SEDANG (segitiga)')
ax.plot(zs, [mf_out_berat(z)  for z in zs], color='#ef4444', linewidth=2.5, label='BERAT (naik)')
ax.fill_between(zs, [mf_out_ringan(z) for z in zs], alpha=0.15, color='#3b82f6')
ax.fill_between(zs, [mf_out_sedang(z) for z in zs], alpha=0.15, color='#fbbf24')
ax.fill_between(zs, [mf_out_berat(z)  for z in zs], alpha=0.15, color='#ef4444')
ax.set_title('Membership Function Output: Risiko PJK (skala 0-100)\n'
             'Tsukamoto mensyaratkan MF output monoton',
             fontweight='bold')
ax.set_xlabel('Nilai Crisp Risiko (z)')
ax.set_ylabel('μ(z)')
ax.legend(fontsize=10)
ax.set_ylim(-0.05, 1.1)
plt.tight_layout()
plt.savefig('07_membership_output.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] MF output tersimpan: 07_membership_output.png')

# =====================================================================
# TAHAP 4: BASIS ATURAN FUZZY (RULE BASE)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 4: BASIS ATURAN FUZZY')
print('=' * 70)

print('\nAturan dirumuskan berdasarkan KOMBINASI FAKTOR RISIKO PJK yang divalidasi')
print('secara medis. Setiap aturan mereferensikan pedoman klinis sebagai sumber.')
print('Antesedent menggunakan variabel klinis ASLI (bukan PC) → interpretable')
print('langsung oleh dokter dan auditable terhadap pedoman.')

def rule_base(memb):
    """
    Basis aturan fuzzy KNOWLEDGE-DRIVEN — kombinasi faktor risiko klinis.

    memb: dict {feature: {label: μ}}  (mis. memb['chol']['TINGGI'])
    Returns: list of (alpha, output_label) — α-cut tiap aturan terbakar.
    """
    fired = []

    # ============ Aturan BERAT (kombinasi faktor risiko mayor) ============
    # R1: Hiperkolesterolemia + Hipertensi → BERAT
    #     [Framingham — koeksistensi 2 faktor risiko mayor naikkan risiko 4-8x]
    a = min(memb['chol']['TINGGI'], memb['trestbps']['HT'])
    if a > 0: fired.append((a, 'BERAT'))

    # R2: Iskemia bermakna + usia tua → BERAT
    #     [ACC/AHA — oldpeak ≥2mm pada lansia = strong predictor stenosis]
    a = min(memb['oldpeak']['TINGGI'], memb['age']['TUA'])
    if a > 0: fired.append((a, 'BERAT'))

    # R3: Hiperkolesterolemia + Iskemia bermakna → BERAT
    #     [NCEP + ACC/AHA — dislipidemia + bukti iskemia objektif]
    a = min(memb['chol']['TINGGI'], memb['oldpeak']['TINGGI'])
    if a > 0: fired.append((a, 'BERAT'))

    # R4: Chronotropic incompetence + usia tua → BERAT
    #     [Bruce — thalach RENDAH pada lansia = severe cardiac dysfunction]
    a = min(memb['thalach']['RENDAH'], memb['age']['TUA'])
    if a > 0: fired.append((a, 'BERAT'))

    # ============ Aturan SEDANG (1-2 faktor risiko menengah) =============
    # R5: Borderline cholesterol + pra-hipertensi → SEDANG  [NCEP + JNC-7]
    a = min(memb['chol']['BORDERLINE'], memb['trestbps']['PRA_HT'])
    if a > 0: fired.append((a, 'SEDANG'))

    # R6: Iskemia ringan-sedang (oldpeak SEDANG) → SEDANG  [ACC/AHA]
    a = memb['oldpeak']['SEDANG']
    if a > 0: fired.append((a, 'SEDANG'))

    # R7: Hipertensi + usia paruh baya → SEDANG  [JNC-7 + Framingham]
    a = min(memb['trestbps']['HT'], memb['age']['PARUH_BAYA'])
    if a > 0: fired.append((a, 'SEDANG'))

    # R8: Borderline kolesterol + usia paruh baya → SEDANG  [NCEP]
    a = min(memb['chol']['BORDERLINE'], memb['age']['PARUH_BAYA'])
    if a > 0: fired.append((a, 'SEDANG'))

    # R9: Hiperkolesterolemia + paruh baya → SEDANG  [NCEP]
    a = min(memb['chol']['TINGGI'], memb['age']['PARUH_BAYA'])
    if a > 0: fired.append((a, 'SEDANG'))

    # R10: thalach RENDAH + paruh baya → SEDANG  [Bruce]
    a = min(memb['thalach']['RENDAH'], memb['age']['PARUH_BAYA'])
    if a > 0: fired.append((a, 'SEDANG'))

    # ============ Aturan RINGAN (faktor risiko minimal) ===================
    # R11: Tiga indikator klinis utama dalam batas normal → RINGAN
    a = min(memb['chol']['NORMAL'], memb['trestbps']['NORMAL'],
            memb['oldpeak']['NORMAL'])
    if a > 0: fired.append((a, 'RINGAN'))

    # R12: Tidak ada iskemia + usia muda → RINGAN  [ACC/AHA + Framingham]
    a = min(memb['oldpeak']['NORMAL'], memb['age']['MUDA'])
    if a > 0: fired.append((a, 'RINGAN'))

    # R13: Kapasitas aerob baik (thalach TINGGI) + kolesterol normal → RINGAN
    a = min(memb['thalach']['TINGGI'], memb['chol']['NORMAL'])
    if a > 0: fired.append((a, 'RINGAN'))

    # R14: Kapasitas aerob baik + usia muda → RINGAN  [Bruce + Framingham]
    a = min(memb['thalach']['TINGGI'], memb['age']['MUDA'])
    if a > 0: fired.append((a, 'RINGAN'))

    return fired

print('\n--- Daftar Aturan Fuzzy (Knowledge-Driven, dengan sumber pedoman) ---')
rules_text = [
    'R1 : IF chol TINGGI     AND trestbps HT        THEN BERAT   [Framingham]',
    'R2 : IF oldpeak TINGGI  AND age TUA            THEN BERAT   [ACC/AHA]',
    'R3 : IF chol TINGGI     AND oldpeak TINGGI     THEN BERAT   [NCEP+ACC]',
    'R4 : IF thalach RENDAH  AND age TUA            THEN BERAT   [Bruce]',
    'R5 : IF chol BORDERLINE AND trestbps PRA_HT    THEN SEDANG  [NCEP+JNC-7]',
    'R6 : IF oldpeak SEDANG                          THEN SEDANG  [ACC/AHA]',
    'R7 : IF trestbps HT     AND age PARUH_BAYA     THEN SEDANG  [JNC-7]',
    'R8 : IF chol BORDERLINE AND age PARUH_BAYA     THEN SEDANG  [NCEP]',
    'R9 : IF chol TINGGI     AND age PARUH_BAYA     THEN SEDANG  [NCEP]',
    'R10: IF thalach RENDAH  AND age PARUH_BAYA     THEN SEDANG  [Bruce]',
    'R11: IF chol NORMAL  AND trestbps NORMAL  AND oldpeak NORMAL → RINGAN',
    'R12: IF oldpeak NORMAL  AND age MUDA           THEN RINGAN  [ACC/AHA+Frmgm]',
    'R13: IF thalach TINGGI  AND chol NORMAL        THEN RINGAN  [Bruce+NCEP]',
    'R14: IF thalach TINGGI  AND age MUDA           THEN RINGAN  [Bruce+Frmgm]',
]
for r in rules_text:
    print(f'  {r}')

# =====================================================================
# TAHAP 5: MESIN INFERENSI TSUKAMOTO
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 5: MESIN INFERENSI FUZZY TSUKAMOTO')
print('=' * 70)

print('\nLangkah Tsukamoto:')
print('  1. Fuzzifikasi: hitung μ tiap PC pada RENDAH/SEDANG/TINGGI')
print('  2. Inferensi  : α-predikat = MIN(μ antesedent) untuk tiap aturan')
print('  3. Konsekuen  : z_i = inverse-MF(α_i) pada output monoton')
print('  4. Defuzzifikasi (weighted average):')
print('       z* = Σ(α_i · z_i) / Σ α_i')

def tsukamoto_inference(clinical_row):
    """Jalankan inferensi Tsukamoto untuk satu pasien menggunakan FITUR KLINIS.

    clinical_row: dict {feature: value} dengan kunci dari CLINICAL_FEATURES.
    Returns: (z_star, detail, alpha_max)
      • alpha_max = derajat keanggotaan maksimum di antara aturan yang terbakar
        — dipakai sebagai komponen "confidence" gabungan dengan CF MYCIN.
    """
    memb = {feat: fuzzify(clinical_row[feat], CLINICAL_MF[feat])
            for feat in CLINICAL_FEATURES}
    fired = rule_base(memb)

    if not fired:
        return 50.0, [], 0.0  # default tengah jika tidak ada aturan terbakar

    inv_map = {'RINGAN': inv_ringan, 'SEDANG': inv_sedang, 'BERAT': inv_berat}
    num, den = 0.0, 0.0
    detail = []
    for alpha, label in fired:
        z = inv_map[label](alpha)
        num += alpha * z
        den += alpha
        detail.append((alpha, label, z))

    z_star = num / den if den > 0 else 50.0
    alpha_max = max(a for a, _, _ in detail)
    return z_star, detail, alpha_max

# Inferensi untuk semua pasien — input: variabel klinis asli
print('\n[INFO] Menjalankan inferensi Tsukamoto KNOWLEDGE-DRIVEN untuk seluruh dataset...')
clinical_rows = df_clinical[CLINICAL_FEATURES].to_dict('records')
risk_scores = np.array([tsukamoto_inference(row)[0] for row in clinical_rows])
# alpha_max per pasien — dipakai untuk confidence gabungan di pipeline akhir
alpha_max_per_patient = np.array([tsukamoto_inference(row)[2] for row in clinical_rows])
print(f'[✓] Selesai. Total pasien diinferensi: {len(risk_scores)}')
print(f'    Rentang skor risiko: [{risk_scores.min():.2f}, {risk_scores.max():.2f}]')
print(f'    Rata-rata           : {risk_scores.mean():.2f}')
print(f'    Median              : {np.median(risk_scores):.2f}')

# =====================================================================
# TAHAP 6: FORWARD CHAINING + CERTAINTY FACTOR (KB EKSTERNAL)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 6: FORWARD CHAINING + CF — LOAD KNOWLEDGE BASE EKSTERNAL')
print('=' * 70)

KB_FILE = 'knowledge_base.json'
if not os.path.exists(KB_FILE):
    print(f'\n[ERROR] File KB "{KB_FILE}" tidak ditemukan!')
    print('        Pastikan knowledge_base.json ada di direktori yang sama.')
    sys.exit(1)

with open(KB_FILE, 'r', encoding='utf-8') as f:
    KB = json.load(f)

print(f'\n[✓] KB dimuat   : {KB_FILE}')
print(f'    Nama        : {KB["name"]}')
print(f'    Versi       : {KB["version"]}')
print(f'    Total rule  : {len(KB["rules"])}')
print(f'    CF threshold: {KB.get("cf_threshold", 0.2)} (rule dengan |CF| < threshold diabaikan)')

# --- Pretty-print rule list ---
print('\n--- Daftar Aturan (terorganisir per kelompok) ---')
groups = {}
for r in KB['rules']:
    groups.setdefault(r.get('group', 'lain'), []).append(r)
for grp, rules in groups.items():
    print(f'\n  [Kelompok: {grp}]')
    for r in rules:
        print(f'    {r["id"]:<7} (CF={r["cf"]:+.2f}) — {r["description"]}')


# =====================================================================
# DSL EVALUATOR + CF ENGINE + WORKING MEMORY + EXPLAINER
# =====================================================================
def collect_vars(cond):
    """Kumpulkan semua nama variabel yang dirujuk oleh sebuah kondisi (rekursif)."""
    if not isinstance(cond, dict):
        return []
    if 'var' in cond:
        return [cond['var']]
    out = []
    for c in cond.get('args', []):
        out.extend(collect_vars(c))
    return out

def evaluate_cond(cond, facts):
    """Evaluasi kondisi DSL pada working memory (facts: {var: value})."""
    op = cond.get('op')
    if op in ('lt', 'lte', 'gt', 'gte', 'eq', 'neq'):
        v = facts.get(cond['var'])
        if v is None:
            return False
        target = cond['val']
        return {
            'lt':  v <  target, 'lte': v <= target,
            'gt':  v >  target, 'gte': v >= target,
            'eq':  v == target, 'neq': v != target,
        }[op]
    if op == 'between':
        v = facts.get(cond['var'])
        if v is None:
            return False
        lo, hi = cond['val']
        return lo <= v < hi
    if op == 'and':
        return all(evaluate_cond(c, facts) for c in cond['args'])
    if op == 'or':
        return any(evaluate_cond(c, facts) for c in cond['args'])
    if op == 'not':
        return not evaluate_cond(cond['args'][0], facts)
    return False

def cf_combine(cf1, cf2):
    """
    Kombinasi MYCIN untuk dua CF yang menyimpulkan FAKTA SAMA:
      • Keduanya positif    : CF = CF1 + CF2 · (1 − CF1)
      • Keduanya negatif    : CF = CF1 + CF2 · (1 + CF1)
      • Tanda berlawanan    : CF = (CF1 + CF2) / (1 − min(|CF1|, |CF2|))
    """
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1.0 - cf1)
    if cf1 <= 0 and cf2 <= 0:
        return cf1 + cf2 * (1.0 + cf1)
    denom = 1.0 - min(abs(cf1), abs(cf2))
    return (cf1 + cf2) / denom if denom > 1e-9 else (1.0 if cf1 + cf2 > 0 else -1.0)

def forward_chain_cf(initial_facts, kb, initial_cf=None, max_iter=10):
    """
    Forward chaining MYCIN-style.

    Working memory (wm) struktur per fakta:
        wm[var] = {
            'value'   : nilai fakta,
            'cf'      : CF gabungan saat ini,
            'history' : list of dict (jejak penambahan/peng-kombinasian CF)
        }

    Kembalikan (wm, trace) di mana trace adalah log linear seluruh firing rule
    untuk keperluan explanation HOW/WHY.
    """
    cf_threshold = kb.get('cf_threshold', 0.2)
    initial_cf = initial_cf or {}

    wm = {}
    for k, v in initial_facts.items():
        cf0 = initial_cf.get(k, 1.0)
        wm[k] = {
            'value': v, 'cf': cf0,
            'history': [{'iter': 0, 'source': 'INITIAL', 'value': v, 'cf': cf0}]
        }
    trace = []

    for it in range(1, max_iter + 1):
        changed = False
        for rule in kb['rules']:
            facts_simple = {k: v['value'] for k, v in wm.items()}
            if not evaluate_cond(rule['antecedent'], facts_simple):
                continue
            # CF antecedent = MIN dari CF variabel yang dirujuk (konvensi MYCIN untuk AND)
            ante_vars = collect_vars(rule['antecedent'])
            ante_cfs = [wm[v]['cf'] for v in ante_vars if v in wm]
            ante_cf = min(ante_cfs) if ante_cfs else 1.0
            if ante_cf <= 0:
                continue
            rule_cf = rule['cf']
            new_cf = rule_cf * ante_cf  # CF konsekuen (sebelum digabung)

            for var, val in rule['consequent'].items():
                if var not in wm:
                    if abs(new_cf) < cf_threshold:
                        continue  # CF terlalu kecil untuk dipercaya
                    wm[var] = {
                        'value': val, 'cf': new_cf,
                        'history': [{
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_after': new_cf, 'ante_vars': ante_vars
                        }]
                    }
                    changed = True
                    trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                  'val': val, 'cf_after': new_cf, 'kind': 'NEW'})
                elif wm[var]['value'] == val:
                    # Fakta sama → kombinasi CF MYCIN
                    old_cf = wm[var]['cf']
                    combined = cf_combine(old_cf, new_cf)
                    if abs(combined - old_cf) > 1e-6:
                        wm[var]['cf'] = combined
                        wm[var]['history'].append({
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_before': old_cf, 'cf_after': combined,
                            'ante_vars': ante_vars
                        })
                        changed = True
                        trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                      'val': val, 'cf_after': combined, 'kind': 'COMBINED'})
                else:
                    # Konflik nilai → ambil yang CF-nya lebih tinggi
                    if new_cf > wm[var]['cf']:
                        wm[var]['value'] = val
                        wm[var]['cf'] = new_cf
                        wm[var]['history'].append({
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_after': new_cf, 'override': True,
                            'ante_vars': ante_vars
                        })
                        changed = True
                        trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                      'val': val, 'cf_after': new_cf, 'kind': 'OVERRIDE'})
        if not changed:
            break
    return wm, trace

def explain_why(wm, fact_name):
    """
    Penjelasan WHY: kenapa fakta ini ada di working memory?
    Tampilkan rangkaian rule + CF yang membentuknya.
    """
    if fact_name not in wm:
        return f'  WHY {fact_name}? → fakta tidak ada di working memory.'
    f = wm[fact_name]
    lines = [f'  WHY {fact_name} = "{f["value"]}" (CF gabungan = {f["cf"]:+.3f})?']
    for h in f['history']:
        if h['source'] == 'INITIAL':
            lines.append(f'    [iter {h["iter"]}] INPUT awal → CF={h["cf"]:+.3f}')
        else:
            extra = ''
            if 'cf_before' in h:
                extra = f' [combine MYCIN: {h["cf_before"]:+.3f} ⊕ {h["cf_added"]:+.3f} → {h["cf_after"]:+.3f}]'
            elif h.get('override'):
                extra = ' [OVERRIDE: CF lebih tinggi]'
            lines.append(
                f'    [iter {h["iter"]}] {h["source"]:<7}: '
                f'rule_CF={h["rule_cf"]:+.2f} × ante_CF={h["ante_cf"]:+.3f} '
                f'= {h["cf_added"]:+.3f}{extra}'
            )
    return '\n'.join(lines)

def explain_how(wm, fact_name, kb, depth=0, visited=None):
    """
    Penjelasan HOW: traversal mundur (backward) — bagaimana fakta ini diturunkan?
    Rekursif sampai mencapai fakta INPUT awal.
    """
    visited = visited or set()
    indent = '  ' * (depth + 1)
    if fact_name in visited:
        return f'{indent}↺ {fact_name} (sudah ditelusuri)'
    visited = visited | {fact_name}

    if fact_name not in wm:
        return f'{indent}? {fact_name} (tidak ada di WM)'
    f = wm[fact_name]
    lines = [f'{indent}{fact_name} = "{f["value"]}" (CF={f["cf"]:+.3f})']
    rules_by_id = {r['id']: r for r in kb['rules']}
    for h in f['history']:
        if h['source'] == 'INITIAL':
            lines.append(f'{indent}  └─ INPUT awal (CF={h["cf"]:+.3f})')
        else:
            rule = rules_by_id.get(h['source'])
            desc = rule['description'] if rule else h['source']
            lines.append(f'{indent}  └─ via {h["source"]}: "{desc}"')
            for av in h.get('ante_vars', []):
                lines.append(explain_how(wm, av, kb, depth + 2, visited))
    return '\n'.join(lines)

# Backward-compat shim: nama lama tetap ada agar bagian lama tidak rusak
def forward_chaining(initial_facts, kb=None, max_iter=10):
    kb = kb or KB
    wm, _ = forward_chain_cf(initial_facts, kb, max_iter=max_iter)
    facts_flat = {k: v['value'] for k, v in wm.items()}
    fired = [h['source'] for v in wm.values() for h in v['history'] if h['source'] != 'INITIAL']
    return facts_flat, fired


# =====================================================================
# BACKWARD CHAINING (GOAL-DRIVEN) — sebagai pembanding dgn Forward Chaining
# =====================================================================
def backward_chain_cf(goal_var, goal_val, kb, facts, _depth=0,
                      _seen=None, _stats=None):
    """Pembuktian goal_var = goal_val secara MUNDUR (goal-driven).

    Strategi:
      1. Jika goal sudah terbukti dari facts → return langsung (CF dari fact).
      2. Cari semua rule yg konsekuennya memuat {goal_var: goal_val}.
      3. Untuk setiap rule, BUKTIKAN antesedent:
         - Variabel di antesedent harus ada di facts (atau dibuktikan rekursif).
         - Evaluasi kondisi crisp pada facts.
      4. Hitung CF rule = rule_cf × min(CF antesedent).
      5. Pilih rule dgn CF terbesar (best-first).

    Return: (proved: bool, cf: float, trace: list[dict])
    """
    _seen = _seen or set()
    _stats = _stats if _stats is not None else {'rules_examined': 0,
                                                  'rules_proved': 0,
                                                  'depth_max': 0}
    _stats['depth_max'] = max(_stats['depth_max'], _depth)

    sig = (goal_var, str(goal_val))
    if sig in _seen:
        return False, 0.0, [{'depth': _depth, 'kind': 'CYCLE', 'goal': sig}], _stats
    _seen = _seen | {sig}

    # 1) Goal sudah ada di facts?
    if goal_var in facts:
        v = facts[goal_var]
        cur_val = v['value'] if isinstance(v, dict) else v
        cur_cf = v['cf'] if isinstance(v, dict) else 1.0
        if cur_val == goal_val:
            return True, cur_cf, [{'depth': _depth, 'kind': 'KNOWN_FACT',
                                    'var': goal_var, 'val': goal_val,
                                    'cf': cur_cf}], _stats

    # 2) Cari rule kandidat
    candidates = [r for r in kb['rules']
                  if r['consequent'].get(goal_var) == goal_val]
    if not candidates:
        return False, 0.0, [{'depth': _depth, 'kind': 'NO_RULE',
                              'goal': sig}], _stats

    best_cf = 0.0
    best_trace = []
    proved_any = False
    full_trace = []

    for rule in candidates:
        _stats['rules_examined'] += 1
        ante_vars = collect_vars(rule['antecedent'])

        # Bangun "facts simple" untuk evaluasi kondisi
        facts_simple = {k: (vv['value'] if isinstance(vv, dict) else vv)
                         for k, vv in facts.items()}

        # Variabel antesedent harus diketahui (di facts) — kalau tidak, coba bukti rekursif
        sub_traces = []
        ante_cf = 1.0
        ante_ok = True
        for av in ante_vars:
            if av in facts:
                cf_av = (facts[av]['cf'] if isinstance(facts[av], dict) else 1.0)
                ante_cf = min(ante_cf, cf_av)
            else:
                # Variabel belum ada → tidak bisa dibuktikan tanpa fakta tambahan
                ante_ok = False
                sub_traces.append({'depth': _depth+1, 'kind': 'UNKNOWN_VAR',
                                    'var': av})
                break

        if not ante_ok:
            full_trace.append({'depth': _depth, 'kind': 'TRIED',
                               'rule': rule['id'], 'reason': 'unknown ante var',
                               'sub': sub_traces})
            continue

        # Evaluasi kondisi crisp
        if not evaluate_cond(rule['antecedent'], facts_simple):
            full_trace.append({'depth': _depth, 'kind': 'TRIED',
                               'rule': rule['id'], 'reason': 'antecedent false',
                               'sub': sub_traces})
            continue

        # Lolos — rule berhasil membuktikan goal
        _stats['rules_proved'] += 1
        rule_cf = rule['cf']
        this_cf = rule_cf * ante_cf
        full_trace.append({'depth': _depth, 'kind': 'PROVED',
                           'rule': rule['id'], 'rule_cf': rule_cf,
                           'ante_cf': ante_cf, 'cf': this_cf,
                           'ante_vars': ante_vars, 'sub': sub_traces})
        proved_any = True
        if this_cf > best_cf:
            best_cf = this_cf
            best_trace = [full_trace[-1]]

    return proved_any, best_cf, full_trace, _stats





def backward_demo(risk_value, alpha_max, kb=KB):
    """Demo BC: buktikan kelas=1 dan kelas=0 untuk satu skor risiko.

    Returns dict ringkasan untuk dibandingkan dgn FC.
    """
    facts = {'risk': {'value': risk_value, 'cf': alpha_max}}
    out = {}
    for goal in [1, 0]:
        proved, cf, trace, stats = backward_chain_cf(
            'kelas', goal, kb, facts)
        out[goal] = {'proved': proved, 'cf': cf, 'trace': trace, 'stats': stats}
    return out

# =====================================================================
# TAHAP 7: JALANKAN PIPELINE LENGKAP
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 7: PIPELINE LENGKAP UNTUK SELURUH DATASET')
print('=' * 70)

results = []
all_traces = []  # log seluruh trace untuk audit/explanation
for i, clinical_row in enumerate(clinical_rows):
    risk, detail, alpha_max = tsukamoto_inference(clinical_row)
    # initial_cf "risk" = alpha_max → ketidakpastian fuzzy dipropagasi ke FC
    wm, trace = forward_chain_cf({'risk': risk}, KB, initial_cf={'risk': alpha_max})
    all_traces.append(trace)

    def get(var, default=None):
        return wm[var]['value'] if var in wm else default

    def cf(var):
        return round(wm[var]['cf'], 4) if var in wm else None

    # Confidence gabungan = α_max (derajat fuzzy) × CF kelas (MYCIN dari KB)
    kelas_cf_val = wm['kelas']['cf'] if 'kelas' in wm else 0.0
    confidence = round(alpha_max * kelas_cf_val, 4)

    results.append({
        'pasien': i + 1,
        **{feat: clinical_row[feat] for feat in CLINICAL_FEATURES},
        'risk_score': round(risk, 2),
        'alpha_max': round(alpha_max, 4),
        'kategori': get('kategori', 'UNKNOWN'),
        'kategori_cf': cf('kategori'),
        'kelas_pred': get('kelas', 0),
        'kelas_cf': cf('kelas'),
        'confidence': confidence,
        'tindakan': get('tindakan', '-'),
        'tindakan_cf': cf('tindakan'),
        'urgensi': get('urgensi', '-'),
        'urgensi_cf': cf('urgensi'),
        'n_rules_fired': len(trace),
        'kelas_aktual': int(y_true[i]),
    })

df_result = pd.DataFrame(results)
print(f'\n[✓] Pipeline diterapkan ke {len(df_result)} pasien')
print(f'\n--- 10 Hasil Pertama (dgn α_max & confidence gabungan) ---')
preview_cols = ['pasien', 'risk_score', 'alpha_max', 'kategori',
                'kelas_pred', 'kelas_cf', 'confidence', 'kelas_aktual']
preview_cols = [c for c in preview_cols if c in df_result.columns]
print(df_result[preview_cols].head(10).round(3).to_string(index=False))

# Statistik confidence gabungan (α_max × CF kelas)
conf = df_result['confidence'].dropna()
print(f'\n--- Statistik Confidence Gabungan (α_max × CF_kelas) ---')
print(f'  mean={conf.mean():+.3f}  min={conf.min():+.3f}  max={conf.max():+.3f}')
print(f'  Confidence ≥ 0.7 (high)   : {(conf>=0.7).sum():>4} pasien ({(conf>=0.7).mean()*100:5.1f}%)')
print(f'  Confidence 0.4–0.7 (med)  : {((conf>=0.4)&(conf<0.7)).sum():>4} pasien ({((conf>=0.4)&(conf<0.7)).mean()*100:5.1f}%)')
print(f'  Confidence < 0.4 (low)    : {(conf<0.4).sum():>4} pasien ({(conf<0.4).mean()*100:5.1f}%)')

# Statistik CF
print('\n--- Statistik Certainty Factor (CF) per fakta turunan ---')
for col in ['kategori_cf', 'kelas_cf', 'tindakan_cf', 'urgensi_cf']:
    if col in df_result.columns:
        s = df_result[col].dropna()
        print(f'  {col:<14}: mean={s.mean():+.3f}  min={s.min():+.3f}  max={s.max():+.3f}  '
              f'(jumlah CF≥0.7 = {(s>=0.7).sum()}/{len(s)})')

# =====================================================================
# TAHAP 8: EVALUASI PERFORMA
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 8: EVALUASI PERFORMA SISTEM PAKAR')
print('=' * 70)

y_pred = df_result['kelas_pred'].values
y_act = df_result['kelas_aktual'].values

acc = accuracy_score(y_act, y_pred)
prec = precision_score(y_act, y_pred, zero_division=0)
rec = recall_score(y_act, y_pred, zero_division=0)
f1 = f1_score(y_act, y_pred, zero_division=0)
cm = confusion_matrix(y_act, y_pred)

print('\n--- Metrik Klasifikasi (Sehat=0, Sakit PJK=1) ---')
print(f'  Accuracy  : {acc*100:6.2f}%')
print(f'  Precision : {prec*100:6.2f}%')
print(f'  Recall    : {rec*100:6.2f}%')
print(f'  F1-Score  : {f1*100:6.2f}%')

print('\n--- Confusion Matrix ---')
print(f'                  Pred 0  Pred 1')
print(f'  Aktual 0 (Sehat) {cm[0,0]:>6}  {cm[0,1]:>6}')
print(f'  Aktual 1 (Sakit) {cm[1,0]:>6}  {cm[1,1]:>6}')

print('\n--- Classification Report Lengkap ---')
print(classification_report(y_act, y_pred, target_names=['Sehat', 'Sakit PJK'], zero_division=0))

# Visualisasi confusion matrix + distribusi skor
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Sehat', 'Sakit PJK'],
            yticklabels=['Sehat', 'Sakit PJK'],
            cbar=False, annot_kws={'size': 14, 'fontweight': 'bold'},
            ax=axes[0])
axes[0].set_title(f'Confusion Matrix\nAccuracy = {acc*100:.2f}% | F1 = {f1*100:.2f}%',
                  fontweight='bold')
axes[0].set_xlabel('Prediksi')
axes[0].set_ylabel('Aktual')

axes[1].hist(risk_scores[y_act == 0], bins=30, alpha=0.7,
             color='#3b82f6', label='Aktual: Sehat', edgecolor='white')
axes[1].hist(risk_scores[y_act == 1], bins=30, alpha=0.7,
             color='#ef4444', label='Aktual: Sakit PJK', edgecolor='white')
for thr, lbl, col in [(30, 'KB-R1/R2', 'green'),
                      (50, 'KB-R3', 'orange'),
                      (65, 'KB-R4', 'red')]:
    axes[1].axvline(thr, color=col, linestyle='--', linewidth=1.3, alpha=0.7,
                    label=f'Threshold {thr} ({lbl})')
axes[1].set_xlabel('Skor Risiko Tsukamoto (0–100)')
axes[1].set_ylabel('Jumlah Pasien')
axes[1].set_title('Distribusi Skor Risiko per Kelas Aktual', fontweight='bold')
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig('08_evaluasi_sistem.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] Plot evaluasi tersimpan: 08_evaluasi_sistem.png')

# Distribusi kategori klinis
print('\n--- Distribusi Kategori Klinis (Hasil Forward Chaining) ---')
kat_count = df_result['kategori'].value_counts()
for kat, cnt in kat_count.items():
    print(f'  {kat:<25} : {cnt:>4} pasien ({cnt/len(df_result)*100:5.2f}%)')

print('\n--- Distribusi Urgensi ---')
urg_count = df_result['urgensi'].value_counts()
for urg, cnt in urg_count.items():
    print(f'  {urg:<45} : {cnt:>4} pasien ({cnt/len(df_result)*100:5.2f}%)')

# =====================================================================
# TAHAP 9: STUDI KASUS — TRACE LENGKAP + EXPLANATION FACILITY (WHY/HOW)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 9: STUDI KASUS — TRACE INFERENSI + WHY/HOW')
print('=' * 70)

print('\nMenampilkan: working memory step-by-step, jejak rule firing,')
print('             penjelasan WHY (kenapa) dan HOW (bagaimana) untuk fakta kunci.')

def _label_conf(c):
    """Klasifikasi level confidence gabungan untuk readability."""
    if c >= 0.7:  return 'TINGGI'
    if c >= 0.4:  return 'SEDANG'
    if c > 0:     return 'RENDAH'
    return 'TIDAK YAKIN'

sorted_idx = np.argsort(risk_scores)
sample_idx = [
    sorted_idx[5],
    sorted_idx[len(sorted_idx) // 2],
    sorted_idx[-5],
]
labels_case = ['KASUS A (skor rendah)', 'KASUS B (skor tengah)', 'KASUS C (skor tinggi)']

for case_label, idx in zip(labels_case, sample_idx):
    print(f'\n{"═" * 70}')
    print(f'  {case_label} — Pasien #{idx+1}')
    print(f'{"═" * 70}')

    clinical_row = clinical_rows[idx]
    print('  Profil Klinis Pasien:')
    for feat in CLINICAL_FEATURES:
        unit = feat_unit[feat]
        print(f'    {feat:<10} = {clinical_row[feat]:>7.1f} {unit}')

    print('\n  Fuzzifikasi (μ tiap variabel klinis):')
    for feat in CLINICAL_FEATURES:
        memb = fuzzify(clinical_row[feat], CLINICAL_MF[feat])
        memb_str = ' | '.join(f'{k}={v:.3f}' for k, v in memb.items())
        print(f'    {feat:<10}: {memb_str}')

    risk, detail, alpha_max = tsukamoto_inference(clinical_row)
    print(f'\n  Tsukamoto — aturan fuzzy yang AKTIF (α > 0):')
    for k, (alpha, label, z) in enumerate(detail, 1):
        print(f'    Rule#{k}: α={alpha:.3f} → output={label:<7} → z={z:6.2f}')
    print(f'  Defuzzifikasi (weighted avg) → SKOR RISIKO = {risk:.2f}')
    print(f'  α-predikat tertinggi (kepastian fuzzy) = {alpha_max:.3f}')

    # Forward chaining + CF + working memory  (initial_cf = alpha_max)
    wm, trace = forward_chain_cf({'risk': risk}, KB, initial_cf={'risk': alpha_max})

    print(f'\n  ── FORWARD CHAINING (Working Memory step-by-step) ──')
    print(f'    Total firing event: {len(trace)}')
    for ev in trace:
        kind_tag = {'NEW': '＋', 'COMBINED': '⊕', 'OVERRIDE': '↻'}.get(ev['kind'], '?')
        print(f'    [iter {ev["iter"]}] {kind_tag} {ev["rule"]:<7} → '
              f'{ev["var"]} = "{ev["val"]}"  (CF={ev["cf_after"]:+.3f}, {ev["kind"]})')

    print(f'\n  ── WORKING MEMORY FINAL ──')
    for var, info in wm.items():
        val = info['value']
        if isinstance(val, str) and len(val) > 50:
            val = val[:47] + '...'
        print(f'    {var:<10} = {val}  (CF={info["cf"]:+.3f}, {len(info["history"])} step)')

    # Explanation facility — fakta kunci
    print(f'\n  ── EXPLANATION FACILITY (MYCIN-style) ──')
    for key_fact in ['kategori', 'kelas', 'urgensi']:
        if key_fact in wm:
            print()
            print(explain_why(wm, key_fact))

    print(f'\n  ── HOW kelas DISIMPULKAN (backward trace) ──')
    if 'kelas' in wm:
        print(explain_how(wm, 'kelas', KB))

    aktual = int(y_true[idx])
    pred = wm.get('kelas', {}).get('value', 0)
    cocok = '✓ COCOK' if pred == aktual else '✗ TIDAK COCOK'

    # ── Confidence gabungan = α_max × CF kelas (MYCIN) ──
    kelas_cf_disp = wm['kelas']['cf'] if 'kelas' in wm else 0.0
    confidence_disp = alpha_max * kelas_cf_disp
    print(f'\n  ── CONFIDENCE GABUNGAN (Fuzzy α × MYCIN CF) ──')
    print(f'    α-predikat tertinggi  : {alpha_max:.3f}')
    print(f'    CF kelas (MYCIN)      : {kelas_cf_disp:+.3f}')
    print(f'    Confidence final      : {confidence_disp:+.3f}  '
          f'({_label_conf(confidence_disp)})')

    # ── Backward Chaining: pembanding goal-driven ──
    print(f'\n  ── BACKWARD CHAINING (pembuktian goal-driven) ──')
    bc_result = backward_demo(risk, alpha_max, KB)
    for goal_val in [1, 0]:
        r = bc_result[goal_val]
        st = r['stats']
        status = '✓ TERBUKTI' if r['proved'] else '✗ tidak terbukti'
        print(f'    Goal: kelas = {goal_val}  → {status}  '
              f'(CF={r["cf"]:+.3f}, rule diperiksa={st["rules_examined"]}, '
              f'rule terbukti={st["rules_proved"]})')
        if r['proved']:
            for ev in r['trace']:
                if ev['kind'] == 'PROVED':
                    print(f'      • {ev["rule"]}: rule_CF={ev["rule_cf"]:+.2f} × '
                          f'ante_CF={ev["ante_cf"]:+.3f} = {ev["cf"]:+.3f}')

    # ── Bandingkan FC vs BC (jumlah rule firing/inspeksi) ──
    fc_firings = len(trace)
    total_examined = sum(bc_result[g]['stats']['rules_examined'] for g in [1, 0])
    print(f'\n  ── PERBANDINGAN FC vs BC ──')
    print(f'    Forward Chaining   : {fc_firings:>3} firing event '
          f'(data-driven, eksploratif)')
    print(f'    Backward Chaining  : {total_examined:>3} rule diperiksa '
          f'(goal-driven, fokus)')
    if fc_firings > 0:
        ratio = total_examined / fc_firings
        print(f'    Rasio BC/FC        : {ratio:.2f}× — '
              f'{"BC lebih efisien" if ratio < 1 else "FC menelusuri lebih banyak"}')

    print(f'\n  ── VERIFIKASI ──')
    print(f'    Prediksi: kelas={pred} ({"Sakit" if pred==1 else "Sehat"})')
    print(f'    Aktual  : kelas={aktual} ({"Sakit" if aktual==1 else "Sehat"})  [{cocok}]')

# =====================================================================
# TAHAP 10: SIMPAN HASIL
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 10: SIMPAN HASIL')
print('=' * 70)

OUT_FILE = 'diagnosis_hasil.csv'
df_result.to_csv(OUT_FILE, index=False)
print(f'\n[✓] Hasil diagnosis tersimpan: {OUT_FILE}')
print(f'    Shape : {df_result.shape}')
print(f'    Kolom : {list(df_result.columns)}')

# =====================================================================
# RINGKASAN AKHIR
# =====================================================================
print('\n' + '=' * 70)
print('RINGKASAN SISTEM PAKAR HIBRIDA')
print('=' * 70)

print(f'''
┌─────────────────────────────────────────────────────────────────┐
│   SISTEM PAKAR HIBRIDA — KNOWLEDGE-DRIVEN (v2 literatur medis)  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Arsitektur SBP:                                                │
│    Inference Engine : fuzzy_forward_chaining.py                 │
│    Knowledge Base   : knowledge_base.json (eksternal, editable) │
│    Working Memory   : in-memory + history per fakta             │
│    Uncertainty      : Certainty Factor (MYCIN-style)            │
│    Explanation      : WHY / HOW facility                        │
│                                                                 │
│  Input fuzzy  : {len(CLINICAL_FEATURES)} variabel klinis (age, chol, trestbps,    │
│                  thalach, oldpeak)                              │
│  MF source    : NCEP ATP III, JNC-7/AHA, ACC/AHA, Framingham    │
│  Inferensi    : Fuzzy Tsukamoto ({len(rules_text)} aturan, 3 himpunan)         │
│  KB           : {len(KB["rules"])} production rules dengan CF                   │
│                                                                 │
│  Total pasien : {len(df_result)} pasien                                       │
│  Akurasi      : {acc*100:6.2f}%                                          │
│  Precision    : {prec*100:6.2f}%                                          │
│  Recall       : {rec*100:6.2f}%                                          │
│  F1-Score     : {f1*100:6.2f}%                                          │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│  ALUR (knowledge-driven):                                       │
│   Variabel klinis (age, chol, BP, thalach, oldpeak)            │
│      → Fuzzifikasi via ambang literatur medis                   │
│      → α-predikat → Inverse MF → Defuzzifikasi (Tsukamoto)     │
│      → Forward Chaining + CF combination (MYCIN)                │
│      → Diagnosis + Rekomendasi + Explanation (WHY/HOW)          │
│                                                                 │
│  PCA tetap dipakai sebagai analisis pendukung (mengonfirmasi    │
│  fitur dominan & multikolinearitas) — bukan input fuzzifikasi.  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
''')

print('File output yang dihasilkan:')
print('  [PNG] 06_membership_input.png    - MF klinis (NCEP/JNC-7/ACC-AHA/Framingham)')
print('  [PNG] 07_membership_output.png   - MF output (RINGAN/SEDANG/BERAT)')
print('  [PNG] 08_evaluasi_sistem.png     - Confusion matrix + distribusi skor')
print('  [CSV] diagnosis_hasil.csv        - Hasil diagnosis + CF tiap fakta')
print('  [JSON] knowledge_base.json       - KB eksternal (15 rules dengan CF)')
print(f"\n{'=' * 70}")
print('SELESAI! Sistem pakar hibrida siap dipakai untuk diagnosis PJK.')
print(f"{'=' * 70}")

print('\nMode interaktif (CLI wizard) tersedia:  '
      'python fuzzy_forward_chaining.py --interactive')


# =====================================================================
# TAHAP 11: MODE INTERAKTIF (CLI WIZARD) — diaktifkan dgn --interactive
# =====================================================================
def _ask_float(prompt, lo=None, hi=None):
    while True:
        try:
            raw = input(prompt).strip()
            v = float(raw)
            if lo is not None and v < lo:
                print(f'    [warn] nilai < {lo} — tidak realistis. Coba lagi.')
                continue
            if hi is not None and v > hi:
                print(f'    [warn] nilai > {hi} — tidak realistis. Coba lagi.')
                continue
            return v
        except ValueError:
            print('    [error] masukkan angka (mis. 145 atau 1.5).')

def _show_progressive_inference(known):
    """Tampilkan kategori fuzzy sementara berdasarkan fitur yg sudah diketahui."""
    sets_summary = []
    for feat, val in known.items():
        memb = fuzzify(val, CLINICAL_MF[feat])
        top_label = max(memb.items(), key=lambda kv: kv[1])
        if top_label[1] > 0:
            sets_summary.append(f'{feat}={top_label[0]}({top_label[1]:.2f})')
    if sets_summary:
        print('    [progresif] kategori fuzzy sementara: ' + ', '.join(sets_summary))

def interactive_wizard():
    """CLI wizard: tanya gejala progresif → fuzzifikasi → FC + BC → confidence."""
    print('\n' + '=' * 70)
    print('TAHAP 11: MODE INTERAKTIF — CLI WIZARD DIAGNOSIS PJK')
    print('=' * 70)
    print('\nSistem akan bertanya 5 variabel klinis secara progresif. Setiap')
    print('jawaban langsung difuzzifikasi sehingga Anda dapat melihat bagaimana')
    print('sistem menyusun kepercayaannya secara bertahap (mirip wizard).')
    print('Tekan Ctrl+C kapan saja untuk batal.\n')

    known = {}
    feat_prompts = [
        ('age',      'Usia pasien (tahun, 20-100)            : ', 20, 100),
        ('chol',     'Kolesterol total (mg/dL, 100-600)      : ', 100, 600),
        ('trestbps', 'Tek. darah sistolik istirahat (mmHg)   : ', 80, 250),
        ('thalach',  'Detak jantung max saat exercise (bpm)  : ', 60, 220),
        ('oldpeak',  'Depresi ST saat exercise (mm, 0-6)     : ', 0, 8),
    ]
    for feat, prompt, lo, hi in feat_prompts:
        unit_info = f'  [literatur: {CLINICAL_LITERATURE[feat]["sumber"].split(";")[0]}]'
        print(unit_info)
        v = _ask_float('    ' + prompt, lo=lo, hi=hi)
        known[feat] = v
        # Progressive feedback — tampilkan fuzzifikasi & rule sementara
        memb_now = fuzzify(v, CLINICAL_MF[feat])
        memb_str = ' | '.join(f'{k}={mv:.2f}' for k, mv in memb_now.items())
        print(f'    → μ({feat}={v}) = [{memb_str}]')
        _show_progressive_inference(known)
        print()

    # Inferensi penuh
    print('-' * 70)
    print('INFERENSI LENGKAP (Forward Chaining)')
    print('-' * 70)
    risk, detail, alpha_max = tsukamoto_inference(known)
    print(f'\nTsukamoto — aturan AKTIF:')
    for k, (alpha, label, z) in enumerate(detail, 1):
        print(f'  Rule#{k}: α={alpha:.3f} → {label:<7} → z={z:6.2f}')
    print(f'\nSkor risiko (defuzzifikasi)  : {risk:.2f}/100')
    print(f'α-predikat tertinggi (fuzzy) : {alpha_max:.3f}')

    # Forward chaining MYCIN-style
    wm, trace = forward_chain_cf({'risk': risk}, KB,
                                  initial_cf={'risk': alpha_max})
    print(f'\nForward Chaining: {len(trace)} firing event')

    kelas_pred = wm.get('kelas', {}).get('value', '?')
    kategori = wm.get('kategori', {}).get('value', '?')
    urgensi = wm.get('urgensi', {}).get('value', '?')
    tindakan = wm.get('tindakan', {}).get('value', '?')
    kelas_cf = wm.get('kelas', {}).get('cf', 0.0)
    confidence = alpha_max * kelas_cf

    print('\n' + '═' * 70)
    print('  HASIL DIAGNOSIS')
    print('═' * 70)
    label_kelas = "Sakit PJK" if kelas_pred == 1 else "Sehat"
    print(f'  Kelas prediksi  : {kelas_pred}  ({label_kelas})')
    print(f'  Kategori risiko : {kategori}')
    print(f'  Urgensi         : {urgensi}')
    print(f'  Tindakan        : {tindakan}')
    print(f'\n  ── CONFIDENCE GABUNGAN (Fuzzy α × MYCIN CF) ──')
    print(f'    α-predikat tertinggi  : {alpha_max:.3f}')
    print(f'    CF kelas (MYCIN)      : {kelas_cf:+.3f}')
    print(f'    Confidence final      : {confidence:+.3f}  '
          f'({_label_conf(confidence)})')

    # Backward Chaining sebagai pembanding
    print(f'\n  ── BACKWARD CHAINING (pembanding goal-driven) ──')
    bc = backward_demo(risk, alpha_max, KB)
    for goal in [1, 0]:
        r = bc[goal]
        st = r['stats']
        status = '✓ TERBUKTI' if r['proved'] else '✗ tidak terbukti'
        print(f'    Goal kelas={goal}: {status}  CF={r["cf"]:+.3f}  '
              f'(periksa {st["rules_examined"]} rule, terbukti {st["rules_proved"]})')

    fc_n = len(trace)
    bc_n = sum(bc[g]['stats']['rules_examined'] for g in [1, 0])
    print(f'\n  ── PERBANDINGAN PARADIGMA ──')
    print(f'    Forward Chaining   : {fc_n} firing event (data-driven)')
    print(f'    Backward Chaining  : {bc_n} rule diperiksa (goal-driven)')
    print(f'    Kesimpulan         : kedua paradigma menghasilkan kelas={kelas_pred} '
          f'(konsisten)' if bc[kelas_pred]['proved'] else
          f'    Kesimpulan         : FC=kelas {kelas_pred}, BC tidak membuktikan goal yg sama (cek input)')
    print('═' * 70)

if RUN_MODE.interactive:
    try:
        interactive_wizard()
    except (KeyboardInterrupt, EOFError):
        print('\n[INFO] Mode interaktif dibatalkan.')
