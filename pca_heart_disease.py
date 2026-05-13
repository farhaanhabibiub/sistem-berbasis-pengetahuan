# -*- coding: utf-8 -*-
"""
Implementasi PCA - Cleveland Heart Disease Dataset
Versi script (dikonversi dari notebook Colab agar bisa dijalankan di terminal lokal).

Cara menjalankan:
    1. (opsional) buat virtual env: python -m venv .venv && .venv\\Scripts\\activate
    2. pip install -r requirements.txt
    3. python pca_heart_disease.py
"""

import sys
import io

# Pastikan stdout mendukung Unicode (untuk karakter ✓, ±, dll. di Windows)
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches  # noqa: F401  (dipertahankan agar paritas dgn notebook)
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi visualisasi
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
sns.set_style('whitegrid')

print('=' * 70)
print('IMPLEMENTASI PCA - CLEVELAND HEART DISEASE DATASET')
print('=' * 70)
print('Library berhasil di-import!\n')

# =====================================================================
# TAHAP 1: LOAD DATASET
# =====================================================================
url = ('https://archive.ics.uci.edu/ml/'
       'machine-learning-databases/heart-disease/processed.cleveland.data')

columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal', 'target'
]

df = pd.read_csv(url, names=columns, na_values='?')

print('=' * 70)
print('TAHAP 1: LOAD DATASET')
print('=' * 70)
print(f'\nSumber  : UCI Machine Learning Repository')
print(f'Dataset : Cleveland Heart Disease (processed)')
print(f'Shape   : {df.shape[0]} baris × {df.shape[1]} kolom')
print(f'\n--- Info Dataset ---')
print(df.info())
print(f'\n--- 5 Baris Pertama ---')
print(df.head().to_string())

# =====================================================================
# TAHAP 2: EKSPLORASI DATA AWAL (EDA)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 2: EKSPLORASI DATA AWAL (EDA)')
print('=' * 70)

# Cek missing values
print('\n--- Missing Values ---')
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
    print(f'\nTotal missing values: {df.isnull().sum().sum()}')
    print('Kolom dengan missing values:')
    for col in missing[missing > 0].index:
        print(f'  - {col}: {missing[col]} nilai kosong ({missing[col]/len(df)*100:.1f}% dari total data)')
else:
    print('Tidak ada missing values!')

# Distribusi target dengan persentase
print('\n--- Distribusi Target (SEBELUM binarisasi) ---')
total = len(df)
print(f'Total data: {total} pasien')
print(f'  Nilai 0 (Sehat / Tidak Ada Penyakit) : {(df["target"] == 0).sum()} pasien  ({(df["target"] == 0).sum()/total*100:.1f}%)')
print(f'  Nilai 1 (Penyakit Tingkat 1)         : {(df["target"] == 1).sum()} pasien  ({(df["target"] == 1).sum()/total*100:.1f}%)')
print(f'  Nilai 2 (Penyakit Tingkat 2)         : {(df["target"] == 2).sum()} pasien  ({(df["target"] == 2).sum()/total*100:.1f}%)')
print(f'  Nilai 3 (Penyakit Tingkat 3)         : {(df["target"] == 3).sum()} pasien  ({(df["target"] == 3).sum()/total*100:.1f}%)')
print(f'  Nilai 4 (Penyakit Tingkat 4)         : {(df["target"] == 4).sum()} pasien  ({(df["target"] == 4).sum()/total*100:.1f}%)')
print(f'  ─────────────────────────────────────────────────────────')
print(f'  Sehat (target = 0)       : {(df["target"] == 0).sum()} pasien  ({(df["target"] == 0).sum()/total*100:.1f}%)')
print(f'  Sakit PJK (target 1–4)  : {(df["target"] > 0).sum()} pasien  ({(df["target"] > 0).sum()/total*100:.1f}%)')

# Visualisasi distribusi target
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie chart
labels_pie = ['Sehat\n(target=0)', 'Sakit PJK\n(target 1–4)']
sizes = [(df['target'] == 0).sum(), (df['target'] > 0).sum()]
colors_pie = ['#3b82f6', '#ef4444']
explode = (0.05, 0.05)
wedges, texts, autotexts = axes[0].pie(
    sizes, explode=explode, labels=labels_pie,
    colors=colors_pie, autopct='%1.1f%%',
    startangle=90, textprops={'fontsize': 11})
for at in autotexts:
    at.set_fontweight('bold')
axes[0].set_title('Distribusi Kelas Target\n(Binary: Sehat vs Sakit PJK)',
                   fontweight='bold', fontsize=12)

# Bar chart distribusi nilai target 0–4
target_counts = df['target'].value_counts().sort_index()
bar_colors = ['#3b82f6', '#fbbf24', '#f97316', '#ef4444', '#7c3aed']
bars = axes[1].bar(target_counts.index, target_counts.values,
                    color=bar_colors, edgecolor='white', linewidth=0.8)
axes[1].set_xlabel('Nilai Target\n(0 = Sehat, 1–4 = Tingkat Keparahan Penyakit)', fontsize=11)
axes[1].set_ylabel('Jumlah Pasien', fontsize=11)
axes[1].set_title('Distribusi Nilai Target (0–4)\nDemografi Dataset Cleveland', fontweight='bold', fontsize=12)
axes[1].set_xticks([0, 1, 2, 3, 4])
axes[1].set_xticklabels(['0\n(Sehat)', '1\n(Ringan)', '2\n(Sedang)', '3\n(Berat)', '4\n(Kritis)'])
for bar, count in zip(bars, target_counts.values):
    pct = count / total * 100
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                 f'{count}\n({pct:.1f}%)', ha='center', va='bottom',
                 fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('00_distribusi_target.png', dpi=150, bbox_inches='tight')
plt.show()
print('\n[✓] Plot distribusi target tersimpan: 00_distribusi_target.png')

# Statistik deskriptif
print('\n--- Statistik Deskriptif ---')
print(df.describe().round(2).to_string())

# =====================================================================
# TAHAP 3: PREPROCESSING
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 3: PREPROCESSING')
print('=' * 70)

n_before = len(df)

# Tampilkan baris mana yang mengandung missing values
print('\n--- Baris yang mengandung Missing Values ---')
missing_rows = df[df.isnull().any(axis=1)]
print(f'Jumlah baris dengan missing values: {len(missing_rows)}')
print(missing_rows[['ca', 'thal']].to_string())
print('\n→ Kolom "ca" (jumlah pembuluh darah) dan "thal" (thalassemia)')
print('  adalah atribut kategorikal/ordinal sehingga imputasi (misal: mean/median)')
print('  tidak tepat digunakan. Listwise deletion dipilih karena data hilang')
print('  hanya 6 baris (1.98%), jauh di bawah batas toleransi 5%.')

# Hapus baris dengan missing values
df = df.dropna()
df['target_binary'] = (df['target'] > 0).astype(int)
n_after = len(df)

print(f'\n--- Ringkasan Pembersihan Data ---')
print(f'  Data SEBELUM pembersihan : {n_before} baris')
print(f'               ↓ Dihapus  : {n_before - n_after} baris (mengandung missing values pada kolom ca & thal)')
print(f'  Data SETELAH pembersihan : {n_after} baris (siap digunakan untuk analisis)')
print(f'\n--- Target Binary (Setelah Konversi) ---')
print(f'  0 (Sehat)  : {(df["target_binary"] == 0).sum()} pasien ({(df["target_binary"] == 0).sum()/n_after*100:.1f}%)')
print(f'  1 (Sakit)  : {(df["target_binary"] == 1).sum()} pasien ({(df["target_binary"] == 1).sum()/n_after*100:.1f}%)')

X = df[columns[:-1]]
y = df['target_binary']

print(f'\nShape fitur (X)  : {X.shape} → 297 data × 13 fitur')
print(f'Shape target (y) : {y.shape} → 297 label kelas biner')

# =====================================================================
# Distribusi 13 Fitur
# =====================================================================
feature_desc = {
    'age': 'Usia (tahun)',
    'sex': 'Jenis Kelamin (0/1)',
    'cp': 'Tipe Nyeri Dada (1-4)',
    'trestbps': 'Tek. Darah Istirahat (mmHg)',
    'chol': 'Kolesterol Serum (mg/dl)',
    'fbs': 'Gula Darah Puasa (0/1)',
    'restecg': 'Hasil ECG Istirahat (0-2)',
    'thalach': 'Detak Jantung Maks. (bpm)',
    'exang': 'Angina-Olahraga (0/1)',
    'oldpeak': 'Depresi ST (0-6.2)',
    'slope': 'Kemiringan ST (1-3)',
    'ca': 'Jml Pembuluh Utama (0-3)',
    'thal': 'Thalassemia (3/6/7)'
}

fig, axes = plt.subplots(3, 5, figsize=(22, 13))
fig.suptitle('Distribusi 13 Fitur Cleveland Heart Disease Dataset\n'
             'Sumbu X = Nilai Atribut | Sumbu Y = Frekuensi (Jumlah Pasien)',
             fontsize=15, fontweight='bold', y=1.02)

for i, col in enumerate(X.columns):
    ax = axes[i // 5, i % 5]
    ax.hist(X[col], bins=25, color='#3b82f6', alpha=0.75, edgecolor='white')
    ax.set_title(f'{col}\n({feature_desc[col]})', fontsize=9, fontweight='bold')
    ax.set_xlabel('Nilai Atribut', fontsize=8)
    ax.set_ylabel('Frekuensi (Jml Pasien)', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.axvline(X[col].mean(), color='red', linestyle='--',
               linewidth=1.5, label=f'Mean={X[col].mean():.1f}')
    ax.legend(fontsize=7, loc='upper right')

for j in range(len(X.columns), 15):
    axes[j // 5, j % 5].set_visible(False)

plt.tight_layout()
plt.savefig('01_distribusi_fitur.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] Plot distribusi fitur tersimpan: 01_distribusi_fitur.png')
print('    Catatan: Garis merah putus-putus = nilai rata-rata (mean) setiap fitur')

# =====================================================================
# TAHAP 4: ANALISIS KORELASI (JUSTIFIKASI PCA)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 4: ANALISIS KORELASI (JUSTIFIKASI PCA)')
print('=' * 70)
print('\nKorelasi dihitung menggunakan Koefisien Korelasi Pearson (r).')
print('Rumus: r = Σ[(xi - x̄)(yi - ȳ)] / √[Σ(xi-x̄)² · Σ(yi-ȳ)²]')
print('Rentang nilai: -1 (korelasi negatif sempurna) s/d +1 (korelasi positif sempurna)')
print('Threshold |r| > 0.25 dipilih berdasarkan skala Cohen (1988): mulai berada pada')
print('kategori lemah-sedang yang bermakna secara praktis untuk dataset biomedis.')

corr_matrix = X.corr()

print('\n--- Pasangan Fitur dengan Korelasi |r| > 0.25 ---')
high_corr = []
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.25:
            high_corr.append({
                'Fitur_1': corr_matrix.columns[i],
                'Fitur_2': corr_matrix.columns[j],
                'r (Pearson)': round(r, 3),
                'Interpretasi': 'Sedang' if abs(r) < 0.5 else ('Kuat' if abs(r) < 0.7 else 'Sangat Kuat')
            })

df_corr = pd.DataFrame(high_corr).sort_values('r (Pearson)', key=abs, ascending=False)
print(df_corr.to_string(index=False))
print(f'\nTotal pasangan fitur berkorelasi (|r| > 0.25): {len(df_corr)} pasangan')

# Heatmap korelasi
fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
cmap = sns.diverging_palette(220, 20, as_cmap=True)

sns.heatmap(corr_matrix,
            mask=mask,
            cmap=cmap,
            vmax=1.0, vmin=-1.0,
            center=0,
            annot=True,
            fmt='.2f',
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Koefisien Korelasi Pearson (r)', 'shrink': 0.8},
            annot_kws={'size': 9},
            ax=ax)

ax.set_title('Matriks Korelasi Pearson – 13 Fitur Cleveland Dataset\n'
             'Skala warna: Merah = korelasi positif kuat (+1), Biru = korelasi negatif kuat (−1)\n'
             'Nilai mendekati 0 (putih) = tidak ada hubungan linear antar fitur',
             fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('02_matriks_korelasi.png', dpi=150, bbox_inches='tight')
plt.show()

print('\n[✓] Heatmap korelasi tersimpan: 02_matriks_korelasi.png')
print('\nINTERPRETASI HEATMAP:')
print('  • Warna MERAH  (+0.5 s/d +1.0) = korelasi positif kuat (satu fitur naik, yang lain ikut naik)')
print('  • Warna BIRU   (−0.5 s/d −1.0) = korelasi negatif kuat (satu naik, yang lain turun)')
print('  • Warna PUTIH  (sekitar 0.0)   = tidak ada hubungan linear')
print('\n⚠ KESIMPULAN: Terdapat multikolinearitas antar fitur (|r| > 0.25 pada beberapa pasangan),')
print('  sehingga PCA DIPERLUKAN untuk menghilangkan redundansi dan memadatkan informasi.')

# =====================================================================
# TAHAP 5: STANDARDISASI (Z-SCORE)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 5: STANDARDISASI (Z-SCORE)')
print('=' * 70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print('\nRumus Z-Score: z = (x − μ) / σ')
print('Tujuan       : Menyamakan skala semua fitur agar PCA tidak bias')
print('               karena perbedaan satuan dan rentang nilai antar fitur.')
print('Contoh       : Fitur "chol" (100–600 mg/dl) vs "fbs" (0–1) — skala berbeda jauh.')
print('               Tanpa standardisasi, PCA akan didominasi oleh fitur berskala besar.')

print('\n--- Perbandingan Sebelum dan Setelah Standardisasi ---')
print(f'  {"Fitur":<12} {"Mean Sebelum":>14} {"Std Sebelum":>12} {"Mean Sesudah":>14} {"Std Sesudah":>12}')
print(f'  {"-"*66}')
for col in X.columns:
    print(f'  {col:<12} {X[col].mean():>14.4f} {X[col].std():>12.4f} '
          f'{X_scaled_df[col].mean():>14.8f} {X_scaled_df[col].std():>12.8f}')

print(f'\n[✓] Setelah standardisasi: Mean ≈ 0, Std ≈ 1 untuk semua fitur')
print(f'    Shape data terstandardisasi: {X_scaled.shape}')

# =====================================================================
# TAHAP 6: MATRIKS KOVARIANS (PERHITUNGAN MANUAL + VERIFIKASI)
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 6: MATRIKS KOVARIANS (PERHITUNGAN MANUAL + VERIFIKASI)')
print('=' * 70)

n = X_scaled.shape[0]
X_centered = X_scaled - X_scaled.mean(axis=0)
cov_manual = (1 / (n - 1)) * (X_centered.T @ X_centered)

cov_matrix = np.cov(X_scaled.T)

print(f'\nLangkah 1: Data distandarisasi → X_std (shape: {X_scaled.shape})')
print(f'Langkah 2: Cov = (1/(n-1)) × X_std.T × X_std')
print(f'           = (1/{n-1}) × (297×13).T × (297×13)')
print(f'           = (1/{n-1}) × (13×297) × (297×13)')
print(f'           → Matriks kovarians berukuran (13 × 13)')
print(f'\nShape matriks kovarians: {cov_matrix.shape}')
print(f'\nVerifikasi: |Cov_manual - Cov_numpy| maks = {np.max(np.abs(cov_manual - cov_matrix)):.2e} ✓')

print('\n--- Matriks Kovarians (5 fitur pertama: age, sex, cp, trestbps, chol) ---')
print('Catatan: Diagonal = varians tiap fitur (≈1.0 karena sudah distandarisasi)')
print('         Off-diagonal = kovarians antar pasangan fitur (≈ korelasi Pearson)')
print()
print(pd.DataFrame(cov_matrix[:5, :5],
                    columns=X.columns[:5],
                    index=X.columns[:5]).round(4).to_string())

print('\n--- Matriks Kovarians Lengkap (13×13) ---')
print(pd.DataFrame(cov_matrix, columns=X.columns, index=X.columns).round(3).to_string())

# =====================================================================
# TAHAP 7: EIGENVALUE & EIGENVECTOR
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 7: EIGENVALUE & EIGENVECTOR (PERHITUNGAN MANUAL)')
print('=' * 70)

eigenvalues_raw, eigenvectors_raw = np.linalg.eig(cov_matrix)

idx = eigenvalues_raw.argsort()[::-1]
eigenvalues = eigenvalues_raw[idx].real
eigenvectors = eigenvectors_raw[:, idx].real

print('\nProses dekomposisi eigen dari matriks kovarians:')
print('  Σ · v = λ · v')
print('  di mana: Σ = matriks kovarians (13×13)')
print('           λ = eigenvalue (skalar)')
print('           v = eigenvector (vektor 13 dimensi)')

print(f'\n[✓] Diperoleh {len(eigenvalues)} pasang eigenvalue-eigenvector (sesuai jumlah fitur)')

total_var = eigenvalues.sum()
print(f'    Total eigenvalue (= total varians): {total_var:.4f}')

print('\n--- Tabel Eigenvalue (diurutkan dari terbesar) ---')
print(f'{"PC":<6} {"Eigenvalue (λ)":>16} {"Varians (%)":>12} {"Kumulatif (%)":>14} {"λ > 1? (Kaiser)":>16}')
print('-' * 68)

eigenvalue_table = []
cumulative = 0
for i, ev in enumerate(eigenvalues):
    var_pct = (ev / total_var) * 100
    cumulative += var_pct
    kaiser_mark = '✓ Pilih' if ev > 1.0 else '✗ Buang'
    print(f'  PC{i+1:<3} {ev:>16.4f} {var_pct:>12.2f}% {cumulative:>13.2f}% {kaiser_mark:>16}')
    eigenvalue_table.append({
        'Komponen': f'PC{i+1}',
        'Eigenvalue': round(ev, 4),
        'Varians (%)': round(var_pct, 2),
        'Kumulatif (%)': round(cumulative, 2)
    })

df_eigen = pd.DataFrame(eigenvalue_table)
n_kaiser = sum(1 for ev in eigenvalues if ev > 1.0)
print(f'\n[INFO] Kaiser Criterion (Kaiser, 1960): Pilih PC dengan eigenvalue λ > 1.0')
print(f'       Justifikasi: λ > 1 berarti PC menjelaskan varians lebih besar dari satu')
print(f'       variabel terstandardisasi (varians tiap variabel std = 1.0)')
print(f'       → Jumlah PC yang dipilih: {n_kaiser} komponen')

# =====================================================================
# Perbandingan Threshold + Scree Plot
# =====================================================================
explained_var = (eigenvalues / total_var) * 100
cumulative_var = np.cumsum(explained_var)

print('=' * 70)
print('PERBANDINGAN THRESHOLD VARIANS KUMULATIF')
print('=' * 70)
print(f'\n{"Threshold":>12} {"Jumlah PC":>10} {"Varians Tercakup":>18} {"Fitur Dikurangi":>16}')
print('-' * 60)
for thresh in [80, 85, 90, 95]:
    n_pc = np.searchsorted(cumulative_var, thresh) + 1
    actual_var = cumulative_var[n_pc - 1]
    print(f'  {thresh}%{"":>8} {n_pc:>10} {actual_var:>16.2f}% {13 - n_pc:>14} fitur dihilangkan')

print('\nKeterangan: Semakin tinggi threshold, semakin banyak PC yang diperlukan')
print('            → trade-off antara kelengkapan informasi vs efisiensi reduksi')

fig, axes = plt.subplots(1, 2, figsize=(17, 7))

# --- Scree Plot ---
ax1 = axes[0]
colors_bar = ['#3b82f6' if ev > 1.0 else '#94a3b8' for ev in eigenvalues]
bars = ax1.bar(range(1, 14), explained_var, color=colors_bar,
               edgecolor='white', linewidth=0.5, alpha=0.85)

ax1_twin = ax1.twinx()
ax1_twin.plot(range(1, 14), cumulative_var, 'ro-',
              markersize=6, linewidth=2, label='Kumulatif')

thresh_styles = {
    80: ('green', '-', '80% (Hair et al., 2014: rekomendasi minimum klinis)'),
    85: ('olive', '--', '85%'),
    90: ('orange', ':', '90%'),
    95: ('purple', '-.', '95%')
}
for thresh, (color, ls, label) in thresh_styles.items():
    ax1_twin.axhline(y=thresh, color=color, linestyle=ls,
                     linewidth=1.3, alpha=0.8, label=f'Threshold {label}')

ax1_twin.set_ylabel('Kumulatif Varians (%)', color='red')
ax1_twin.tick_params(axis='y', labelcolor='red')
ax1_twin.legend(loc='center right', fontsize=7.5)
ax1.set_xlabel('Principal Component')
ax1.set_ylabel('Explained Variance (%)')
ax1.set_title('Scree Plot\nBiru = PC terpilih (λ > 1), Abu-abu = PC dibuang\n'
              'Garis kumulatif menunjukkan akumulasi varians terjelaskan',
              fontweight='bold', fontsize=10)
ax1.set_xticks(range(1, 14))
ax1.set_xticklabels([f'PC{i}' for i in range(1, 14)], rotation=45)
for bar, pct in zip(bars, explained_var):
    if pct > 4:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.2,
                 f'{pct:.1f}%', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

# --- Eigenvalue Plot ---
ax2 = axes[1]
ax2.plot(range(1, 14), eigenvalues, 'bo-', markersize=8, linewidth=2, label='Eigenvalue')
ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2,
            label='Kaiser Criterion: λ = 1.0\n(Kaiser, 1960)')
ax2.fill_between(range(1, 14), eigenvalues, alpha=0.1, color='blue')

for i, ev in enumerate(eigenvalues):
    if ev > 1.0:
        ax2.plot(i + 1, ev, 'go', markersize=14, alpha=0.25)
    ax2.annotate(f'λ={ev:.2f}', (i + 1, ev),
                 textcoords='offset points', xytext=(8, 5),
                 fontsize=7.5, fontweight='bold',
                 color='darkblue' if ev > 1.0 else 'gray')

ax2.set_xlabel('Principal Component')
ax2.set_ylabel('Eigenvalue (λ)')
ax2.set_title('Eigenvalue Plot + Kaiser Criterion\n'
              'Komponen terpilih (hijau, λ > 1) menjelaskan varians\n'
              'lebih besar dari 1 variabel terstandardisasi',
              fontweight='bold', fontsize=10)
ax2.set_xticks(range(1, 14))
ax2.set_xticklabels([f'PC{i}' for i in range(1, 14)], rotation=45)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig('03_scree_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] Scree plot tersimpan: 03_scree_plot.png')

# =====================================================================
# TAHAP 8: TERAPKAN PCA
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 8: TERAPKAN PCA (REDUKSI DIMENSI)')
print('=' * 70)

n_components = n_kaiser
print(f'\nJumlah komponen terpilih (Kaiser Criterion, λ > 1.0): {n_components}')

pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

print(f'\n--- Hasil Transformasi PCA ---')
print(f'  Shape SEBELUM PCA : {X_scaled.shape} (297 pasien × 13 fitur asli)')
print(f'  Shape SETELAH PCA : {X_pca.shape} (297 pasien × {n_components} principal components)')
print(f'  Pengurangan dimensi: 13 → {n_components} ({(1 - n_components/13)*100:.1f}% reduksi jumlah fitur)')

total_explained = sum(pca.explained_variance_ratio_) * 100
print(f'\n--- Explained Variance per Komponen ---')
print(f'{"Komponen":<10} {"Varians (%)":>12} {"Kumulatif (%)":>14}')
print('-' * 38)
cumulative_check = 0
for i, var in enumerate(pca.explained_variance_ratio_):
    cumulative_check += var * 100
    print(f'  PC{i+1:<6} {var*100:>12.2f}% {cumulative_check:>13.2f}%')

print(f'\n  TOTAL VARIANS TERJELASKAN: {total_explained:.2f}%')
print(f'  Interpretasi: {total_explained:.2f}% informasi dari 13 fitur asli berhasil')
print(f'  dipadatkan ke dalam {n_components} Principal Components.')
print(f'  Sisa {100-total_explained:.2f}% merupakan varians yang tidak tertangkap')
print(f'  (dapat dianggap sebagai noise atau informasi redundan yang tidak signifikan).')

pc_columns = [f'PC{i+1}' for i in range(n_components)]
df_pca = pd.DataFrame(X_pca, columns=pc_columns)
df_pca['target'] = y.values

print(f'\n--- 5 Baris Pertama Data Tereduksi ---')
print(df_pca.head().to_string())

# =====================================================================
# TAHAP 9: COMPONENT LOADINGS
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 9: COMPONENT LOADINGS (INTERPRETASI PC)')
print('=' * 70)

loadings = pd.DataFrame(
    pca.components_.T,
    columns=pc_columns,
    index=X.columns
)

print('\n--- Matriks Loading (Kontribusi Fitur Asli terhadap PC) ---')
print('Rentang nilai loading: −1.0 (kontribusi negatif penuh) s/d +1.0 (kontribusi positif penuh)')
print('Interpretasi loading (Comrey & Lee, 1992):')
print('  |loading| < 0.32  : Dapat diabaikan (poor)')
print('  |loading| 0.32–0.44: Kontribusi lemah (poor-fair)')
print('  |loading| ≥ 0.45  : Kontribusi bermakna (fair s/d excellent)')
print()
print(loadings.round(3).to_string())

print('\n--- Top 3 Fitur Dominan per Komponen ---')
for col in loadings.columns:
    top3 = loadings[col].abs().sort_values(ascending=False).head(3)
    features = []
    for feat_name, val in top3.items():
        sign = '+' if loadings.loc[feat_name, col] > 0 else '-'
        features.append(f'{feat_name} ({sign}{val:.3f})')
    pc_var = pca.explained_variance_ratio_[int(col[2:])-1] * 100
    print(f'\n  {col} ({pc_var:.1f}% varians):')
    for f in features:
        print(f'    • {f}')

fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(loadings,
            cmap='RdBu_r',
            center=0,
            vmin=-0.4, vmax=0.4,
            annot=True,
            fmt='.3f',
            linewidths=0.5,
            cbar_kws={'label': 'Loading Value (−0.4 s/d +0.4)'},
            annot_kws={'size': 9},
            ax=ax)
ax.set_title(f'PCA Component Loadings ({n_components} Komponen)\n'
             f'Skala warna ±0.4 (Comrey & Lee, 1992): Merah = loading positif, Biru = negatif\n'
             f'Nilai mendekati 0 (putih) = fitur tidak berkontribusi pada PC tersebut',
             fontsize=11, fontweight='bold', pad=15)
ax.set_ylabel('Fitur Asli (13 Atribut)')
ax.set_xlabel('Principal Component')
plt.tight_layout()
plt.savefig('04_component_loadings.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] Loading heatmap tersimpan: 04_component_loadings.png')
print('\nCatatan: Skala ±0.4 dipilih agar perbedaan kontribusi antar fitur lebih')
print('  mudah terlihat secara visual (mayoritas loading < 0.4).')
print('  Loading > ±0.4 = warna jenuh (merah/biru pekat) = fitur dominan.')

# =====================================================================
# Scatter Plot PCA
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

scatter_pairs = [(0, 1), (0, 2), (1, 2)]
titles = ['PC1 vs PC2', 'PC1 vs PC3', 'PC2 vs PC3']

for ax, (pc_x, pc_y), title in zip(axes, scatter_pairs, titles):
    for label, color, name, marker in [(0, '#3b82f6', 'Sehat (0)', 'o'),
                                        (1, '#ef4444', 'Sakit PJK (1)', '^')]:
        mask = y.values == label
        ax.scatter(X_pca[mask, pc_x], X_pca[mask, pc_y],
                   c=color, alpha=0.6, s=35, label=name,
                   marker=marker, edgecolors='white', linewidth=0.3)

    ax.set_xlabel(f'PC{pc_x+1} — menjelaskan {pca.explained_variance_ratio_[pc_x]*100:.1f}% varians\n(Nilai = skor proyeksi pasien pada komponen ini)',
                  fontsize=9)
    ax.set_ylabel(f'PC{pc_y+1} — menjelaskan {pca.explained_variance_ratio_[pc_y]*100:.1f}% varians\n(Nilai = skor proyeksi pasien pada komponen ini)',
                  fontsize=9)
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.3, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.3, alpha=0.5)

plt.suptitle('Scatter Plot Principal Components: Pemisahan Kelas Sehat vs Sakit PJK\n'
             'Titik biru (○) = Sehat, Segitiga merah (△) = Sakit PJK',
             fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('05_scatter_pca.png', dpi=150, bbox_inches='tight')
plt.show()
print('[✓] Scatter plot PCA tersimpan: 05_scatter_pca.png')
print('\nInterpretasi: Semakin terpisah titik biru dan merah, semakin baik')
print('  PC tersebut dalam membedakan pasien sehat dan sakit.')
print('  Pemisahan yang tidak sempurna menunjukkan sifat dataset yang')
print('  memerlukan klasifier (Fuzzy Tsukamoto + Forward Chaining).')

# =====================================================================
# TAHAP 10: VERIFIKASI ORTOGONALITAS
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 10: VERIFIKASI ORTOGONALITAS')
print('=' * 70)

pc_corr = np.corrcoef(X_pca.T)
print('\n--- Matriks Korelasi antar Principal Components ---')
print(pd.DataFrame(pc_corr, columns=pc_columns, index=pc_columns).round(6).to_string())
print('\n[✓] Semua korelasi antar PC ≈ 0.000000')
print('    Ini membuktikan PCA berhasil menghilangkan multikolinearitas!')
print('    Setiap PC bersifat ORTOGONAL (independen satu sama lain).')
print('\n    Manfaat untuk Fuzzy Tsukamoto: Tidak ada redundansi informasi')
print('    antar variabel input — setiap PC membawa informasi unik.')

# =====================================================================
# TAHAP 11: SIMPAN HASIL
# =====================================================================
print('\n' + '=' * 70)
print('TAHAP 11: SIMPAN HASIL')
print('=' * 70)

df_pca.to_csv('cleveland_pca_reduced.csv', index=False)
print(f'[✓] Dataset tereduksi tersimpan: cleveland_pca_reduced.csv')
print(f'    Shape: {df_pca.shape} | Kolom: {list(df_pca.columns)}')

# Simpan dataset bersih (fitur asli, urutan baris identik dgn cleveland_pca_reduced.csv)
# Dipakai oleh fuzzy_forward_chaining.py untuk membangun MF berbasis literatur medis.
df_clean = X.copy()
df_clean['target'] = y.values
df_clean.to_csv('cleveland_clean.csv', index=False)
print(f'[✓] Dataset bersih (fitur asli) tersimpan: cleveland_clean.csv')
print(f'    Shape: {df_clean.shape}  → digunakan modul fuzzy untuk MF klinis')

loadings.to_csv('pca_loadings.csv')
print(f'[✓] Component loadings tersimpan: pca_loadings.csv')

df_eigen.to_csv('pca_eigenvalues.csv', index=False)
print(f'[✓] Tabel eigenvalue tersimpan: pca_eigenvalues.csv')

# =====================================================================
# RINGKASAN
# =====================================================================
print('\n' + '=' * 70)
print('RINGKASAN IMPLEMENTASI PCA')
print('=' * 70)

print(f'''
┌─────────────────────────────────────────────────────────────────┐
│                    HASIL IMPLEMENTASI PCA                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Dataset     : Cleveland Heart Disease (UCI ML Repository)      │
│  Total data  : 303 baris asli → {n_after} baris (6 baris missing values │
│                pada kolom ca & thal dihapus = listwise deletion) │
│  Fitur asli  : 13 atribut                                       │
│  Komponen    : {n_components} principal components (Kaiser Criterion, λ > 1) │
│  Varians     : {sum(pca.explained_variance_ratio_)*100:.2f}% total varians terjelaskan           │
│  Reduksi     : 13 → {n_components} fitur ({(1-n_components/13)*100:.1f}% pengurangan dimensi)      │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│  INTERPRETASI KOMPONEN:                                         │''')

for i in range(n_components):
    top_feat = loadings[f'PC{i+1}'].abs().sort_values(ascending=False).head(2)
    feat_names = ', '.join(top_feat.index)
    var_pct = pca.explained_variance_ratio_[i] * 100
    print(f'│    PC{i+1} ({var_pct:5.2f}%): {feat_names:<42s} │')

print(f'''
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│  RELEVANSI UNTUK SISTEM PAKAR HIBRIDA:                          │
│                                                                 │
│  • {n_components} PC menjadi input variabel Fuzzy Tsukamoto              │
│  • Jumlah aturan fuzzy: maks 2^{n_components} = {2**n_components} rules (vs ribuan)      │
│  • Output Tsukamoto → fakta baru → Forward Chaining             │
│  • Multikolinearitas TERELIMINASI (korelasi antar PC ≈ 0)       │
│                                                                 │
│  ALUR: Dataset → Standardisasi → PCA → Fuzzy Tsukamoto →       │
│        Forward Chaining → Klasifikasi Risiko + Rekomendasi      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
''')

print('File output yang dihasilkan:')
print('  [PNG] 00_distribusi_target.png    - Pie chart + bar chart distribusi pasien')
print('  [PNG] 01_distribusi_fitur.png     - Distribusi 13 fitur (dengan label sumbu)')
print('  [PNG] 02_matriks_korelasi.png     - Heatmap korelasi Pearson (skala ±1)')
print('  [PNG] 03_scree_plot.png           - Scree plot + perbandingan threshold 80/85/90/95%')
print('  [PNG] 04_component_loadings.png   - Loading heatmap (skala ±0.4, Comrey & Lee 1992)')
print('  [PNG] 05_scatter_pca.png          - Scatter plot PC1 vs PC2 vs PC3')
print('  [CSV] cleveland_pca_reduced.csv   - Dataset tereduksi')
print('  [CSV] pca_loadings.csv            - Component loadings')
print('  [CSV] pca_eigenvalues.csv         - Tabel eigenvalue')
print(f"\n{'=' * 70}")
print('SELESAI! Dataset siap digunakan untuk Fuzzy Tsukamoto.')
print(f"{'=' * 70}")
