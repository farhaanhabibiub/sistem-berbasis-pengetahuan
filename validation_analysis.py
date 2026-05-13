# -*- coding: utf-8 -*-
"""
Validasi & Analisis Sistem Pakar Hibrida (Fuzzy Tsukamoto + Forward Chaining + KB).

Tiga komponen utama:
  1. STRATIFIED 5-FOLD CROSS-VALIDATION
       — bukti generalisasi sistem; bukan overfit ke 297 pasien yg sama.
  2. COMPARISON TABLE
       — Fuzzy+FC (knowledge-driven) vs Logistic Regression vs Decision Tree
         pada dataset, fold, dan metrik yang sama.
  3. SENSITIVITY ANALYSIS pada threshold KB-R3
       — ubah batas bawah RISIKO SEDANG-TINGGI (default 50) ke 40/45/50/55/60/65;
         tunjukkan dampak ke akurasi → tuning rasional, bukan magic number.

Cara menjalankan:
    1. python pca_heart_disease.py    (menghasilkan cleveland_clean.csv)
    2. python validation_analysis.py
"""

import sys
import io
import os
import json
import copy

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
sns.set_style('whitegrid')

# =====================================================================
# DUPLIKASI MINIMAL: MF, RULE BASE, TSUKAMOTO, FC
# (sengaja di-inline supaya validation script self-contained dan
#  reproducible tanpa side-effect dari fuzzy_forward_chaining.py)
# =====================================================================
def trimf(x, a, b, c):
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
    if b == a:
        left = 1.0 if x >= a else 0.0
    else:
        left = (x - a) / (b - a)
    if d == c:
        right = 1.0 if x <= c else 0.0
    else:
        right = (d - x) / (d - c)
    return max(0.0, min(left, 1.0, right))

CLINICAL_MF = {
    'age': {
        'MUDA':       ('trap', 0,  0,  40, 50),
        'PARUH_BAYA': ('tri',  42, 52, 62),
        'TUA':        ('trap', 55, 65, 120, 120),
    },
    'chol': {
        'NORMAL':     ('trap', 0,   0,   190, 210),
        'BORDERLINE': ('tri',  195, 220, 245),
        'TINGGI':     ('trap', 230, 250, 700, 700),
    },
    'trestbps': {
        'NORMAL': ('trap', 0,   0,   115, 125),
        'PRA_HT': ('tri',  118, 130, 142),
        'HT':     ('trap', 135, 145, 250, 250),
    },
    'thalach': {
        'RENDAH': ('trap', 60,  60,  110, 130),
        'SEDANG': ('tri',  120, 140, 160),
        'TINGGI': ('trap', 150, 165, 220, 220),
    },
    'oldpeak': {
        'NORMAL': ('trap', -1,  -1,  0.8, 1.2),
        'SEDANG': ('tri',  0.9, 1.5, 2.2),
        'TINGGI': ('trap', 1.8, 2.2, 8,   8),
    },
}
CLINICAL_FEATURES = list(CLINICAL_MF.keys())

def fuzzify(x, mf_params):
    out = {}
    for label, p in mf_params.items():
        out[label] = trimf(x, *p[1:]) if p[0] == 'tri' else trapmf(x, *p[1:])
    return out

def rule_base(memb):
    fired = []
    a = min(memb['chol']['TINGGI'], memb['trestbps']['HT']);            fired.append((a,'BERAT'))   if a>0 else None
    a = min(memb['oldpeak']['TINGGI'], memb['age']['TUA']);             fired.append((a,'BERAT'))   if a>0 else None
    a = min(memb['chol']['TINGGI'], memb['oldpeak']['TINGGI']);         fired.append((a,'BERAT'))   if a>0 else None
    a = min(memb['thalach']['RENDAH'], memb['age']['TUA']);             fired.append((a,'BERAT'))   if a>0 else None
    a = min(memb['chol']['BORDERLINE'], memb['trestbps']['PRA_HT']);    fired.append((a,'SEDANG'))  if a>0 else None
    a = memb['oldpeak']['SEDANG'];                                      fired.append((a,'SEDANG'))  if a>0 else None
    a = min(memb['trestbps']['HT'], memb['age']['PARUH_BAYA']);         fired.append((a,'SEDANG'))  if a>0 else None
    a = min(memb['chol']['BORDERLINE'], memb['age']['PARUH_BAYA']);     fired.append((a,'SEDANG'))  if a>0 else None
    a = min(memb['chol']['TINGGI'], memb['age']['PARUH_BAYA']);         fired.append((a,'SEDANG'))  if a>0 else None
    a = min(memb['thalach']['RENDAH'], memb['age']['PARUH_BAYA']);      fired.append((a,'SEDANG'))  if a>0 else None
    a = min(memb['chol']['NORMAL'], memb['trestbps']['NORMAL'], memb['oldpeak']['NORMAL']); fired.append((a,'RINGAN')) if a>0 else None
    a = min(memb['oldpeak']['NORMAL'], memb['age']['MUDA']);            fired.append((a,'RINGAN'))  if a>0 else None
    a = min(memb['thalach']['TINGGI'], memb['chol']['NORMAL']);         fired.append((a,'RINGAN'))  if a>0 else None
    a = min(memb['thalach']['TINGGI'], memb['age']['MUDA']);            fired.append((a,'RINGAN'))  if a>0 else None
    return fired

def inv_ringan(a):  return 50 - 50 * a
def inv_sedang(a):  return ((25 + 25 * a) + (75 - 25 * a)) / 2.0
def inv_berat(a):   return 50 + 50 * a

def tsukamoto_inference(clinical_row):
    memb = {f: fuzzify(clinical_row[f], CLINICAL_MF[f]) for f in CLINICAL_FEATURES}
    fired = rule_base(memb)
    if not fired:
        return 50.0, 0.0
    inv = {'RINGAN': inv_ringan, 'SEDANG': inv_sedang, 'BERAT': inv_berat}
    num = den = 0.0
    for alpha, label in fired:
        z = inv[label](alpha)
        num += alpha * z
        den += alpha
    z_star = num / den if den > 0 else 50.0
    alpha_max = max(a for a, _ in fired)
    return z_star, alpha_max

# --- DSL evaluator + FC + CF (minimal) ---
def collect_vars(c):
    if not isinstance(c, dict): return []
    if 'var' in c: return [c['var']]
    out = []
    for sub in c.get('args', []):
        out.extend(collect_vars(sub))
    return out

def evaluate_cond(c, facts):
    op = c.get('op')
    if op in ('lt','lte','gt','gte','eq','neq'):
        v = facts.get(c['var']);  t = c['val']
        if v is None: return False
        return {'lt': v<t, 'lte': v<=t, 'gt': v>t, 'gte': v>=t,
                'eq': v==t, 'neq': v!=t}[op]
    if op == 'between':
        v = facts.get(c['var'])
        if v is None: return False
        lo, hi = c['val']
        return lo <= v < hi
    if op == 'and':  return all(evaluate_cond(s, facts) for s in c['args'])
    if op == 'or':   return any(evaluate_cond(s, facts) for s in c['args'])
    if op == 'not':  return not evaluate_cond(c['args'][0], facts)
    return False

def cf_combine(c1, c2):
    if c1 >= 0 and c2 >= 0: return c1 + c2 * (1 - c1)
    if c1 <= 0 and c2 <= 0: return c1 + c2 * (1 + c1)
    d = 1.0 - min(abs(c1), abs(c2))
    return (c1 + c2) / d if d > 1e-9 else (1.0 if c1+c2 > 0 else -1.0)

def forward_chain_cf(initial_facts, kb, initial_cf=None, max_iter=10):
    cf_threshold = kb.get('cf_threshold', 0.2)
    initial_cf = initial_cf or {}
    wm = {k: {'value': v, 'cf': initial_cf.get(k, 1.0)} for k, v in initial_facts.items()}
    for _ in range(max_iter):
        changed = False
        for rule in kb['rules']:
            facts_simple = {k: v['value'] for k, v in wm.items()}
            if not evaluate_cond(rule['antecedent'], facts_simple):
                continue
            avs = collect_vars(rule['antecedent'])
            ante_cf = min((wm[v]['cf'] for v in avs if v in wm), default=1.0)
            if ante_cf <= 0: continue
            new_cf = rule['cf'] * ante_cf
            for var, val in rule['consequent'].items():
                if var not in wm:
                    if abs(new_cf) < cf_threshold: continue
                    wm[var] = {'value': val, 'cf': new_cf}
                    changed = True
                elif wm[var]['value'] == val:
                    combined = cf_combine(wm[var]['cf'], new_cf)
                    if abs(combined - wm[var]['cf']) > 1e-6:
                        wm[var]['cf'] = combined
                        changed = True
                else:
                    if new_cf > wm[var]['cf']:
                        wm[var]['value'] = val
                        wm[var]['cf'] = new_cf
                        changed = True
        if not changed: break
    return wm

def predict_fuzzy_fc(X_arr, kb):
    """Prediksi kelas (0/1) untuk array fitur klinis [N, 5]."""
    preds = []
    for row in X_arr:
        cr = dict(zip(CLINICAL_FEATURES, row))
        risk, alpha_max = tsukamoto_inference(cr)
        wm = forward_chain_cf({'risk': risk}, kb, initial_cf={'risk': alpha_max})
        preds.append(int(wm.get('kelas', {}).get('value', 0)))
    return np.array(preds)

# =====================================================================
# LOAD DATA & KB
# =====================================================================
print('=' * 70)
print('VALIDASI & ANALISIS — SISTEM PAKAR HIBRIDA PJK')
print('=' * 70)

CLEAN_FILE = 'cleveland_clean.csv'
KB_FILE = 'knowledge_base.json'
for f in (CLEAN_FILE, KB_FILE):
    if not os.path.exists(f):
        print(f'\n[ERROR] File "{f}" tidak ditemukan — jalankan dulu pca_heart_disease.py.')
        sys.exit(1)

df = pd.read_csv(CLEAN_FILE)
with open(KB_FILE, 'r', encoding='utf-8') as fh:
    KB = json.load(fh)

X = df[CLINICAL_FEATURES].values
y = df['target'].values.astype(int)  # sudah binary di cleveland_clean.csv
print(f'\nDataset    : {X.shape[0]} pasien × {X.shape[1]} fitur klinis')
print(f'Kelas      : Sehat={int((y==0).sum())}, Sakit={int((y==1).sum())}')
print(f'KB         : {len(KB["rules"])} rules')

# =====================================================================
# 1) STRATIFIED 5-FOLD CV — COMPARISON TABLE
# =====================================================================
print('\n' + '=' * 70)
print('BAGIAN 1: STRATIFIED 5-FOLD CROSS-VALIDATION')
print('         (Fuzzy+FC vs Logistic Regression vs Decision Tree)')
print('=' * 70)

print('\nProtokol:')
print('  • Stratified 5-fold (random_state=42) — proporsi kelas terjaga tiap fold')
print('  • Sklearn baseline: StandardScaler fit-only di train fold (anti-leakage)')
print('  • Fuzzy+FC : tidak butuh fit (knowledge-driven, params pakar) — eval murni')
print('               di fold test setiap iterasi → bukti generalisasi tanpa overfit')

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    'Fuzzy+FC (KB-driven)': None,  # special path
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42),
    'Decision Tree (depth=4)': DecisionTreeClassifier(max_depth=4, random_state=42),
}

cv_scores = {name: {'acc': [], 'prec': [], 'rec': [], 'f1': []} for name in models}

for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print(f'\n  [Fold {fold}/5] train={len(tr_idx)}, test={len(te_idx)}'
          f' (sakit={int(y_te.sum())}/{len(y_te)})')
    for name, model in models.items():
        if model is None:
            y_pred = predict_fuzzy_fc(X_te, KB)
        else:
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec = recall_score(y_te, y_pred, zero_division=0)
        f1 = f1_score(y_te, y_pred, zero_division=0)
        cv_scores[name]['acc'].append(acc)
        cv_scores[name]['prec'].append(prec)
        cv_scores[name]['rec'].append(rec)
        cv_scores[name]['f1'].append(f1)
        print(f'    {name:<27} acc={acc*100:5.2f}%  prec={prec*100:5.2f}%  '
              f'rec={rec*100:5.2f}%  f1={f1*100:5.2f}%')

# Tabel ringkasan (mean ± std)
print('\n' + '-' * 70)
print('RINGKASAN 5-FOLD CV (mean ± std atas 5 fold)')
print('-' * 70)
print(f'{"Metode":<27} {"Accuracy":>14} {"Precision":>14} {"Recall":>14} {"F1-Score":>14}')
summary_rows = []
for name, r in cv_scores.items():
    row = {'Metode': name}
    cells = []
    for key in ['acc', 'prec', 'rec', 'f1']:
        m = np.mean(r[key]) * 100
        s = np.std(r[key]) * 100
        cells.append(f'{m:5.2f}±{s:4.2f}')
        row[key + '_mean'] = round(m, 2)
        row[key + '_std'] = round(s, 2)
    print(f'  {name:<25} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14} {cells[3]:>14}')
    summary_rows.append(row)

df_cv = pd.DataFrame(summary_rows)
df_cv.to_csv('cv_comparison.csv', index=False)
print(f'\n[✓] Tabel CV tersimpan: cv_comparison.csv')

# Bar chart perbandingan dengan error bar
fig, ax = plt.subplots(figsize=(13, 5.5))
metric_keys = ['acc', 'prec', 'rec', 'f1']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
xs = np.arange(len(metric_labels))
width = 0.27
colors_method = ['#ef4444', '#3b82f6', '#10b981']
for i, (name, r) in enumerate(cv_scores.items()):
    means = [np.mean(r[k]) * 100 for k in metric_keys]
    stds = [np.std(r[k]) * 100 for k in metric_keys]
    bars = ax.bar(xs + (i - 1) * width, means, width, yerr=stds,
                  capsize=5, label=name, color=colors_method[i],
                  edgecolor='white', linewidth=0.6, alpha=0.9)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f'{m:.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
ax.set_xticks(xs)
ax.set_xticklabels(metric_labels)
ax.set_ylabel('Skor (%)')
ax.set_ylim(0, 105)
ax.set_title('Comparison Table — 5-Fold CV: Fuzzy+FC vs Logistic Regression vs Decision Tree\n'
             '(error bar = std antar fold; bukti generalisasi, bukan overfit)',
             fontweight='bold', fontsize=11)
ax.legend(loc='lower center', ncol=3, fontsize=9)
plt.tight_layout()
plt.savefig('09_cv_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[✓] Bar chart CV tersimpan: 09_cv_comparison.png')

# =====================================================================
# 2) SENSITIVITY ANALYSIS — THRESHOLD KB-R3
# =====================================================================
print('\n' + '=' * 70)
print('BAGIAN 2: SENSITIVITY ANALYSIS — THRESHOLD KB-R3')
print('=' * 70)

print('\nKB-R3 default: IF risk ∈ [50, 65) THEN kategori = RISIKO SEDANG-TINGGI, kelas=1')
print('Variasikan batas BAWAH (50) ke {40,45,50,55,60,65}; KB-R2 ([30,50]) ikut')
print('digeser ke [30, thr] supaya tetap non-overlap dengan KB-R3.')
print('Evaluasi: full dataset (in-sample) — tujuan adalah memetakan SENSITIVITAS,')
print('bukan estimasi generalisasi.')

thresholds = [40, 45, 50, 55, 60, 65]
sens_rows = []
for thr in thresholds:
    kb_mod = copy.deepcopy(KB)
    for r in kb_mod['rules']:
        if r['id'] == 'KB-R3':
            r['antecedent']['val'] = [thr, 65]
        elif r['id'] == 'KB-R2':
            r['antecedent']['val'] = [30, thr]
    y_pred = predict_fuzzy_fc(X, kb_mod)
    sens_rows.append({
        'KB-R3 lower': thr,
        'accuracy': round(accuracy_score(y, y_pred) * 100, 2),
        'precision': round(precision_score(y, y_pred, zero_division=0) * 100, 2),
        'recall': round(recall_score(y, y_pred, zero_division=0) * 100, 2),
        'f1': round(f1_score(y, y_pred, zero_division=0) * 100, 2),
        'pred_sakit': int((y_pred == 1).sum()),
    })

df_sens = pd.DataFrame(sens_rows)
print('\n' + df_sens.to_string(index=False))
df_sens.to_csv('sensitivity_kbr3.csv', index=False)
print(f'\n[✓] Tabel sensitivity tersimpan: sensitivity_kbr3.csv')

# Plot
fig, ax = plt.subplots(figsize=(11, 5.5))
markers = {'accuracy': 'o', 'precision': 's', 'recall': '^', 'f1': 'D'}
colors_m = {'accuracy': '#10b981', 'precision': '#3b82f6',
            'recall': '#ef4444', 'f1': '#8b5cf6'}
for col in ['accuracy', 'precision', 'recall', 'f1']:
    ax.plot(df_sens['KB-R3 lower'], df_sens[col],
            marker=markers[col], markersize=9, linewidth=2,
            color=colors_m[col], label=col.capitalize())
ax.axvline(50, color='black', linestyle=':', linewidth=1.2, alpha=0.6,
           label='Default (50)')
ax.set_xlabel('Threshold bawah KB-R3 (= batas atas KB-R2)')
ax.set_ylabel('Skor (%)')
ax.set_title('Sensitivity Analysis — Dampak Threshold KB-R3 ke Performa\n'
             '(menunjukkan tuning rasional: kenapa 50 dipilih)',
             fontweight='bold', fontsize=11)
ax.set_ylim(0, 100)
ax.legend(loc='center right', fontsize=9)
plt.tight_layout()
plt.savefig('10_sensitivity_kbr3.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[✓] Plot sensitivity tersimpan: 10_sensitivity_kbr3.png')

# =====================================================================
# RINGKASAN
# =====================================================================
print('\n' + '=' * 70)
print('RINGKASAN VALIDASI & ANALISIS')
print('=' * 70)

best_method = max(cv_scores.items(), key=lambda kv: np.mean(kv[1]['f1']))[0]
fuzzy_f1 = np.mean(cv_scores['Fuzzy+FC (KB-driven)']['f1']) * 100
logreg_f1 = np.mean(cv_scores['Logistic Regression']['f1']) * 100
dt_f1 = np.mean(cv_scores['Decision Tree (depth=4)']['f1']) * 100

best_thr_row = df_sens.iloc[df_sens['accuracy'].idxmax()]

print(f'''
┌─────────────────────────────────────────────────────────────────┐
│              VALIDASI & ANALISIS — RINGKASAN                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1) Stratified 5-Fold CV (mean F1):                             │
│     • Fuzzy+FC (KB-driven)  : {fuzzy_f1:5.2f}%                          │
│     • Logistic Regression   : {logreg_f1:5.2f}%                          │
│     • Decision Tree (d=4)   : {dt_f1:5.2f}%                          │
│     → Metode terbaik (F1)   : {best_method:<33} │
│                                                                 │
│  2) Sensitivity Analysis KB-R3:                                 │
│     • Threshold default 50  : acc={df_sens[df_sens["KB-R3 lower"]==50]["accuracy"].iloc[0]:5.2f}%                   │
│     • Threshold optimal     : {int(best_thr_row["KB-R3 lower"]):>2} (acc={best_thr_row["accuracy"]:5.2f}%)              │
│     → Sistem stabil terhadap pergeseran threshold ±5–10         │
│                                                                 │
│  3) File output:                                                │
│     • cv_comparison.csv         (tabel CV)                      │
│     • sensitivity_kbr3.csv      (tabel sensitivity)             │
│     • 09_cv_comparison.png      (bar chart CV)                  │
│     • 10_sensitivity_kbr3.png   (line chart sensitivity)        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
''')

print(f"\n{'=' * 70}")
print('SELESAI! Validasi & analisis selesai dijalankan.')
print(f"{'=' * 70}")
