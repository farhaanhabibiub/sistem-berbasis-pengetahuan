# -*- coding: utf-8 -*-
"""
Inference Engine (pure module) — Fuzzy Tsukamoto + Forward Chaining + MYCIN-CF.

Diekstrak dari fuzzy_forward_chaining.py agar bisa dipakai web app (Streamlit)
tanpa side-effect print/plot/CSV load.

Entry-point utama:
    diagnose(age, chol, trestbps, thalach, oldpeak) -> dict
"""

from __future__ import annotations

import json
import os
from typing import Any

# =====================================================================
# 1. MEMBERSHIP FUNCTION (KNOWLEDGE-DRIVEN, AMBANG KLINIS)
# =====================================================================
CLINICAL_LITERATURE = {
    'age': {
        'sumber': "Framingham Heart Study (D'Agostino et al., 2008); AHA/ACC 2019",
        'rasional': 'MUDA <45, PARUH_BAYA 45–59, TUA ≥60.',
    },
    'chol': {
        'sumber': 'NCEP ATP III (NIH, 2002); WHO Cardiovascular Risk Charts (2007)',
        'rasional': 'NORMAL <200, BORDERLINE 200–239, TINGGI ≥240 mg/dL.',
    },
    'trestbps': {
        'sumber': 'JNC-7 (Chobanian et al., 2003); ACC/AHA 2017',
        'rasional': 'NORMAL <120, PRA_HT 120–139, HT ≥140 mmHg.',
    },
    'thalach': {
        'sumber': 'ACC/AHA Exercise Testing (Gibbons et al., 2002); Bruce Protocol',
        'rasional': 'RENDAH <120, SEDANG 120–150, TINGGI ≥150 bpm (TINGGI = protektif).',
    },
    'oldpeak': {
        'sumber': "ACC/AHA Exercise Testing (Gibbons et al., 2002); Ellestad's 5th ed.",
        'rasional': 'NORMAL <1.0, SEDANG 1.0–2.0, TINGGI ≥2.0 mm depresi ST.',
    },
}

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


def fuzzify(x, mf_params):
    result = {}
    for label, params in mf_params.items():
        if params[0] == 'tri':
            result[label] = trimf(x, *params[1:])
        else:
            result[label] = trapmf(x, *params[1:])
    return result


# =====================================================================
# 2. OUTPUT MF (Tsukamoto — monoton) + inverse
# =====================================================================
def mf_out_ringan(z):
    if z <= 0: return 1.0
    if z >= 50: return 0.0
    return (50 - z) / 50.0


def mf_out_sedang(z):
    if z <= 25 or z >= 75: return 0.0
    if z <= 50: return (z - 25) / 25.0
    return (75 - z) / 25.0


def mf_out_berat(z):
    if z <= 50: return 0.0
    if z >= 100: return 1.0
    return (z - 50) / 50.0


def inv_ringan(alpha): return 50 - 50 * alpha
def inv_sedang(alpha): return (25 + 25 * alpha + 75 - 25 * alpha) / 2.0
def inv_berat(alpha):  return 50 + 50 * alpha


# =====================================================================
# 3. RULE BASE FUZZY (14 aturan IF-THEN — kombinasi faktor risiko)
# =====================================================================
RULE_DESCRIPTIONS = {
    'R1':  ('chol TINGGI ∧ trestbps HT',           'BERAT',  'Framingham'),
    'R2':  ('oldpeak TINGGI ∧ age TUA',            'BERAT',  'ACC/AHA'),
    'R3':  ('chol TINGGI ∧ oldpeak TINGGI',        'BERAT',  'NCEP + ACC/AHA'),
    'R4':  ('thalach RENDAH ∧ age TUA',            'BERAT',  'Bruce'),
    'R5':  ('chol BORDERLINE ∧ trestbps PRA_HT',   'SEDANG', 'NCEP + JNC-7'),
    'R6':  ('oldpeak SEDANG',                       'SEDANG', 'ACC/AHA'),
    'R7':  ('trestbps HT ∧ age PARUH_BAYA',        'SEDANG', 'JNC-7 + Framingham'),
    'R8':  ('chol BORDERLINE ∧ age PARUH_BAYA',    'SEDANG', 'NCEP'),
    'R9':  ('chol TINGGI ∧ age PARUH_BAYA',        'SEDANG', 'NCEP'),
    'R10': ('thalach RENDAH ∧ age PARUH_BAYA',     'SEDANG', 'Bruce'),
    'R11': ('chol NORMAL ∧ trestbps NORMAL ∧ oldpeak NORMAL', 'RINGAN', 'Multi-faktor protektif'),
    'R12': ('oldpeak NORMAL ∧ age MUDA',           'RINGAN', 'ACC/AHA + Framingham'),
    'R13': ('thalach TINGGI ∧ chol NORMAL',        'RINGAN', 'Bruce + NCEP'),
    'R14': ('thalach TINGGI ∧ age MUDA',           'RINGAN', 'Bruce + Framingham'),
}


def rule_base(memb):
    """Evaluasi semua aturan fuzzy. Return list of (rule_id, alpha, label)."""
    fired = []
    rules = [
        ('R1',  min(memb['chol']['TINGGI'],     memb['trestbps']['HT']),       'BERAT'),
        ('R2',  min(memb['oldpeak']['TINGGI'],  memb['age']['TUA']),           'BERAT'),
        ('R3',  min(memb['chol']['TINGGI'],     memb['oldpeak']['TINGGI']),    'BERAT'),
        ('R4',  min(memb['thalach']['RENDAH'],  memb['age']['TUA']),           'BERAT'),
        ('R5',  min(memb['chol']['BORDERLINE'], memb['trestbps']['PRA_HT']),   'SEDANG'),
        ('R6',  memb['oldpeak']['SEDANG'],                                      'SEDANG'),
        ('R7',  min(memb['trestbps']['HT'],     memb['age']['PARUH_BAYA']),    'SEDANG'),
        ('R8',  min(memb['chol']['BORDERLINE'], memb['age']['PARUH_BAYA']),    'SEDANG'),
        ('R9',  min(memb['chol']['TINGGI'],     memb['age']['PARUH_BAYA']),    'SEDANG'),
        ('R10', min(memb['thalach']['RENDAH'],  memb['age']['PARUH_BAYA']),    'SEDANG'),
        ('R11', min(memb['chol']['NORMAL'],     memb['trestbps']['NORMAL'],
                    memb['oldpeak']['NORMAL']),                                 'RINGAN'),
        ('R12', min(memb['oldpeak']['NORMAL'],  memb['age']['MUDA']),          'RINGAN'),
        ('R13', min(memb['thalach']['TINGGI'],  memb['chol']['NORMAL']),       'RINGAN'),
        ('R14', min(memb['thalach']['TINGGI'],  memb['age']['MUDA']),          'RINGAN'),
    ]
    for rid, alpha, label in rules:
        if alpha > 0:
            fired.append((rid, alpha, label))
    return fired


def tsukamoto_inference(clinical_row):
    """Jalankan inferensi Tsukamoto. Return (z_star, fired_details, alpha_max, memb)."""
    memb = {feat: fuzzify(clinical_row[feat], CLINICAL_MF[feat])
            for feat in CLINICAL_FEATURES}
    fired = rule_base(memb)

    if not fired:
        return 50.0, [], 0.0, memb

    inv_map = {'RINGAN': inv_ringan, 'SEDANG': inv_sedang, 'BERAT': inv_berat}
    num, den = 0.0, 0.0
    detail = []
    for rid, alpha, label in fired:
        z = inv_map[label](alpha)
        num += alpha * z
        den += alpha
        detail.append({'rule_id': rid, 'alpha': alpha, 'output': label, 'z': z})

    z_star = num / den if den > 0 else 50.0
    alpha_max = max(d['alpha'] for d in detail)
    return z_star, detail, alpha_max, memb


# =====================================================================
# 4. FORWARD CHAINING + MYCIN-CF
# =====================================================================
def collect_vars(cond):
    if not isinstance(cond, dict):
        return []
    if 'var' in cond:
        return [cond['var']]
    out = []
    for c in cond.get('args', []):
        out.extend(collect_vars(c))
    return out


def evaluate_cond(cond, facts):
    op = cond.get('op')
    if op in ('lt', 'lte', 'gt', 'gte', 'eq', 'neq'):
        v = facts.get(cond['var'])
        if v is None:
            return False
        target = cond['val']
        return {
            'lt':  v < target,  'lte': v <= target,
            'gt':  v > target,  'gte': v >= target,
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
    """Kombinasi MYCIN — 3 kasus (positif, negatif, berlawanan tanda)."""
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1.0 - cf1)
    if cf1 <= 0 and cf2 <= 0:
        return cf1 + cf2 * (1.0 + cf1)
    denom = 1.0 - min(abs(cf1), abs(cf2))
    return (cf1 + cf2) / denom if denom > 1e-9 else (1.0 if cf1 + cf2 > 0 else -1.0)


def forward_chain_cf(initial_facts, kb, initial_cf=None, max_iter=10):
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
            ante_vars = collect_vars(rule['antecedent'])
            ante_cfs = [wm[v]['cf'] for v in ante_vars if v in wm]
            ante_cf = min(ante_cfs) if ante_cfs else 1.0
            if ante_cf <= 0:
                continue
            rule_cf = rule['cf']
            new_cf = rule_cf * ante_cf

            for var, val in rule['consequent'].items():
                if var not in wm:
                    if abs(new_cf) < cf_threshold:
                        continue
                    wm[var] = {
                        'value': val, 'cf': new_cf,
                        'history': [{
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_after': new_cf, 'ante_vars': ante_vars,
                            'description': rule.get('description', ''),
                        }]
                    }
                    changed = True
                    trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                  'val': val, 'cf_after': new_cf, 'kind': 'NEW',
                                  'description': rule.get('description', '')})
                elif wm[var]['value'] == val:
                    old_cf = wm[var]['cf']
                    combined = cf_combine(old_cf, new_cf)
                    if abs(combined - old_cf) > 1e-6:
                        wm[var]['cf'] = combined
                        wm[var]['history'].append({
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_before': old_cf, 'cf_after': combined,
                            'ante_vars': ante_vars,
                            'description': rule.get('description', ''),
                        })
                        changed = True
                        trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                      'val': val, 'cf_after': combined,
                                      'kind': 'COMBINED',
                                      'description': rule.get('description', '')})
                else:
                    if new_cf > wm[var]['cf']:
                        wm[var]['value'] = val
                        wm[var]['cf'] = new_cf
                        wm[var]['history'].append({
                            'iter': it, 'source': rule['id'],
                            'value': val, 'rule_cf': rule_cf,
                            'ante_cf': ante_cf, 'cf_added': new_cf,
                            'cf_after': new_cf, 'override': True,
                            'ante_vars': ante_vars,
                            'description': rule.get('description', ''),
                        })
                        changed = True
                        trace.append({'iter': it, 'rule': rule['id'], 'var': var,
                                      'val': val, 'cf_after': new_cf,
                                      'kind': 'OVERRIDE',
                                      'description': rule.get('description', '')})
        if not changed:
            break
    return wm, trace


# =====================================================================
# 5. KB LOADER (cached)
# =====================================================================
_KB_CACHE: dict | None = None


def load_kb(path: str | None = None) -> dict:
    global _KB_CACHE
    if _KB_CACHE is not None:
        return _KB_CACHE
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, 'knowledge_base.json')
    with open(path, 'r', encoding='utf-8') as f:
        _KB_CACHE = json.load(f)
    return _KB_CACHE


# =====================================================================
# 6. PUBLIC API — diagnose()
# =====================================================================
def diagnose(age: float, chol: float, trestbps: float,
             thalach: float, oldpeak: float) -> dict[str, Any]:
    """Diagnosa lengkap satu pasien.

    Returns dict berisi:
        - input: dict input klinis
        - fuzzification: μ tiap variabel
        - fuzzy_rules_fired: list rule fuzzy + α + output + z
        - risk_score: float 0-100 (hasil defuzzifikasi Tsukamoto)
        - alpha_max: kepastian fuzzy (0-1)
        - kategori, kategori_cf
        - kelas, kelas_cf
        - tindakan, tindakan_cf
        - urgensi, urgensi_cf
        - confidence: α_max × CF kelas (0-1)
        - fc_trace: jejak forward chaining
        - wm: working memory (untuk WHY/HOW)
    """
    kb = load_kb()
    clinical_row = {
        'age': float(age), 'chol': float(chol),
        'trestbps': float(trestbps), 'thalach': float(thalach),
        'oldpeak': float(oldpeak),
    }

    risk, fuzzy_detail, alpha_max, memb = tsukamoto_inference(clinical_row)

    wm, fc_trace = forward_chain_cf(
        {'risk': risk}, kb, initial_cf={'risk': alpha_max}
    )

    def _get(var, default=None):
        return wm[var]['value'] if var in wm else default

    def _cf(var):
        return round(wm[var]['cf'], 4) if var in wm else None

    kelas_cf_val = wm['kelas']['cf'] if 'kelas' in wm else 0.0
    confidence = round(alpha_max * kelas_cf_val, 4)

    return {
        'input': clinical_row,
        'fuzzification': memb,
        'fuzzy_rules_fired': fuzzy_detail,
        'risk_score': round(risk, 2),
        'alpha_max': round(alpha_max, 4),
        'kategori': _get('kategori', 'TIDAK DIKETAHUI'),
        'kategori_cf': _cf('kategori'),
        'kelas': _get('kelas', 0),
        'kelas_cf': _cf('kelas'),
        'tindakan': _get('tindakan', '-'),
        'tindakan_cf': _cf('tindakan'),
        'urgensi': _get('urgensi', '-'),
        'urgensi_cf': _cf('urgensi'),
        'confidence': confidence,
        'fc_trace': fc_trace,
        'wm': wm,
    }


# =====================================================================
# 7. WHY / HOW EXPLANATION (string-builder, untuk ditampilkan di UI)
# =====================================================================
def explain_why(wm: dict, fact_name: str) -> str:
    if fact_name not in wm:
        return f'WHY {fact_name}? → fakta tidak ada di working memory.'
    f = wm[fact_name]
    lines = [f'**WHY** `{fact_name}` = "{f["value"]}" (CF gabungan = {f["cf"]:+.3f})']
    for h in f['history']:
        if h['source'] == 'INITIAL':
            lines.append(f'- [iter {h["iter"]}] **INPUT awal** → CF={h["cf"]:+.3f}')
        else:
            extra = ''
            if 'cf_before' in h:
                extra = f' _(combine MYCIN: {h["cf_before"]:+.3f} ⊕ {h["cf_added"]:+.3f} → {h["cf_after"]:+.3f})_'
            elif h.get('override'):
                extra = ' _(OVERRIDE: CF lebih tinggi)_'
            lines.append(
                f'- [iter {h["iter"]}] **{h["source"]}**: '
                f'rule_CF={h["rule_cf"]:+.2f} × ante_CF={h["ante_cf"]:+.3f} '
                f'= {h["cf_added"]:+.3f}{extra}'
            )
    return '\n'.join(lines)


def explain_how(wm: dict, fact_name: str, kb: dict | None = None,
                depth: int = 0, visited=None) -> str:
    kb = kb or load_kb()
    visited = visited or set()
    indent = '  ' * depth + '- '
    if fact_name in visited:
        return f'{indent}↺ `{fact_name}` (sudah ditelusuri)'
    visited = visited | {fact_name}

    if fact_name not in wm:
        return f'{indent}? `{fact_name}` (tidak ada di WM)'
    f = wm[fact_name]
    lines = [f'{indent}**{fact_name}** = "{f["value"]}" (CF={f["cf"]:+.3f})']
    rules_by_id = {r['id']: r for r in kb['rules']}
    for h in f['history']:
        if h['source'] == 'INITIAL':
            lines.append(f'{"  " * (depth + 1)}- INPUT awal (CF={h["cf"]:+.3f})')
        else:
            rule = rules_by_id.get(h['source'])
            desc = rule['description'] if rule else h['source']
            lines.append(f'{"  " * (depth + 1)}- via **{h["source"]}**: _{desc}_')
            for av in h.get('ante_vars', []):
                lines.append(explain_how(wm, av, kb, depth + 2, visited))
    return '\n'.join(lines)
