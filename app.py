# -*- coding: utf-8 -*-
"""
Streamlit Web App — Sistem Pakar Hibrida Diagnosis Penyakit Jantung Koroner.

Run lokal:
    streamlit run app.py

Deploy:
    Push ke GitHub, lalu hubungkan ke https://share.streamlit.io
"""

import streamlit as st
import pandas as pd

from inference_core import (
    diagnose,
    explain_why,
    explain_how,
    load_kb,
    CLINICAL_LITERATURE,
    RULE_DESCRIPTIONS,
)


st.set_page_config(
    page_title="Sistem Pakar PJK — Skrining Dini",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================================
# CSS — kartu hasil + status pill
# =====================================================================
st.markdown("""
<style>
    .result-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-low    { background: #ecfdf5; border-color: #10b981; color: #064e3b; }
    .result-medlow { background: #fefce8; border-color: #eab308; color: #713f12; }
    .result-medhi  { background: #fff7ed; border-color: #f97316; color: #7c2d12; }
    .result-high   { background: #fef2f2; border-color: #ef4444; color: #7f1d1d; }
    .metric-big { font-size: 2.2rem; font-weight: 700; line-height: 1; }
    .metric-label { font-size: 0.85rem; opacity: 0.75; text-transform: uppercase;
                    letter-spacing: 0.05em; }
    .pill {
        display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
        font-size: 0.8rem; font-weight: 600; margin-right: 0.4rem;
    }
    .pill-emergency { background: #dc2626; color: white; }
    .pill-urgent    { background: #ea580c; color: white; }
    .pill-routine   { background: #ca8a04; color: white; }
    .pill-preventif { background: #16a34a; color: white; }
    .disclaimer {
        background: #f3f4f6; border-left: 4px solid #6b7280;
        padding: 0.75rem 1rem; border-radius: 6px; font-size: 0.85rem;
        color: #374151; margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# SIDEBAR — input + metodologi
# =====================================================================
with st.sidebar:
    st.markdown("## 🫀 Skrining Dini PJK")
    st.caption("Sistem Pakar Hibrida: Fuzzy Tsukamoto + Forward Chaining + MYCIN-CF")

    st.markdown("### 📋 Data Klinis Pasien")

    age = st.number_input(
        "Usia (tahun)",
        min_value=18, max_value=100, value=55, step=1,
        help="Framingham/AHA: risiko tinggi mulai usia ≥45 (pria), ≥60 absolut.",
    )
    chol = st.number_input(
        "Kolesterol Total (mg/dL)",
        min_value=100, max_value=600, value=240, step=1,
        help="NCEP ATP III: <200 normal, 200–239 borderline, ≥240 tinggi.",
    )
    trestbps = st.number_input(
        "Tekanan Darah Sistolik Istirahat (mmHg)",
        min_value=80, max_value=220, value=140, step=1,
        help="JNC-7: <120 normal, 120–139 prehipertensi, ≥140 hipertensi.",
    )
    thalach = st.number_input(
        "Detak Jantung Maksimum (bpm)",
        min_value=60, max_value=220, value=130, step=1,
        help="Saat stress test. Bruce: 85% × (220-usia). TINGGI = protektif.",
    )
    oldpeak = st.number_input(
        "Depresi Segmen ST (mm)",
        min_value=0.0, max_value=8.0, value=2.0, step=0.1, format="%.1f",
        help="ACC/AHA: <1.0 normal, 1.0–2.0 sugestif, ≥2.0 sangat sugestif iskemia.",
    )

    submitted = st.button("🩺 Diagnosa Sekarang", type="primary", use_container_width=True)

    st.markdown("---")
    with st.expander("ℹ️ Tentang Sistem"):
        st.markdown("""
**Metodologi:**
- **Fuzzy Tsukamoto** untuk inferensi skor risiko (0-100)
- **Forward Chaining** + **MYCIN Certainty Factor** untuk klasifikasi & rekomendasi
- **14 aturan fuzzy** + **15 aturan KB eksternal**

**Validasi (Stratified 5-Fold CV):**
- Recall: **76%** (cocok untuk skrining)
- Accuracy: 64% | F1: 66%

**Sumber pedoman medis:**
- NCEP ATP III, JNC-7/AHA, ACC/AHA, Framingham, Bruce Protocol

**Dataset:** Cleveland Heart Disease (UCI ML Repo, 297 pasien)
        """)


# =====================================================================
# HEADER
# =====================================================================
st.markdown("# 🫀 Sistem Pakar Skrining Dini Penyakit Jantung Koroner")
st.markdown(
    "Diagnosa awal risiko PJK berbasis **kombinasi faktor risiko klinis** menggunakan "
    "*fuzzy logic* dan *expert system*. Sistem ini dirancang sebagai **alat skrining**, "
    "**bukan** pengganti pemeriksaan medis profesional."
)


# =====================================================================
# DEFAULT STATE — landing
# =====================================================================
if not submitted:
    st.info("👈 Masukkan data klinis pasien di sidebar, lalu klik **Diagnosa Sekarang**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🔬 5 Variabel Klinis")
        st.markdown("""
        - **Usia** (Framingham)
        - **Kolesterol Total** (NCEP)
        - **Tekanan Darah** (JNC-7)
        - **Detak Maksimum** (Bruce)
        - **Depresi ST** (ACC/AHA)
        """)
    with col2:
        st.markdown("### 🧠 Mesin Inferensi")
        st.markdown("""
        - **Fuzzy Tsukamoto** — skor risiko 0-100
        - **Forward Chaining** — derivasi kategori
        - **MYCIN CF** — kuantifikasi kepastian
        - Penjelasan **WHY/HOW** lengkap
        """)
    with col3:
        st.markdown("### 📊 Output Sistem")
        st.markdown("""
        - **Kategori risiko** (4 level)
        - **Skor risiko** numerik
        - **Tingkat urgensi**
        - **Rekomendasi tindakan**
        - **Confidence score**
        """)

    st.markdown("""
    <div class="disclaimer">
    ⚠️ <b>Disclaimer Medis:</b> Hasil sistem ini bersifat <i>screening</i> dan <b>tidak</b>
    menggantikan diagnosis dokter. Untuk evaluasi PJK definitif diperlukan pemeriksaan
    lengkap (EKG, ekokardiografi, angiografi koroner, dll.) oleh tenaga medis.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# =====================================================================
# RUN INFERENCE
# =====================================================================
result = diagnose(age, chol, trestbps, thalach, oldpeak)


# =====================================================================
# RENDER HASIL
# =====================================================================
kategori = result['kategori']
kelas = result['kelas']
risk = result['risk_score']
conf = result['confidence']
urgensi = result['urgensi']

# Tentukan tema kartu
if 'TINGGI' in kategori and 'SEDANG' not in kategori:
    card_class = 'result-high'
    emoji = '🔴'
elif 'SEDANG-TINGGI' in kategori:
    card_class = 'result-medhi'
    emoji = '🟠'
elif 'SEDANG-RENDAH' in kategori:
    card_class = 'result-medlow'
    emoji = '🟡'
elif 'RENDAH' in kategori:
    card_class = 'result-low'
    emoji = '🟢'
else:
    card_class = 'result-medlow'
    emoji = '⚪'

# Pill urgensi
if 'EMERGENCY' in urgensi:
    pill = '<span class="pill pill-emergency">EMERGENCY</span>'
elif 'URGENT' in urgensi:
    pill = '<span class="pill pill-urgent">URGENT</span>'
elif 'ROUTINE' in urgensi:
    pill = '<span class="pill pill-routine">ROUTINE</span>'
elif 'PREVENTIF' in urgensi:
    pill = '<span class="pill pill-preventif">PREVENTIF</span>'
else:
    pill = ''


st.markdown(f"""
<div class="result-card {card_class}">
    <div class="metric-label">Hasil Diagnosa</div>
    <div class="metric-big">{emoji} {kategori}</div>
    <div style="margin-top: 0.5rem;">
        {pill}
        <span style="font-size: 0.95rem;">{urgensi}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Metrics grid
c1, c2, c3, c4 = st.columns(4)
c1.metric("Skor Risiko", f"{risk:.1f} / 100")
c2.metric("Kelas Prediksi", "SAKIT (1)" if kelas == 1 else "SEHAT (0)",
          help="Klasifikasi biner dari forward chaining.")
c3.metric("Confidence", f"{conf:+.2f}",
          help="α_max (kepastian fuzzy) × CF kelas (MYCIN). Rentang -1..+1.")
c4.metric("CF Kategori", f"{result['kategori_cf']:+.2f}" if result['kategori_cf'] is not None else "—")

# Tindakan
st.markdown("### 💊 Rekomendasi Tindakan")
st.success(result['tindakan'])
if result['tindakan_cf'] is not None:
    st.caption(f"Certainty Factor tindakan: **{result['tindakan_cf']:+.3f}**")


# =====================================================================
# DETAIL — fuzzification + rules + trace
# =====================================================================
st.markdown("---")
st.markdown("## 🔍 Detail Inferensi")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Fuzzifikasi",
    "2️⃣ Aturan Fuzzy",
    "3️⃣ Forward Chaining",
    "4️⃣ Penjelasan (WHY/HOW)",
])


# --- TAB 1: Fuzzifikasi ----------------------------------------------
with tab1:
    st.markdown("**Derajat keanggotaan μ(x) untuk tiap variabel klinis:**")
    fuzz_rows = []
    for feat, memb in result['fuzzification'].items():
        for label, mu in memb.items():
            fuzz_rows.append({
                'Variabel': feat,
                'Nilai': result['input'][feat],
                'Himpunan': label,
                'μ': round(mu, 3),
            })
    df_fuzz = pd.DataFrame(fuzz_rows)
    pivot = df_fuzz.pivot_table(index=['Variabel', 'Nilai'],
                                  columns='Himpunan', values='μ',
                                  fill_value=0.0)
    st.dataframe(pivot, use_container_width=True)

    st.markdown("**Sumber literatur ambang klinis:**")
    for feat, info in CLINICAL_LITERATURE.items():
        st.markdown(f"- **{feat}**: {info['rasional']} _({info['sumber']})_")


# --- TAB 2: Aturan Fuzzy ---------------------------------------------
with tab2:
    fired = result['fuzzy_rules_fired']
    if not fired:
        st.warning("Tidak ada aturan fuzzy yang terbakar (default skor = 50).")
    else:
        st.markdown(f"**{len(fired)} aturan fuzzy terbakar** "
                    f"(α-predikat = MIN antesedent):")
        rule_rows = []
        for d in sorted(fired, key=lambda x: -x['alpha']):
            ante, output, src = RULE_DESCRIPTIONS.get(
                d['rule_id'], ('?', '?', '?'))
            rule_rows.append({
                'Rule': d['rule_id'],
                'IF': ante,
                'THEN': d['output'],
                'α': round(d['alpha'], 3),
                'z (inv-MF)': round(d['z'], 2),
                'Sumber': src,
            })
        st.dataframe(pd.DataFrame(rule_rows), use_container_width=True,
                      hide_index=True)
        st.markdown(f"**Defuzzifikasi (weighted average):** "
                    f"z* = Σ(α·z) / Σα = **{risk:.2f}**")
        st.markdown(f"**α-predikat tertinggi:** {result['alpha_max']:.3f} "
                    "(dipakai sebagai kepastian fuzzy)")


# --- TAB 3: Forward Chaining -----------------------------------------
with tab3:
    fc_trace = result['fc_trace']
    if not fc_trace:
        st.info("Tidak ada rule KB yang terbakar.")
    else:
        st.markdown(f"**{len(fc_trace)} firing event** pada knowledge base eksternal:")
        trace_rows = []
        for ev in fc_trace:
            kind_icon = {'NEW': '➕ NEW',
                          'COMBINED': '⊕ COMBINED',
                          'OVERRIDE': '↻ OVERRIDE'}.get(ev['kind'], ev['kind'])
            trace_rows.append({
                'Iter': ev['iter'],
                'Rule KB': ev['rule'],
                'Variabel': ev['var'],
                'Nilai': str(ev['val'])[:50],
                'CF setelah': round(ev['cf_after'], 4),
                'Tipe': kind_icon,
                'Deskripsi': ev.get('description', ''),
            })
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True,
                      hide_index=True)

        st.markdown("### Working Memory Akhir")
        wm_rows = []
        for var, info in result['wm'].items():
            wm_rows.append({
                'Variabel': var,
                'Nilai': str(info['value'])[:80],
                'CF gabungan': round(info['cf'], 4),
                'Jumlah update': len(info['history']),
            })
        st.dataframe(pd.DataFrame(wm_rows), use_container_width=True,
                      hide_index=True)


# --- TAB 4: WHY / HOW ------------------------------------------------
with tab4:
    st.markdown("Pilih fakta untuk dijelaskan secara MYCIN-style "
                "(`WHY` = kenapa, `HOW` = bagaimana diturunkan):")

    facts_available = list(result['wm'].keys())
    facts_available = [f for f in facts_available if f != 'risk']
    if not facts_available:
        st.info("Tidak ada fakta turunan untuk dijelaskan.")
    else:
        selected = st.selectbox("Fakta", facts_available,
                                  index=facts_available.index('kategori')
                                  if 'kategori' in facts_available else 0)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### WHY (jejak CF gabungan)")
            st.markdown(explain_why(result['wm'], selected))
        with c2:
            st.markdown("#### HOW (traversal mundur ke INPUT awal)")
            st.markdown(explain_how(result['wm'], selected, load_kb()))


# =====================================================================
# FOOTER — disclaimer
# =====================================================================
st.markdown("---")
st.markdown("""
<div class="disclaimer">
⚠️ <b>Disclaimer Medis:</b> Sistem ini adalah <b>alat bantu skrining dini</b> berbasis
fuzzy expert system, <b>BUKAN diagnosis medis definitif</b>. Akurasi tervalidasi 64%
dengan recall 76% pada Cleveland Heart Disease dataset (UCI). Hasil <b>HARUS</b>
dikonfirmasi oleh dokter melalui pemeriksaan klinis lengkap (anamnesis, EKG,
ekokardiografi, lipid panel, dan/atau angiografi koroner sesuai indikasi).<br><br>
🏥 Hubungi tenaga medis profesional untuk evaluasi lebih lanjut, terutama bila hasil
menunjukkan kategori <b>SEDANG-TINGGI</b> atau <b>TINGGI</b>.
</div>
""", unsafe_allow_html=True)

st.caption("Tugas Sistem Berbasis Pengetahuan · Cleveland Heart Disease Dataset (UCI) · "
           "Fuzzy Tsukamoto + Forward Chaining + MYCIN-CF")
