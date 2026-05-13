# 🚀 Panduan Deployment ke Streamlit Community Cloud

Panduan ini akan men-deploy aplikasi **Sistem Pakar PJK** ke web sehingga
publik bisa mengaksesnya via URL `https://<nama-app>.streamlit.app`.

**Yang dibutuhkan:**
- Akun GitHub (gratis) — https://github.com/signup
- Akun Streamlit Cloud (gratis, login pakai GitHub) — https://share.streamlit.io

**Estimasi waktu:** 10–15 menit.

---

## Langkah 1 — Test aplikasi secara lokal (opsional tapi disarankan)

```bash
# Pastikan dependencies sudah terpasang
pip install -r requirements.txt

# Jalankan
streamlit run app.py
```

Browser akan otomatis terbuka ke `http://localhost:8501`. Coba input data
pasien dan klik **Diagnosa Sekarang** — pastikan hasil muncul.

---

## Langkah 2 — Push ke GitHub

### 2a. Buat repository baru di GitHub
1. Buka https://github.com/new
2. Repository name: `sistem-pakar-pjk` (atau bebas, tapi catat namanya)
3. Visibility: **Public** (wajib agar Streamlit Cloud gratis bisa akses)
4. **JANGAN** centang "Add README" / "Add .gitignore" — biar kosong dulu
5. Klik **Create repository**

### 2b. Push project lokal ke repo tersebut

Buka PowerShell di folder project, lalu jalankan:

```powershell
# Inisialisasi git (kalau belum)
git init
git branch -M main

# Tambahkan file
git add app.py inference_core.py knowledge_base.json requirements.txt
git add fuzzy_forward_chaining.py pca_heart_disease.py validation_analysis.py
git add .streamlit/config.toml .gitignore README.md DEPLOY.md
git add cleveland_clean.csv cleveland_pca_reduced.csv pca_loadings.csv

git commit -m "Initial commit: Sistem Pakar PJK web app"

# Hubungkan ke GitHub (ganti USERNAME dengan akun GitHub Anda)
git remote add origin https://github.com/USERNAME/sistem-pakar-pjk.git
git push -u origin main
```

> **Catatan:** Streamlit Cloud hanya butuh `app.py`, `inference_core.py`,
> `knowledge_base.json`, `requirements.txt`, dan `.streamlit/config.toml`.
> File `.csv` dan `.py` lain boleh dimasukkan untuk reproducibility, tapi
> tidak diperlukan untuk runtime web.

---

## Langkah 3 — Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io
2. Klik **Sign in with GitHub** → otorisasi akses
3. Di dashboard, klik tombol **Create app** (atau **New app**)
4. Pilih **Deploy a public app from GitHub**
5. Isi form:
   - **Repository:** `USERNAME/sistem-pakar-pjk`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL** (kustom): `pjk-screening` (akan jadi `pjk-screening.streamlit.app`)
6. Klik **Deploy!**

Streamlit Cloud akan:
- Clone repo
- Install dependencies dari `requirements.txt`
- Boot app

Proses build pertama ~3–5 menit. Setelah selesai, Anda akan dapat URL publik
yang bisa dibagikan ke siapapun.

---

## Langkah 4 — Update app setelah perubahan

Setiap kali Anda push commit baru ke `main` di GitHub, Streamlit Cloud akan
**otomatis re-deploy**. Tidak perlu intervensi manual.

```powershell
# Setelah edit file
git add .
git commit -m "Update: <deskripsi perubahan>"
git push
```

---

## ⚠️ Troubleshooting

### "ModuleNotFoundError: streamlit"
Pastikan `streamlit>=1.30` ada di `requirements.txt` dan sudah di-push ke
GitHub. Cek build log di Streamlit Cloud → tab **Manage app** → **Logs**.

### "FileNotFoundError: knowledge_base.json"
Pastikan `knowledge_base.json` sudah ter-commit ke repo:
```powershell
git ls-files | findstr knowledge_base
```
Kalau belum muncul, jalankan `git add knowledge_base.json` lalu push lagi.

### App "sleeping" / lambat saat pertama kali dibuka
Free tier Streamlit Cloud meng-hibernate app yang tidak diakses selama beberapa
hari. Pengguna pertama setelah hibernate harus menunggu ~30 detik untuk wake up.
Ini normal — app akan responsif sepenuhnya setelah wake.

### Mau pakai custom domain (mis. `pjk.universitasku.ac.id`)
Free tier tidak mendukung custom domain. Untuk upgrade, lihat
https://docs.streamlit.io/deploy/streamlit-community-cloud.

---

## 📋 Checklist final sebelum demo ke dosen

- [ ] App jalan tanpa error secara lokal (`streamlit run app.py`)
- [ ] Repo GitHub sudah public dan semua file ter-commit
- [ ] URL `<app>.streamlit.app` dapat diakses dari browser lain (mode incognito)
- [ ] Disclaimer medis tampil di footer (bukan diagnosis definitif)
- [ ] Tab "Penjelasan (WHY/HOW)" menampilkan trace MYCIN-style
- [ ] Submit beberapa kasus uji (kasus A skor rendah, B skor tengah, C skor tinggi)
  dari README — pastikan output konsisten dengan batch analysis

---

🎓 Selamat! Aplikasi skrining dini PJK siap digunakan oleh publik.
