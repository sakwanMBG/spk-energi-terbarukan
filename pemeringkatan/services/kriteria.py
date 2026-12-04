"""Definisi 10 kriteria dan pembobotan AHP (bagian 1-3 notebook)."""
from functools import lru_cache

import numpy as np

# field   : nama field di model Wilayah
# kolom   : nama kolom di CSV
# log     : True -> transformasi log(1+x) saat praproses
# level   : tingkat kepentingan 1-9 untuk membentuk matriks perbandingan berpasangan AHP
KRITERIA = [
    dict(kode="K-1", field="k1", kolom="C01_populasi_2024", nama="Populasi",
         aspek="Sosial ekonomi", atribut="benefit", log=True, level=3, satuan="jiwa"),
    dict(kode="K-2", field="k2", kolom="C02_ntl_radiance_mean", nama="Cahaya malam",
         aspek="Sosial ekonomi", atribut="benefit", log=True, level=3, satuan=""),
    dict(kode="K-3", field="k3", kolom="C03_ipm_2024", nama="IPM",
         aspek="Sosial ekonomi", atribut="benefit", log=False, level=2, satuan=""),
    dict(kode="K-4", field="k4", kolom="C04_dist_to_primary_trunk_km", nama="Jarak ke jalan arteri",
         aspek="Sumber daya", atribut="cost", log=True, level=4, satuan="km"),
    dict(kode="K-5", field="k5", kolom="C05_elevation_std_m", nama="Variasi elevasi",
         aspek="Sumber daya", atribut="cost", log=False, level=3, satuan="m"),
    dict(kode="K-6", field="k6", kolom="C06_allsky_sfc_sw_dwn_mean", nama="Radiasi surya",
         aspek="Sumber daya", atribut="benefit", log=False, level=6, satuan=""),
    dict(kode="K-7", field="k7", kolom="C07_wind_speed_100m_mean_ms", nama="Kecepatan angin 100 m",
         aspek="Sumber daya", atribut="benefit", log=False, level=5, satuan="m/s"),
    dict(kode="K-8", field="k8", kolom="C08_pct_lahan_tersedia", nama="Lahan tersedia",
         aspek="Sumber daya", atribut="benefit", log=True, level=5, satuan="%"),
    dict(kode="K-9", field="k9", kolom="C09_pct_tree_cover", nama="Tutupan pohon",
         aspek="Lingkungan", atribut="cost", log=False, level=2, satuan="%"),
    dict(kode="K-10", field="k10", kolom="C10_pct_ekosistem_sensitif", nama="Ekosistem sensitif",
         aspek="Lingkungan", atribut="cost", log=True, level=4, satuan="%"),
]

JUMLAH = len(KRITERIA)
BENEFIT = np.array([k["atribut"] == "benefit" for k in KRITERIA])
FIELDS = [k["field"] for k in KRITERIA]
RI_N10 = 1.49  # Random Index untuk n = 10


def matriks_ahp(level=None):
    """Matriks perbandingan berpasangan dari selisih tingkat kepentingan (skala 1-9)."""
    level = [k["level"] for k in KRITERIA] if level is None else level
    n = len(level)
    A = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            d = level[i] - level[j]
            A[i, j] = min(1 + d, 9) if d >= 0 else 1 / min(1 - d, 9)
    return A


@lru_cache(maxsize=1)
def _ahp():
    A = matriks_ahp()
    n = len(A)
    w = (A / A.sum(axis=0)).mean(axis=1)
    lam = ((A @ w) / w).mean()
    ci = (lam - n) / (n - 1)
    return tuple(w), float(ci / RI_N10)


def bobot_resmi():
    """Bobot AHP hasil penelitian (jumlah = 1)."""
    return np.array(_ahp()[0])


def cr_resmi():
    """Consistency Ratio dari matriks AHP resmi."""
    return _ahp()[1]


# =====================================================================
# AHP MATRIKS PENGGUNA (khusus halaman Simulasi)
# Fungsi di bawah TIDAK dipakai oleh bobot/CR resmi di atas, sehingga
# pembobotan resmi penelitian tetap tidak berubah.
# =====================================================================
BATAS_CR = 0.10

# Random Index Saaty (n = 1..15)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
                9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59}

# 17 nilai skala Saaty, urut dari 1/9 sampai 9 (indeks 8 = nilai 1)
SKALA_SAATY = [1 / k for k in range(9, 1, -1)] + [float(k) for k in range(1, 10)]
_LOG_SKALA = np.log(SKALA_SAATY)
INDEKS_SATU = 8

KETERANGAN_SAATY = {
    1: "Sama penting",
    2: "Nilai antara sama penting dan sedikit lebih penting",
    3: "Sedikit lebih penting",
    4: "Nilai antara sedikit lebih penting dan lebih penting",
    5: "Lebih penting",
    6: "Nilai antara lebih penting dan sangat lebih penting",
    7: "Sangat lebih penting",
    8: "Nilai antara sangat lebih penting dan mutlak lebih penting",
    9: "Mutlak lebih penting",
}


def label_saaty(v):
    """Teks tampilan nilai skala: 5 -> '5', 0,2 -> '1/5'."""
    i = indeks_saaty(v)
    return str(i - INDEKS_SATU + 1) if i >= INDEKS_SATU else f"1/{INDEKS_SATU - i + 1}"


def daftar_skala():
    """17 pilihan skala untuk antarmuka: nilai desimal, label, dan keterangan."""
    hasil = []
    for v in SKALA_SAATY:
        besar = round(v if v >= 1 else 1 / v)
        hasil.append(dict(nilai=v, label=label_saaty(v), besar=besar,
                          keterangan=KETERANGAN_SAATY[besar], kebalikan=v < 1))
    return hasil


def indeks_saaty(v):
    """Indeks (0..16) nilai skala Saaty terdekat secara logaritmik."""
    return int(np.argmin(np.abs(_LOG_SKALA - np.log(v))))


def nilai_saaty(mentah):
    """Ubah input ('5', '1/5', '0.2', '0,2', 0.2) menjadi float skala Saaty yang tepat.

    Mengembalikan None bila input bukan salah satu dari 17 nilai skala Saaty.
    """
    try:
        if isinstance(mentah, str):
            teks = mentah.strip().replace(",", ".")
            if "/" in teks:
                a, b = teks.split("/", 1)
                v = float(a) / float(b)
            else:
                v = float(teks)
        else:
            v = float(mentah)
    except (ValueError, ZeroDivisionError, TypeError):
        return None
    if not np.isfinite(v) or v <= 0:
        return None
    s = SKALA_SAATY[indeks_saaty(v)]
    return s if abs(v - s) <= 1e-6 * max(1.0, s) else None


def pasangan_atas(n=JUMLAH):
    """Daftar pasangan (i, j) segitiga atas, i < j, urut baris. n=10 -> 45 pasangan."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def bentuk_matriks(atas, n=JUMLAH):
    """Matriks resiprokal penuh dari nilai segitiga atas (urutan pasangan_atas).

    Diagonal = 1, a_ji = 1 / a_ij.
    """
    pasangan = pasangan_atas(n)
    if len(atas) != len(pasangan):
        raise ValueError(f"Butuh {len(pasangan)} nilai perbandingan, diterima {len(atas)}.")
    A = np.ones((n, n))
    for (i, j), v in zip(pasangan, atas):
        if v is None or not np.isfinite(v) or v <= 0:
            raise ValueError("Matriks perbandingan belum lengkap atau berisi nilai tidak valid.")
        A[i, j] = float(v)
        A[j, i] = 1.0 / float(v)
    return A


def _eigen_utama(A):
    """Eigenvalue terbesar (lambda maks) dan eigenvector utama ternormalisasi (jumlah 1)."""
    nilai, vektor = np.linalg.eig(A)
    k = int(np.argmax(nilai.real))
    w = np.abs(vektor[:, k].real)
    return float(nilai[k].real), w / w.sum()


def hitung_ahp_pengguna(A):
    """Bobot prioritas AHP metode eigenvector utama beserta uji konsistensi.

    CI = (lambda_maks - n) / (n - 1),  CR = CI / RI.
    """
    A = np.asarray(A, dtype=float)
    n = len(A)
    lam, w = _eigen_utama(A)
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    ri = RANDOM_INDEX.get(n, RANDOM_INDEX[15])
    cr = ci / ri if ri > 0 else 0.0
    if abs(ci) < 1e-12:                       # matriks konsisten sempurna
        ci = cr = 0.0
    return dict(
        n=n,
        bobot=[float(x) for x in w],
        lambda_maks=float(lam),
        ci=float(ci),
        ri=float(ri),
        cr=float(cr),
        konsisten=bool(cr <= BATAS_CR + 1e-9),
    )


def _cr_cepat(A):
    n = len(A)
    lam = float(np.max(np.linalg.eigvals(A).real))
    ri = RANDOM_INDEX.get(n, RANDOM_INDEX[15])
    return ((lam - n) / (n - 1)) / ri if ri > 0 and n > 1 else 0.0


def _matriks_dari_indeks(idx, pasangan, n):
    A = np.ones((n, n))
    for (i, j), k in zip(pasangan, idx):
        A[i, j] = SKALA_SAATY[k]
        A[j, i] = 1.0 / SKALA_SAATY[k]
    return A


def _rekomendasi_manual(A, pasangan, jumlah=5):
    """Pasangan yang paling tidak selaras dengan bobot (|ln(a_ij * w_j / w_i)| terbesar)."""
    _, w = _eigen_utama(A)
    daftar = []
    for p, (i, j) in enumerate(pasangan):
        dev = abs(np.log(A[i, j] * w[j] / w[i]))
        saran = SKALA_SAATY[indeks_saaty(min(9.0, max(1 / 9, w[i] / w[j])))]
        daftar.append((dev, p, i, j, saran))
    daftar.sort(reverse=True)
    return [dict(i=i, j=j, nilai=float(A[i, j]), saran=float(s),
                 label=label_saaty(A[i, j]), label_saran=label_saaty(s))
            for dev, p, i, j, s in daftar[:jumlah] if dev > 1e-9]


def _greedy_seimbang(idx0, pasangan, n, dilindungi, boleh_balik, maks_ubah, batas, alpha=0.5):
    """Ubah pasangan satu per satu (masing-masing maksimal sekali) ke arah nilai yang
    selaras dengan bobot saat ini sampai CR <= batas. Mengembalikan indeks baru atau None."""
    cur = list(idx0)
    diubah = set()
    for _ in range(maks_ubah):
        A = _matriks_dari_indeks(cur, pasangan, n)
        cr_kini = _cr_cepat(A)
        if cr_kini <= batas:
            return cur
        _, w = _eigen_utama(A)
        kandidat = []
        for p, (i, j) in enumerate(pasangan):
            if p in dilindungi or p in diubah:
                continue
            target = indeks_saaty(min(9.0, max(1 / 9, w[i] / w[j])))
            if target == cur[p]:
                continue
            langkah = 1 if target > cur[p] else -1
            for baru in range(cur[p] + langkah, target + langkah, langkah):
                if not boleh_balik and (baru - INDEKS_SATU) * (idx0[p] - INDEKS_SATU) < 0:
                    break                      # jangan membalik arah preferensi
                uji = list(cur)
                uji[p] = baru
                cr_baru = _cr_cepat(_matriks_dari_indeks(uji, pasangan, n))
                kandidat.append((cr_baru, abs(baru - idx0[p]), p, baru))
        if not kandidat:
            return None
        layak = [k for k in kandidat if k[0] <= batas]
        if layak:
            _, _, p, baru = min(layak, key=lambda k: (k[1], k[0]))
        else:
            terbaik = max(kandidat, key=lambda k: (cr_kini - k[0]) / (k[1] ** alpha))
            if terbaik[0] >= cr_kini:          # tidak ada perubahan yang menurunkan CR
                return None
            _, _, p, baru = terbaik
        cur[p] = baru
        diubah.add(p)
    return cur if _cr_cepat(_matriks_dari_indeks(cur, pasangan, n)) <= batas else None


def _haluskan(cur, idx0, pasangan, n, batas):
    """Kembalikan setiap perubahan selangkah demi selangkah ke nilai asli pengguna
    selama CR tetap <= batas (meminimalkan besar dan jumlah perubahan)."""
    cur = list(cur)
    ada_perbaikan = True
    while ada_perbaikan:
        ada_perbaikan = False
        urut = sorted((p for p in range(len(cur)) if cur[p] != idx0[p]),
                      key=lambda p: abs(cur[p] - idx0[p]))
        for p in urut:
            langkah = 1 if idx0[p] > cur[p] else -1
            uji = list(cur)
            uji[p] += langkah
            if _cr_cepat(_matriks_dari_indeks(uji, pasangan, n)) <= batas:
                cur = uji
                ada_perbaikan = True
    return cur


def seimbangkan_matriks(atas, n=JUMLAH, batas=BATAS_CR, maks_ubah=None):
    """Usulan penyeimbangan matriks pengguna agar CR <= batas dengan perubahan minimal.

    Strategi bertingkat (berhenti pada tingkat pertama yang berhasil):
      1. nilai kuat pengguna (7, 8, 9 dan kebalikannya) dikunci, arah preferensi dijaga;
      2. hanya nilai mutlak (9 dan 1/9) yang dikunci, arah preferensi dijaga;
      3. tanpa penguncian, arah preferensi dijaga;
      4. tanpa penguncian, arah preferensi boleh berubah.
    Pada setiap tingkat dipilih perubahan yang paling menurunkan CR per besar perubahan,
    diprioritaskan pada pasangan yang paling menyimpang dari bobot, lalu setiap perubahan
    dikembalikan sedekat mungkin ke nilai asli. Usulan TIDAK diterapkan otomatis.
    """
    pasangan = pasangan_atas(n)
    A0 = bentuk_matriks(atas, n)
    idx0 = [indeks_saaty(v) for v in atas]
    awal = hitung_ahp_pengguna(A0)
    if awal["konsisten"]:
        return dict(status="sudah_konsisten", awal=awal, perubahan=[], atas_baru=list(map(float, atas)))
    if maks_ubah is None:
        maks_ubah = max(3, int(round(0.3 * len(pasangan))))   # n=10 -> 14 dari 45 pasangan

    kuat = {p for p, k in enumerate(idx0) if abs(k - INDEKS_SATU) >= 6}     # 7, 8, 9
    mutlak = {p for p, k in enumerate(idx0) if abs(k - INDEKS_SATU) >= 8}   # 9
    tingkat = [(kuat, False), (mutlak, False), (set(), False), (set(), True)]
    hasil_idx = None
    for dilindungi, boleh_balik in tingkat:
        calon = []
        for alpha in (0.0, 0.5, 1.0):      # beberapa variasi skor; pilih perubahan paling sedikit & kecil
            r = _greedy_seimbang(idx0, pasangan, n, dilindungi, boleh_balik, maks_ubah, batas, alpha)
            if r is not None:
                r = _haluskan(r, idx0, pasangan, n, batas)
                ubah = [abs(a - b) for a, b in zip(r, idx0) if a != b]
                calon.append((len(ubah), sum(ubah), r))
        if calon:
            hasil_idx = min(calon, key=lambda c: (c[0], c[1]))[2]
            break

    if hasil_idx is None:
        return dict(status="manual", awal=awal, perubahan=[],
                    rekomendasi=_rekomendasi_manual(A0, pasangan),
                    pesan=("Matriks tidak dapat diseimbangkan tanpa mengubah terlalu banyak "
                           f"preferensi (lebih dari {maks_ubah} perbandingan). Silakan perbaiki "
                           "secara manual pasangan-pasangan berikut."))

    atas_baru = [SKALA_SAATY[k] for k in hasil_idx]
    akhir = hitung_ahp_pengguna(bentuk_matriks(atas_baru, n))
    perubahan = [dict(i=i, j=j, lama=float(atas[p]), baru=float(atas_baru[p]),
                      label_lama=label_saaty(atas[p]), label_baru=label_saaty(atas_baru[p]),
                      langkah=abs(hasil_idx[p] - idx0[p]))
                 for p, (i, j) in enumerate(pasangan) if hasil_idx[p] != idx0[p]]
    return dict(status="usulan", awal=awal, akhir=akhir, perubahan=perubahan,
                atas_baru=[float(v) for v in atas_baru])


def lengkapi_matriks(atas, n=JUMLAH, batas=BATAS_CR):
    """Lengkapi sel kosong pada matriks parsial memakai regresi logaritmik (least squares)
    agar konsisten (CR <= batas) sambil mempertahankan nilai yang sudah diisi pengguna.
    """
    pasangan = pasangan_atas(n)
    if len(atas) != len(pasangan):
        raise ValueError(f"Butuh {len(pasangan)} posisi perbandingan, diterima {len(atas)}.")
    terisi = [(p, i, j, float(v)) for p, ((i, j), v) in enumerate(zip(pasangan, atas)) if v is not None]
    if not terisi:
        raise ValueError("Isi minimal satu perbandingan terlebih dahulu sebelum menyeimbangkan otomatis.")
    if len(terisi) == len(pasangan):
        u = seimbangkan_matriks(atas, n, batas)
        if u["status"] == "sudah_konsisten":
            return dict(status="ok", atas_baru=u["atas_baru"], akhir=u["awal"],
                        diisi=0, perubahan=[])
        if u["status"] == "usulan":
            return dict(status="ok", atas_baru=u["atas_baru"], akhir=u["akhir"],
                        diisi=0, perubahan=u["perubahan"])
        return dict(status="manual", pesan=u["pesan"], rekomendasi=u["rekomendasi"])

    # Susun sistem persamaan linear: y_i - y_j = ln(a_ij) untuk sel yang terisi
    m = len(terisi)
    M = np.zeros((m + n, n))
    rhs = np.zeros(m + n)
    for r, (_, i, j, v) in enumerate(terisi):
        M[r, i] = 1.0
        M[r, j] = -1.0
        rhs[r] = np.log(v)
    eps = 1e-3                                    # menjaga kriteria yang belum terhubung tetap netral (y = 0)
    for k in range(n):
        M[m + k, k] = eps
    y, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    w = np.exp(y - np.mean(y))

    atas_baru = []
    diisi = 0
    for (i, j), v in zip(pasangan, atas):
        if v is not None:
            atas_baru.append(float(v))
        else:
            saran = SKALA_SAATY[indeks_saaty(min(9.0, max(1 / 9, float(w[i] / w[j]))))]
            atas_baru.append(float(saran))
            diisi += 1

    akhir = hitung_ahp_pengguna(bentuk_matriks(atas_baru, n))
    perubahan = []
    if not akhir["konsisten"]:
        u = seimbangkan_matriks(atas_baru, n, batas)
        if u["status"] != "usulan":
            return dict(status="manual", pesan=u["pesan"], rekomendasi=u["rekomendasi"])
        atas_baru = u["atas_baru"]
        akhir = u["akhir"]
        perubahan = [c for c in u["perubahan"]
                     if atas[pasangan.index((c["i"], c["j"]))] is not None]

    return dict(status="ok", atas_baru=atas_baru, akhir=akhir, diisi=diisi, perubahan=perubahan)
