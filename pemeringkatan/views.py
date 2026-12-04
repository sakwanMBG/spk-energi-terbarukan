import numpy as np
from django.contrib import messages
from django.core.paginator import Paginator
from django.db.models import Avg, Count, Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods
from scipy.stats import spearmanr

from .models import Wilayah
from .services.data import jalankan_simulasi
from .services.evaluasi import muat_evaluasi_0_7
from .services.geospasial import (
    _persentil_arrays,
    data_peta_wilayah,
    deskripsi_geografis,
    koordinat_wilayah,
    rekomendasi_energi,
    ringkasan_karakteristik,
)
from .services.kriteria import (
    BATAS_CR,
    JUMLAH,
    KRITERIA,
    bentuk_matriks,
    bobot_resmi,
    cr_resmi,
    daftar_skala,
    hitung_ahp_pengguna,
    lengkapi_matriks,
    nilai_saaty,
    pasangan_atas,
    seimbangkan_matriks,
)
from .services.lanskap import dapatkan_gambar_lanskap, fallback_gambar_wilayah

SESSION_BOBOT = "bobot_simulasi"      # (lama) bobot slider persen; hanya dibersihkan saat reset
SESSION_AHP = "ahp_simulasi"          # 45 nilai segitiga atas matriks AHP pengguna (float / None)
SESSION_HASIL = "hasil_simulasi"      # {"bobot": [...%], "hasil": [[kode, net_flow, peringkat], ...], "ahp": {...}}
PESAN_TIDAK_KONSISTEN = ("Matriks perbandingan belum konsisten. Nilai Consistency Ratio masih melebihi "
                         "batas 0,10. Silakan perbaiki matriks sebelum melanjutkan ke pemeringkatan.")


def _bobot_resmi_persen():
    return [round(float(x) * 100, 2) for x in bobot_resmi()]


# ---------------------------------------------------------------- 1. Beranda
def beranda(request):
    qs = Wilayah.objects.all()
    total = qs.count()
    ctx = {"total": total}
    if total:
        top5 = list(qs.order_by("peringkat_promethee")[:5])
        surya_arr, angin_arr = _persentil_arrays()
        top5_cards = []
        for w in top5:
            rek = rekomendasi_energi(w, surya_arr, angin_arr)
            skor_bar = max(8, min(100, round(((w.net_flow or 0) + 1) / 2 * 100, 1)))
            top5_cards.append({
                "w": w,
                "rek": rek,
                "skor_bar": skor_bar,
                "koor": koordinat_wilayah(w.kode_bps),
            })
        ctx.update(
            jumlah_provinsi=qs.values("provinsi").distinct().count(),
            per_jenis=qs.exclude(jenis="").values("jenis").annotate(n=Count("id")).order_by("-n"),
            top5=top5,
            top5_cards=top5_cards,
            peta_wilayah=data_peta_wilayah(qs.order_by("peringkat_promethee")),
            rata_ipm=qs.aggregate(a=Avg("k3"))["a"],
            top_provinsi=qs.filter(peringkat_promethee__lte=20).values("provinsi")
                           .annotate(n=Count("id")).order_by("-n")[:5],
        )
    bobot = [dict(k, persen=p) for k, p in zip(KRITERIA, _bobot_resmi_persen())]
    ctx.update(bobot=bobot, cr=cr_resmi())
    return render(request, "pemeringkatan/beranda.html", ctx)


def api_wilayah_peta(request):
    """Endpoint JSON seluruh wilayah penelitian beserta koordinat dan rekomendasi energi."""
    q = request.GET.get("q", "").strip()
    qs = Wilayah.objects.order_by("peringkat_promethee")
    if q:
        qs = qs.filter(Q(kabkota__icontains=q) | Q(provinsi__icontains=q))
    items = data_peta_wilayah(qs)
    return JsonResponse({"total": len(items), "wilayah": items})


def evaluasi(request):
    """Halaman perbandingan hasil evaluasi 0-7 AHP-TOPSIS vs AHP-PROMETHEE II."""
    ctx = muat_evaluasi_0_7()
    return render(request, "pemeringkatan/evaluasi.html", ctx)


# ----------------------------------------------------- 2. Pemeringkatan resmi
URUTAN = {
    "promethee": "peringkat_promethee",
    "topsis": "peringkat_topsis",
    "nama": "kabkota",
    "provinsi": "provinsi",
}


def peringkat_resmi(request):
    q = request.GET.get("q", "").strip()
    prov = request.GET.get("provinsi", "").strip()
    urut = request.GET.get("urut", "promethee")
    if urut not in URUTAN:
        urut = "promethee"

    qs = Wilayah.objects.all()
    if q:
        qs = qs.filter(Q(kabkota__icontains=q) | Q(provinsi__icontains=q))
    if prov:
        qs = qs.filter(provinsi=prov)
    qs = qs.order_by(URUTAN[urut], "kabkota")

    halaman = Paginator(qs, 25).get_page(request.GET.get("page"))
    surya_arr, angin_arr = _persentil_arrays()
    for w in halaman.object_list:
        w.rekomendasi = rekomendasi_energi(w, surya_arr, angin_arr)
        w.koor = koordinat_wilayah(w.kode_bps)
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "pemeringkatan/peringkat.html", {
        "halaman": halaman,
        "peta_wilayah": data_peta_wilayah(halaman.object_list),
        "q": q, "prov": prov, "urut": urut,
        "daftar_provinsi": Wilayah.objects.order_by("provinsi").values_list("provinsi", flat=True).distinct(),
        "qs": params.urlencode(),
    })


# ------------------------------------------------------------ 3. Detail wilayah
def detail_wilayah(request, kode):
    w = get_object_or_404(Wilayah, kode_bps=kode)
    total = Wilayah.objects.count()
    bobot = _bobot_resmi_persen()
    baris = []
    for k, b in zip(KRITERIA, bobot):
        nilai = getattr(w, k["field"])
        # persentase wilayah lain yang lebih buruk pada kriteria ini (memperhatikan benefit/cost)
        lawan = {f"{k['field']}__lt": nilai} if k["atribut"] == "benefit" else {f"{k['field']}__gt": nilai}
        lebih_buruk = Wilayah.objects.filter(**lawan).count()
        baris.append(dict(k, nilai=nilai, bobot=b,
                          unggul=round(lebih_buruk / (total - 1) * 100, 1) if total > 1 else 0))
    rek = rekomendasi_energi(w)
    return render(request, "pemeringkatan/detail.html", {
        "w": w,
        "baris": baris,
        "total": total,
        "rekomendasi": rek,
        "karakteristik": ringkasan_karakteristik(w, rek),
        "deskripsi_geografis": deskripsi_geografis(w, rek),
        "gambar_lanskap": dapatkan_gambar_lanskap(w),
        "gambar_fallback": fallback_gambar_wilayah(w),
    })


# ---------------------------------------------------------------- 4-7. Simulasi
# Bobot simulasi diperoleh dari matriks perbandingan berpasangan AHP (skala Saaty)
# yang diisi pengguna; pemeringkatan tetap memakai PROMETHEE II (jalankan_simulasi).
JUMLAH_PASANGAN = len(pasangan_atas(JUMLAH))      # 10 kriteria -> 45 perbandingan


def _persen_100(bobot):
    """Bobot (jumlah 1) -> persen 2 desimal yang totalnya tepat 100."""
    hasil = np.round(np.asarray(bobot, dtype=float) * 100, 2)
    hasil[int(np.argmax(hasil))] += round(100 - hasil.sum(), 2)
    return [round(float(x), 2) for x in hasil]


def _baca_matriks(post):
    """Baca nilai segitiga atas (field p-i-j). Mengembalikan (daftar float/None, daftar galat)."""
    atas, galat = [], []
    for i, j in pasangan_atas(JUMLAH):
        mentah = str(post.get(f"p-{i}-{j}", "")).strip()
        if not mentah:
            atas.append(None)
            continue
        v = nilai_saaty(mentah)
        if v is None:
            galat.append(f"{KRITERIA[i]['kode']} terhadap {KRITERIA[j]['kode']}")
        atas.append(v)
    return atas, galat


def _atas_session(request):
    atas = request.session.get(SESSION_AHP)
    if not isinstance(atas, list) or len(atas) != JUMLAH_PASANGAN:
        return [None] * JUMLAH_PASANGAN
    return [nilai_saaty(v) if v is not None else None for v in atas]


def _hasil_ahp(atas):
    """Hitung AHP pengguna bila lengkap; tambahkan bobot persen untuk tampilan."""
    if any(v is None for v in atas):
        return None
    hasil = hitung_ahp_pengguna(bentuk_matriks(atas, JUMLAH))
    hasil["persen"] = _persen_100(hasil["bobot"])
    return hasil


def _json_galat(pesan, status=400):
    return JsonResponse({"ok": False, "pesan": pesan}, status=status)


@require_http_methods(["GET", "POST"])
def simulasi(request):
    if request.method == "GET":
        atas = _atas_session(request)
        return render(request, "pemeringkatan/simulasi.html", {
            "kriteria": [{k: c[k] for k in ("kode", "nama", "aspek", "atribut")} for c in KRITERIA],
            "skala": daftar_skala(),
            "atas": atas,
            "hasil_ahp": _hasil_ahp(atas),
            "jumlah_pasangan": JUMLAH_PASANGAN,
            "jumlah_kriteria": JUMLAH,
            "batas_cr": BATAS_CR,
            "ada_hasil": bool(request.session.get(SESSION_HASIL)),
        })

    aksi = request.POST.get("aksi") or "jalankan"
    if aksi == "reset":                                            # kembali ke kondisi awal
        for kunci in (SESSION_BOBOT, SESSION_AHP, SESSION_HASIL):
            request.session.pop(kunci, None)
        messages.info(request, "Matriks perbandingan AHP dan area hasil simulasi dikembalikan ke kondisi awal.")
        return redirect("pemeringkatan:simulasi")
    if aksi not in ("hitung", "seimbangkan", "seimbangkan_otomatis", "jalankan"):
        return _json_galat("Aksi tidak dikenal.")

    atas, galat = _baca_matriks(request.POST)
    kosong = sum(v is None for v in atas) - len(galat)
    if galat:
        pesan = "Nilai perbandingan tidak valid (harus salah satu dari 17 skala Saaty): " + ", ".join(galat)
        if aksi == "jalankan":
            messages.error(request, pesan)
            return redirect("pemeringkatan:simulasi")
        return _json_galat(pesan)

    request.session[SESSION_AHP] = atas                           # simpan float (bukan teks)
    pesan_kosong = (f"Masih ada {kosong} dari {JUMLAH_PASANGAN} perbandingan yang belum diisi. "
                    "Lengkapi seluruh matriks terlebih dahulu.")

    if aksi == "hitung":                                           # Hitung Bobot AHP
        if kosong:
            return _json_galat(pesan_kosong)
        return JsonResponse({"ok": True, "hasil": _hasil_ahp(atas)})

    if aksi == "seimbangkan":                                      # Usulan Seimbangkan Matriks
        if kosong:
            return _json_galat(pesan_kosong)
        usulan = seimbangkan_matriks(atas, JUMLAH)
        if usulan.get("akhir"):
            usulan["akhir"]["persen"] = _persen_100(usulan["akhir"]["bobot"])
        return JsonResponse({"ok": True, "usulan": usulan})

    if aksi == "seimbangkan_otomatis":                             # Lengkapi sel kosong + seimbangkan
        if kosong == JUMLAH_PASANGAN:
            return _json_galat("Isi minimal satu perbandingan terlebih dahulu sebelum menyeimbangkan otomatis.")
        res = lengkapi_matriks(atas, JUMLAH)
        if res["status"] == "ok":
            res["akhir"]["persen"] = _persen_100(res["akhir"]["bobot"])
            request.session[SESSION_AHP] = res["atas_baru"]
        return JsonResponse({"ok": True, "hasil_lengkapi": res})

    # aksi == "jalankan"  -> validasi ulang di backend, bobot dihitung ulang dari matriks
    if kosong:
        messages.error(request, pesan_kosong)
        return redirect("pemeringkatan:simulasi")
    ahp = _hasil_ahp(atas)
    if not ahp["konsisten"]:
        messages.error(request, PESAN_TIDAK_KONSISTEN)
        return redirect("pemeringkatan:simulasi")
    if not Wilayah.objects.exists():
        messages.error(request, "Data wilayah belum diimpor.")
        return redirect("pemeringkatan:simulasi")

    bobot_ahp_persen = [w * 100 for w in ahp["bobot"]]            # bobot AHP pengguna -> PROMETHEE II
    request.session[SESSION_HASIL] = {
        "bobot": ahp["persen"],
        "hasil": jalankan_simulasi(bobot_ahp_persen),
        "ahp": {k: ahp[k] for k in ("lambda_maks", "ci", "ri", "cr")},
    }
    return redirect("pemeringkatan:hasil")


# ------------------------------------------------------------ 8. Hasil simulasi
def hasil_simulasi(request):
    data = request.session.get(SESSION_HASIL)
    if not data:
        messages.info(request, "Belum ada hasil simulasi. Atur bobot lalu jalankan simulasi.")
        return redirect("pemeringkatan:simulasi")

    sim = {kode: (flow, rank) for kode, flow, rank in data["hasil"]}
    daftar = []
    for w in Wilayah.objects.all():
        if w.kode_bps not in sim:
            continue
        flow, rank = sim[w.kode_bps]
        daftar.append(dict(kode=w.kode_bps, kabkota=w.kabkota, provinsi=w.provinsi,
                           flow=flow, rank_sim=rank, rank_resmi=w.peringkat_promethee,
                           selisih=w.peringkat_promethee - rank))   # positif = naik dibanding resmi
    daftar.sort(key=lambda r: (r["rank_sim"], r["rank_resmi"]))

    rs = np.array([r["rank_sim"] for r in daftar])
    rr = np.array([r["rank_resmi"] for r in daftar])
    rho = float(spearmanr(rs, rr)[0]) if len(daftar) > 2 else None
    top_sim = {r["kode"] for r in daftar if r["rank_sim"] <= 10}
    top_resmi = {r["kode"] for r in daftar if r["rank_resmi"] <= 10}

    top10_resmi = sorted((r for r in daftar if r["rank_resmi"] <= 10), key=lambda r: r["rank_resmi"])
    bobot = [dict(k, resmi=r, simulasi=s, beda=round(s - r, 2))
             for k, r, s in zip(KRITERIA, _bobot_resmi_persen(), data["bobot"])]

    return render(request, "pemeringkatan/hasil.html", {
        "ahp": data.get("ahp"),
        "top10": daftar[:10],
        "top10_resmi": top10_resmi,
        "daftar": daftar,
        "bobot": bobot,
        "spearman": rho,
        "irisan_top10": len(top_sim & top_resmi),
        "rata_selisih": float(np.abs(rs - rr).mean()) if len(daftar) else 0,
        "naik": sum(1 for r in daftar if r["selisih"] > 0),
        "turun": sum(1 for r in daftar if r["selisih"] < 0),
        "sama": sum(1 for r in daftar if r["selisih"] == 0),
        "total": len(daftar),
    })
