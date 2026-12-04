"""Pengujian AHP matriks pengguna (unit) dan alur Simulasi AHP -> PROMETHEE II (integrasi)."""
import csv
from pathlib import Path

import numpy as np
from django.conf import settings
from django.test import Client, TestCase
from django.urls import reverse

from .models import Wilayah
from .services import kriteria as kr
from .services.data import ambil_matriks, hitung_resmi, jalankan_simulasi
from .services.metode import peringkat, praproses, promethee
from .views import PESAN_TIDAK_KONSISTEN, SESSION_AHP, SESSION_HASIL

SKALA_LABEL = ["1/9", "1/8", "1/7", "1/6", "1/5", "1/4", "1/3", "1/2",
               "1", "2", "3", "4", "5", "6", "7", "8", "9"]


def atas_konsisten(w):
    """Segitiga atas dari bobot w dibulatkan ke skala Saaty terdekat."""
    return [kr.SKALA_SAATY[kr.indeks_saaty(min(9, max(1 / 9, w[i] / w[j])))] for i, j in kr.pasangan_atas(len(w))]


def atas_dari_level():
    A = kr.matriks_ahp()
    return [float(A[i, j]) for i, j in kr.pasangan_atas()]


def atas_tidak_konsisten():
    """Matriks dengan nilai 9 yang konsisten dipertahankan + ketidakkonsistenan pada pasangan lain."""
    atas = atas_dari_level()
    pas = kr.pasangan_atas()
    ubah = {(0, 1): 9.0, (1, 2): 5.0, (0, 2): 1 / 5, (3, 4): 1 / 7, (5, 9): 1 / 5, (6, 8): 1 / 6, (2, 7): 7.0}
    for (i, j), v in ubah.items():
        atas[pas.index((i, j))] = v
    return atas


def lambda_power(A, iterasi=2000):
    """Referensi independen: power iteration untuk eigenvector utama."""
    w = np.ones(len(A)) / len(A)
    for _ in range(iterasi):
        w = A @ w
        w = w / w.sum()
    return float(((A @ w) / w).mean()), w


# =============================================================== UNIT TEST
class SkalaSaatyTest(TestCase):
    def test_17_nilai_skala(self):
        self.assertEqual(len(kr.SKALA_SAATY), 17)
        self.assertEqual([kr.label_saaty(v) for v in kr.SKALA_SAATY], SKALA_LABEL)
        self.assertEqual(len(kr.daftar_skala()), 17)

    def test_pecahan_disimpan_sebagai_desimal(self):
        for k in range(2, 10):
            v = kr.nilai_saaty(f"1/{k}")
            self.assertIsInstance(v, float)
            self.assertAlmostEqual(v, 1 / k, places=12)
            self.assertAlmostEqual(kr.nilai_saaty(str(1 / k)), 1 / k, places=12)   # desimal dari form
        self.assertEqual(kr.nilai_saaty("0,2"), 0.2)
        self.assertEqual(kr.nilai_saaty("9"), 9.0)
        self.assertEqual(kr.nilai_saaty(1), 1.0)

    def test_nilai_di_luar_skala_ditolak(self):
        for salah in ["10", "1/10", "0", "-3", "abc", "", "2.5", "1/0", "nan", "inf"]:
            self.assertIsNone(kr.nilai_saaty(salah), salah)


class MatriksResiprokalTest(TestCase):
    def test_bentuk_matriks(self):
        atas = atas_tidak_konsisten()
        A = kr.bentuk_matriks(atas)
        self.assertEqual(A.shape, (10, 10))
        self.assertEqual(len(kr.pasangan_atas()), 45)
        np.testing.assert_allclose(np.diag(A), 1.0)
        np.testing.assert_allclose(A * A.T, np.ones((10, 10)))           # a_ij * a_ji = 1
        self.assertEqual(A[0, 1], 9.0)
        self.assertAlmostEqual(A[1, 0], 1 / 9)
        self.assertAlmostEqual(A[5, 9], 1 / 5)
        self.assertEqual(A[9, 5], 5.0)

    def test_matriks_tidak_lengkap_ditolak(self):
        atas = atas_dari_level()
        atas[3] = None
        with self.assertRaises(ValueError):
            kr.bentuk_matriks(atas)
        with self.assertRaises(ValueError):
            kr.bentuk_matriks(atas[:44])


class PerhitunganAHPTest(TestCase):
    def test_contoh_3x3_saaty(self):
        A = np.array([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]])
        h = kr.hitung_ahp_pengguna(A)
        lam_ref, w_ref = lambda_power(A)
        self.assertAlmostEqual(h["lambda_maks"], lam_ref, places=8)
        np.testing.assert_allclose(h["bobot"], w_ref, atol=1e-8)
        self.assertAlmostEqual(h["lambda_maks"], 3.0385, places=4)
        self.assertAlmostEqual(h["ci"], (h["lambda_maks"] - 3) / 2, places=12)
        self.assertEqual(h["ri"], 0.58)
        self.assertAlmostEqual(h["cr"], h["ci"] / 0.58, places=12)
        self.assertAlmostEqual(h["cr"], 0.0332, places=4)
        self.assertTrue(h["konsisten"])

    def test_matriks_konsisten_sempurna(self):
        w = np.array([1, 2, 4, 8, 1, 2, 4, 8, 2, 4], dtype=float)
        A = w[:, None] / w[None, :]
        h = kr.hitung_ahp_pengguna(A)
        np.testing.assert_allclose(h["bobot"], w / w.sum(), atol=1e-10)
        self.assertAlmostEqual(h["lambda_maks"], 10, places=8)
        self.assertEqual(h["ci"], 0.0)
        self.assertEqual(h["cr"], 0.0)

    def test_matriks_10x10_lambda_ci_ri_cr(self):
        A = kr.bentuk_matriks(atas_tidak_konsisten())
        h = kr.hitung_ahp_pengguna(A)
        lam_ref, w_ref = lambda_power(A)
        self.assertAlmostEqual(sum(h["bobot"]), 1.0, places=12)
        self.assertTrue(all(b > 0 for b in h["bobot"]))
        np.testing.assert_allclose(h["bobot"], w_ref, atol=1e-8)
        self.assertAlmostEqual(h["lambda_maks"], lam_ref, places=8)
        self.assertEqual(h["ri"], 1.49)
        self.assertAlmostEqual(h["ci"], (lam_ref - 10) / 9, places=8)
        self.assertAlmostEqual(h["cr"], h["ci"] / 1.49, places=12)
        self.assertGreater(h["cr"], 0.10)
        self.assertFalse(h["konsisten"])

    def test_random_index(self):
        self.assertEqual(kr.RANDOM_INDEX[10], 1.49)
        self.assertEqual(kr.RANDOM_INDEX[10], kr.RI_N10)
        self.assertEqual(kr.RANDOM_INDEX[3], 0.58)

    def test_batas_cr(self):
        self.assertEqual(kr.BATAS_CR, 0.10)


class AHPResmiTidakBerubahTest(TestCase):
    def test_bobot_dan_cr_resmi_tetap(self):
        # perhitungan resmi asli (normalisasi kolom) dihitung ulang secara independen
        level = [3, 3, 2, 4, 3, 6, 5, 5, 2, 4]
        A = np.ones((10, 10))
        for i in range(10):
            for j in range(10):
                d = level[i] - level[j]
                A[i, j] = min(1 + d, 9) if d >= 0 else 1 / min(1 - d, 9)
        w = (A / A.sum(axis=0)).mean(axis=1)
        cr = (((A @ w) / w).mean() - 10) / 9 / 1.49
        np.testing.assert_allclose(kr.bobot_resmi(), w)
        self.assertAlmostEqual(kr.cr_resmi(), cr, places=12)
        np.testing.assert_allclose(kr.matriks_ahp(), A)


class SeimbangkanMatriksTest(TestCase):
    def test_usulan_menurunkan_cr_dengan_perubahan_minimal(self):
        atas = atas_tidak_konsisten()
        salinan = list(atas)
        u = kr.seimbangkan_matriks(atas)
        self.assertEqual(atas, salinan)                       # input tidak diubah diam-diam
        self.assertEqual(u["status"], "usulan")
        self.assertGreater(u["awal"]["cr"], 0.10)
        self.assertLessEqual(u["akhir"]["cr"], 0.10)
        self.assertTrue(u["akhir"]["konsisten"])
        self.assertAlmostEqual(sum(u["akhir"]["bobot"]), 1.0, places=12)
        # CR akhir memang CR dari matriks usulan
        h = kr.hitung_ahp_pengguna(kr.bentuk_matriks(u["atas_baru"]))
        self.assertAlmostEqual(h["cr"], u["akhir"]["cr"], places=12)
        # hanya nilai skala Saaty, dan pasangan yang tidak tercantum di 'perubahan' tetap sama
        pas = kr.pasangan_atas()
        diubah = {(c["i"], c["j"]) for c in u["perubahan"]}
        for p, (i, j) in enumerate(pas):
            self.assertIsNotNone(kr.nilai_saaty(u["atas_baru"][p]))
            if (i, j) not in diubah:
                self.assertEqual(u["atas_baru"][p], atas[p])
            else:
                self.assertNotEqual(u["atas_baru"][p], atas[p])
        self.assertGreater(len(u["perubahan"]), 0)
        self.assertLessEqual(len(u["perubahan"]), 14)        # <= 30% dari 45 perbandingan

    def test_nilai_9_pengguna_dipertahankan(self):
        atas = atas_tidak_konsisten()
        u = kr.seimbangkan_matriks(atas)
        for p, v in enumerate(atas):
            if v in (9.0, 1 / 9):
                self.assertEqual(u["atas_baru"][p], v)

    def test_arah_preferensi_dijaga(self):
        atas = atas_tidak_konsisten()
        u = kr.seimbangkan_matriks(atas)
        for c in u["perubahan"]:
            self.assertGreaterEqual((c["lama"] - 1) * (c["baru"] - 1), 0)

    def test_tidak_ada_perubahan_yang_tidak_perlu(self):
        """Mengembalikan satu langkah perubahan mana pun ke nilai asli membuat CR > 0,10."""
        atas = atas_tidak_konsisten()
        u = kr.seimbangkan_matriks(atas)
        pas = kr.pasangan_atas()
        for c in u["perubahan"]:
            p = pas.index((c["i"], c["j"]))
            idx = kr.indeks_saaty(c["baru"])
            idx += 1 if kr.indeks_saaty(c["lama"]) > idx else -1
            uji = list(u["atas_baru"])
            uji[p] = kr.SKALA_SAATY[idx]
            self.assertGreater(kr.hitung_ahp_pengguna(kr.bentuk_matriks(uji))["cr"], 0.10)

    def test_matriks_konsisten_tidak_diubah(self):
        u = kr.seimbangkan_matriks(atas_dari_level())
        self.assertEqual(u["status"], "sudah_konsisten")
        self.assertEqual(u["perubahan"], [])

    def test_rekomendasi_manual_bila_perubahan_terlalu_besar(self):
        u = kr.seimbangkan_matriks(atas_tidak_konsisten(), maks_ubah=1)
        self.assertEqual(u["status"], "manual")
        self.assertTrue(u["rekomendasi"])
        self.assertIn("manual", u["pesan"])

    def test_berbagai_matriks_acak(self):
        rng = np.random.RandomState(7)
        for t in range(15):
            w = rng.dirichlet(np.ones(10))
            idx = [min(16, max(0, kr.indeks_saaty(v) + rng.choice([-3, -2, 0, 0, 1, 2, 4])))
                   for v in atas_konsisten(w)]
            atas = [kr.SKALA_SAATY[k] for k in idx]
            u = kr.seimbangkan_matriks(atas)
            if u["status"] == "usulan":
                self.assertLessEqual(u["akhir"]["cr"], 0.10 + 1e-9)
                for p, v in enumerate(atas):
                    if v in (9.0, 1 / 9):
                        self.assertEqual(u["atas_baru"][p], v)

    def test_lengkapi_matriks_parsial_mempertahankan_nilai_pengguna(self):
        pas = kr.pasangan_atas()
        atas = [None] * 45
        atas[pas.index((0, 1))] = 6.0                        # misal K1 vs K2 = 6
        atas[pas.index((0, 2))] = 7.0                        # misal K1 vs K3 = 7
        res = kr.lengkapi_matriks(atas)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["diisi"], 43)
        self.assertEqual(res["perubahan"], [])
        self.assertEqual(res["atas_baru"][pas.index((0, 1))], 6.0)
        self.assertEqual(res["atas_baru"][pas.index((0, 2))], 7.0)
        self.assertTrue(res["akhir"]["konsisten"])
        self.assertLessEqual(res["akhir"]["cr"], 0.10)

    def test_lengkapi_matriks_kosong_ditolak(self):
        with self.assertRaises(ValueError):
            kr.lengkapi_matriks([None] * 45)


# ======================================================== INTEGRATION TEST
def impor_sampel(jumlah=40):
    path = Path(settings.BASE_DIR) / "data" / "data_kriteria_kabkota.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        baris = list(csv.DictReader(f))[:jumlah]
    for r in baris:
        Wilayah.objects.create(
            kode_bps=r["bps_kabkota_code"].strip(), kabkota=r["kabkota_name"].strip(),
            provinsi=r["prov_name"].strip(), jenis=(r.get("jenis_wilayah") or "").strip(),
            **{k["field"]: float(r[k["kolom"]]) for k in kr.KRITERIA})
    hitung_resmi()


def data_post(atas, aksi):
    d = {"aksi": aksi}
    for (i, j), v in zip(kr.pasangan_atas(), atas):
        d[f"p-{i}-{j}"] = "" if v is None else repr(v)
    return d


class AlurSimulasiAHPTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        impor_sampel()

    def setUp(self):
        self.c = Client()
        self.url = reverse("pemeringkatan:simulasi")

    def test_halaman_simulasi_menampilkan_matriks_tanpa_slider(self):
        r = self.c.get(self.url)
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertNotIn('<input type="range"', html)
        self.assertNotIn("data-bobot", html)
        self.assertIn('id="ahp-matriks"', html)
        self.assertIn("Hitung Bobot AHP", html)
        self.assertIn("Seimbangkan Otomatis", html)
        self.assertNotIn("Seimbangkan Matriks", html)
        self.assertIn("Perbandingan terisi:", html)
        self.assertIn("Panduan pengisian matriks AHP", html)
        self.assertEqual(r.context["jumlah_pasangan"], 45)
        self.assertEqual([k["nama"] for k in r.context["kriteria"]], [k["nama"] for k in kr.KRITERIA])
        self.assertEqual([s["label"] for s in r.context["skala"]], SKALA_LABEL)
        self.assertEqual(r.context["atas"], [None] * 45)      # nilai default 1 tidak dianggap jawaban
        self.assertIsNone(r.context["hasil_ahp"])

    def test_hitung_matriks_belum_lengkap_ditolak(self):
        atas = atas_dari_level()
        atas[10] = None
        r = self.c.post(self.url, data_post(atas, "hitung"))
        self.assertEqual(r.status_code, 400)
        self.assertIn("1 dari 45", r.json()["pesan"])

    def test_nilai_di_luar_skala_ditolak(self):
        atas = atas_dari_level()
        d = data_post(atas, "hitung")
        d["p-0-1"] = "10"
        r = self.c.post(self.url, d)
        self.assertEqual(r.status_code, 400)

    def test_hitung_bobot_dan_simpan_session_float(self):
        atas = atas_dari_level()
        d = data_post(atas, "hitung")
        d["p-0-9"] = "1/2"                                  # pecahan sebagai teks pun disimpan desimal
        atas[kr.pasangan_atas().index((0, 9))] = 0.5
        r = self.c.post(self.url, d)
        self.assertEqual(r.status_code, 200)
        h = r.json()["hasil"]
        self.assertAlmostEqual(sum(h["bobot"]), 1.0, places=10)
        self.assertAlmostEqual(sum(h["persen"]), 100.0, places=6)
        ref = kr.hitung_ahp_pengguna(kr.bentuk_matriks(atas))
        self.assertAlmostEqual(h["cr"], ref["cr"], places=12)
        tersimpan = self.c.session[SESSION_AHP]
        self.assertEqual(len(tersimpan), 45)
        self.assertTrue(all(isinstance(v, float) for v in tersimpan))
        self.assertEqual(tersimpan[kr.pasangan_atas().index((0, 9))], 0.5)
        # halaman memuat ulang matriks dan hasil dari session
        g = self.c.get(self.url)
        self.assertEqual(g.context["atas"], tersimpan)
        self.assertIsNotNone(g.context["hasil_ahp"])

    def test_jalankan_dengan_cr_tidak_konsisten_ditolak_backend(self):
        r = self.c.post(self.url, data_post(atas_tidak_konsisten(), "jalankan"), follow=True)
        self.assertRedirects(r, self.url)
        self.assertIn(PESAN_TIDAK_KONSISTEN, [str(m) for m in r.context["messages"]])
        self.assertNotIn(SESSION_HASIL, self.c.session)

    def test_jalankan_matriks_kosong_atau_bobot_slider_lama_ditolak(self):
        lama = {"aksi": "jalankan", **{k["field"]: "10" for k in kr.KRITERIA}}
        r = self.c.post(self.url, lama)
        self.assertRedirects(r, self.url)
        self.assertNotIn(SESSION_HASIL, self.c.session)

    def test_aksi_tidak_dikenal(self):
        r = self.c.post(self.url, data_post(atas_dari_level(), "seimbangkan_bobot"))
        self.assertEqual(r.status_code, 400)

    def test_jalankan_konsisten_memakai_bobot_ahp_di_promethee(self):
        resmi_awal = list(Wilayah.objects.order_by("kode_bps").values_list(
            "kode_bps", "net_flow", "peringkat_promethee", "v_topsis", "peringkat_topsis"))
        w = np.array([1, 2, 3, 2, 1, 9, 4, 6, 1, 3], dtype=float)
        atas = atas_konsisten(w)
        ahp = kr.hitung_ahp_pengguna(kr.bentuk_matriks(atas))
        self.assertTrue(ahp["konsisten"])

        r = self.c.post(self.url, data_post(atas, "jalankan"))
        self.assertRedirects(r, reverse("pemeringkatan:hasil"))
        sesi = self.c.session[SESSION_HASIL]

        # hasil = PROMETHEE II dengan bobot AHP pengguna (bukan bobot resmi / slider)
        wilayah, nilai = ambil_matriks()
        phi = promethee(praproses(nilai), np.array(ahp["bobot"]))
        rank = peringkat(phi)
        self.assertEqual([h[0] for h in sesi["hasil"]], [o.kode_bps for o in wilayah])
        np.testing.assert_allclose([h[1] for h in sesi["hasil"]], phi, atol=1e-12)
        self.assertEqual([h[2] for h in sesi["hasil"]], list(rank))
        self.assertEqual(sesi["hasil"], jalankan_simulasi([b * 100 for b in ahp["bobot"]]))
        phi_resmi = promethee(praproses(nilai), kr.bobot_resmi())
        self.assertFalse(np.allclose(phi, phi_resmi))
        self.assertAlmostEqual(sum(sesi["bobot"]), 100.0, places=6)
        np.testing.assert_allclose(sesi["bobot"], np.array(ahp["bobot"]) * 100, atol=0.05)
        self.assertAlmostEqual(sesi["ahp"]["cr"], ahp["cr"], places=12)

        # data resmi di database tidak berubah
        resmi_akhir = list(Wilayah.objects.order_by("kode_bps").values_list(
            "kode_bps", "net_flow", "peringkat_promethee", "v_topsis", "peringkat_topsis"))
        self.assertEqual(resmi_awal, resmi_akhir)

        # halaman hasil tetap hasil PROMETHEE II
        h = self.c.get(reverse("pemeringkatan:hasil"))
        self.assertEqual(h.status_code, 200)
        self.assertContains(h, "PROMETHEE II")
        self.assertContains(h, "Top 10 Hasil Simulasi")
        self.assertEqual(h.context["total"], Wilayah.objects.count())
        self.assertEqual(h.context["top10"][0]["rank_sim"], 1)
        for kunci in ("spearman", "irisan_top10", "rata_selisih", "naik", "turun", "sama"):
            self.assertIn(kunci, h.context)
        self.assertEqual(h.context["naik"] + h.context["turun"] + h.context["sama"], h.context["total"])

    def test_seimbangkan_lalu_jalankan(self):
        atas = atas_tidak_konsisten()
        r = self.c.post(self.url, data_post(atas, "seimbangkan"))
        self.assertEqual(r.status_code, 200)
        u = r.json()["usulan"]
        self.assertEqual(u["status"], "usulan")
        self.assertLessEqual(u["akhir"]["cr"], 0.10)
        self.assertAlmostEqual(sum(u["akhir"]["persen"]), 100.0, places=6)
        # usulan belum diterapkan: session masih matriks awal
        self.assertEqual(self.c.session[SESSION_AHP], atas)
        # setelah disetujui (dikirim ulang), simulasi dapat dijalankan
        r2 = self.c.post(self.url, data_post(u["atas_baru"], "jalankan"))
        self.assertRedirects(r2, reverse("pemeringkatan:hasil"))

    def test_seimbangkan_otomatis_parsial_lalu_jalankan(self):
        pas = kr.pasangan_atas()
        atas = [None] * 45
        atas[pas.index((0, 1))] = 6.0
        atas[pas.index((0, 2))] = 7.0
        # kosong semua ditolak
        r_kosong = self.c.post(self.url, data_post([None] * 45, "seimbangkan_otomatis"))
        self.assertEqual(r_kosong.status_code, 400)
        # parsial 2 sel -> melengkapi 43 sel lain tanpa mengubah 6 dan 7
        r = self.c.post(self.url, data_post(atas, "seimbangkan_otomatis"))
        self.assertEqual(r.status_code, 200)
        res = r.json()["hasil_lengkapi"]
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["diisi"], 43)
        self.assertEqual(res["perubahan"], [])
        self.assertEqual(res["atas_baru"][pas.index((0, 1))], 6.0)
        self.assertEqual(res["atas_baru"][pas.index((0, 2))], 7.0)
        self.assertLessEqual(res["akhir"]["cr"], 0.10)
        self.assertEqual(self.c.session[SESSION_AHP], res["atas_baru"])
        # langsung bisa menjalankan simulasi PROMETHEE II
        r2 = self.c.post(self.url, data_post(res["atas_baru"], "jalankan"))
        self.assertRedirects(r2, reverse("pemeringkatan:hasil"))

    def test_reset(self):
        self.c.post(self.url, data_post(atas_dari_level(), "jalankan"))
        self.assertIn(SESSION_HASIL, self.c.session)
        self.c.post(self.url, {"aksi": "reset"})
        self.assertNotIn(SESSION_HASIL, self.c.session)
        self.assertNotIn(SESSION_AHP, self.c.session)

    def test_halaman_lain_tetap_berjalan(self):
        kode = Wilayah.objects.first().kode_bps
        for url in [reverse("pemeringkatan:beranda"), reverse("pemeringkatan:peringkat"),
                    reverse("pemeringkatan:detail", args=[kode]), reverse("pemeringkatan:evaluasi"),
                    reverse("pemeringkatan:api_wilayah_peta")]:
            self.assertEqual(self.c.get(url).status_code, 200, url)
        # tanpa hasil, halaman hasil mengarahkan kembali ke simulasi
        self.assertRedirects(self.c.get(reverse("pemeringkatan:hasil")), self.url)
