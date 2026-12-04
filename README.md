# Sistem Pendukung Keputusan Pemeringkatan Wilayah Potensial Energi Terbarukan

## Deskripsi

Sistem Pendukung Keputusan (SPK) Pemeringkatan Wilayah Potensial Energi Terbarukan merupakan aplikasi berbasis web yang dikembangkan untuk membantu proses penentuan prioritas wilayah berdasarkan sejumlah kriteria yang berkaitan dengan potensi pengembangan energi terbarukan.

Sistem ini mengimplementasikan metode **Analytical Hierarchy Process (AHP)** untuk proses pembobotan kriteria dan **Preference Ranking Organization Method for Enrichment Evaluation (PROMETHEE)** untuk menghasilkan pemeringkatan alternatif wilayah.

Melalui sistem ini, pengguna dapat mengatur atau memperbarui bobot kriteria, kemudian melihat hasil pemeringkatan wilayah yang dihitung menggunakan metode PROMETHEE.

## Tujuan Pengembangan

- Membantu proses pengambilan keputusan dalam menentukan wilayah potensial untuk pengembangan energi terbarukan.
- Mengimplementasikan metode AHP dalam proses pembobotan kriteria.
- Mengimplementasikan metode PROMETHEE dalam proses pemeringkatan alternatif wilayah.
- Menyediakan sistem berbasis web yang memudahkan pengguna dalam melihat dan memahami hasil pemeringkatan.

## Metode yang Digunakan

### 1. Analytical Hierarchy Process (AHP)

AHP merupakan metode pengambilan keputusan multikriteria yang digunakan untuk menentukan tingkat kepentingan atau bobot setiap kriteria.

Dalam sistem ini, AHP digunakan sebagai dasar pembobotan kriteria. Pengguna dapat mengisi atau memperbarui bobot yang digunakan dalam proses pemeringkatan.

### 2. Preference Ranking Organization Method for Enrichment Evaluation (PROMETHEE)

PROMETHEE merupakan metode pengambilan keputusan multikriteria yang digunakan untuk menentukan urutan prioritas alternatif berdasarkan nilai preferensi.

Dalam sistem ini, PROMETHEE digunakan untuk mengolah data alternatif wilayah berdasarkan kriteria dan bobot yang telah ditentukan, kemudian menghasilkan nilai dan urutan pemeringkatan.

## Alur Kerja Sistem

1. Pengguna mengakses aplikasi melalui halaman web.
2. Sistem menyediakan data alternatif wilayah dan kriteria penilaian.
3. Pengguna mengisi atau memperbarui bobot kriteria.
4. Sistem menggunakan bobot tersebut dalam proses perhitungan PROMETHEE.
5. Sistem menampilkan hasil pemeringkatan alternatif wilayah berdasarkan nilai perhitungan.
6. Pengguna dapat melihat hasil pemeringkatan sebagai bahan pendukung pengambilan keputusan.

## Teknologi yang Digunakan

- **Python 3.14.7** – Bahasa pemrograman utama.
- **Django 6.1.1** – Framework untuk pengembangan aplikasi web.
- **HTML** – Membuat struktur halaman web.
- **CSS** – Mengatur tampilan dan desain antarmuka.
- **JavaScript** – Mendukung interaksi dan fungsi pada halaman web.
- **Git** – Mengelola versi kode sumber.
- **GitHub** – Menyimpan dan mengelola repository proyek.
- **Vercel** – Platform deployment aplikasi web.

## Fitur Sistem

- Pengelolaan bobot kriteria.
- Pembaruan bobot kriteria oleh pengguna.
- Proses pemeringkatan menggunakan metode PROMETHEE.
- Penyajian hasil perhitungan dan urutan prioritas alternatif wilayah.
- Antarmuka aplikasi berbasis web.

## Tujuan Akhir

Pengembangan sistem ini diharapkan dapat memberikan alternatif solusi dalam proses pemeringkatan wilayah potensial energi terbarukan secara sistematis dan terukur. Hasil yang disajikan dapat digunakan sebagai bahan pertimbangan dalam mendukung pengambilan keputusan terkait pengembangan energi terbarukan.

---

**Catatan:** Sistem ini merupakan alat bantu pengambilan keputusan. Hasil pemeringkatan bergantung pada data, kriteria, dan bobot yang digunakan dalam proses perhitungan.