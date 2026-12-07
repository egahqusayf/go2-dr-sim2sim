# Fase 4: Analisis & dokumentasi

Semua path relatif terhadap `p07-dr-sim2sim/`. Laporan akhir (pengganti Bagian 4–5 dokumen Project 7):
**`../report/LAPORAN_Project07.md`** dan **`../report/LAPORAN_Project07.pdf`** (9 halaman, dibuat oleh `scripts/build_report_pdf.py`).

## Langkah 1: gambar ringkas
| gambar | isi | skrip |
|---|---|---|
| `results/figures/fase4_hero.png` | **gambar utama/kartu**: jatuh OOD & error nominal per level DR di 3 simulator | `analyze_hypotheses.py` |
| `results/figures/fase4_param_importance.png` | bar chart pentingnya parameter (ablation) di 3 simulator, * p < 0,05 | `analyze_hypotheses.py` |
| `results/figures/fase4_sim2sim_gap.png` | gap jatuh OOD (MuJoCo − Isaac) per level | `analyze_hypotheses.py` |
| `results/figures/fase4_action_stats.png` | gaya kontrol (laju aksi, komponen > 5 Hz, torsi RMS) | `analyze_action_stats.py` |

![](../results/figures/fase4_hero.png)
![](../results/figures/fase4_param_importance.png)
![](../results/figures/fase4_sim2sim_gap.png)

## Langkah 2: video berdampingan Isaac Lab vs MuJoCo
`results/figures/fase4_isaac_vs_mujoco.gif` (12,5 fps, 11,8 MB) + `_filmstrip.png`.
- Baris: policy "tanpa DR" s0 dan "lebar" s0.
- Kolom: Isaac Lab, MuJoCo matched, MuJoCo menagerie.
- Perintah lurus 0,6 m/s, robot mulai diam, kamera dunia tetap.

![](../results/figures/fase4_isaac_vs_mujoco_filmstrip.png)

Cara membuat:
1. `render_policy_isaaclab.py --zero_init_vel --vx 0.6 --steps 300` membuat `fase4_isaac_<run>.gif`.
2. `render_policy_mujoco.py --fixed_cam --warmup 30 --cmd 0.6 0 0 --seconds 6.6 --size 640 360` membuat
   `fase4_mj_<varian>_<run>.gif`.
3. `combine_side_by_side.py` menggabungkannya.

Catatan kamera: FOV MuJoCo disamakan dengan viewport Isaac (focal 18,15 mm / aperture 20,95 mm → HFOV 60°), tetapi
pose kamera render Isaac tidak bisa dibaca, sehingga **kamera hanya mendekati**.

## Langkah 3: uji hipotesis (`scripts/analyze_hypotheses.py` → `results/tables/fase4_hypotheses.md`)
| hipotesis | status | ringkas |
|---|---|---|
| H1 sedang = trade-off terbaik | ❌ tidak terbukti | lebar < sedang untuk jatuh OOD: Isaac −8,0 poin (p = 0,034), matched −9,0 (p = 0,019), menagerie −14,5 (p = 0,12); harga nominal tidak signifikan (+0,003 m/s, p = 0,50) |
| H2 latensi & motor terpenting | ❌ tidak terbukti | massa+COM & gesekan terpenting di ketiga simulator; motor tidak signifikan; latensi merugikan di matched (−3,2, p = 0,008) |
| H3 gap tetap ada (kontak) tapi mengecil dengan DR | ✅ sebagian | gap matched +4,6 poin (p < 0,001), terkonsentrasi di gesekan ≥ 1,1 (+21 poin); mengecil: matched ρ = −0,56 (p = 0,058), menagerie ρ = −0,76 (p = 0,004); gap terbesar justru dari dinamika sendi |

## Langkah 4: hipotesis tambahan dari Fase 3, latensi → koreksi agresif (`scripts/analyze_action_stats.py`)
`results/figures/fase4_action_stats.png`, `results/sim2sim/action_stats.json`

![](../results/figures/fase4_action_stats.png)

Hasil di MuJoCo matched, kondisi nominal:

| | laju aksi | fraksi > 5 Hz | torsi RMS |
|---|---|---|---|
| lebar | 0,247 | 0,108 | 5,11 N m |
| lebar tanpa latensi | 0,225 | 0,162 | 4,69 N m |

Kesimpulannya **tidak didukung**: policy "lebar" tidak lebih agresif, malah lebih halus.

Keunggulan "lebar tanpa latensi" di menagerie dengan 3 seed:
- signifikan untuk error kecepatan (0,28 vs 0,40 m/s, p = 0,002);
- belum signifikan untuk jatuh (p = 0,12).

Penyebabnya terbuka, dan dicatat di laporan.

## Langkah 5: checklist publikasi (Lampiran dokumen utama)
| item | status | catatan |
|---|---|---|
| Bagian 4 & 5 diganti hasil nyata, termasuk hipotesis yang tidak terbukti | ✅ | `LAPORAN_Project07.md/.pdf`, H1 & H2 ditulis tidak terbukti |
| Setiap angka dari skrip di repo, dengan jumlah seed dan mean ± std | ✅ | angka laporan disalin dari `results/tables/fase3_sim2sim.md`, `fase2_grid_summary.md`, dan `fase4_hypotheses.md`; n disebut per tabel |
| Repo publik dengan README, cara menjalankan ulang, versi library, lisensi | ✅ | https://github.com/zonarobotdanai-tech/p07-dr-sim2sim (publik), README + perintah per fase + versi + `LICENSE` (MIT) |
| Satu gambar utama + satu video/GIF demo | ✅ | `fase4_hero.png` + `fase4_isaac_vs_mujoco.gif`. GIF 11,8 MB; untuk web sebaiknya dikonversi ke MP4 (ffmpeg belum terpasang) |
| Paragraf keterbatasan yang jujur | ✅ | Bagian 6 laporan |
| Lisensi dataset dicek | ✅ | tidak memakai dataset; MuJoCo Menagerie Go2 = BSD-3-Clause, dicantumkan |
| Setiap referensi diberi link DOI/halaman resmi, dibaca minimal abstrak + metode | ⚠️ sebagian | 5 link DOI/arXiv dicek resolve (doi.org 302). **Membaca abstrak + metode harus dilakukan sendiri** (ringkasan ada di `../RINGKASAN_JURNAL.md`) |
