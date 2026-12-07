# Fase 4: uji hipotesis H1–H3

Unit statistik = seed (3 per metode, 5 untuk baseline Fase 1). Welch t dua sisi; paired t untuk gap per checkpoint; Spearman untuk tren. Tanpa koreksi multiple comparison; dengan n = 3, p < 0,05 butuh efek besar, jadi p > 0,05 berarti *tidak terbukti*, bukan *terbukti tidak ada efek*.

## H1: randomisasi tingkat sedang memberi trade-off terbaik

| simulator | jatuh OOD sedang [%] | jatuh OOD lebar [%] | lebar − sedang | p |
|---|---|---|---|---|
| Isaac Lab (training) | 17,2 | 9,2 | -8,0 | p = 0,034 |
| MuJoCo matched | 20,6 | 11,6 | -9,0 | p = 0,019 |
| MuJoCo menagerie | 48,6 | 34,1 | -14,5 | p = 0,120 |

Harga nominal di Isaac (lebar − sedang): error kecepatan 0,0026 m/s (p = 0,496), daya 4,2 W (p = 0,160). Jatuh nominal di Isaac 0% untuk keduanya.

Level di front Pareto (error nominal Isaac vs jatuh OOD): Isaac Lab (training): sempit, sedang, lebar; MuJoCo matched: sempit, sedang, lebar; MuJoCo menagerie: sempit, sedang, lebar.

## H2: latensi aktuator dan kekuatan motor adalah parameter paling penting

Δ jatuh OOD (rata-rata 70 sel) saat satu kelompok dihapus dari level *lebar* [poin %], positif = penting.

| tanpa kelompok | Isaac Lab (training) | MuJoCo matched | MuJoCo menagerie |
|---|---|---|---|
| tanpa gesekan | **+4,1** (p = 0,014) | **+12,7** (p = 0,016) | +14,5 (p = 0,076) |
| tanpa massa + COM | **+5,4** (p = 0,006) | **+4,7** (p = 0,038) | **+18,5** (p = 0,033) |
| tanpa kekuatan motor | +0,6 (p = 0,751) | −0,1 (p = 0,966) | +7,6 (p = 0,155) |
| tanpa latensi | +1,8 (p = 0,216) | **−3,2** (p = 0,008) | −10,4 (p = 0,134) |
| tanpa dorongan | +2,3 (p = 0,403) | +1,1 (p = 0,096) | +4,5 (p = 0,584) |

Peringkat (Δ terbesar dulu): Isaac Lab (training): massa + COM > gesekan > dorongan > latensi > kekuatan motor; MuJoCo matched: gesekan > massa + COM > dorongan > kekuatan motor > latensi; MuJoCo menagerie: massa + COM > gesekan > kekuatan motor > dorongan > latensi.

## H3: gap sim-to-sim tetap ada (model kontak), tetapi mengecil dengan randomisasi yang tepat

Gap = MuJoCo − Isaac pada checkpoint yang sama (17 checkpoint level: baseline + 4 level × 3 seed).

| gap | MuJoCo matched | MuJoCo menagerie |
|---|---|---|
| jatuh OOD [poin %] | +4,6 ± 2,5 (p < 0,001) | +28,3 ± 11,2 (p < 0,001) |
| jatuh nominal [poin %] | +3,2 ± 3,4 (p = 0,002) | +46,6 ± 22,3 (p < 0,001) |
| error kecepatan nominal [m/s] | +0,018 ± 0,005 (p < 0,001) | +0,391 ± 0,047 (p < 0,001) |

Gap jatuh per pita gesekan (heatmap, semua massa), rata-rata 17 checkpoint [poin %]:

| gesekan | MuJoCo matched | MuJoCo menagerie |
|---|---|---|
| ≤ 0,2 | −8,5 | −5,6 |
| 0,35–0,8 | −1,3 | +28,3 |
| ≥ 1,1 | +21,1 | +43,6 |

Tren gap jatuh OOD terhadap lebar DR (tanpa → lebar, 12 checkpoint), Spearman ρ:

- MuJoCo matched: tanpa DR 6,4, sempit 5,8, sedang 3,5, lebar 2,5 → ρ = -0,56 (p = 0,058)
- MuJoCo menagerie: tanpa DR 42,7, sempit 34,3, sedang 31,4, lebar 24,9 → ρ = -0,76 (p = 0,004)
