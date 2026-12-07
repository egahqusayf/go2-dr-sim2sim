# Fase 2: Level domain randomization & ablation

Semua path relatif terhadap `p07-dr-sim2sim/`. Checkpoint ada di `~/robotics/IsaacLab-3.0-beta2/logs/rsl_rl/p07_dr_<level>/`.

## Langkah 1: definisi 4 level DR (`p07_tasks/dr_levels.py`)

Basis semua level adalah task Fase 1 `P07-Go2-Flat-v0` (Go2 flat + reward tinggi base + penalti kontak paha/betis).
Noise observasi bawaan **aktif** di semua level, jadi perbedaan antar level hanya pada randomisasi dinamika.

| kelompok | tanpa (`none`) | sempit (`narrow`) | sedang (`medium`) | lebar (`wide`) |
|---|---|---|---|---|
| gesekan statis (dinamis = 0,75×) | 0,8 | 0,6–1,0 | 0,4–1,25 | 0,2–1,5 |
| pengali massa base (log-uniform) | 1,0 | 0,9–1,1 | 0,8–1,25 | 0,6–1,6 |
| offset COM base x,y | 0 | ±2 cm | ±5 cm | ±8 cm |
| pengali batas torsi motor | 1,0 | 0,9–1,1 | 0,8–1,2 | 0,6–1,4 |
| latensi aktuator [step 5 ms] | 0 | 0–1 (0–5 ms) | 0–3 (0–15 ms) | 0–6 (0–30 ms) |
| dorongan base tiap 10–15 s | – | ±0,3 m/s | ±0,5 m/s | ±1,0 m/s |

Catatan: config bawaan Isaac Lab yang dipakai baseline Fase 1 punya gesekan tetap 0,8, massa ×0,8–1,25, COM ±5 cm,
dorongan ±0,5 m/s, tanpa randomisasi motor/latensi. Level ini paling dekat dengan "sedang", **bukan** "sempit".
Karena itu baseline Fase 1 ditampilkan sebagai metode terpisah, "Fase 1 (DR bawaan)".

**Aktuator baru `p07_tasks/actuators.py`.** `RandomizedDCMotor` identik dengan `DCMotor` Isaac Lab (PD → kurva
torsi-kecepatan DC), kecuali dua hal:
- batas torsi dikali skala kekuatan per env;
- perintah ditunda d step fisika per env (`DelayBuffer`).

Keduanya diacak ulang tiap reset. Untuk evaluasi, nilainya dikunci dengan `set_fixed_params()`.

**Task gym.** Ada empat task level, `P07-Go2-DR-{none,narrow,medium,wide}-v0`, dan lima task ablation,
`P07-Go2-DR-wide-no{friction,mass,motor,latency,push}-v0`. Ablation memakai level lebar dengan satu kelompok
dikembalikan ke nilai "tanpa". Semua task dilatih 1000 iterasi PPO dengan 4096 env (Fase 1 hanya 300 iterasi;
jatuh masih turun di iterasi 300).

**Pilot.** 20 iterasi `P07-Go2-DR-wide-v0` berjalan tanpa error. `params/env.yaml` mencatat semua rentang:
- aktuator `RandomizedDCMotor`, strength 0,6–1,4, delay 0–6;
- gesekan 0,2–1,5, massa 0,6–1,6, COM ±0,08, dorongan ±1,0;
- `dr_params` untuk jejak.

## Langkah 2: grid evaluasi (`scripts/eval_grid_isaaclab.py`)

Satu proses per checkpoint, 71 sel × 24 env = 1704 env paralel. Parameter diatur **per env**:
- gesekan dan massa lewat event `randomize_rigid_body_material/mass` yang dipanggil manual per kelompok env;
- motor dan latensi lewat `set_fixed_params`;
- dorongan dengan menulis kecepatan root pada t = 5 s.

| sumbu | nilai | rentang training "lebar" |
|---|---|---|
| heatmap gesekan × massa | {0,1; 0,2; 0,35; 0,5; 0,8; 1,1; 1,5} × {0,6; 0,8; 1,0; 1,25; 1,6; 2,0; 2,5} | 0,2–1,5 × 0,6–1,6 |
| kekuatan motor | 0,4 … 1,2 | 0,6–1,4 |
| latensi | 0 … 50 ms | 0–30 ms |
| dorongan sekali | 0 … 3 m/s | ±1 m/s |

Kondisi evaluasi:
- 24 perintah kecepatan **tetap**, sama untuk semua sel dan metode;
- tanpa resampling, tanpa noise observasi;
- satu episode 20 s per env.

Metriknya sama dengan Fase 1: jatuh, error kecepatan, daya, CoT, dan tinggi base. Satu checkpoint butuh ±27 s.

Validasi pada baseline Fase 1 s0, sel nominal: jatuh 0%, error 0,080 m/s, tinggi 0,298 m. Ini konsisten dengan
`eval_isaaclab.py` Fase 1 (0,095 m/s; selisihnya karena di sini tanpa noise dan perintah tetap).

## Langkah 3: antrian training + grid (`scripts/run_fase2_queue.sh`)

Isi antrian adalah 9 task × 3 seed = 27 run. Setiap run dilatih 1000 iterasi, langsung dievaluasi di grid, lalu
policy diekspor ke JIT/ONNX (`exported/`). Antrian bisa dijalankan ulang: run yang sudah selesai dilewati.
Lognya ada di `logs/fase2_queue.log`, `logs/train_dr_<task>_s<seed>.log`, dan `logs/fase2_gpu.csv`.

## Langkah 4: hasil (27 run baru + 5 baseline Fase 1 = 32 checkpoint dievaluasi di grid)

Komputasi:
- antrian berjalan 12:30–16:20;
- ±430 s training + ±30 s grid per run;
- VRAM puncak 7,1 GB.

Tabel lengkapnya ada di `results/tables/fase2_grid_summary.md` dan `.csv`.

> **Revisi definisi "jatuh" (Fase 3, 2026-12-07 sore).** Versi awal hanya menghitung kontak **badan**, sama
> dengan terminasi training. Di USD Go2, kepala (`Head_upper`/`Head_lower`) adalah body terpisah, sehingga robot
> yang menukik dengan moncong menempel tanah tidak terhitung jatuh. Saat membangun runner MuJoCo, definisi
> disamakan menjadi **badan ATAU kepala menyentuh tanah > 1 N** di kedua simulator, dan semua grid Isaac diulang.
> Angka di bawah memakai definisi baru. Angka lama disimpan di `results/eval_grid_v1_base_only/`: OOD jatuh
> 15,6% → 25,6% untuk "tanpa DR" s0. Urutan level tidak berubah.

### 4a. Heatmap jatuh & error, gesekan × massa
`results/figures/fase2_heatmap_fall.png`, `results/figures/fase2_heatmap_err.png` (gaya DORAEMON Fig. 3)

![](../results/figures/fase2_heatmap_fall.png)
![](../results/figures/fase2_heatmap_err.png)

- **Gesekan rendah dan gesekan tinggi sama-sama berbahaya.** Pada gesekan 1,5, "tanpa DR" jatuh 19–81%, sedangkan
  "lebar" 0–53% (dan ≤ 1% selama massa ≤ 1,25).
- **Gesekan 0,1 tetap gagal untuk semua metode** (17–76%). Nilai ini di luar semua rentang training. Level "lebar"
  yang paling baik di sana (17–53%).
- **"Lebar" juga lebih baik di luar rentang massanya.** Di massa ×2,0–2,5, "lebar" jatuh 0–53%, sedangkan "tanpa
  DR" 38–81%.

### 4b. Sapuan motor / latensi / dorongan
`results/figures/fase2_sweeps.png`

![](../results/figures/fase2_sweeps.png)

- **Kekuatan motor:** semua level aman di ≥ 0,6. Di 0,4, "tanpa DR" jatuh 29% dan "lebar" 0%.
- **Latensi:** "tanpa DR" jatuh 33% pada 50 ms, sedangkan "lebar" (dilatih ≤ 30 ms) hanya 1%.
- **Dorongan:** ini pembeda terbesar. Di 2 m/s, "lebar" jatuh ±17%, sedangkan level lain 53–62%.

### 4c. Nominal vs di luar nominal
`results/figures/fase2_nominal_vs_ood.png`

![](../results/figures/fase2_nominal_vs_ood.png)

| level (3 seed) | err nominal [m/s] | daya nominal [W] | jatuh OOD [%] | err OOD [m/s] |
|---|---|---|---|---|
| Fase 1 (DR bawaan, 300 it, 5 seed) | 0,087 ± 0,007 | 74,7 | 20,7 ± 2,2 | 0,243 |
| tanpa | 0,051 ± 0,003 | 64,5 | 30,1 ± 3,7 | 0,240 |
| sempit | **0,046 ± 0,001** | 68,0 | 24,3 ± 1,2 | 0,217 |
| sedang | 0,055 ± 0,002 | 69,9 | 17,2 ± 2,6 | 0,208 |
| lebar | 0,058 ± 0,004 | 74,1 | **9,2 ± 1,1** | **0,157** |

Jatuh nominal 0% untuk semua level. Ketahanan naik secara monoton dari tanpa ke sempit, sedang, lalu lebar.
Harga yang dibayar di kondisi nominal kecil: error +0,012 m/s (sempit → lebar) dan daya +6 W. **Di rentang ini, efek
"DR terlalu lebar" belum terlihat** di Isaac sendiri. Untuk transfer ke MuJoCo, lihat Fase 3.

### 4d. Ablation leave-one-out dari "lebar"
`results/figures/fase2_ablation.png`

![](../results/figures/fase2_ablation.png)

| tanpa kelompok | Δ jatuh di sumbunya sendiri [poin %] | Δ jatuh OOD keseluruhan [poin %] |
|---|---|---|
| gesekan | +5,4 ± 4,7 | **+4,1 ± 1,3** |
| massa + COM | +5,8 ± 1,9 | **+5,4 ± 1,3** |
| kekuatan motor | +0,2 ± 0,3 | +0,6 ± 2,3 |
| latensi | +6,4 ± 3,3 | +1,8 ± 1,7 |
| dorongan | +7,1 ± 8,0 | +2,3 ± 3,2 |

Bacaan dan batas interpretasinya, dengan n = 3 seed (± adalah gabungan std kedua metode, bukan interval kepercayaan):
- **Massa+COM dan gesekan paling penting untuk ketahanan keseluruhan.** Dengan kepala ikut dihitung, randomisasi
  massa kini terlihat penting: tanpa itu, robot berat lebih sering menukik.
- **Latensi penting di sumbunya sendiri.** Jatuh di sapuan latensi naik dari 0,2% ke 6,6%, tapi efeknya ke
  keseluruhan kecil. Jatuh nominal "tanpa latensi" 1,4 ± 2,0% hanya berasal dari 1 dari 24 env pada satu seed.
- **Dorongan berefek besar tapi variansnya tinggi.** Jatuh di sapuan dorongan per seed adalah 11/21/29% untuk
  "tanpa dorongan" vs 19/12/10% untuk "lebar", dan keduanya tumpang tindih.
- **Kekuatan motor tidak terukur pentingnya** di grid ini.
- **Temuan menarik:** "lebar tanpa dorongan" tetap jauh lebih tahan dorongan (20% jatuh di sumbu dorongan)
  daripada "sedang" (30%). Randomisasi lain ikut membuat policy tahan dorongan.
- **Untuk klaim yang lebih kuat, seed perlu ditambah** (5 seed).

## Langkah 5: menjalankan ulang

```bash
cd ~/robotics/IsaacLab-3.0-beta2
bash <repo>/scripts/run_fase2_queue.sh            # SEEDS="0 1 2" default; run yang ada dilewati
bash <repo>/scripts/watch_fase2.sh                # pantau live (opsional, terminal lain)
<repo>/.venv-mujoco/bin/python <repo>/scripts/plot_fase2_grid.py
```

## Bekal untuk Fase 3
- Semua checkpoint `model_999.pt` sudah diekspor ke `exported/policy.pt` dan `exported/policy.onnx` di folder run.
- Grid Fase 3 di MuJoCo harus memakai sumbu dan perintah yang **sama**, yaitu nilai di `eval_grid_isaaclab.py` dan
  generator perintah dengan seed 0.
- Kandidat utama untuk sim-to-sim adalah "tanpa" vs "lebar" (perbedaan paling jelas), ditambah "sedang"
  (paling mirip DR bawaan).
