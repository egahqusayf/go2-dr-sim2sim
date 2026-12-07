# Fase 3: Sim-to-sim Isaac Lab → MuJoCo

Semua path relatif terhadap `p07-dr-sim2sim/`. MuJoCo 4.1.0 berjalan di `.venv-mujoco` (CPU, tanpa torch). Policy
dijalankan dari file **ONNX** hasil ekspor, sama seperti saat deploy ke robot.

## Langkah 1: ekspor policy
Ke-32 checkpoint (5 baseline Fase 1 + 27 run Fase 2) sudah diekspor saat grid Fase 2 dijalankan dengan
`--export`. Hasilnya ada di `<run>/exported/policy.pt` (TorchScript) dan `policy.onnx` (input `obs` [1, 48],
output `actions` [1, 12]).

Pemeriksaan ONNX vs policy Isaac pada 250 observasi yang sama: selisih aksi maksimum **1,2 × 10⁻⁶**.
Agen tidak memakai normalisasi observasi, jadi tidak ada statistik normalizer yang perlu dibawa.

## Langkah 2: referensi dari Isaac (`scripts/dump_isaac_reference.py`)
| keluaran | isi |
|---|---|
| `notes/isaac_go2_dynamics.json` | urutan sendi, armature (0), friction sendi (0), batas sendi, massa & inersia per body, dt, decimation |
| `configs/grid_spec.json` | 71 sel, 24 perintah tetap, dan arah dorongan per env (generator seed 0, identik dengan grid Isaac) |
| `results/sim2sim/isaac_ref_traj.npz` | trajektori 5 s policy "tanpa DR" s0, perintah (0,6; 0; 0,3), untuk validasi |

Sumbu grid dipindah ke `scripts/grid_spec.py` (Python murni), dan dipakai bersama oleh Isaac dan MuJoCo.

## Langkah 3: runner MuJoCo (`scripts/mujoco_go2.py`)

**Disamakan dengan Isaac Lab:**
| aspek | Isaac Lab | MuJoCo (runner) |
|---|---|---|
| urutan sendi | hip×4, thigh×4, calf×4 | dipetakan dengan nama ke qpos/qvel/actuator Menagerie (urutan per kaki) |
| kontrol | 50 Hz, dt fisika 5 ms, decimation 4 | sama (`timestep` 0,005) |
| aksi | q* = q_default + 0,25·a, tanpa clip | sama |
| aktuator | DCMotor eksplisit: kp 25, kd 0,5, saturasi 23,5 N m, v_lim 30 | DCMotor yang sama ditulis di Python tiap step fisika → `ctrl` torsi (`ctrlrange` dimatikan) |
| latensi / kekuatan motor | `RandomizedDCMotor` (DelayBuffer, skala limit) | sama (ring buffer target, skala limit) |
| observasi `base_lin_vel` | **kecepatan COM** base di frame base (`root_lin_vel_b` = `root_com_lin_vel_b`) | v_origin + ω × r_COM, diputar ke frame base |
| `base_ang_vel`, gravitasi | frame base | `qvel[3:6]` (sudah lokal), Rᵀ·(0,0,−1) |
| quaternion | **xyzw** (Isaac Lab 3) | wxyz (hanya dipakai internal) |
| massa / inersia base | skala + hitung ulang inersia | `body_mass`, `body_inertia` × m |
| gesekan | robot = f, lantai 1,0 mode *multiply* → efektif f | lihat varian di bawah |
| jatuh | badan ATAU kepala menyentuh tanah > 1 N | semua geom kolisi body `base` (badan + kepala) vs lantai > 1 N |

**Dua varian model Go2 (Menagerie, BSD-3):**

| varian | joint damping / frictionloss / armature | massa calf | gesekan | tafsir |
|---|---|---|---|---|
| `matched` | 0 / 0 / 0 (seperti Isaac) | 0,194 kg (= calf + foot Isaac) | semua geom kolisi = f, condim 3 | sisa celah = **mesin fisika** (kontak lunak MuJoCo vs PhysX, solver) |
| `menagerie` | 2 N m s/rad / 0,2 N m / 0,01 (asli) | 0,241 kg (asli, total 15,21 kg) | hanya kaki = f (condim 6), geom lain tanpa gesekan | "robot lain": dinamika sendi yang **tidak pernah** dirandomisasi saat training |

**Perbedaan yang sengaja tidak disamakan** (dicatat sebagai batas):
- **Kondisi awal.** Isaac `reset_base` memberi pose ±0,5 m, yaw acak, dan kecepatan awal ±0,5. MuJoCo mulai diam
  di z = 0,4 m, yaw 0.
- **Batas kecepatan sendi.** PhysX memakai 30,1 dan 15,7 rad/s (calf); MuJoCo tidak membatasi.
- **Gesekan statis vs dinamis.** MuJoCo tidak membedakan keduanya; dipakai μ = koefisien statis f.
- **Torsional/rolling friction kaki** Menagerie (0,02 / 0,01) tetap ada di varian `menagerie`.

**Kecepatan:** ±0,12 s per episode 20 s di 1 core. Satu grid (1704 episode) butuh ±16–20 s di 12–16 proses.

## Langkah 4: validasi, policy "tanpa DR" harus bisa berdiri dan berjalan (`scripts/validate_mujoco.py`)
`results/figures/fase3_validation_traj.png`, `results/sim2sim/validation.json`

![](../results/figures/fase3_validation_traj.png)

| | Isaac | MuJoCo matched | MuJoCo menagerie |
|---|---|---|---|
| berdiri, aksi nol 20 s | – | ✅ tinggi 0,269 m | ✅ tinggi 0,270 m |
| policy 20 s, perintah (0,6; 0; 0,3) | ✅ | ✅ tidak jatuh, err 0,056 m/s | ❌ **jatuh pada 1,3 s** |
| tinggi base, rata-rata 1–5 s | 0,299 m | 0,287 m | – |
| v_x, rata-rata 1–5 s (perintah 0,6) | 0,607 | 0,571 | – |
| ω_z, rata-rata 1–5 s (perintah 0,3) | 0,315 | 0,291 | – |

Frekuensi langkah `matched` sama dengan Isaac, hanya fasenya bergeser. **Syarat validasi terpenuhi untuk `matched`.**
Di `menagerie`, policy yang sama sudah gagal di kondisi nominal. Damping sendi 2 N m s/rad (4× kd = 0,5 dari PD)
dan frictionloss 0,2 N m membuat kaki lambat merespons, sehingga robot perlahan tenggelam lalu menukik.

Render (GIF + filmstrip, kamera mengikuti robot, 6 s):
- `results/figures/fase3_matched_none_vs_wide.gif`: keduanya berjalan stabil di `matched`

  ![](../results/figures/fase3_matched_none_vs_wide_filmstrip.png)
- `results/figures/fase3_menagerie_none_wide_nolat.gif`: di `menagerie`, "tanpa DR" jatuh 1,3 s, "lebar" jatuh
  4,4 s, dan "lebar tanpa latensi" tetap berjalan

  ![](../results/figures/fase3_menagerie_none_wide_nolat_filmstrip.png)

**Dua koreksi yang ditemukan saat validasi:**
1. **Definisi jatuh.** Awalnya runner menghitung kepala, sedangkan Isaac tidak. Lalu sempat diubah ke badan saja,
   tapi dengan itu robot yang ambruk dengan moncong di tanah tidak terhitung jatuh. Akhirnya **kedua** simulator
   memakai badan ATAU kepala, dan grid Isaac Fase 2 diulang. Lihat catatan revisi di `FASE2_CATATAN.md`.
2. **Bug pemilihan checkpoint** di skrip antrian. `sort -t_ -k2 -n` pada path memilih `model_50` untuk baseline.
   Diperbaiki ke `sort -V`, lalu 5 grid baseline Isaac diulang. ONNX baseline tidak terdampak (dicek dari
   waktu file).

## Langkah 5: grid yang sama di MuJoCo (`scripts/eval_grid_mujoco.py`, `scripts/run_fase3_queue.sh`)
Isi grid: 32 checkpoint × 2 varian × 1704 episode. Grid Isaac diulang dengan definisi jatuh baru.
Antrian berjalan 16:32–17:20.

Catatan operasional:
- Satu proses Isaac sempat **macet** di awal (1 thread menunggu futex, CPU 0%) saat aplikasi Isaac Sim GUI sedang
  terbuka. Proses itu dihentikan lalu diulang.
- Saat menjalankan evaluasi Isaac, sebaiknya aplikasi GUI ditutup.

### 5a. Per level DR, 3 simulator
`results/figures/fase3_sim2sim_levels.png`, `results/tables/fase3_sim2sim.md`

![](../results/figures/fase3_sim2sim_levels.png)

| level | Isaac: nominal / OOD jatuh | MuJoCo matched: nominal / OOD | MuJoCo menagerie: nominal / OOD |
|---|---|---|---|
| Fase 1 (DR bawaan) | 0 / 20,7 % | 4,2 / 25,5 % | 31,7 / 36,8 % |
| tanpa | 0 / 30,1 % | 5,6 / 36,4 % | 79,2 / 72,8 % |
| sempit | 0 / 24,3 % | 1,4 / 30,1 % | 58,3 / 58,5 % |
| sedang | 0 / 17,2 % | 4,2 / 20,6 % | 45,8 / 48,6 % |
| lebar | 0 / **9,2 %** | **0** / **11,6 %** | 27,8 / 34,1 % |
| lebar tanpa latensi | 1,4 / 11,0 % | 1,4 / 8,4 % | **9,7 / 23,7 %** |

Error kecepatan nominal:
- Isaac 0,046–0,059 m/s untuk run Fase 2 (baseline Fase 1: 0,087);
- MuJoCo matched 0,062–0,088 m/s (baseline 0,106);
- MuJoCo menagerie 0,28–0,51 m/s (robot hampir tidak maju).

### 5b. Heatmap & sapuan per simulator
| | Isaac | MuJoCo matched | MuJoCo menagerie |
|---|---|---|---|
| jatuh gesekan × massa | `fase2_heatmap_fall.png` | `fase3_mj_matched_heatmap_fall.png` | `fase3_mj_menagerie_heatmap_fall.png` |
| error gesekan × massa | `fase2_heatmap_err.png` | `fase3_mj_matched_heatmap_err.png` | `fase3_mj_menagerie_heatmap_err.png` |
| sapuan motor/latensi/dorongan | `fase2_sweeps.png` | `fase3_mj_matched_sweeps.png` | `fase3_mj_menagerie_sweeps.png` |
| ablation | `fase2_ablation.png` | `fase3_mj_matched_ablation.png` | `fase3_mj_menagerie_ablation.png` |

![](../results/figures/fase3_mj_matched_heatmap_fall.png)
![](../results/figures/fase3_mj_menagerie_heatmap_fall.png)

Isaac vs MuJoCo per sumbu, "tanpa DR" vs "lebar":

![](../results/figures/fase3_sim2sim_sweeps_menagerie.png)

(Untuk varian `matched`: `fase3_sim2sim_sweeps_matched.png`.)

### 5c. Apakah ketahanan di Isaac memprediksi transfer?
`results/figures/fase3_transfer_scatter.png` (17 checkpoint level, tanpa ablation)

![](../results/figures/fase3_transfer_scatter.png)

Korelasi Pearson jatuh OOD Isaac vs MuJoCo per checkpoint:
- **matched r = 0,96**, dengan titik-titik dekat garis y = x dan sedikit di atasnya;
- **menagerie r = 0,78**, dengan semua titik jauh di atas y = x.

### 5d. Ablation leave-one-out di tiap simulator (Δ jatuh OOD vs "lebar", poin %, n = 3)
| tanpa | Isaac | MuJoCo matched | MuJoCo menagerie |
|---|---|---|---|
| gesekan | +4,1 ± 1,3 | **+12,7 ± 2,5** | **+14,5 ± 8,4** |
| massa + COM | **+5,4 ± 1,3** | +4,7 ± 1,6 | **+18,5 ± 8,0** |
| kekuatan motor | +0,6 ± 2,3 | −0,1 ± 2,4 | +7,6 ± 5,6 |
| latensi | +1,8 ± 1,7 | −3,2 ± 0,8 | **−10,4 ± 7,8** |
| dorongan | +2,3 ± 3,2 | +1,1 ± 0,7 | +4,5 ± 10,5 |

Δ di sumbu latensi sendiri: Isaac +6,4, matched +14,1, dan menagerie −9,2.

## Temuan Fase 3
1. **Ada celah sim-to-sim bahkan dengan model yang disamakan.**
   - Di Isaac, jatuh nominal 0% untuk semua level. Di `matched`, 1,4–5,6% untuk semua level kecuali "lebar" (0%).
   - Error kecepatan nominal naik dari ±0,05 ke ±0,07 m/s.
   - Sumber terbesar adalah **gesekan tinggi**. Pada gesekan 1,5, "tanpa DR" jatuh 56–93% di MuJoCo vs 19–81% di
     Isaac. Diduga karena kontak lunak MuJoCo dengan μ tinggi membuat kaki "lengket" atau tersandung.
2. **DR membantu transfer, dan urutannya sama di ketiga simulator.** Jatuh OOD tanpa > sempit > sedang > lebar.
   Peringkat ketahanan di Isaac sangat memprediksi peringkat di `matched` (r = 0,96) dan cukup baik untuk
   `menagerie` (r = 0,78).
3. **Dinamika sendi yang tidak dirandomisasi adalah celah terbesar.** Damping 2 dan frictionloss 0,2 di `menagerie`
   menjatuhkan 79% episode "tanpa DR" di kondisi nominal. DR "lebar" menurunkannya ke 28%, tapi tidak menutup
   celah. Ini konsisten dengan argumen DROPO/DORAEMON: DR hanya melindungi terhadap parameter yang
   dirandomisasi (atau yang efeknya mirip).
4. **Temuan tak terduga: randomisasi latensi merugikan transfer ke `menagerie`.**
   - "Lebar tanpa latensi" adalah policy terbaik di `menagerie`: nominal 9,7%, OOD 23,7%, error 0,28 m/s.
     Konsisten di 3 seed.
   - Di sapuan latensi `menagerie`, policy "lebar" justru jatuh **lebih jarang** saat latensi uji ditambah
     (28% di 0 ms → 13% di 40 ms).
   - Hipotesis (belum diuji): policy yang dilatih dengan latensi mengantisipasi keterlambatan dengan koreksi yang
     lebih agresif. Ini merugikan saat sendi teredam. Fase 4 dapat menguji dengan mengukur amplitudo/frekuensi
     aksi, atau dengan menambah DR damping sendi.
5. **Kelompok DR yang paling penting untuk transfer berbeda dari yang paling penting di Isaac.**
   - Di Isaac: massa ≈ gesekan > lainnya.
   - Di `matched`: **gesekan** dominan, sesuai temuan 1.
   - Di `menagerie`: **massa+COM dan gesekan** dominan, sedangkan latensi bernilai negatif.
   - Artinya ablation di simulator training saja tidak cukup untuk memilih DR yang tepat.

## Menjalankan ulang
```bash
# dari folder IsaacLab
./isaaclab.sh -p <repo>/scripts/dump_isaac_reference.py --headless \
    --checkpoint logs/rsl_rl/p07_dr_none/<run>_none_s0/model_999.pt
# dari folder repo
.venv-mujoco/bin/python scripts/validate_mujoco.py
bash scripts/run_fase3_queue.sh                              # grid Isaac (GPU) || grid MuJoCo 2 varian (CPU)
.venv-mujoco/bin/python scripts/plot_fase2_grid.py           # Isaac
.venv-mujoco/bin/python scripts/plot_fase2_grid.py --grid results/eval_grid_mujoco/matched --prefix fase3_mj_matched --label "MuJoCo matched"
.venv-mujoco/bin/python scripts/plot_fase2_grid.py --grid results/eval_grid_mujoco/menagerie --prefix fase3_mj_menagerie --label "MuJoCo menagerie"
.venv-mujoco/bin/python scripts/plot_fase3_sim2sim.py
MUJOCO_GL=egl .venv-mujoco/bin/python scripts/render_policy_mujoco.py --variant menagerie \
    --runs none_s0 wide_s0 wide-nolatency_s0 --out fase3_menagerie_none_wide_nolat
```

## Bekal untuk Fase 4
- Video berdampingan Isaac vs MuJoCo: render Isaac (`render_policy_isaaclab.py`) dan MuJoCo
  (`render_policy_mujoco.py`) dengan perintah yang sama, lalu gabungkan.
- Uji hipotesis latensi (temuan 4), dan opsional tambah DR damping/friksi sendi sebagai level ke-5.
- Tambah seed (5) untuk ablation; selisih di `menagerie` punya std besar.
