# Fase 1: Baseline di Isaac Lab (selesai 2026-12-07)

Semua path relatif terhadap folder repo `p07-dr-sim2sim/`. Checkpoint ada di
`~/robotics/IsaacLab-3.0-beta2/logs/rsl_rl/p07_go2_flat/<tanggal>_baseline_s{0..4}/` (+ `exported/policy.pt`, `policy.onnx`).

---

## Langkah 1: Jalankan task velocity-tracking bawaan dengan rsl_rl PPO
Task resmi `Isaac-Velocity-Flat-Unitree-Go2-v0` dilatih 5 seed. Hasil metriknya bagus (0% jatuh, error 0,085 m/s), **tetapi gaya jalannya MERAYAP**.

**Visual:**
- `results/figures/fase1_default_cfg_crawl_diag.png`: kamera tetap. Frame 1–2: aksi nol (berdiri 0,28 m); frame 3–5: policy merayap.
- `results/figures/fase1_crawl_vs_upright.png`: **perbandingan utama A (merayap) vs B (tegak)**
- `results/figures/fase1_default_cfg_crawl_training_curves.png`: kurva training config bawaan

**Diagnosis** (`scripts/diag_base_height.py`, 1 env, perintah 1 m/s):

| | Tinggi base | thigh | calf |
|---|---|---|---|
| Aksi nol (pose default) | 0,280 m | 0,86 rad | −1,74 rad |
| Policy config bawaan | **0,120 m** | 1,44 rad | −2,10 rad |

**Penyebab:** config Go2 flat bawaan tidak punya reward tinggi base, dan `undesired_contacts = None` untuk Go2. Merayap adalah solusi termudah bagi PPO.

**Keputusan (disetujui 2026-12-07):** tambah reward, lalu latih ulang. Task baru `P07-Go2-Flat-v0` (`p07_tasks/go2_flat.py`) = config resmi +
- `base_height_l2` target 0,30 m, bobot −50
- `undesired_contacts` paha & betis (>1 N), bobot −1

Hasil config bawaan disimpan sebagai temuan: `results/eval/default_cfg_crawl/`, `results/tables/fase0b_default_cfg_crawl_nominal.md`.

### Hyperparameter (sama dengan config resmi Go2 flat)
| | |
|---|---|
| Algoritma | PPO (rsl-rl-lib 5.0.1), actor & critic MLP [128,128,128] ELU, init_std 1,0 |
| Rollout | 4096 env × 24 step / iterasi = 98.304 transisi; 300 iterasi = 29,5 juta transisi |
| PPO | clip 0,2; 5 epoch; 4 minibatch; lr 1e-3 adaptif (KL target 0,01); γ 0,99; λ 0,95; entropi 0,01 |
| Simulasi | dt fisika 0,005 s, decimation 4, sehingga kontrol 50 Hz; episode 20 s |
| Aksi | q* = q_default + 0,25·a, DCMotor kp 25 / kd 0,5 / 23,5 Nm |

### Biaya komputasi (RTX 5080 16 GB)
| | |
|---|---|
| Waktu training | **139–165 s per seed** (±0,4–0,5 s/iterasi) |
| VRAM puncak | **±4,9 GB** (`logs/baseline_s0_gpu.csv`), sisa ±11 GB untuk Fase 2 |
| Evaluasi 1024 env × 20 s | ±10 s |

**Visual:** `results/figures/fase1_training_curves_5seeds.png` berisi kurva 5 seed (reward, panjang episode, reward tracking, fraksi jatuh).
⚠️ Fraksi jatuh masih **turun** di iterasi 300 (±2–3%), jadi belum konvergen penuh. Rekomendasi untuk Fase 2: naikkan ke ±1000 iterasi (±8 menit/run).

---

## Langkah 2: Script evaluasi
`scripts/eval_isaaclab.py`: 1024 env, satu episode penuh (20 s) per env. Kondisi **nominal bersih**: gesekan 0,8/0,6, massa ×1, COM 0, tanpa dorongan, tanpa noise observasi.

| Metrik | Definisi |
|---|---|
| `lin_vel_err` | rata-rata ‖v_xy,cmd − v_xy‖ [m/s] |
| `yaw_rate_err` | rata-rata \|ω_z,cmd − ω_z\| [rad/s] |
| `fall_rate` | fraksi env yang terminasi (base menyentuh tanah) sebelum 20 s |
| `ep_len_s` | panjang episode rata-rata [s] |
| `power_W` | Σ\|τ·q̇\| rata-rata [W] |
| `cot` | cost of transport = P/(m·g·\|v\|) saat \|v\| > 0,1 m/s |
| `base_height` | tinggi base rata-rata [m], detektor gaya merayap |

Parameter yang bisa digeser (untuk Fase 2): `--friction`, `--mass_scale`, `--motor_strength`, `--obs_noise`.
Opsi `--export` menyimpan `policy.pt` (JIT) dan `policy.onnx` untuk Fase 3.

**Validasi script:**
- Deterministik: run ulang nominal menghasilkan angka **identik**.
- Peka: gesekan 0,2 + motor 50% (policy lama) membuat error naik 3× (0,094 → 0,283) dan jatuh 0% → 14%.

## Langkah 3: Seed evaluasi tetap
`--eval_seed 12345` (default) dipakai untuk **semua** metode, sehingga pose awal, perintah kecepatan, dan urutan acak sama.

---

## Hasil baseline (5 seed, nominal) → `results/tables/fase1_baseline_nominal.md`
| Metrik | Mean ± std |
|---|---|
| lin_vel_err | 0,095 ± 0,009 m/s |
| yaw_rate_err | 0,082 ± 0,013 rad/s |
| fall_rate | 1,6 ± 1,5 % (s1 terburuk 4,2%) |
| power_W | 75,8 ± 2,4 W |
| cot | 0,73 ± 0,02 |
| base_height | 0,297 ± 0,002 m |

Perbandingan dengan config bawaan (merayap): daya **119 → 76 W**, CoT **1,11 → 0,73**, dengan error tracking setara. Harga gaya tegak: sedikit lebih sering jatuh (0% → 1,6%).

**Visual:** `results/figures/fase1_baseline_s0_walk.gif` (animasi 5 s, perintah 1 m/s, kamera tetap) dan `…_filmstrip.png`.
Catatan: panah hijau (visualisasi perintah) tertinggal di titik awal. Ini artefak marker, bukan fisika.

---

## Masukan untuk Fase 2–3
- [ ] Naikkan `max_iterations` (mis. 1000) supaya jatuh konvergen; samakan untuk semua level DR
- [ ] Massa Go2: Isaac Lab **15,02 kg** vs MuJoCo **15,21 kg** (selisih 1,3%), catat sebagai sumber gap
- [ ] Tambah parameter DR yang belum ada: kekuatan motor, latensi aktuator, gesekan (saat ini tetap)
- [ ] Untuk MuJoCo: tinggi base dan gaya jalan tegak harus dicek ulang dengan metrik `base_height` yang sama
