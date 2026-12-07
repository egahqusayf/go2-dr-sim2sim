# Fase 0: Persiapan & Literatur (selesai 2026-12-07)

Semua path gambar relatif terhadap folder repo `p07-dr-sim2sim/`.

---

## Langkah 1: Literatur, konsep kunci, dan di mana visualnya

### 1a. Reality gap
**Definisi kerja:** selisih performa policy antara lingkungan tempat ia dilatih (simulator A) dan lingkungan tempat ia dijalankan (dunia nyata atau, di project ini, simulator B = MuJoCo). Penyebabnya parameter fisik yang tidak pasti (massa, gesekan, gain motor), fenomena yang tidak dimodelkan (latensi, backlash), dan perbedaan model kontak antar-engine.
- Sumber: DROPO, Bagian 1 (Introduction), hal. 1–2.

### 1b. Domain randomization (DR): terlalu sempit vs terlalu lebar
| Kondisi | Akibat | Sumber |
|---|---|---|
| **Terlalu sempit / tanpa DR** | Policy *overfit* ke satu set parameter dan gagal saat parameter bergeser | DORAEMON Fig. 3 panel "No-DR": area sukses (garis hijau) sempit |
| **Terlalu lebar (fixed wide DR)** | Policy terlalu konservatif dan bisa gagal belajar sama sekali, karena sebagian kombinasi parameter tidak mungkin diselesaikan | DORAEMON Fig. 3 panel "Fixed-DR": area sukses justru paling kecil; DROPO Bagian 5: "randomizing as much as possible … leads to significant increase in computation cost … some parameter combinations may be physically impossible" |
| **Pas (dipelajari otomatis)** | Area sukses terluas | DORAEMON Fig. 3 panel "DORAEMON"; Fig. 1 (distribusi Beta melebar selama sukses ≥ α) |

**Implikasi untuk RQ1:** kurva performa terhadap lebar DR diharapkan berbentuk ∩ (naik lalu turun). Level "sedang" adalah hipotesis H1.

### 1c. Visual literatur (sudah dipotong ke `results/figures/literatur/`)
| File | Asal (paper → halaman → gambar) | Apa yang ditunjukkan & kenapa penting |
|---|---|---|
| `orbit_fig3_world_agent.png` | Orbit (`jurnal/01_…`) hal. 3, **Fig. 3** | Abstraksi *World* (robot, sensor, actuator model) vs *Agent*. DR bekerja di sisi World |
| `orbit_fig4_actuator_groups.png` | Orbit hal. 3, **Fig. 4** | Aktuator per grup sendi (DC Motor, Actuator Net). Ini dasar pilihan robot di Langkah 4 |
| `isaaclab_fig8_actuators.png` | Isaac Lab (`jurnal/04_…`) hal. 10, **Figure 8** | Implicit PD vs **DCMotor** vs ActuatorNet. Go2 memakai DCMotor |
| `dropo_fig2_overview.png` | DROPO (`jurnal/03_…`) hal. 3, **Figure 2** | Data offline → optimasi distribusi parameter (likelihood) → training dengan DR |
| `doraemon_fig1_beta_distributions.png` | DORAEMON (`jurnal/05_…`) hal. 6, **Figure 1** | Distribusi DR melebar sampai batas α. Ilustrasi "seberapa lebar" |
| `doraemon_fig2_fig3_sim2sim.png` | DORAEMON hal. 7, **Figure 2 & 3** | Fig. 2: success rate dan entropi DR per metode (sim-to-sim). Fig. 3: **heatmap return pada grid massa × gesekan**, format visual yang akan Anda tiru untuk evaluasi di Fase 2 |

Catatan koreksi: Ji et al. (2022) memakai robot **Mini Cheetah** dan simulator **RaiSim** (hal. 3, Table I: noise state awal). Paper ini menjadi acuan parameter noise, bukan platform.

---

## Langkah 2: Cek instalasi Isaac Lab ✅
- Lokasi: `~/robotics/IsaacLab-3.0-beta2` (Isaac Lab **3.0.0**, Isaac Sim **6.0.0-rc.59** di `~/isaac-sim`)
- GPU: RTX 5080 16 GB, driver 595.99; PyTorch 2.10.0+cu128; **rsl-rl-lib 5.0.1**; onnx dan onnxruntime tersedia
- `./isaaclab.sh -p scripts/environments/list_envs.py --keyword Velocity` → 62 env velocity, termasuk:
  - `Isaac-Velocity-Flat-Unitree-Go2-v0` / `-Play-v0` / `Rough-…`
  - `Isaac-Velocity-Flat-Anymal-C-v0` / …
  - `Isaac-Velocity-Flat-Unitree-Go2-Warp-v0` (versi eksperimental berbasis Warp)
- ⚠️ API 3.0 berbeda dari tutorial lama: env dibuat lewat `resolve_task_config` dan `launch_simulation` (lihat `scripts/inspect_isaaclab_go2.py`).
- 💡 Isaac Lab 3.0 punya preset fisika **`newton_mjwarp`** (solver MuJoCo-Warp di dalam Isaac Lab, dengan argumen `env.sim.physics=newton_mjwarp`). Ini bisa menjadi target sim-to-sim **kedua** tanpa menulis runner sendiri: PhysX → Newton/MJWarp → MuJoCo asli.

**Visual:** `results/figures/fase0_isaaclab_go2_flat.png` berisi 16 Go2 paralel di env `Isaac-Velocity-Flat-Unitree-Go2-v0` (aksi nol, setelah 120 step). Pose dan arah hadap yang berbeda-beda berasal dari event `reset_base` (yaw acak ±π) dan `reset_robot_joints` (skala posisi sendi 0,5–1,5). Panah hijau-biru adalah perintah kecepatan.

### DR bawaan env Go2 (dari `velocity_env_cfg.py`, kelas `EventsCfg`)
| Event | Mode | Nilai default | Catatan untuk project |
|---|---|---|---|
| `physics_material` | startup | static 0,8 / dynamic 0,6, **tidak diacak** | Gesekan perlu dibuka rentangnya |
| `add_base_mass` | startup | ×[0,8; 1,25] log-uniform | Massa sudah diacak ±25% |
| `base_com` | startup | x,y ±5 cm; z ±1 cm | |
| `base_external_force_torque` | reset | 0 (**nonaktif**) | |
| `push_robot` | interval 10–15 s | v_xy ±0,5 m/s | |
| Noise observasi | tiap step | lin_vel ±0,1; ang_vel ±0,2; gravity ±0,05; q ±0,01; q̇ ±1,5 | |
| Kekuatan motor / latensi | – | **tidak ada** | Harus ditambah sendiri (RQ2) |

Kesimpulan: konfigurasi default ini dipakai sebagai level **"sempit"**. Level "tanpa" mematikan semua event di atas.

---

## Langkah 3: Struktur repo ✅
Lihat `README.md`. Git lokal sudah di-*init* (belum ada commit/remote). MuJoCo 4.1.0 dipasang di venv terpisah `.venv-mujoco/` agar tidak mengganggu Python Isaac Sim.

---

## Langkah 4: Pilih robot → **Unitree Go2** ✅
| Kriteria | Go2 | ANYmal-C |
|---|---|---|
| Env Isaac Lab | ✅ flat & rough | ✅ flat & rough |
| Model MuJoCo Menagerie | ✅ `unitree_go2/scene.xml` | ✅ `anybotics_anymal_c/scene.xml` |
| Aktuator di Isaac Lab | **DCMotor** (kp=25, kd=0,5, 23,5 Nm, 30 rad/s): rumus analitik | **ActuatorNet LSTM** (`anydrive_3_lstm_jit.pt`): jaringan saraf |
| Aktuator di MuJoCo | motor torsi, sehingga PD+DCMotor bisa ditulis sama persis | aktuator posisi kp=100, tidak sama dengan LSTM |
| Massa | 15,2 kg (lebih ringan, sim lebih cepat) | 45,0 kg |

**Alasan utama:** model aktuator Go2 bisa direplikasi identik di MuJoCo, sehingga gap sim-to-sim yang terukur berasal dari **fisika/kontak** (yang ingin diteliti), bukan dari salah meniru aktuator. ANYmal-C akan mencampur kedua sumber gap tersebut.

**Visual:**
- `results/figures/fase0_mujoco_go2_vs_anymalc.png`: kedua robot dirender di MuJoCo (pose keyframe "home" untuk Go2)
- `results/figures/fase0_joint_mapping_and_spec.png`: **temuan terpenting Fase 0**
  - Kiri: urutan sendi Isaac Lab (per tipe: hip, hip, hip, hip, thigh, …) **berbeda** dengan MuJoCo (per kaki: FL hip, FL thigh, FL calf, …). Aksi dan observasi wajib dipermutasi.
  - Kanan: daftar parameter yang harus disamakan di Fase 3 (dt 0,005 vs 0,002; torsi calf MuJoCo 45,4 Nm vs Isaac 23,5 Nm; aturan kombinasi gesekan *multiply* vs *max*).

Spesifikasi lengkap env Isaac Lab tersimpan di `notes/isaaclab_go2_spec.json` (urutan sendi, default joint pos, dimensi observasi 48 = lin_vel 3 + ang_vel 3 + gravity 3 + command 3 + q 12 + q̇ 12 + last action 12, aksi 12, scale 0,25).

---

## Yang dibawa ke Fase 1
- [ ] Catat massa total Go2 di Isaac Lab dan bandingkan dengan 15,21 kg di MuJoCo
- [ ] Train baseline `Isaac-Velocity-Flat-Unitree-Go2-v0` (rsl_rl), ukur VRAM dan waktu untuk 4096 env
- [ ] Tulis script evaluasi dengan seed tetap
