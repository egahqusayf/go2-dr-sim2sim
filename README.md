# go2-dr-sim2sim

Domain randomization skala besar di Isaac Lab + sim-to-sim transfer ke MuJoCo (Unitree Go2, velocity tracking).

![Gambar utama](results/figures/fase4_hero.png)

**Hasil singkat** (3 seed per level, 71 kondisi × 24 perintah per checkpoint):
- Makin lebar DR, makin jarang jatuh di semua simulator. Jatuh OOD tanpa DR → lebar: Isaac Lab 30,1 → 9,2 %, MuJoCo matched 36,4 → 11,6 %, MuJoCo menagerie 72,8 → 34,1 %.
- Harga di kondisi nominal tidak terukur ("lebar" vs "sedang": +0,003 m/s, p = 0,50).
- Massa+COM dan gesekan paling menentukan; kekuatan motor tidak signifikan; randomisasi latensi merugikan transfer.

Laporan lengkap: [`report/LAPORAN_Project07.pdf`](report/LAPORAN_Project07.pdf) ([Markdown](report/LAPORAN_Project07.md)).
Halaman studi kasus untuk portofolio: [`portfolio_web/index.html`](portfolio_web/index.html) (buka lewat server lokal, mis. `python3 -m http.server -d portfolio_web`).

## Struktur
```
p07_tasks/          task Isaac Lab: P07-Go2-Flat-v0 (Fase 1), P07-Go2-DR-<level>-v0 & P07-Go2-DR-wide-no<grup>-v0 (Fase 2)
  go2_flat.py                   Go2 flat resmi + reward tinggi base & kontak paha/betis
  dr_levels.py                  4 level DR + 5 ablation leave-one-out
  actuators.py                  RandomizedDCMotor: kekuatan motor & latensi per env
scripts/            semua script (pathlib, jalan di Linux/Windows)
  run_fase2_queue.sh            Fase 2: antrian train semua level/ablation + grid eval (bisa dilanjutkan)
  watch_fase2.sh                Fase 2: pantau training live di terminal
  eval_grid_isaaclab.py         Fase 2: grid gesekan x massa + sapuan motor/latensi/dorongan, 1 proses/checkpoint
  plot_fase2_grid.py            Fase 2/3: heatmap, sapuan, nominal vs OOD, ablation, tabel (--grid untuk MuJoCo)
  grid_spec.py                  sumbu grid evaluasi (dipakai Isaac & MuJoCo)
  dump_isaac_reference.py       Fase 3: dinamika Go2 Isaac, spesifikasi grid, trajektori acuan
  mujoco_go2.py                 Fase 3: runner MuJoCo (konvensi Isaac, DCMotor, varian matched/menagerie)
  validate_mujoco.py            Fase 3: validasi Isaac vs MuJoCo
  eval_grid_mujoco.py           Fase 3: grid yang sama di MuJoCo (paralel CPU, ONNX)
  run_fase3_queue.sh            Fase 3: grid Isaac ulang || grid MuJoCo
  plot_fase3_sim2sim.py         Fase 3: perbandingan 3 simulator, korelasi transfer
  render_policy_mujoco.py       Fase 3/4: GIF + filmstrip MuJoCo (kamera mengikuti / kamera tetap seperti Isaac)
  analyze_action_stats.py       Fase 4: gaya kontrol policy (uji hipotesis latensi)
  analyze_hypotheses.py         Fase 4: uji H1–H3, gambar utama, pentingnya parameter, gap
  combine_side_by_side.py       Fase 4: video berdampingan Isaac vs MuJoCo
  build_report_pdf.py           Fase 4: report/LAPORAN_Project07.md -> PDF (Chrome headless)
  train.py                      Fase 1: pembungkus train.py rsl_rl resmi + registrasi p07_tasks
  eval_isaaclab.py              Fase 1: evaluasi seed tetap, parameter dinamika bisa digeser, ekspor JIT/ONNX
  render_policy_isaaclab.py     Fase 1: GIF + filmstrip policy berjalan
  diag_base_height.py           Fase 1: diagnosis tinggi base (temuan gaya merayap)
  aggregate_eval.py             Fase 1: tabel mean ± std antar seed
  plot_training_curves.py       Fase 1: kurva training dari TensorBoard
  inspect_isaaclab_go2.py       Fase 0: spesifikasi env + render Isaac Lab
  inspect_mujoco_robots.py      Fase 0: inspeksi & render Go2/ANYmal-C di MuJoCo
  plot_fase0_joint_mapping.py   Fase 0: diagram pemetaan sendi Isaac <-> MuJoCo
results/figures/    gambar hasil (fase0_*, fase1_*) & literatur/ (potongan gambar paper)
results/eval_grid/  JSON grid Isaac per checkpoint (jatuh = badan atau kepala); eval_grid_v1_base_only/ = versi lama
results/eval_grid_mujoco/<varian>/  JSON grid MuJoCo per checkpoint
results/sim2sim/    trajektori acuan Isaac & hasil validasi
configs/            grid_spec.json (sel, perintah tetap, arah dorongan)
results/eval/       JSON hasil evaluasi (default_cfg_crawl/ = temuan config bawaan)
results/tables/     tabel mean ± std (md + csv)
logs/               log training/eval + log VRAM
notes/              catatan per fase + isaaclab_go2_spec.json
third_party/        mujoco_menagerie (sparse: unitree_go2, anybotics_anymal_c), tidak di-commit
.venv-mujoco/       venv MuJoCo 4.1.0, terpisah dari Python Isaac Sim, tidak di-commit
```

## Lingkungan
- Isaac Lab 3.0.0 (`~/robotics/IsaacLab-3.0-beta2`) + Isaac Sim 6.0.0-rc.59, rsl-rl-lib 5.0.1, torch 2.10.0+cu128
- MuJoCo 4.1.0 di `.venv-mujoco`
- GPU RTX 5080 16 GB

## Menjalankan ulang Fase 0
```bash
# Isaac Lab (dari folder IsaacLab)
./isaaclab.sh -p <repo>/scripts/inspect_isaaclab_go2.py --headless --enable_cameras --num_envs 16

# MuJoCo (dari folder repo)
python3 -m venv .venv-mujoco && .venv-mujoco/bin/pip install mujoco numpy pillow matplotlib onnxruntime
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set unitree_go2 anybotics_anymal_c
MUJOCO_GL=egl .venv-mujoco/bin/python scripts/inspect_mujoco_robots.py
.venv-mujoco/bin/python scripts/plot_fase0_joint_mapping.py
```

## Fase 1: training & evaluasi baseline
```bash
cd ~/robotics/IsaacLab-3.0-beta2
for s in 0 1 2 3 4; do
  ./isaaclab.sh -p <repo>/scripts/train.py --task P07-Go2-Flat-v0 --headless --seed $s --run_name baseline_s$s
  ./isaaclab.sh -p <repo>/scripts/eval_isaaclab.py --headless --export \
      --checkpoint logs/rsl_rl/p07_go2_flat/*baseline_s$s/model_299.pt --tag nominal
done
python3 <repo>/scripts/aggregate_eval.py --pattern "*baseline_s*__model_299__nominal.json" --out <repo>/results/tables/fase1_baseline_nominal
```

## Fase 2: level DR & ablation
```bash
cd ~/robotics/IsaacLab-3.0-beta2
bash <repo>/scripts/run_fase2_queue.sh        # 9 task x 3 seed, ±3,5 jam; SEEDS="3 4" untuk tambah seed
bash <repo>/scripts/watch_fase2.sh            # opsional, di terminal lain
<repo>/.venv-mujoco/bin/python <repo>/scripts/plot_fase2_grid.py
```

## Fase 3: sim-to-sim ke MuJoCo
```bash
cd ~/robotics/IsaacLab-3.0-beta2
./isaaclab.sh -p <repo>/scripts/dump_isaac_reference.py --headless --checkpoint logs/rsl_rl/p07_dr_none/<run>/model_999.pt
cd <repo>
.venv-mujoco/bin/python scripts/validate_mujoco.py
bash scripts/run_fase3_queue.sh       # tutup aplikasi Isaac Sim GUI dulu
.venv-mujoco/bin/python scripts/plot_fase3_sim2sim.py
```

## Fase 4: analisis & laporan
```bash
.venv-mujoco/bin/pip install scipy markdown
.venv-mujoco/bin/python scripts/analyze_hypotheses.py
.venv-mujoco/bin/python scripts/analyze_action_stats.py
.venv-mujoco/bin/python scripts/combine_side_by_side.py      # setelah render Isaac & MuJoCo (lihat notes/FASE4_CATATAN.md)
.venv-mujoco/bin/python scripts/build_report_pdf.py
.venv-mujoco/bin/python scripts/export_web_data.py         # angka untuk portfolio_web/data.js
```
Laporan akhir: `report/LAPORAN_Project07.md` / `.pdf`.

## Lisensi
Kode di repo ini: MIT (lihat `LICENSE`).

## Lisensi pihak ketiga
MuJoCo Menagerie: lihat `third_party/mujoco_menagerie/*/LICENSE` (Go2: BSD-3-Clause).
