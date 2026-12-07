# Domain Randomization Skala Besar di Isaac Lab + Sim-to-Sim Transfer

**Project 7 · PC Lab (Linux, RTX 5080, Isaac Lab 3.0) · Status: hasil nyata (Desember 2026)**

> **Ringkasan kartu.** Seberapa lebar randomisasi yang dibutuhkan agar policy lokomotif tetap berjalan di physics
> engine yang berbeda? Kami melatih 32 policy Unitree Go2 di Isaac Lab dengan 4 level domain randomization (DR) dan
> 5 ablation. Setiap policy diuji di 71 kondisi fisika yang sama di Isaac Lab dan dua model MuJoCo. Hasilnya:
> - DR terlebar yang diuji paling tahan di semua simulator. Jatuh di kondisi non-nominal turun dari 30% ke 9% di
>   Isaac, dan dari 36% ke 12% di MuJoCo dengan model yang disamakan.
> - Harga di kondisi nominal tidak signifikan.
> - Massa dan gesekan, bukan latensi atau kekuatan motor, yang paling menentukan.
> - Dinamika sendi yang tidak pernah dirandomisasi tetap membuka gap besar.

![Gambar utama](../results/figures/fase4_hero.png)

*Gambar 1. Kiri: persentase jatuh di 70 kondisi non-nominal per level DR, di tiga simulator. Kanan: error pelacakan
kecepatan di kondisi nominal. Mean ± std antar 3 seed.*

## 1. Latar Belakang
Isaac Lab, penerus Orbit [1, 4], menjalankan ribuan environment paralel di GPU, lengkap dengan alat domain
randomization. Policy lokomotif dari simulasi sudah bisa dipindahkan ke robot nyata [2]. Namun distribusi
randomisasi yang tepat masih sulit ditentukan: terlalu sempit membuat policy gagal saat dipindahkan, terlalu lebar
membuatnya terlalu konservatif [3, 5]. Tanpa robot fisik, *sim-to-sim transfer* (melatih di satu physics engine,
menguji di engine lain) dipakai sebagai pengganti untuk mengukur reality gap.

## 2. Rumusan Masalah
- **RQ1.** Bagaimana lebar rentang randomisasi memengaruhi performa nominal dan keberhasilan transfer?
- **RQ2.** Parameter mana (massa, gesekan, kekuatan motor, latensi aktuator, dorongan eksternal) yang paling
  menentukan keberhasilan transfer?
- **RQ3.** Seberapa besar gap performa ketika policy dari Isaac Lab (PhysX) dijalankan di MuJoCo?

## 3. Metode
- **Tugas.** Unitree Go2 berjalan di lantai datar mengikuti perintah kecepatan (v_x, v_y, ω_z) ∈ [−1, 1].
  - Task dasar: `Isaac-Velocity-Flat-Unitree-Go2-v0`.
  - Ditambah reward tinggi base (target 0,30 m) dan penalti kontak paha/betis. Tanpa keduanya, policy bawaan
    belajar "merayap" dengan base di 0,12 m.
- **Training.**
  - PPO (rsl_rl 5.0), 4096 environment paralel, 1000 iterasi (±7 menit per run di RTX 5080).
  - Kontrol 50 Hz; aktuator DCMotor (kp 25, kd 0,5, batas 23,5 N m).
  - Noise observasi aktif di semua level.
- **Level DR.** Aktuator baru `RandomizedDCMotor` mengacak kekuatan motor dan latensi per environment.

  | kelompok | tanpa | sempit | sedang | lebar |
  |---|---|---|---|---|
  | gesekan statis | 0,8 | 0,6–1,0 | 0,4–1,25 | 0,2–1,5 |
  | massa base (× ; + offset COM) | 1,0 | 0,9–1,1; ±2 cm | 0,8–1,25; ±5 cm | 0,6–1,6; ±8 cm |
  | kekuatan motor (× batas torsi) | 1,0 | 0,9–1,1 | 0,8–1,2 | 0,6–1,4 |
  | latensi aktuator | 0 | 0–5 ms | 0–15 ms | 0–30 ms |
  | dorongan base tiap 10–15 s | – | ±0,3 m/s | ±0,5 m/s | ±1,0 m/s |

- **Ablation.** Level *lebar* dengan satu kelompok dikembalikan ke "tanpa". Pembanding tambahan: DR bawaan Isaac
  Lab (300 iterasi, 5 seed).
- **Sim-to-sim.** Policy diekspor ke ONNX; selisih aksi dengan policy Isaac ≤ 1,2·10⁻⁶. Policy lalu dijalankan di
  MuJoCo 4.1 dengan Go2 dari MuJoCo Menagerie.
  - Disamakan dengan Isaac: urutan sendi, konvensi observasi (kecepatan COM di frame base, quaternion xyzw),
    DCMotor yang sama, dan frekuensi kontrol.
  - Dua varian model:
    - **MuJoCo matched**: damping/friksi/armature sendi 0 dan massa disamakan dengan Isaac. Sisa gap = mesin fisika.
    - **MuJoCo menagerie**: model asli, dengan damping sendi 2 N m s/rad dan frictionloss 0,2 N m. Ini "robot lain"
      dengan dinamika sendi yang tidak pernah dirandomisasi.
- **Protokol evaluasi.**
  - Grid 71 kondisi:
    - gesekan 0,1–1,5 × massa 0,6–2,5 (49 sel);
    - sapuan kekuatan motor 0,4–1,2;
    - latensi 0–50 ms;
    - dorongan 0–3 m/s.
  - Masing-masing 24 perintah kecepatan tetap (1704 episode 20 s per checkpoint), identik di ketiga simulator.
  - **Jatuh** = badan atau kepala menyentuh tanah (> 1 N).
  - **OOD** = rata-rata 70 kondisi non-nominal.
  - Kebanyakan kondisi berada di luar rentang training level mana pun.
- **Metrik:** tingkat jatuh, error pelacakan kecepatan, panjang episode, daya mekanik, cost of transport.
- **Statistik:** 3 seed per konfigurasi (5 untuk baseline). Uji Welch t antar metode (unit = seed), paired t untuk
  gap per checkpoint, dan Spearman untuk tren.

## 4. Hasil dan Pembahasan

### 4.1 RQ1: lebar randomisasi vs performa nominal & transfer

| level DR | Isaac: err nominal [m/s] | Isaac: jatuh OOD | MuJoCo matched: jatuh nominal / OOD | MuJoCo menagerie: jatuh nominal / OOD |
|---|---|---|---|---|
| DR bawaan Isaac Lab (n = 5) | 0,087 ± 0,007 | 20,7 ± 2,2 % | 4,2 ± 4,6 / 25,5 ± 2,2 % | 31,7 ± 15,7 / 36,8 ± 6,9 % |
| tanpa | 0,051 ± 0,003 | 30,1 ± 3,7 % | 5,6 ± 2,0 / 36,4 ± 5,1 % | 79,2 ± 3,4 / 72,8 ± 3,7 % |
| sempit | **0,046 ± 0,001** | 24,3 ± 1,2 % | 1,4 ± 2,0 / 30,1 ± 1,3 % | 58,3 ± 14,8 / 58,5 ± 9,6 % |
| sedang | 0,055 ± 0,002 | 17,2 ± 2,6 % | 4,2 ± 0,0 / 20,6 ± 2,0 % | 45,8 ± 12,3 / 48,6 ± 8,4 % |
| lebar | 0,058 ± 0,004 | **9,2 ± 1,1 %** | **0,0 ± 0,0 / 11,6 ± 0,5 %** | 27,8 ± 10,4 / 34,1 ± 5,1 % |

Di Isaac, jatuh di kondisi nominal 0% untuk semua level.

Makin lebar DR, makin jarang policy jatuh, **secara monoton di ketiga simulator** (Gambar 1).
- Dibanding "sedang", level "lebar" mengurangi jatuh OOD:
  - 8,0 poin di Isaac (p = 0,034);
  - 9,0 poin di MuJoCo matched (p = 0,019);
  - 14,5 poin di MuJoCo menagerie (p = 0,12, tidak signifikan).
- Harganya di kondisi nominal kecil dan tidak signifikan: error +0,003 m/s (p = 0,50) dan daya +4,2 W (p = 0,16).
- Efek "terlalu konservatif" dari DR yang terlalu lebar tidak muncul pada rentang yang kami uji. Policy "lebar"
  justru satu-satunya yang tidak pernah jatuh di kondisi nominal MuJoCo matched.

Heatmap per simulator: `fase2_heatmap_fall.png` (Isaac), `fase3_mj_matched_heatmap_fall.png`, dan
`fase3_mj_menagerie_heatmap_fall.png`, di folder `results/figures/`.

### 4.2 RQ2: parameter mana yang paling menentukan?

![Pentingnya parameter](../results/figures/fase4_param_importance.png)

*Gambar 2. Kenaikan jatuh OOD saat satu kelompok dihapus dari DR "lebar" (ablation leave-one-out, n = 3 seed).
\* p < 0,05.*

| tanpa kelompok | Isaac | MuJoCo matched | MuJoCo menagerie |
|---|---|---|---|
| gesekan | **+4,1** (p = 0,014) | **+12,7** (p = 0,016) | +14,5 (p = 0,076) |
| massa + COM | **+5,4** (p = 0,006) | **+4,7** (p = 0,038) | **+18,5** (p = 0,033) |
| kekuatan motor | +0,6 (p = 0,75) | −0,1 (p = 0,97) | +7,6 (p = 0,16) |
| latensi | +1,8 (p = 0,22) | **−3,2** (p = 0,008) | −10,4 (p = 0,13) |
| dorongan | +2,3 (p = 0,40) | +1,1 (p = 0,10) | +4,5 (p = 0,58) |

Nilai dalam tabel adalah Δ jatuh OOD dalam poin %.

- **Massa dan gesekan adalah dua kelompok terpenting di setiap simulator.** Menghapus randomisasi gesekan
  melipatgandakan jatuh OOD di MuJoCo matched (11,6% → 24,3%).
- **Kekuatan motor tidak terukur pentingnya.** Pada grid ini, bahkan policy tanpa DR baru goyah pada ≤ 50% torsi.
- **Latensi** hanya membantu pada sumbunya sendiri (Isaac +6,4 poin, matched +14,1 poin di sapuan latensi). Secara
  keseluruhan, latensi tidak membantu, bahkan merugikan setelah transfer (lihat 4.4).

### 4.3 RQ3: seberapa besar gap sim-to-sim?

![Gap sim-to-sim](../results/figures/fase4_sim2sim_gap.png)

*Gambar 3. Gap jatuh OOD (MuJoCo − Isaac pada checkpoint yang sama) per level DR.*

| gap (MuJoCo − Isaac, 17 checkpoint) | MuJoCo matched | MuJoCo menagerie |
|---|---|---|
| jatuh OOD | +4,6 ± 2,5 poin (p < 0,001) | +28,3 ± 11,2 poin (p < 0,001) |
| jatuh nominal | +3,2 ± 3,4 poin (p = 0,002) | +46,6 ± 22,3 poin (p < 0,001) |
| error kecepatan nominal | +0,018 ± 0,005 m/s (p < 0,001) | +0,39 ± 0,05 m/s (p < 0,001) |

- **Dengan model yang disamakan, gap kecil tapi nyata, dan terkonsentrasi di gesekan tinggi.** Rata-rata gap jatuh:
  - −8,5 poin di gesekan ≤ 0,2 (MuJoCo malah lebih mudah);
  - −1,3 poin di 0,35–0,8;
  - **+21,1 poin di ≥ 1,1**.

  Pola ini konsisten dengan perbedaan model kontak (kontak lunak MuJoCo vs PhysX).
- **Gap mengecil dengan DR yang lebih lebar.**
  - Matched: 6,4 → 5,8 → 3,5 → 2,5 poin (Spearman ρ = −0,56, p = 0,058).
  - Menagerie: 42,7 → 34,3 → 31,4 → 24,9 poin (ρ = −0,76, p = 0,004).
- **Peringkat ketahanan terbawa ke simulator lain.** Korelasi jatuh OOD per checkpoint, Isaac vs MuJoCo: r = 0,96
  (matched) dan 0,78 (menagerie).
- **Dinamika sendi yang tidak dimodelkan adalah gap terbesar.** Di MuJoCo menagerie, policy tanpa DR jatuh 79% di
  kondisi *nominal*, karena robot perlahan tenggelam lalu menukik. DR lebar menurunkannya ke 28%, tapi tidak
  menutup gap.

![Video berdampingan](../results/figures/fase4_isaac_vs_mujoco.gif)

*Video 1. Policy "tanpa DR" (atas) dan "lebar" (bawah) dengan perintah 0,6 m/s, di Isaac Lab, MuJoCo matched, dan
MuJoCo menagerie. Kamera MuJoCo dibuat mendekati kamera Isaac (FOV sama), tetapi tidak identik.*

### 4.4 Temuan tak terduga: randomisasi latensi merugikan transfer
Policy "lebar tanpa latensi" adalah policy terbaik di MuJoCo menagerie:
- jatuh nominal 9,7 ± 5,2% vs 27,8 ± 10,4% untuk "lebar" (p = 0,12);
- error kecepatan 0,28 vs 0,40 m/s (p = 0,002).

Di MuJoCo matched, menghapus latensi juga menurunkan jatuh OOD (−3,2 poin, p = 0,008).

Hipotesis awal kami: policy yang dilatih dengan latensi membuat koreksi lebih agresif. Hipotesis ini **tidak
didukung** pengukuran gaya kontrol (`fase4_action_stats.png`). Di kondisi nominal, policy "lebar" justru punya
komponen aksi > 5 Hz yang lebih kecil (0,11 vs 0,16) dan laju perubahan aksi yang hampir sama (0,25 vs 0,23).
Penyebabnya masih terbuka.

### 4.5 Status hipotesis

| hipotesis | status | bukti |
|---|---|---|
| **H1** Randomisasi tingkat sedang memberi trade-off terbaik | ❌ **tidak terbukti** | "Lebar" lebih tahan daripada "sedang" di Isaac (p = 0,034) dan MuJoCo matched (p = 0,019), dengan harga nominal tidak signifikan. Titik "terlalu lebar" belum tercapai pada rentang yang diuji. |
| **H2** Latensi aktuator dan kekuatan motor paling penting | ❌ **tidak terbukti** | Massa+COM dan gesekan paling penting di ketiga simulator. Kekuatan motor tidak signifikan di mana pun. Latensi tidak signifikan di Isaac dan merugikan transfer ke MuJoCo matched (p = 0,008). |
| **H3** Gap sim-to-sim tetap ada akibat model kontak, tetapi mengecil dengan randomisasi yang tepat | ✅ **terbukti sebagian** | Gap tetap ada (p < 0,001), terkonsentrasi di gesekan tinggi (konsisten dengan model kontak), dan mengecil dengan DR lebih lebar (menagerie p = 0,004; matched p = 0,058). Namun gap terbesar berasal dari **dinamika sendi**, bukan kontak. |

### 4.6 Rekomendasi praktis
1. **Mulai dari DR lebar, bukan sedang.** Pada lokomotif datar Go2, rentang "lebar" tidak mengorbankan performa
   nominal secara terukur.
2. **Prioritaskan gesekan (termasuk gesekan tinggi) dan massa/COM.** Ini memberi ketahanan terbesar per parameter.
3. **Randomisasi dinamika sendi** (damping, friksi, armature) perlu ditambahkan. Ini sumber gap terbesar yang belum
   ditutup oleh kelima kelompok yang diuji.
4. **Jangan memilih DR hanya dari ablation di simulator training.** Peringkat kepentingan berubah setelah transfer.
   Latensi tampak netral di Isaac tetapi merugikan di MuJoCo.

## 5. Kesimpulan
Untuk lokomotif datar Unitree Go2 di Isaac Lab:
- **Makin lebar domain randomization, makin tahan policy**, baik di simulator training maupun setelah dipindahkan
  ke MuJoCo.
- Pada rentang yang diuji, harga di kondisi nominal tidak terukur. Dua hipotesis awal (H1 "sedang terbaik", H2
  "latensi & motor terpenting") **tidak terbukti**.
- Massa dan gesekan yang paling menentukan.
- Gap sim-to-sim tetap ada dan mengecil dengan DR lebih lebar. Namun dinamika sendi yang tidak dirandomisasi
  menyisakan gap terbesar. Itulah langkah berikutnya menuju sim-to-real.

## 6. Keterbatasan
- **Sim-to-sim bukan sim-to-real.** MuJoCo hanyalah simulator lain dengan asumsi model kontaknya sendiri. Sensor
  nyata, backlash, panas motor, dan permukaan tidak rata tidak dimodelkan. Observasi kecepatan base diambil langsung
  dari simulator, bukan dari estimator.
- **Daya statistik rendah.** Dengan 3 seed per konfigurasi, beberapa efek (mis. latensi di menagerie, dorongan)
  tidak signifikan walau besar. Tidak ada koreksi multiple comparison: ±30 uji dilaporkan, sehingga sebagian
  p < 0,05 bisa kebetulan.
- **Satu tugas, satu robot.** Hanya lantai datar dan Go2; hasilnya belum tentu berlaku untuk medan kasar atau
  robot lain.
- **Perbedaan protokol.** Baseline DR bawaan dilatih 300 iterasi, level lain 1000 iterasi.
- **Pilihan pemodelan di runner MuJoCo** dapat memengaruhi besar gap:
  - kondisi awal diam (Isaac: kecepatan awal acak);
  - tanpa batas kecepatan sendi;
  - satu koefisien gesekan untuk statis dan dinamis.
- **Definisi jatuh direvisi di tengah project.** Awalnya hanya kontak badan; diubah menjadi badan + kepala agar
  sama di kedua simulator, dan semua grid Isaac diulang. Urutan level tidak berubah, tapi angka absolut naik.
- **Ruang DR terbatas.** Rentang terlebar yang diuji ("lebar") belum cukup ekstrem untuk menemukan titik "terlalu
  lebar". Metode otomatis (DORAEMON [5]) belum diimplementasikan.

## 7. Reproduksi
- **Repo:** repo ini. README berisi perintah lengkap per fase; catatan per fase dengan semua gambar ada di
  `notes/FASE0–3_CATATAN.md`.
- **Pembuat angka & gambar:**
  - `scripts/analyze_hypotheses.py` → `results/tables/fase4_hypotheses.md`
  - `scripts/plot_fase3_sim2sim.py` → `results/tables/fase3_sim2sim.md`
  - `scripts/plot_fase2_grid.py` → tabel per simulator
- **Versi:** Isaac Lab 3.0.0 (isaaclab 6.1.11), Isaac Sim 6.0.0-rc.59, rsl-rl-lib 5.0.1, torch 2.10.0+cu128,
  MuJoCo 4.1.0, onnxruntime, scipy 1.18.1. GPU RTX 5080 16 GB.
- **Komputasi:**
  - 27 run × ±7 menit training;
  - grid Isaac ±30 s per checkpoint;
  - grid MuJoCo ±20 s per checkpoint (12 core CPU).
- **Lisensi pihak ketiga:** MuJoCo Menagerie Go2 (BSD-3-Clause).

## 8. Referensi
1. Mittal, M., et al. (2023). Orbit: A unified simulation framework for interactive robot learning environments.
   *IEEE Robotics and Automation Letters*, 8(6). https://doi.org/10.1109/LRA.2023.3270034
2. Ji, G., et al. (2022). Concurrent training of a control policy and a state estimator for dynamic and robust
   legged locomotion. *IEEE Robotics and Automation Letters*, 7(2), 4630–4637. https://doi.org/10.1109/LRA.2022.3151396
3. Tiboni, G., Arndt, K., & Kyrki, V. (2023). DROPO: Sim-to-real transfer with offline domain randomization.
   *Robotics and Autonomous Systems*, 166, 104432. https://doi.org/10.1016/j.robot.2023.104432
4. NVIDIA: Mittal, M., et al. (2025). Isaac Lab: A GPU-accelerated simulation framework for multi-modal robot
   learning. arXiv:2511.04831. https://arxiv.org/abs/2511.04831
5. Tiboni, G., Klink, P., Peters, J., Tommasi, T., D'Eramo, C., & Chalvatzaki, G. (2024). Domain randomization via
   entropy maximization. *ICLR 2024*. https://arxiv.org/abs/2311.01885
