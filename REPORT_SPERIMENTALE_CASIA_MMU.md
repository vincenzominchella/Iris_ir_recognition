# Report Sperimentale Completo: CASIA-Iris-Interval vs MMU-Iris-Database

Questo documento raccoglie lo stato finale e congelato della pipeline **Iris IR Recognition System**, l'architettura unificata multi-dataset in parallelo (`6` cartelle di output dedicate), i risultati completi su **7 metodi** (5 algoritmici + 2 reti neurali pre-addestrate) e le verifiche sperimentali aggiuntive (`min_valid_roi_ratio = 0.30` e `gabor_max_shift = 4` vs `6`).

---

## 1. Architettura e Script (Pipeline Congelata)

Tutti gli script supportano ora l'esecuzione **automatica in parallelo** su entrambi i dataset (`--dataset casia|mmu|all`, default `all`):

```text
├── step1_prepare_and_segment.py      # Preprocessing, segmentazione (soglia pupilla 4° perc.), Daugman laterale,
│                                     # Rubber Sheet (64x256), binary mask (0=ROI, 1=Non-ROI), filtro ROI >= 30%, FTE/FTA
├── step2_extract_and_match.py        # Partitioned LBP (Grid 4x16, Vertical 1x4, Horizontal 4x1) +
│                                     # 1D Log-Gabor Single-Scale (wl=16, shift ±4) & Multi-Scale (12,18,24, rsig=4.0, shift ±6)
├── step2b_extract_neural.py          # MobileNetV3-Small & DINOv2 ViT-S/14 (pretrained, cosine distance shift-invariante)
├── step3_evaluate_closed_set.py      # Unificato (ex step3 + step3b): --mode quick (CMC) | --mode full (default)
│                                     # Multi-Split 5x, Verifica 1:1 (ROC/DET/EER/Zero-FAR/AUC) e Open-Set Watch List
└── step4_webcam_login.py             # Prototipo OpenCV login/enrollment live da webcam con guida IR e Logout
```

### Struttura delle 6 cartelle di output dedicate
| Dataset | Step 1 (Segmentazione & Mask) | Step 2 (Matrici delle distanze) | Step 3 (Metriche & Grafici) |
|---|---|---|---|
| **CASIA-Iris-Interval** | `output_step1_casia/` | `output_step2_casia/` | `output_step3_casia/` |
| **MMU-Iris-Database** | `output_step1_mmu/` | `output_step2_mmu/` | `output_step3_mmu/` |

*(Adattamento automatico Open-Set in `step3_evaluate_closed_set.py`: `263` classi note / `100` sconosciute su CASIA; `65` classi note / `25` sconosciute su MMU).*

### Scelte chiave congelate in Step 1
- **Soglia pupilla:** `dark_thresh = np.percentile(denoised, 4)` (mantenuta invariata: risolve la segmentazione su iridi scure e pupille piccole come `MMU` e porta `CASIA` oltre il `97%` Rank-1).
- **Limbus:** operatore integro-differenziale di Daugman ristretto ai settori laterali (`[-30°, +30°]`, `[150°, 210°]`).
- **Filtro qualità preventivo:** `min_valid_roi_ratio = 0.30` (scarta come FTE/FTA i campioni con meno del `30%` di area iridea visibile `mask == 0`). Disattivabile via `--min-roi 0.0`.
- **Riparazione Closed-Set post-segmentazione:** se un campione di Gallery fallisce (FTE), promuove un campione valido dal Probe della stessa classe per mantenere `2` template in Gallery e non perdere Probe a valle.

---

## 2. Acquisizione e Qualità (Step 1)

| Metrica | CASIA-Iris-Interval | MMU-Iris-Database |
|---|---:|---:|
| Immagini processate | `2598` (`363` classi, `32` scartate `<3` img) | `450` (`90` classi, `0` scartate) |
| Segmentazioni valide | `2597 / 2598` (`0.04%` failure) | `449 / 450` (`0.22%` failure) |
| **FTE (Gallery)** | **`0.14%`** (`1 / 726`) | **`0.00%`** (`0 / 180`) |
| **FTA (Probe)** | **`0.00%`** (`0 / 1872`) | **`0.37%`** (`1 / 270`) |
| Classi riparate (Probe → Gallery) | `1` (`043_L`) | `0` |
| Split finale (Gallery / Probe) | `726` / `1871` | `180` / `269` |
| Immagine scartata | `043/L/S1043L07.jpg` (ROI `14.6% < 30%`) | `43/L/winl4.bmp` (pupilla non rilevata) |

### Effetto del filtro `min_valid_roi_ratio = 0.30` su CASIA
Prima del filtro (`min_roi = 0.0`, commit `8efe3d5`) → dopo il filtro (`min_roi = 0.30`):
- **1D Log-Gabor Multi-Scale:** `97.12%` → **`97.54%`** (`d': 3.60 → 3.62`)
- **1D Log-Gabor Single-Scale:** `94.55%` → **`95.08%`** (`d': 3.02 → 3.04`)
- **Partitioned LBP Grid (`4x16`):** `79.17%` → `79.16%` (`d': 1.39 → 1.65`)
- **MobileNetV3-Small:** `46.58%` → **`46.66%`** (`d': 1.34 → 1.37`)
- **DINOv2 ViT-S/14:** `37.23%` → **`37.31%`** (`d': 1.34 → 1.39`)

*(Su MMU la soglia `0.30` non scarta alcuna immagine: la più occlusa ha ROI `39.78%`, `34/L/sitil3.bmp`).*

---

## 3. Confronto Closed-Set 1:N sui 7 Metodi (Step 2 / 2b / 3)

### CASIA-Iris-Interval (`output_step3_casia/evaluation_summary.json`)
| Metodo | Rank-1 RR | CMS(5) | CMS(10) | CMS(20) | CMS(50) | $d'$ |
|---|---:|---:|---:|---:|---:|---:|
| **1D Log-Gabor Multi-Scale (12, 18, 24)** | **97.54%** | **98.34%** | **98.88%** | **98.93%** | **99.31%** | **3.62** |
| **1D Log-Gabor Single-Scale (`wl=16`)** | 95.08% | 97.17% | 97.70% | 98.02% | 98.77% | 3.04 |
| **Partitioned LBP Grid (`4x16`)** | 79.16% | 89.74% | 92.25% | 94.55% | 97.06% | 1.65 |
| **Partitioned LBP Horizontal (`4x1`)** | 51.26% | 71.46% | 77.55% | 83.16% | 91.13% | 0.95 |
| **Partitioned LBP Vertical (`1x4`)** | 49.17% | 69.05% | 76.11% | 82.63% | 89.63% | 0.89 |
| **MobileNetV3-Small (Pretrained)** | 46.66% | 63.71% | 70.66% | 77.93% | 86.10% | 1.37 |
| **DINOv2 ViT-S/14 (Pretrained)** | 37.31% | 58.20% | 66.54% | 75.95% | 85.73% | 1.39 |

### MMU-Iris-Database (`output_step3_mmu/evaluation_summary.json`)
| Metodo | Rank-1 RR | CMS(5) | CMS(10) | CMS(20) | CMS(50) | $d'$ |
|---|---:|---:|---:|---:|---:|---:|
| **1D Log-Gabor Multi-Scale (12, 18, 24)** | **89.96%** | **93.31%** | **94.80%** | **97.03%** | **98.14%** | **2.54** |
| **1D Log-Gabor Single-Scale (`wl=16`)** | 88.10% | 92.19% | 93.68% | 95.54% | 97.40% | 2.30 |
| **Partitioned LBP Grid (`4x16`)** | 86.99% | 91.82% | 93.68% | 95.17% | 96.65% | 1.64 |
| **Partitioned LBP Vertical (`1x4`)** | 57.62% | 81.41% | 85.50% | 88.85% | 94.80% | 0.83 |
| **MobileNetV3-Small (Pretrained)** | 51.67% | 70.63% | 79.18% | 87.36% | 94.42% | 1.25 |
| **DINOv2 ViT-S/14 (Pretrained)** | 47.58% | 73.61% | 78.81% | 87.73% | 95.54% | 1.21 |
| **Partitioned LBP Horizontal (`4x1`)** | 44.24% | 69.52% | 76.58% | 85.13% | 95.17% | 0.85 |

---

## 4. Validazione Robusta (`1D Log-Gabor Multi-Scale`)

| Metrica | CASIA-Iris-Interval | MMU-Iris-Database |
|---|---:|---:|
| **Multi-Split (5×) Rank-1 RR** | **`97.18% ± 0.16%`** | **`90.11% ± 0.99%`** |
| **Multi-Split (5×) CMS(5) / CMS(10)** | `98.35% ± 0.26%` / `98.66% ± 0.29%` | `94.20% ± 1.14%` / `95.46% ± 0.89%` |
| **Multi-Split (5×) $d'$** | **`3.563 ± 0.031`** | **`2.559 ± 0.029`** |
| **Verifica 1:1 — coppie (gen / imp)** | `8.914` / `3.361.992` | `896` / `99.680` |
| **Verifica 1:1 — AUC / $d'$** | **`0.99081`** / **`3.626`** | **`0.96053`** / **`2.555`** |
| **Verifica 1:1 — EER ($\theta_{\text{EER}}$)** | **`3.09%`** (`θ = 0.4211`) | **`9.12%`** (`θ = 0.4166`) |
| **Zero-FAR (FRR @ FAR = 0%)** | **`20.83%`** (`θ = 0.3311`) | `35.27%` (`θ = 0.3219`) |
| **Zero-FRR (FAR @ FRR = 0%)** | `99.26%` (`θ = 0.4936`) | `98.06%` (`θ = 0.4871`) |
| **GAR @ FAR ≤ 0.1%** | **`93.01%`** (`θ = 0.3881`) | `75.78%` (`θ = 0.3583`) |
| **GAR @ FAR ≤ 1.0%** | **`95.79%`** (`θ = 0.4093`) | `83.71%` (`θ = 0.3853`) |
| **Open-Set DIR(1) @ FPIR ≤ 1%** | **`93.94%`** (`θ = 0.3530`) | **`83.23%`** (`θ = 0.3410`) |
| **Open-Set DIR(1) @ FPIR ≤ 5%** | **`95.71%`** (`θ = 0.3680`) | `85.60%` (`θ = 0.3520`) |

---

## 5. Verifica `gabor_max_shift = 4` vs `6` (Single-Scale `wl=16`)

Ogni step corrisponde a `360° / 128 ≈ 2.81°` (`shift=4` → `±11.25°`; `shift=6` → `±16.88°`).

| Dataset | `max_shift` | Rank-1 RR | $d'$ | `gen` (μ ± σ) | `imp` (μ ± σ) |
|---|---:|---:|---:|---|---|
| **CASIA** | **4** (mantenuto) | **95.08%** | **3.036** | `0.335 ± 0.061` | `0.470 ± 0.013` |
| **CASIA** | 6 | 94.98% | 3.002 | `0.335 ± 0.061` | `0.468 ± 0.012` |
| **MMU** | **4** (mantenuto) | 88.10% | 2.299 | `0.348 ± 0.070` | `0.465 ± 0.017` |
| **MMU** | 6 | 88.10% | **2.331** | `0.347 ± 0.068` | `0.462 ± 0.016` |

**Conclusione:** mantenuto `gabor_max_shift = 4` sulla baseline single-scale (su CASIA `6` riduce leggermente Rank-1 e $d'$ perché aumenta i falsi allineamenti fortunati tra impostori).

---

## 6. Grafici Principali

| CASIA-Iris-Interval (`output_step3_casia/`) | MMU-Iris-Database (`output_step3_mmu/`) |
|---|---|
| ![CASIA CMC](output_step3_casia/cmc_comparison.png) | ![MMU CMC](output_step3_mmu/cmc_comparison.png) |
| ![CASIA ROC](output_step3_casia/verification_roc.png) | ![MMU ROC](output_step3_mmu/verification_roc.png) |

---

## 7. Comandi di Esecuzione

```bash
# Pipeline completa in parallelo su CASIA + MMU (6 cartelle output)
python step1_prepare_and_segment.py
python step2_extract_and_match.py
python step2b_extract_neural.py
python step3_evaluate_closed_set.py              # --mode full (default) oppure --mode quick

# Singolo dataset (opzionale)
python step1_prepare_and_segment.py --dataset mmu --min-roi 0.30
python step3_evaluate_closed_set.py --dataset casia --mode quick

# Login biometrico live da webcam
python step4_webcam_login.py
```
