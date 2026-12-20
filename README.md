# Iris IR Recognition System

Sistema biometrico per il riconoscimento dell'iride nel vicino infrarosso (**NIR**) sviluppato per il corso di **Biometric Systems** (Sapienza Università di Roma).

La pipeline è interamente algoritmica (nessun training neurale): dalla segmentazione dell'occhio alla normalizzazione polare (*Daugman Rubber Sheet Model*), estrazione di feature (**Partitioned LBP** e **1D Log-Gabor Multi-Scala**), valutazione biometrica completa (**Closed-Set**, **Multi-Split**, **Verifica 1:1** e **Open-Set Watch List**) fino al prototipo locale di **login tramite webcam**.

---

## Architettura della Pipeline

```text
Immagine occhio (NIR / Webcam IR)
  │
  ├─► Step 1: Preprocessing, Segmentazione & Normalizzazione (step1_prepare_and_segment.py)
  │     • Rimozione riflessi speculari (inpainting Telea)
  │     • Pupilla: soglia 12° percentile + morfologia + HoughCircles
  │     • Limbus: operatore integro-differenziale di Daugman sui settori laterali
  │     • Daugman Rubber Sheet Model (64 x 256) + CLAHE + binary mask (0 = ROI, 1 = Non-ROI)
  │     • Tracciamento separato FTE (Gallery) e FTA (Probe)
  │
  ├─► Step 2: Feature Extraction & Matching (step2_extract_and_match.py)
  │     • Partitioned LBP pesato (Grid 4x16, Vertical 1x4, Horizontal 4x1) + Chi-quadro pesato
  │     • 1D Log-Gabor Single-Scale (wl=16) + Hamming Distance mascherata
  │     • 1D Log-Gabor Multi-Scale (wl=12, 18, 24, smoothing radiale σ=4.0, shift ±6)
  │
  ├─► Step 3: Valutazione Biometrica (step3_evaluate_closed_set.py & step3b_robust_validation.py)
  │     • Closed-Set 1:N: Rank-1 RR, CMS(k), Curva CMC comparativa e indice d'
  │     • Multi-Split (5 ripetizioni): media ± deviazione standard
  │     • Verifica 1:1 (All-against-All): FAR, FRR, GAR, EER, Zero-FAR, Zero-FRR, ROC, DET (probit), AUC
  │     • Open-Set Watch List: DIR(1, θ), FPIR(θ), FNIR(θ)
  │
  └─► Step 4: Prototipo Login Webcam (step4_webcam_login.py)
        • Riquadro guida iride con feedback di posizionamento in tempo reale
        • Enrollment rapido in DB locale (users_db/) e autenticazione Open-Set con soglia θ
        • Schermata "Bentornato, <Nome>!" con Logout per nuovo tentativo
```

---

## Struttura del Repository

```text
.
├── data/CASIA-Iris-Interval/                # Dataset NIR (2639 immagini, 395 classi-occhio)
├── step1_prepare_and_segment.py             # Preparazione, segmentazione, normalizzazione, FTE/FTA
├── step2_extract_and_match.py               # Estrazione feature e calcolo matrici delle distanze
├── step3_evaluate_closed_set.py             # Valutazione Closed-Set e confronto CMC dei 5 metodi
├── step3b_robust_validation.py              # Validazione Multi-Split, Verifica 1:1 e Open-Set
├── step4_webcam_login.py                    # App leggera OpenCV di login biometrico con webcam
├── output_step1/                            # Manifest JSON, tensori .npz e 15 immagini di debug
├── output_step2/                            # Matrici delle distanze (.npz)
├── output_step3/                            # Grafici PNG e riepiloghi JSON
├── Iris_Recognition_Project_Code_Analysis_Documentation.docx  # Documentazione tecnica e log problemi
└── README.md
```

---

## Risultati Principali (`CASIA-Iris-Interval`)

- **Segmentazione (Step 1):** **`2598 / 2598`** riuscite (`363` classi con `≥ 3` immagini, `726` Gallery, `1872` Probe) — **FTE = `0.00%`**, **FTA = `0.00%`** *(valori riferiti ad acquisizioni NIR controllate da laboratorio).*

### Confronto Closed-Set 1:N (singolo split, `seed=42`)

| Metodo | Rank-1 RR | CMS(5) | CMS(10) | CMS(50) | Indice $d'$ |
|---|---:|---:|---:|---:|---:|
| **1D Log-Gabor Multi-Scale (12, 18, 24)** | **94.44%** | **96.69%** | **96.96%** | **97.97%** | **3.05** |
| **1D Log-Gabor Single-Scale (`wl=16`)** | 88.46% | 94.87% | 95.67% | 97.17% | 2.63 |
| **Partitioned LBP Grid (`4x16`)** | 79.06% | 88.35% | 90.12% | 95.83% | 1.47 |
| **Partitioned LBP Vertical (`1x4`)** | 49.25% | 68.75% | 75.43% | 89.64% | 0.20 |
| **Partitioned LBP Horizontal (`4x1`)** | 47.44% | 68.16% | 74.95% | 88.41% | 0.21 |

### Validazione Robusta (`1D Log-Gabor Multi-Scale`)

- **Multi-Split Closed-Set (5 split):** Rank-1 RR = **`94.82% ± 0.69%`**, CMS(5) = **`96.81% ± 0.21%`**, CMS(10) = **`97.28% ± 0.23%`**, $d'$ = **`3.095 ± 0.022`**
- **Verifica 1:1 All-against-All (`8.923` genuine / `3.364.580` impostor):**
  - **EER:** `5.11%` ($\theta_{\text{EER}} = 0.4283$) | **AUC:** `0.9793` | **$d'$:** `3.158`
  - **GAR @ FAR ≤ 0.1%:** `88.97%` ($\theta = 0.3890$) | **GAR @ FAR ≤ 1.0%:** `92.82%` ($\theta = 0.4112$)
- **Open-Set Watch List (`263` classi note / `100` sconosciute, media su 5 split):**
  - **FPIR ≤ 1%:** `DIR(1) = 87.63%` ($\theta = 0.3430$) | **FPIR ≤ 5%:** `DIR(1) = 91.69%` ($\theta = 0.3650$)

### Grafici generati (`output_step3/`)

| Confronto CMC | Verifica 1:1 (ROC) | Open-Set (Watch List) |
|---|---|---|
| ![CMC Comparison](output_step3/cmc_comparison.png) | ![ROC Curve](output_step3/verification_roc.png) | ![Open-Set DIR vs FPIR](output_step3/openset_dir_fpir.png) |

---

## Installazione e Utilizzo

### Requisiti
Python `3.10+` (testato su Python `3.12`) con:
```bash
pip install numpy scipy opencv-python matplotlib python-docx
```

### Esecuzione della pipeline completa
```bash
python step1_prepare_and_segment.py
python step2_extract_and_match.py
python step3_evaluate_closed_set.py
python step3b_robust_validation.py
```

### Prototipo Login Webcam (Step 4)
```bash
# Modalità live con webcam
python step4_webcam_login.py
python step4_webcam_login.py --camera 1 --threshold 0.343

# Test / Enrollment da immagine (senza webcam)
python step4_webcam_login.py --enroll "Mario" --image data/CASIA-Iris-Interval/001/L/S1001L01.jpg
python step4_webcam_login.py --image data/CASIA-Iris-Interval/001/L/S1001L02.jpg
```
Comandi in finestra live: **`[E]`** registra nuovo utente · **`[SPAZIO]`** scatto/verifica manuale · **`[L]`/`[SPAZIO]`/`[INVIO]`** logout · **`[Q]`** esci.

---

## Documentazione Completa

Per l'analisi dettagliata del codice, la cronologia dei **problemi riscontrati e soluzioni adottate** e le note di progetto complete, consultare [Iris_Recognition_Project_Code_Analysis_Documentation.docx](Iris_Recognition_Project_Code_Analysis_Documentation.docx).
