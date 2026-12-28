import argparse
import os
import re
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates


# ==============================================================================
# 1. CONFIGURAZIONE GLOBALE DEL PROGETTO (PIPELINE CONGELATA)
# ==============================================================================
DATASETS = {
    "casia": {
        "name": "CASIA-Iris-Interval",
        "dataset_dir": "data/CASIA-Iris-Interval",
        "output_dir": "output_step1_casia",
    },
    "mmu": {
        "name": "MMU-Iris-Database",
        "dataset_dir": "data/MMU-Iris-Database",
        "output_dir": "output_step1_mmu",
    },
}

CONFIG = {
    # Valori di default (sovrascritti automaticamente da DATASETS per esecuzione parallela)
    "dataset_dir": "data/CASIA-Iris-Interval",
    "output_dir": "output_step1_casia",
    # Numero di immagini per ciascun occhio da inserire nella GALLERY (enrollment).
    "gallery_samples_per_class": 2,
    # Numero minimo di immagini totali richieste affinché un occhio venga incluso
    "min_samples_per_class": 3,
    # Soglia minima di area ROI valida (mask == 0) per accettare il campione (FTE/FTA).
    # Impostare a 0.0 per disattivare il controllo qualità.
    "min_valid_roi_ratio": 0.30,
    # Seed fisso per garantire che lo split Gallery/Probe sia 100% riproducibile
    "random_seed": 42,
    # Dimensioni della striscia iridea normalizzata (Rubber Sheet Model di Daugman)
    "norm_height": 64,
    "norm_width": 256,
    # Numero di immagini campione per cui salvare il grafico diagnostico PNG
    "num_debug_images": 15,
    # Posterizzazione ispirata all'algoritmo ISIS (Lezione 10)
    "use_isis_posterization": True,
}


# ==============================================================================
# 2. PREPARAZIONE DATASET & SPLIT CLOSED-SET (GALLERY VS PROBE)
# ==============================================================================
def parse_casia_identity(file_path: Path) -> str:
    """
    Estrae l'identificativo univoco della classe biometrica (Soggetto + Occhio).
    NOTA BIOMETRICA IMPORTANTE:
    L'iride dell'occhio sinistro (L) e quella dell'occhio destro (R) dello stesso
    individuo possiedono pattern trabecolari completamente indipendenti.
    Pertanto costituiscono due classi/identità distinte (es. '001_L' e '001_R').
    """
    filename = file_path.stem  # Nome file senza estensione (es. 'S1001L01')

    # Pattern standard CASIA-Iris-Interval: S1<ID_3_CIFRE><L|R><CAMPIONE_2_CIFRE>
    match = re.match(r"^S1(\d{3})([LR])(\d{2})$", filename, re.IGNORECASE)
    if match:
        subject_id = match.group(1)
        eye_side = match.group(2).upper()
        return f"{subject_id}_{eye_side}"

    # Fallback robusto nel caso il mirror Kaggle usi sottocartelle tipo .../001/L/img.jpg
    parts = [p.upper() for p in file_path.parts]
    if len(parts) >= 3 and parts[-2] in {"L", "R"}:
        return f"{parts[-3]}_{parts[-2]}"

    # Ultimo fallback: usa il nome della cartella padre
    return file_path.parent.name


def build_closed_set_split(dataset_dir: str, gallery_per_class: int, min_samples: int, seed: int) -> dict:
    """
    Scansiona il dataset e costruisce la suddivisione tra Gallery (G) e Probe (P)
    rispettando rigorosamente i vincoli della valutazione biometrica Closed-Set:
      1. Nessuna sovrapposizione di campioni tra Gallery e Probe (G ∩ P = ∅).
      2. Ogni identità presente nel Probe set è presente anche nella Gallery.
    """
    rng = random.Random(seed)
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Cartella dataset non trovata: {root.resolve()}")

    # Raccogliamo tutte le immagini valide nel dataset
    valid_exts = {".jpg", ".jpeg", ".bmp", ".png"}
    all_images = sorted([p for p in root.rglob("*") if p.suffix.lower() in valid_exts])

    if not all_images:
        raise RuntimeError(f"Nessuna immagine trovata in {root.resolve()}")

    # Raggruppiamo i percorsi immagine per classe biometrica (es. '001_L')
    class_to_files = {}
    for img_path in all_images:
        class_id = parse_casia_identity(img_path)
        class_to_files.setdefault(class_id, []).append(img_path.as_posix())

    gallery = []
    probe = []
    skipped_classes = 0

    for class_id in sorted(class_to_files.keys()):
        files = sorted(class_to_files[class_id])
        # Scartiamo classi con troppo pochi campioni per avere sia Gallery sia Probe
        if len(files) < min_samples:
            skipped_classes += 1
            continue

        # Mescoliamo in modo deterministico i campioni della singola classe
        rng.shuffle(files)

        # I primi 'gallery_per_class' campioni diventano i template registrati (Gallery)
        g_files = files[:gallery_per_class]
        # I restanti campioni diventano i test query (Probe)
        p_files = files[gallery_per_class:]

        for f in g_files:
            gallery.append({"class_id": class_id, "image_path": f})
        for f in p_files:
            probe.append({"class_id": class_id, "image_path": f})

    split_data = {
        "total_classes": len({item["class_id"] for item in gallery}),
        "skipped_classes": skipped_classes,
        "gallery_count": len(gallery),
        "probe_count": len(probe),
        "gallery": gallery,
        "probe": probe,
    }
    return split_data


# ==============================================================================
# 3. PREPROCESSING & SEGMENTAZIONE (PUPILLA E IRIDE / LIMBUS)
# ==============================================================================
def remove_specular_reflections(gray_img: np.ndarray, thresh_val: int = 235) -> tuple[np.ndarray, np.ndarray]:
    """
    Rileva e ricostruisce (inpainting) i riflessi speculari prodotti dagli illuminatori IR.
    I punti bianchi saturi dentro la pupilla creano falsi gradienti che possono
    ingannare la Trasformata di Hough Circolare.
    Restituisce:
      - immagine ripulita per la segmentazione
      - maschera binaria dei riflessi (True = riflesso presente)
    """
    # Soglia alta per isolare i picchi di saturazione luminosa (glint)
    _, reflection_mask = cv2.threshold(gray_img, thresh_val, 255, cv2.THRESH_BINARY)

    # Dilatazione morfologica per coprire anche l'alone sfumato attorno al riflesso
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    reflection_mask_dilated = cv2.dilate(reflection_mask, kernel, iterations=1)

    # Ricostruzione locale dei pixel saturati tramite algoritmo Telea
    inpainted = cv2.inpaint(gray_img, reflection_mask_dilated, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return inpainted, (reflection_mask_dilated > 0)


def posterize_image(gray_img: np.ndarray, levels: int = 6) -> np.ndarray:
    """
    Applica la posterizzazione (quantizzazione dei livelli di grigio) ispirata al
    metodo ISIS (Lezione 10). Riduce le micro-variazioni di tessitura interna e
    ciglia sottili, rendendo più netti i macro-bordi pupilla-iride e iride-sclera.
    """
    step = 256.0 / levels
    posterized = (np.floor(gray_img / step) * step + step / 2.0).astype(np.uint8)
    return posterized


def detect_limbus_daugman(clean_img: np.ndarray, xp: float, yp: float, rp: float) -> tuple[float, float, float] | None:
    """
    Localizza il limbus (contorno esterno iride-sclera) tramite operatore
    integro-differenziale di Daugman ristretto ai settori laterali
    ([-30°, +30°] e [150°, 210°]) per evitare le occlusioni di palpebre e ciglia.
    """
    h, w = clean_img.shape
    med = cv2.medianBlur(clean_img, 5)
    blur = cv2.GaussianBlur(med.astype(np.float32), (0, 0), sigmaX=2.2)

    a1 = np.deg2rad(np.linspace(-30.0, 30.0, 25))
    a2 = np.deg2rad(np.linspace(150.0, 210.0, 25))
    angles = np.concatenate([a1, a2])
    cos_a = np.cos(angles)[None, None, :]
    sin_a = np.sin(angles)[None, None, :]

    r_min = max(int(round(rp * 1.45)), int(min(h, w) * 0.22))
    r_max = min(int(round(rp * 3.80)), int(min(h, w) * 0.49))
    if r_min + 6 >= r_max:
        return None

    radii = np.arange(r_min, r_max + 1, 2, dtype=np.float32)

    # Ricerca coarse attorno al centro pupillare
    dxs = np.arange(-10, 11, 2, dtype=np.float32)
    dys = np.arange(-8, 9, 2, dtype=np.float32)
    gx, gy = np.meshgrid(xp + dxs, yp + dys)
    cx = gx.ravel()[:, None, None]
    cy = gy.ravel()[:, None, None]

    rr = radii[None, :, None]
    xs = np.rint(cx + rr * cos_a).astype(np.int32)
    ys = np.rint(cy + rr * sin_a).astype(np.int32)

    in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    vals = blur[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)]
    counts = np.sum(in_bounds, axis=2)
    valid_r = counts >= (len(angles) * 0.45)
    means = np.where(valid_r, np.sum(vals * in_bounds, axis=2) / np.maximum(counts, 1), np.nan)

    # Derivata radiale firmata verso l'esterno (iride -> sclera chiara)
    diff = means[:, 2:] - means[:, :-2]
    if diff.shape[1] >= 3:
        diff_s = 0.25 * diff[:, :-2] + 0.5 * diff[:, 1:-1] + 0.25 * diff[:, 2:]
        r_candidates = radii[2:-2]
    else:
        diff_s = diff
        r_candidates = radii[1:-1]

    c_dist = np.hypot(cx.ravel()[:, None] - xp, cy.ravel()[:, None] - yp)
    geom_ok = (c_dist + rp + 4.0) < r_candidates[None, :]
    score = np.where(np.isfinite(diff_s) & geom_ok, diff_s, -1e9)

    best_idx = np.unravel_index(np.argmax(score), score.shape)
    if score[best_idx] <= 1.0:
        return None

    bx = float(cx.ravel()[best_idx[0]])
    by = float(cy.ravel()[best_idx[0]])
    br = float(r_candidates[best_idx[1]])

    # Raffinamento fine a passo 1 px
    f_dxs = np.arange(-2, 3, 1, dtype=np.float32)
    f_dys = np.arange(-2, 3, 1, dtype=np.float32)
    fgx, fgy = np.meshgrid(bx + f_dxs, by + f_dys)
    fcx = fgx.ravel()[:, None, None]
    fcy = fgy.ravel()[:, None, None]
    fr_min = max(int(rp + 10), int(br - 6))
    fr_max = min(int(min(h, w) * 0.50), int(br + 6))
    fradii = np.arange(fr_min, fr_max + 1, 1, dtype=np.float32)
    frr = fradii[None, :, None]

    fxs = np.rint(fcx + frr * cos_a).astype(np.int32)
    fys = np.rint(fcy + frr * sin_a).astype(np.int32)
    fib = (fxs >= 0) & (fxs < w) & (fys >= 0) & (fys < h)
    fvals = blur[np.clip(fys, 0, h - 1), np.clip(fxs, 0, w - 1)]
    fcnt = np.sum(fib, axis=2)
    fmeans = np.where(fcnt >= (len(angles) * 0.45), np.sum(fvals * fib, axis=2) / np.maximum(fcnt, 1), np.nan)
    fdiff = fmeans[:, 4:] - fmeans[:, :-4]
    fr_cand = fradii[2:-2]
    fc_dist = np.hypot(fcx.ravel()[:, None] - xp, fcy.ravel()[:, None] - yp)
    fgeom_ok = (fc_dist + rp + 4.0) < fr_cand[None, :]
    fscore = np.where(np.isfinite(fdiff) & fgeom_ok, fdiff, -1e9)
    fbest = np.unravel_index(np.argmax(fscore), fscore.shape)
    if fscore[fbest] <= 1.0:
        return bx, by, br
    return float(fcx.ravel()[fbest[0]]), float(fcy.ravel()[fbest[0]]), float(fr_cand[fbest[1]])


def segment_iris(gray_img: np.ndarray, use_posterization: bool = True) -> dict:
    """
    Localizza i due contorni circolari dell'occhio:
      1. Contorno interno (Pupilla): cerchio (xp, yp, rp)
      2. Contorno esterno (Iride / Limbus): cerchio (xi, yi, ri)

    Restituisce un dizionario con 'success': True/False (utile per tracciare
    eventuali Failure-to-Enroll / Failure-to-Acquire nella valutazione d'esame).
    """
    h, w = gray_img.shape

    # Step 3.1: Rimozione dei riflessi speculari per non disturbare i gradienti
    clean_img, reflection_mask = remove_specular_reflections(gray_img)

    # Step 3.2: Filtro mediano per eliminare il rumore impulsivo (ciglia sottili)
    # preservando i bordi netti a gradino
    denoised = cv2.medianBlur(clean_img, 7)

    # --------------------------------------------------------------------------
    # FASE A: LOCALIZZAZIONE DELLA PUPILLA (Cerchio interno)
    # --------------------------------------------------------------------------
    # Nelle immagini NIR (come CASIA), la pupilla assorbe la radiazione infrarossa
    # risultando la regione più scura dell'immagine.
    # Calcoliamo il 12° percentile delle intensità per adattarci automaticamente
    # alla luminosità del singolo frame.
    dark_thresh = np.percentile(denoised, 4)
    _, pupil_bin = cv2.threshold(denoised, dark_thresh, 255, cv2.THRESH_BINARY_INV)

    # Operazioni morfologiche (Closing + Opening) per chiudere buchi interni
    # ed eliminare piccole macchie scure dovute alle ciglia
    k_pupil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    pupil_bin = cv2.morphologyEx(pupil_bin, cv2.MORPH_CLOSE, k_pupil, iterations=2)
    pupil_bin = cv2.morphologyEx(pupil_bin, cv2.MORPH_OPEN, k_pupil, iterations=1)

    # Sfocatura leggera prima di HoughCircles per stabilizzare i gradienti di Sobel interni
    pupil_blur = cv2.GaussianBlur(pupil_bin, (9, 9), 2)

    # Trasformata di Hough Circolare per il bordo pupillare
    pupil_circles = cv2.HoughCircles(
        pupil_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=w // 2,
        param1=100,
        param2=18,
        minRadius=int(min(h, w) * 0.06),   # ~17 px su 280x320
        maxRadius=int(min(h, w) * 0.26),   # ~72 px su 280x320
    )

    if pupil_circles is None:
        return {"success": False, "reason": "Pupilla non rilevata da HoughCircles"}

    # Selezioniamo il candidato pupillare più vicino al centro geometrico del frame
    img_cx, img_cy = w / 2.0, h / 2.0
    best_pupil = min(
        pupil_circles[0],
        key=lambda c: np.hypot(c[0] - img_cx, c[1] - img_cy)
    )
    xp, yp, rp = float(best_pupil[0]), float(best_pupil[1]), float(best_pupil[2])

    # --------------------------------------------------------------------------
    # FASE B: LOCALIZZAZIONE DEL LIMBUS / IRIDE ESTERNA (Cerchio esterno)
    # --------------------------------------------------------------------------
    limbus_input = posterize_image(clean_img, levels=8) if use_posterization else clean_img
    limbus = detect_limbus_daugman(limbus_input, xp, yp, rp)
    if limbus is None and use_posterization:
        limbus = detect_limbus_daugman(clean_img, xp, yp, rp)

    if limbus is None:
        return {"success": False, "reason": "Limbus non rilevato da operatore Daugman laterale"}

    xi, yi, ri = limbus

    # Controllo geometrico finale: la pupilla deve trovarsi interamente dentro l'iride
    center_dist = np.hypot(xi - xp, yi - yp)
    if center_dist + rp >= ri:
        return {"success": False, "reason": "Pupilla non contenuta interamente nell'iride"}

    return {
        "success": True,
        "pupil": (xp, yp, rp),
        "iris": (xi, yi, ri),
        "reflection_mask": reflection_mask,
    }


# ==============================================================================
# 4. NORMALIZZAZIONE POLARE (RUBBER SHEET MODEL DI DAUGMAN) E MASCHERA RUMORE
# ==============================================================================
def normalize_iris_rubber_sheet(
    gray_img: np.ndarray,
    pupil: tuple[float, float, float],
    iris: tuple[float, float, float],
    reflection_mask: np.ndarray,
    norm_h: int = 64,
    norm_w: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Implementa il Rubber Sheet Model di Daugman (Lezione 10):
    Mappa l'anello irideo compreso tra pupilla e limbus da coordinate cartesiane (x, y)
    a coordinate polari adimensionali (r, theta) con r ∈ [0, 1] e theta ∈ [0, 2π),
    compensando la dilatazione della pupilla e gestendo l'eccentricità tra i centri.

    Equazioni di trasformazione (Lezione 10):
      x(r, theta) = (1 - r) * xp(theta) + r * xl(theta)
      y(r, theta) = (1 - r) * yp(theta) + r * yl(theta)
    """
    xp, yp, rp = pupil
    xi, yi, ri = iris
    img_h, img_w = gray_img.shape

    # Griglia 1D per l'angolo theta ∈ [0, 2π) e il raggio normalizzato r ∈ [0, 1]
    theta = np.linspace(0.0, 2.0 * np.pi, norm_w, endpoint=False)  # shape: (norm_w,)
    r = np.linspace(0.0, 1.0, norm_h, endpoint=True)              # shape: (norm_h,)

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # 1. Punti sul contorno pupillare (r = 0) per ogni angolo theta
    xp_theta = xp + rp * cos_t
    yp_theta = yp + rp * sin_t

    # 2. Punti sul contorno esterno dell'iride / limbus (r = 1) lungo il raggio che
    #    parte da (xp, yp) in direzione theta. Poiché i centri (xp, yp) e (xi, yi)
    #    possono essere leggermente sfalsati, risolviamo l'intersezione raggio-cerchio:
    #    (xp + d*cos(t) - xi)^2 + (yp + d*sin(t) - yi)^2 = ri^2
    dx = xp - xi
    dy = yp - yi
    b = dx * cos_t + dy * sin_t
    c = (dx ** 2 + dy ** 2) - (ri ** 2)
    # Radice positiva d(theta): distanza dal centro pupillare al bordo del limbus
    d_theta = -b + np.sqrt(np.maximum(b ** 2 - c, 0.0))

    xl_theta = xp + d_theta * cos_t
    yl_theta = yp + d_theta * sin_t

    # 3. Costruzione delle matrici 2D (norm_h x norm_w) delle coordinate (x, y)
    #    usando il broadcasting NumPy: r[:, None] ha shape (norm_h, 1)
    r_col = r[:, None]
    x_grid = (1.0 - r_col) * xp_theta[None, :] + r_col * xl_theta[None, :]
    y_grid = (1.0 - r_col) * yp_theta[None, :] + r_col * yl_theta[None, :]

    # 4. Campionamento bilineare sull'immagine originale tramite SciPy
    #    Nota: map_coordinates richiede l'ordine [righe (y), colonne (x)]
    normalized_strip = map_coordinates(
        gray_img.astype(np.float32),
        [y_grid, x_grid],
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.uint8)

    # Equalizzazione locale adattiva (CLAHE) per uniformare il contrasto della
    # tessitura trabecolare su tutta la striscia rettangolare
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    normalized_enhanced = clahe.apply(normalized_strip)


    # 5. COSTRUZIONE DELLA BINARY MASK (Convenzione slide prof: 0 = ROI / Nero, 1 = Non-ROI / Bianco)

    # 5.1 Riflessi speculari mappati nello spazio polare
    refl_polar = map_coordinates(
        reflection_mask.astype(np.float32),
        [y_grid, x_grid],
        order=0,
        mode="constant",
        cval=1.0,
    ) > 0.5

    # 5.2 Pixel fuori dai bordi dell'immagine originale
    out_of_bounds = (x_grid < 0) | (x_grid >= img_w) | (y_grid < 0) | (y_grid >= img_h)

    # 5.3 Stima robusta della luminosità dell'iride usando i settori laterali
    #     (attorno a 0° e 180°, r ∈ [10%, 70%]), quasi mai coperti da palpebre/ciglia.
    strip_f = normalized_strip.astype(np.float32)
    r0, r1 = int(norm_h * 0.10), int(norm_h * 0.70)
    cols = np.arange(norm_w)
    lat_cols = (cols < int(norm_w * 0.12)) | (cols >= int(norm_w * 0.88)) | (
        (cols >= int(norm_w * 0.38)) & (cols < int(norm_w * 0.62))
    )
    valid_ref = ~(refl_polar | out_of_bounds)
    ref_mask = np.zeros_like(valid_ref, dtype=bool)
    ref_mask[r0:r1, lat_cols] = True
    ref_mask &= valid_ref
    ref_pixels = strip_f[ref_mask]

    if ref_pixels.size < 100:
        ref_pixels = strip_f[valid_ref]

    if ref_pixels.size > 0:
        iris_median = float(np.median(ref_pixels))
        iris_mad = float(np.median(np.abs(ref_pixels - iris_median)))
        sigma_rob = float(np.clip(1.4826 * iris_mad, 6.0, 20.0))
    else:
        iris_median = float(np.median(strip_f))
        sigma_rob = 12.0

    # Soglie adattive selettive rispetto al tessuto irideo pulito
    bright_thresh = min(iris_median + max(3.2 * sigma_rob, 26.0), 224.0)
    dark_thresh = max(iris_median - max(3.0 * sigma_rob, 24.0), 20.0)

    # 5.4 Palpebra/sclera chiara con wrap circolare lungo theta (senza riempimento
    #     verticale incontrollato che può oscurare intere colonne fino a r = 0)
    pad = 6
    bright_raw = (strip_f > bright_thresh).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    b_pad = np.pad(bright_raw, ((0, 0), (pad, pad)), mode="wrap")
    b_pad = cv2.morphologyEx(b_pad, cv2.MORPH_OPEN, k_open)
    b_pad = cv2.morphologyEx(b_pad, cv2.MORPH_CLOSE, k_close)
    bright_clean = b_pad[:, pad:-pad]

    # Riempie solo i piccoli buchi interni alle regioni chiare della palpebra,
    # lasciando intatto tutto lo sfondo connesso al bordo pupillare (r = 0)
    inv = (bright_clean == 0).astype(np.uint8)
    _, inv_lbl = cv2.connectedComponents(inv)
    top_bg_labels = set(np.unique(inv_lbl[:2, :])) - {0}
    internal_holes = (inv > 0) & (~np.isin(inv_lbl, list(top_bg_labels)))
    eyelid_mask = (bright_clean > 0) | internal_holes

    # Mantiene solo regioni chiare connesse al bordo esterno (limbus, ultime 3 righe);
    # eventuali riflessi speculari interni sono già coperti da refl_polar
    n_ey, ey_lbl, ey_stats, _ = cv2.connectedComponentsWithStats(eyelid_mask.astype(np.uint8))
    touch_bottom = set(np.unique(ey_lbl[-3:, :])) - {0}
    eyelid_clean = np.zeros_like(eyelid_mask, dtype=bool)
    for lbl in range(1, n_ey):
        if lbl in touch_bottom and ey_stats[lbl, cv2.CC_STAT_AREA] >= 25:
            eyelid_clean |= (ey_lbl == lbl)

    # 5.5 Ciglia scure: rilevamento diretto + piccola dilatazione 3x3 (wrap circolare),
    #     preservando il tessuto irideo pulito visibile tra una ciglia e l'altra
    dark_raw = (strip_f < dark_thresh).astype(np.uint8)
    d_pad = np.pad(dark_raw, ((0, 0), (pad, pad)), mode="wrap")
    d_pad = cv2.morphologyEx(d_pad, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    d_pad = cv2.dilate(d_pad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    eyelash_mask = (d_pad[:, pad:-pad] > 0)

    # Maschera binaria finale allineata alle slide:
    #   0 (NERO)   = ROI (tessuto irideo valido)
    #   1 (BIANCO) = NON-ROI (palpebre, ciglia, riflessi, fuori bordo)
    noise_mask = (eyelid_clean | eyelash_mask | refl_polar | out_of_bounds).astype(np.uint8)

    return normalized_enhanced, noise_mask


# ==============================================================================
# 5. VISUALIZZAZIONE DIAGNOSTICA E ESECUZIONE PIPELINE COMPLETA
# ==============================================================================
def save_debug_visualization(
    gray_img: np.ndarray,
    pupil: tuple[float, float, float],
    iris: tuple[float, float, float],
    norm_strip: np.ndarray,
    valid_mask: np.ndarray,
    save_path: Path,
):
    """
    Salva un'immagine composita per verificare visivamente la qualità della
    segmentazione (cerchi sovrapposti) e della normalizzazione polare + maschera.
    """
    vis_eye = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    xp, yp, rp = [int(round(v)) for v in pupil]
    xi, yi, ri = [int(round(v)) for v in iris]

    # Disegna in verde il contorno della pupilla e in rosso il contorno del limbus
    cv2.circle(vis_eye, (xp, yp), rp, (0, 255, 0), 2)
    cv2.circle(vis_eye, (xp, yp), 2, (0, 255, 0), -1)
    cv2.circle(vis_eye, (xi, yi), ri, (0, 0, 255), 2)

    # Ridimensioniamo la striscia normalizzata e la maschera alla stessa larghezza
    # dell'immagine originale per impilarle verticalmente in un'unica figura
    target_w = vis_eye.shape[1]
    strip_resized = cv2.resize(norm_strip, (target_w, 64), interpolation=cv2.INTER_NEAREST)
    mask_resized = cv2.resize(valid_mask * 255, (target_w, 64), interpolation=cv2.INTER_NEAREST)

    strip_bgr = cv2.cvtColor(strip_resized, cv2.COLOR_GRAY2BGR)
    mask_bgr = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)

    combined = np.vstack([vis_eye, strip_bgr, mask_bgr])
    cv2.imwrite(str(save_path), combined)


def run_pipeline(dataset_key: str = "casia", min_roi_ratio: float | None = None):
    ds = DATASETS[dataset_key]
    cfg = dict(CONFIG)
    cfg["dataset_dir"] = ds["dataset_dir"]
    cfg["output_dir"] = ds["output_dir"]
    if min_roi_ratio is not None:
        cfg["min_valid_roi_ratio"] = float(min_roi_ratio)

    out_dir = Path(cfg["output_dir"])
    debug_dir = out_dir / "debug_visualizations"
    tensors_dir = out_dir / "normalized_tensors"
    debug_dir.mkdir(parents=True, exist_ok=True)
    tensors_dir.mkdir(parents=True, exist_ok=True)

    # Pulizia vecchi tensori / debug per evitare file residui tra esecuzioni
    for old_npz in tensors_dir.glob("*.npz"):
        old_npz.unlink()
    for old_png in debug_dir.glob("*.png"):
        old_png.unlink()

    tag = f"[{ds['name']}]"
    print(f"{tag} [1/3] Indicizzazione dataset e split Closed-Set (Gallery/Probe)...")
    split = build_closed_set_split(
        dataset_dir=cfg["dataset_dir"],
        gallery_per_class=cfg["gallery_samples_per_class"],
        min_samples=cfg["min_samples_per_class"],
        seed=cfg["random_seed"],
    )
    print(
        f"{tag}       Classi (occhi) attive: {split['total_classes']} (scartate <{cfg['min_samples_per_class']} img: {split['skipped_classes']}) | "
        f"Gallery: {split['gallery_count']} img | Probe: {split['probe_count']} img"
    )

    # Elaboriamo Gallery (FTE) e Probe (FTA) mantenendo statistiche separate
    segmented_by_class = {}
    subset_stats = {
        "gallery": {"total": 0, "success": 0, "failed": 0, "failure_reasons": {}},
        "probe": {"total": 0, "success": 0, "failed": 0, "failure_reasons": {}},
    }
    debug_saved = 0
    roi_thresh = cfg["min_valid_roi_ratio"]

    print(f"{tag} [2/3] Segmentazione + Normalizzazione Rubber Sheet (min ROI={roi_thresh:.2f})...")
    for subset_name in ["gallery", "probe"]:
        st = subset_stats[subset_name]
        for item in split[subset_name]:
            st["total"] += 1
            img_path = Path(item["image_path"])
            class_id = item["class_id"]

            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                st["failed"] += 1
                st["failure_reasons"]["Errore lettura file"] = (
                    st["failure_reasons"].get("Errore lettura file", 0) + 1
                )
                continue

            seg = segment_iris(gray, use_posterization=cfg["use_isis_posterization"])
            if not seg["success"]:
                st["failed"] += 1
                reason = seg["reason"]
                st["failure_reasons"][reason] = st["failure_reasons"].get(reason, 0) + 1
                continue

            norm_strip, valid_mask = normalize_iris_rubber_sheet(
                gray_img=gray,
                pupil=seg["pupil"],
                iris=seg["iris"],
                reflection_mask=seg["reflection_mask"],
                norm_h=cfg["norm_height"],
                norm_w=cfg["norm_width"],
            )

            # Controllo qualità minimo: area ROI iridea visibile (mask == 0)
            roi_ratio = float(np.mean(valid_mask == 0))
            if roi_thresh > 0.0 and roi_ratio < roi_thresh:
                st["failed"] += 1
                reason = f"Qualità insufficiente: ROI visibile < {int(round(roi_thresh * 100))}%"
                st["failure_reasons"][reason] = st["failure_reasons"].get(reason, 0) + 1
                continue

            st["success"] += 1

            segmented_by_class.setdefault(class_id, []).append({
                "initial_subset": subset_name,
                "class_id": class_id,
                "source_image": img_path.as_posix(),
                "img_stem": img_path.stem,
                "norm_strip": norm_strip,
                "valid_mask": valid_mask,
                "roi_ratio": roi_ratio,
                "pupil": seg["pupil"],
                "iris": seg["iris"],
                "gray": gray,
            })

    # Riparazione deterministica Closed-Set post-segmentazione
    gallery_target = cfg["gallery_samples_per_class"]
    min_valid_samples = cfg["min_samples_per_class"]
    processed_manifest = {"gallery": [], "probe": []}
    repaired_classes = 0
    dropped_post_seg_classes = 0

    for class_id in sorted(segmented_by_class.keys()):
        samples = segmented_by_class[class_id]
        if len(samples) < min_valid_samples:
            dropped_post_seg_classes += 1
            continue

        g_samples = [s for s in samples if s["initial_subset"] == "gallery"]
        p_samples = [s for s in samples if s["initial_subset"] == "probe"]

        if len(g_samples) < gallery_target:
            needed = gallery_target - len(g_samples)
            g_samples.extend(p_samples[:needed])
            p_samples = p_samples[needed:]
            repaired_classes += 1

        for final_subset, group in [("gallery", g_samples), ("probe", p_samples)]:
            for rec in group:
                tensor_filename = f"{final_subset}_{class_id}_{rec['img_stem']}.npz"
                tensor_path = tensors_dir / tensor_filename
                np.savez_compressed(tensor_path, iris_norm=rec["norm_strip"], mask=rec["valid_mask"])

                processed_manifest[final_subset].append({
                    "class_id": class_id,
                    "source_image": rec["source_image"],
                    "tensor_path": tensor_path.as_posix(),
                    "roi_ratio": round(rec["roi_ratio"], 4),
                    "pupil": rec["pupil"],
                    "iris": rec["iris"],
                })

                if debug_saved < cfg["num_debug_images"]:
                    dbg_path = debug_dir / f"debug_{debug_saved:02d}_{class_id}_{rec['img_stem']}.png"
                    save_debug_visualization(
                        rec["gray"], rec["pupil"], rec["iris"],
                        rec["norm_strip"], rec["valid_mask"], dbg_path,
                    )
                    debug_saved += 1

    g_st, p_st = subset_stats["gallery"], subset_stats["probe"]
    total_processed = g_st["total"] + p_st["total"]
    total_success = g_st["success"] + p_st["success"]
    total_failed = g_st["failed"] + p_st["failed"]

    fte_rate = (g_st["failed"] / g_st["total"]) * 100.0 if g_st["total"] > 0 else 0.0
    fta_rate = (p_st["failed"] / p_st["total"]) * 100.0 if p_st["total"] > 0 else 0.0
    overall_fail_rate = (total_failed / total_processed) * 100.0 if total_processed > 0 else 0.0

    combined_reasons = {}
    for src in (g_st["failure_reasons"], p_st["failure_reasons"]):
        for k, v in src.items():
            combined_reasons[k] = combined_reasons.get(k, 0) + v

    summary = {
        "dataset": ds["name"],
        "config": cfg,
        "statistics": {
            "total_processed": total_processed,
            "successful_segmentations": total_success,
            "failed_segmentations": total_failed,
            "failure_rate_percent": round(overall_fail_rate, 2),
            "fte_gallery": {
                "total": g_st["total"],
                "success": g_st["success"],
                "failed": g_st["failed"],
                "fte_percent": round(fte_rate, 2),
                "failure_breakdown": g_st["failure_reasons"],
            },
            "fta_probe": {
                "total": p_st["total"],
                "success": p_st["success"],
                "failed": p_st["failed"],
                "fta_percent": round(fta_rate, 2),
                "failure_breakdown": p_st["failure_reasons"],
            },
            "closed_set_post_seg": {
                "active_classes": len({x["class_id"] for x in processed_manifest["gallery"]}),
                "repaired_classes_from_probe": repaired_classes,
                "dropped_classes_insufficient_valid": dropped_post_seg_classes,
                "final_gallery_count": len(processed_manifest["gallery"]),
                "final_probe_count": len(processed_manifest["probe"]),
            },
            "failure_breakdown": combined_reasons,
        },
        "data": processed_manifest,
    }

    manifest_path = out_dir / "processed_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"{tag} [3/3] Completato!")
    print(f"{tag}       Segmentazioni riuscite: {total_success}/{total_processed} (Failure totale: {overall_fail_rate:.2f}%)")
    print(f"{tag}       FTE (Gallery):          {fte_rate:.2f}% ({g_st['failed']}/{g_st['total']})")
    print(f"{tag}       FTA (Probe):            {fta_rate:.2f}% ({p_st['failed']}/{p_st['total']})")
    print(
        f"{tag}       Closed-Set finale:      {summary['statistics']['closed_set_post_seg']['active_classes']} classi | "
        f"Gallery: {len(processed_manifest['gallery'])} | Probe: {len(processed_manifest['probe'])}"
    )
    if combined_reasons:
        print(f"{tag}       Cause fallimento:       {combined_reasons}")
    print(f"{tag}       Manifest salvato in:    {manifest_path}")
    return summary["statistics"]


def _run_worker(args: tuple[str, float]):
    key, min_roi = args
    return key, run_pipeline(key, min_roi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1: Segmentazione e normalizzazione (CASIA & MMU in parallelo)")
    parser.add_argument("--dataset", choices=["all", "casia", "mmu"], default="all")
    parser.add_argument("--min-roi", type=float, default=CONFIG["min_valid_roi_ratio"],
                        help="Soglia minima di iride visibile (mask==0), 0.0 per disattivare")
    args = parser.parse_args()

    keys = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    if len(keys) == 1:
        run_pipeline(keys[0], args.min_roi)
    else:
        with ProcessPoolExecutor(max_workers=len(keys)) as ex:
            list(ex.map(_run_worker, [(k, args.min_roi) for k in keys]))