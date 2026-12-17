import os
import re
import json
import random
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates


# ==============================================================================
# 1. CONFIGURAZIONE GLOBALE DEL PROGETTO
# ==============================================================================
CONFIG = {
    # Percorso alla cartella contenente le immagini estratte di CASIA-Iris-Interval
    "dataset_dir": "data/casia_iris_interval",
    # Cartella di output dove salveremo manifest JSON, tensori normalizzati e immagini di debug
    "output_dir": "output_step1",
    # Numero di immagini per ciascun occhio da inserire nella GALLERY (enrollment).
    # Tutte le restanti immagini dello stesso occhio andranno nel PROBE set (test).
    "gallery_samples_per_class": 2,
    # Numero minimo di immagini totali richieste affinché un occhio venga incluso
    # (es. 2 gallery + almeno 1 probe = 3)
    "min_samples_per_class": 3,
    # Seed fisso per garantire che lo split Gallery/Probe sia 100% riproducibile
    "random_seed": 42,
    # Dimensioni della striscia iridea normalizzata (Rubber Sheet Model di Daugman):
    # - norm_height (R): risoluzione radiale (dal bordo pupillare al limbus)
    # - norm_width (Theta): risoluzione angolare (da 0 a 2*pi radianti)
    "norm_height": 64,
    "norm_width": 256,
    # Numero di immagini campione per cui salvare il grafico diagnostico PNG
    "num_debug_images": 15,
    # Attiva/disattiva la posterizzazione ispirata all'algoritmo ISIS (Lezione 10)
    # prima della ricerca dei cerchi (utile per sopprimere il rumore delle ciglia)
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
        class_to_files.setdefault(class_id, []).append(str(img_path))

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

    # Opzionale: posterizzazione ISIS per semplificare le regioni omogenee
    proc_img = posterize_image(denoised, levels=8) if use_posterization else denoised

    # --------------------------------------------------------------------------
    # FASE A: LOCALIZZAZIONE DELLA PUPILLA (Cerchio interno)
    # --------------------------------------------------------------------------
    # Nelle immagini NIR (come CASIA), la pupilla assorbe la radiazione infrarossa
    # risultando la regione più scura dell'immagine.
    # Calcoliamo il 12° percentile delle intensità per adattarci automaticamente
    # alla luminosità del singolo frame.
    dark_thresh = np.percentile(denoised, 12)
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
    # Il contrasto tra iride e sclera è più debole rispetto a quello della pupilla
    # e i bordi superiore/inferiore sono spesso coperti dalle palpebre.
    # Applichiamo un filtro bilaterale per preservare il gradiente del limbus
    # levigando al contempo la texture trabecolare interna dell'iride.
    iris_smooth = cv2.bilateralFilter(proc_img, d=9, sigmaColor=50, sigmaSpace=50)

    # Vincoli fisiologici sul raggio dell'iride rispetto al raggio pupillare rilevato
    min_iris_r = max(int(rp * 1.55), int(min(h, w) * 0.22))
    max_iris_r = min(int(rp * 4.20), int(min(h, w) * 0.48))

    if min_iris_r >= max_iris_r:
        return {"success": False, "reason": "Vincoli raggio iride incoerenti"}

    iris_circles = cv2.HoughCircles(
        iris_smooth,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=w // 2,
        param1=70,
        param2=22,
        minRadius=min_iris_r,
        maxRadius=max_iris_r,
    )

    if iris_circles is None:
        return {"success": False, "reason": "Limbus non rilevato da HoughCircles"}

    # Filtriamo i cerchi candidati dell'iride imponendo che il centro dell'iride
    # non disti più di 18 pixel dal centro della pupilla (i due cerchi non sono
    # perfettamente concentrici, ma il loro scostamento fisiologico è limitato)
    valid_iris = [
        c for c in iris_circles[0]
        if np.hypot(c[0] - xp, c[1] - yp) <= 18.0 and c[2] > (rp + 14.0)
    ]

    if not valid_iris:
        return {"success": False, "reason": "Nessun cerchio limbus coerente con la pupilla"}

    # Scegliamo il candidato con centro più vicino a quello della pupilla
    best_iris = min(valid_iris, key=lambda c: np.hypot(c[0] - xp, c[1] - yp))
    xi, yi, ri = float(best_iris[0]), float(best_iris[1]), float(best_iris[2])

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

    # 5.3 Stima robusta della luminosità dell'iride pulita usando la fascia interna
    #     vicino alla pupilla (r ∈ [8%, 35%]), quasi mai coperta dalle palpebre
    r_start, r_end = int(norm_h * 0.08), int(norm_h * 0.35)
    safe_band = normalized_strip[r_start:r_end, :]
    safe_valid = safe_band[~(refl_polar[r_start:r_end, :] | out_of_bounds[r_start:r_end, :])]

    if safe_valid.size > 0:
        iris_median = float(np.median(safe_valid))
        iris_mad = float(np.median(np.abs(safe_valid.astype(np.float32) - iris_median)))
        sigma_rob = float(np.clip(1.4826 * iris_mad, 8.0, 22.0))
    else:
        iris_median = float(np.median(normalized_strip))
        sigma_rob = 15.0

    # Ciglia scure (molto più scure della mediana dell'iride)
    dark_eyelashes = normalized_strip < (iris_median - 2.2 * sigma_rob)

    # Pelle della palpebra / sclera chiara (più chiara del tessuto irideo in NIR)
    bright_eyelid = normalized_strip > min(iris_median + 2.2 * sigma_rob, 230.0)

    # 5.4 Fusione morfologica (ciglia + pelle palpebra) e riempimento pieno fino al fondo (r = 1)
    raw_occlusion = (dark_eyelashes | bright_eyelid | out_of_bounds).astype(np.uint8)

    # Rimuove puntini isolati di texture iridea
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_occlusion = cv2.morphologyEx(raw_occlusion, cv2.MORPH_OPEN, k_open)

    # Chiude gli spazi vuoti tra le singole ciglia fondendole con la palpebra
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed_occlusion = cv2.morphologyEx(clean_occlusion, cv2.MORPH_CLOSE, k_close)

    # Trova le regioni occluse che toccano il bordo inferiore (limbus) e le riempie
    # completamente verso il basso per non lasciare "buchi" di palpebra dentro la maschera
    num_labels, labels = cv2.connectedComponents(closed_occlusion)
    filled_eyelids = np.zeros_like(closed_occlusion, dtype=bool)
    bottom_labels = set(np.unique(labels[-3:, :])) - {0}

    for lbl in bottom_labels:
        comp_mask = (labels == lbl)
        if np.sum(comp_mask) < 30:
            continue
        cols_with_comp = np.where(np.any(comp_mask, axis=0))[0]
        for col in cols_with_comp:
            top_row = int(np.argmax(comp_mask[:, col]))
            filled_eyelids[top_row:, col] = True

    # Maschera binaria finale allineata alle slide:
    #   0 (NERO)   = ROI (tessuto irideo valido)
    #   1 (BIANCO) = NON-ROI (palpebre piene, ciglia, riflessi, fuori bordo)
    noise_mask = (filled_eyelids | (closed_occlusion > 0) | refl_polar | out_of_bounds).astype(np.uint8)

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


def run_pipeline():
    out_dir = Path(CONFIG["output_dir"])
    debug_dir = out_dir / "debug_visualizations"
    tensors_dir = out_dir / "normalized_tensors"
    debug_dir.mkdir(parents=True, exist_ok=True)
    tensors_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Indicizzazione dataset CASIA e creazione split Closed-Set (Gallery/Probe)...")
    split = build_closed_set_split(
        dataset_dir="data/CASIA-Iris-Interval",
        gallery_per_class=CONFIG["gallery_samples_per_class"],
        min_samples=CONFIG["min_samples_per_class"],
        seed=CONFIG["random_seed"],
    )
    print(
        f"      Classi (occhi) attive: {split['total_classes']} | "
        f"Gallery: {split['gallery_count']} img | Probe: {split['probe_count']} img"
    )

    # Elaboriamo sia Gallery che Probe salvando i tensori pronti per la Feature Extraction
    processed_manifest = {"gallery": [], "probe": []}
    stats = {"total": 0, "success": 0, "failed": 0, "failure_reasons": {}}
    debug_saved = 0

    print("[2/3] Esecuzione Segmentazione + Normalizzazione Rubber Sheet...")
    for subset_name in ["gallery", "probe"]:
        for idx, item in enumerate(split[subset_name]):
            stats["total"] += 1
            img_path = Path(item["image_path"])
            class_id = item["class_id"]

            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                stats["failed"] += 1
                stats["failure_reasons"]["Errore lettura file"] = (
                    stats["failure_reasons"].get("Errore lettura file", 0) + 1
                )
                continue

            seg = segment_iris(gray, use_posterization=CONFIG["use_isis_posterization"])
            if not seg["success"]:
                stats["failed"] += 1
                reason = seg["reason"]
                stats["failure_reasons"][reason] = stats["failure_reasons"].get(reason, 0) + 1
                continue

            norm_strip, valid_mask = normalize_iris_rubber_sheet(
                gray_img=gray,
                pupil=seg["pupil"],
                iris=seg["iris"],
                reflection_mask=seg["reflection_mask"],
                norm_h=CONFIG["norm_height"],
                norm_w=CONFIG["norm_width"],
            )

            # Salviamo la striscia normalizzata e la relativa maschera di occlusione in formato .npz
            tensor_filename = f"{subset_name}_{class_id}_{img_path.stem}.npz"
            tensor_path = tensors_dir / tensor_filename
            np.savez_compressed(tensor_path, iris_norm=norm_strip, mask=valid_mask)

            processed_manifest[subset_name].append({
                "class_id": class_id,
                "source_image": str(img_path),
                "tensor_path": str(tensor_path),
                "pupil": seg["pupil"],
                "iris": seg["iris"],
            })
            stats["success"] += 1

            # Salviamo alcune immagini di debug per ispezione visiva
            if debug_saved < CONFIG["num_debug_images"]:
                dbg_path = debug_dir / f"debug_{debug_saved:02d}_{class_id}_{img_path.stem}.png"
                save_debug_visualization(
                    gray, seg["pupil"], seg["iris"], norm_strip, valid_mask, dbg_path
                )
                debug_saved += 1

    # Salviamo il manifest finale con tutti i metadati e il tasso di fallimento (FTE/FTA)
    fte_rate = (stats["failed"] / stats["total"]) * 100.0 if stats["total"] > 0 else 0.0
    summary = {
        "config": CONFIG,
        "statistics": {
            "total_processed": stats["total"],
            "successful_segmentations": stats["success"],
            "failed_segmentations": stats["failed"],
            "failure_rate_percent": round(fte_rate, 2),
            "failure_breakdown": stats["failure_reasons"],
        },
        "data": processed_manifest,
    }

    manifest_path = out_dir / "processed_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[3/3] Completato!")
    print(f"      Segmentazioni riuscite: {stats['success']}/{stats['total']} (Failure rate: {fte_rate:.2f}%)")
    print(f"      Manifest salvato in:    {manifest_path}")
    print(f"      Immagini di debug in:   {debug_dir}")


if __name__ == "__main__":
    run_pipeline()