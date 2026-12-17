import json
from pathlib import Path
import numpy as np


# ==============================================================================
# 1. CONFIGURAZIONE STEP 2 (FEATURE EXTRACTION & MATCHING)
# ==============================================================================
CONFIG = {
    "manifest_path": "output_step1/processed_manifest.json",
    "output_dir": "output_step2",
    # Modalità di partizionamento LBP (Lezione 10 - Partitioned LBP):
    # - "horizontal": bande orizzontali (anatomicamente significative)
    # - "vertical":   bande verticali (settori angolari dell'iride)
    # - "grid":       griglia 2D (n_rows x n_cols blocchi)
    "partition_mode": "grid",
    "n_rows": 4,   # Usato se mode è "horizontal" o "grid"
    "n_cols": 8,   # Usato se mode è "vertical" o "grid"
    # Numero di bin per l'istogramma LBP (256 per LBP standard a 8 bit)
    # Usando 32 bin raggruppati si ottiene un vettore più compatto e robusto al rumore
    "hist_bins": 32,
}


# ==============================================================================
# 2. CALCOLO LBP (LOCAL BINARY PATTERN) PURO IN NUMPY
# ==============================================================================
def compute_lbp_map(gray: np.ndarray) -> np.ndarray:
    """
    Calcola la mappa LBP standard (8 vicini, raggio 1 pixel) in modo completamente
    vettorializzato con NumPy.
    Ogni pixel viene confrontato con i suoi 8 vicini in senso orario:
    se vicino >= pixel centrale -> bit = 1, altrimenti 0.
    Restituisce una matrice di interi in [0, 255] con stessa shape di gray.
    """
    h, w = gray.shape
    center = gray[1:h-1, 1:w-1]

    # Estrazione dei 8 vicini (pesi 1, 2, 4, 8, 16, 32, 64, 128)
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    neighbors = [
        (gray[0:h-2, 0:w-2], 1),    # top-left
        (gray[0:h-2, 1:w-1], 2),    # top
        (gray[0:h-2, 2:w],   4),    # top-right
        (gray[1:h-1, 2:w],   8),    # right
        (gray[2:h,   2:w],   16),   # bottom-right
        (gray[2:h,   1:w-1], 32),   # bottom
        (gray[2:h,   0:w-2], 64),   # bottom-left
        (gray[1:h-1, 0:w-2], 128),  # left
    ]

    for neighbor, weight in neighbors:
        lbp |= ((neighbor >= center).astype(np.uint8) * weight)

    # Aggiungiamo un bordo di 1 pixel per mantenere la shape originale (h, w)
    lbp_padded = np.pad(lbp, pad_width=1, mode="edge")
    return lbp_padded


# ==============================================================================
# 3. ESTRAZIONE DEL CODICE (PARTITIONED LBP HISTOGRAMS + MASCHERA)
# ==============================================================================
def extract_partitioned_lbp(
    iris_norm: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "grid",
    n_rows: int = 4,
    n_cols: int = 8,
    bins: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide la striscia normalizzata in blocchi/bande e calcola l'istogramma LBP
    normalizzato per ciascuna regione utilizzando SOLO i pixel validi (mask == 1).

    Restituisce:
      - feature_vector: vettore 1D concatenazione di tutti gli istogrammi
      - block_valid_ratio: frazione di pixel validi in ogni blocco (peso di affidabilità)
    """
    lbp_map = compute_lbp_map(iris_norm)
    h, w = lbp_map.shape

    if mode == "horizontal":
        rows, cols = n_rows, 1
    elif mode == "vertical":
        rows, cols = 1, n_cols
    else:  # "grid"
        rows, cols = n_rows, n_cols

    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)

    histograms = []
    valid_ratios = []

    for r_idx in range(rows):
        r0, r1 = row_edges[r_idx], row_edges[r_idx + 1]
        for c_idx in range(cols):
            c0, c1 = col_edges[c_idx], col_edges[c_idx + 1]

            patch_lbp = lbp_map[r0:r1, c0:c1]
            # Convenzione slide prof: 0 = ROI (pixel valido), 1 = Non-ROI (occlusione/rumore)
            patch_mask = (valid_mask[r0:r1, c0:c1] == 0)

            valid_pixels = patch_lbp[patch_mask]
            ratio = valid_pixels.size / float(patch_lbp.size) if patch_lbp.size > 0 else 0.0
            valid_ratios.append(ratio)

            if valid_pixels.size > 0:
                hist, _ = np.histogram(valid_pixels, bins=bins, range=(0, 256))
                hist = hist.astype(np.float32)
                # Normalizzazione L1 per rendere l'istogramma invariante al numero di pixel validi
                hist /= (hist.sum() + 1e-8)
            else:
                hist = np.zeros(bins, dtype=np.float32)

            histograms.append(hist)

    feature_vector = np.concatenate(histograms, axis=0)
    block_valid_ratio = np.array(valid_ratios, dtype=np.float32)
    return feature_vector, block_valid_ratio


# ==============================================================================
# 4. CALCOLO DELLA MATRICE DELLE DISTANZE (CHI-QUADRO)
# ==============================================================================
def compute_chi_square_distance_matrix(
    probe_feats: np.ndarray,
    gallery_feats: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """
    Calcola la matrice delle distanze M (N_probe x N_gallery) usando la distanza
    Chi-quadro:  d(P, G) = sum( (P - G)^2 / (P + G + eps) )

    L'elaborazione a batch evita picchi di memoria su dataset con migliaia di campioni.
    """
    n_probe = probe_feats.shape[0]
    n_gallery = gallery_feats.shape[0]
    dist_matrix = np.zeros((n_probe, n_gallery), dtype=np.float32)
    eps = 1e-8

    for start in range(0, n_probe, batch_size):
        end = min(start + batch_size, n_probe)
        p_batch = probe_feats[start:end, None, :]     # (B, 1, D)
        g_all = gallery_feats[None, :, :]             # (1, N_gallery, D)

        diff_sq = (p_batch - g_all) ** 2
        denom = p_batch + g_all + eps
        dist_matrix[start:end, :] = np.sum(diff_sq / denom, axis=2)

    return dist_matrix


# ==============================================================================
# 5. ESECUZIONE PIPELINE STEP 2
# ==============================================================================
def run_step2():
    manifest_path = Path(CONFIG["manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest dello Step 1 non trovato in {manifest_path.resolve()}. "
            "Esegui prima step1_prepare_and_segment.py."
        )

    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    gallery_items = manifest["data"]["gallery"]
    probe_items = manifest["data"]["probe"]

    print(
        f"[1/3] Estrazione feature Partitioned LBP "
        f"(mode={CONFIG['partition_mode']}, {CONFIG['n_rows']}x{CONFIG['n_cols']}, "
        f"bins={CONFIG['hist_bins']})..."
    )

    def extract_subset(items: list[dict]) -> tuple[np.ndarray, list[str], list[str]]:
        feats = []
        labels = []
        sources = []
        for item in items:
            data = np.load(item["tensor_path"])
            iris_norm = data["iris_norm"]
            mask = data["mask"]

            vec, _ = extract_partitioned_lbp(
                iris_norm=iris_norm,
                valid_mask=mask,
                mode=CONFIG["partition_mode"],
                n_rows=CONFIG["n_rows"],
                n_cols=CONFIG["n_cols"],
                bins=CONFIG["hist_bins"],
            )
            feats.append(vec)
            labels.append(item["class_id"])
            sources.append(item["source_image"])
        return np.vstack(feats), labels, sources

    gallery_feats, gallery_labels, gallery_sources = extract_subset(gallery_items)
    probe_feats, probe_labels, probe_sources = extract_subset(probe_items)

    print(
        f"      Gallery: {gallery_feats.shape[0]} template x {gallery_feats.shape[1]} feature\n"
        f"      Probe:   {probe_feats.shape[0]} query    x {probe_feats.shape[1]} feature"
    )

    # Filtro di sicurezza Closed-Set: verifichiamo che ogni probe abbia almeno
    # un template corrispondente nella Gallery sopravvissuta allo Step 1
    gallery_label_set = set(gallery_labels)
    valid_probe_idx = [i for i, lbl in enumerate(probe_labels) if lbl in gallery_label_set]
    dropped_probes = len(probe_labels) - len(valid_probe_idx)
    if dropped_probes > 0:
        print(
            f"      [NOTA] Esclusi {dropped_probes} probe la cui classe non ha più "
            "template in Gallery dopo i fallimenti di segmentazione dello Step 1."
        )
        probe_feats = probe_feats[valid_probe_idx]
        probe_labels = [probe_labels[i] for i in valid_probe_idx]
        probe_sources = [probe_sources[i] for i in valid_probe_idx]

    print("[2/3] Calcolo della matrice delle distanze Chi-quadro (Probe vs Gallery)...")
    dist_matrix = compute_chi_square_distance_matrix(probe_feats, gallery_feats)

    # Salvataggio della matrice delle distanze e delle etichette per lo Step 3
    out_file = out_dir / "distance_matrix.npz"
    np.savez_compressed(
        out_file,
        distance_matrix=dist_matrix,
        probe_labels=np.array(probe_labels),
        gallery_labels=np.array(gallery_labels),
        probe_sources=np.array(probe_sources),
        gallery_sources=np.array(gallery_sources),
    )

    # Calcolo rapido del Rank-1 Recognition Rate (anteprima prima dello Step 3 completo)
    nearest_idx = np.argmin(dist_matrix, axis=1)
    correct_rank1 = sum(
        1 for p_i, g_i in enumerate(nearest_idx)
        if probe_labels[p_i] == gallery_labels[g_i]
    )
    rr_rank1 = (correct_rank1 / len(probe_labels)) * 100.0 if probe_labels else 0.0

    print("[3/3] Completato!")
    print(f"      Matrice distanze salvata in: {out_file} (shape: {dist_matrix.shape})")
    print(f"      Anteprima Rank-1 Recognition Rate (Closed-Set): {rr_rank1:.2f}% ({correct_rank1}/{len(probe_labels)})")


if __name__ == "__main__":
    run_step2()