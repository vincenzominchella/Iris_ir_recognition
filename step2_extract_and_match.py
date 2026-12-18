import json
from pathlib import Path
import numpy as np


# ==============================================================================
# 1. CONFIGURAZIONE STEP 2 (FEATURE EXTRACTION & MATCHING)
# ==============================================================================
CONFIG = {
    "manifest_path": "output_step1/processed_manifest.json",
    "output_dir": "output_step2",
    # Configurazione Partitioned LBP (Lezione 10 - Partitioned LBP)
    "partition_mode": "grid",
    "n_rows": 4,
    "n_cols": 16,
    "hist_bins": 32,
    # Soglia minima di pixel ROI validi in un blocco (sotto questa soglia il blocco
    # viene considerato occluso e pesato a 0 nel matching Chi-quadro)
    "min_block_valid_ratio": 0.20,
    # Configurazione 1D Log-Gabor IrisCode (Daugman/Masek)
    "gabor_row_step": 4,      # 64 / 4 = 16 bande radiali
    "gabor_col_step": 2,      # 256 / 2 = 128 campioni angolari -> 4096 bit
    "gabor_wavelength": 16.0,
    "gabor_sigma_on_f": 0.55,
    "gabor_max_shift": 4,     # Compensazione rotazione +-4 step (+-5.6 gradi)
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

    # Estrazione degli 8 vicini (pesi 1, 2, 4, 8, 16, 32, 64, 128)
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

    lbp_padded = np.pad(lbp, pad_width=1, mode="edge")
    return lbp_padded


# ==============================================================================
# 3. ESTRAZIONE DEL CODICE: PARTITIONED LBP + MASCHERA
# ==============================================================================
def extract_partitioned_lbp(
    iris_norm: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "grid",
    n_rows: int = 4,
    n_cols: int = 16,
    bins: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide la striscia normalizzata in blocchi/bande e calcola l'istogramma LBP
    normalizzato per ciascuna regione utilizzando SOLO i pixel validi (mask == 0).

    Restituisce:
      - block_histograms: matrice (n_blocks, bins) con l'istogramma di ciascun blocco
      - block_valid_ratio: vettore (n_blocks,) con la frazione di pixel validi per blocco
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
                hist /= (hist.sum() + 1e-8)
            else:
                hist = np.zeros(bins, dtype=np.float32)

            histograms.append(hist)

    return np.stack(histograms, axis=0), np.array(valid_ratios, dtype=np.float32)


def compute_weighted_chi_square_distance_matrix(
    probe_blocks: np.ndarray,
    probe_weights: np.ndarray,
    gallery_blocks: np.ndarray,
    gallery_weights: np.ndarray,
    min_valid_ratio: float = 0.20,
    batch_size: int = 128,
) -> np.ndarray:
    """
    Calcola la matrice delle distanze Chi-quadro PESATA sui blocchi validi.
    I blocchi occlusi (valid_ratio < min_valid_ratio) ricevono peso 0 così da
    non generare falsi match tra due iridi con palpebre chiuse nella stessa zona.
    """
    n_probe = probe_blocks.shape[0]
    n_gallery = gallery_blocks.shape[0]
    dist_matrix = np.zeros((n_probe, n_gallery), dtype=np.float32)
    eps = 1e-8

    pw_eff = np.where(probe_weights >= min_valid_ratio, probe_weights, 0.0)
    gw_eff = np.where(gallery_weights >= min_valid_ratio, gallery_weights, 0.0)

    for start in range(0, n_probe, batch_size):
        end = min(start + batch_size, n_probe)
        p_b = probe_blocks[start:end, None, :, :]   # (B_sz, 1, N_blk, bins)
        g_all = gallery_blocks[None, :, :, :]       # (1, N_gal, N_blk, bins)

        chi_per_blk = np.sum(((p_b - g_all) ** 2) / (p_b + g_all + eps), axis=3)
        w_joint = pw_eff[start:end, None, :] * gw_eff[None, :, :]
        w_sum = np.sum(w_joint, axis=2)

        dist_matrix[start:end, :] = np.where(
            w_sum > 1e-6,
            np.sum(chi_per_blk * w_joint, axis=2) / (w_sum + eps),
            2.0,
        )

    return dist_matrix


# ==============================================================================
# 4. ESTRAZIONE DEL CODICE: 1D LOG-GABOR IRISCODE + HAMMING DISTANCE MASCHERATA
# ==============================================================================
def extract_log_gabor_iriscode(
    iris_norm: np.ndarray,
    valid_mask: np.ndarray,
    row_step: int = 4,
    col_step: int = 2,
    wavelength: float = 16.0,
    sigma_on_f: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Codifica l'iride normalizzata tramite filtro 1D Log-Gabor lungo l'asse angolare
    (quantizzazione di fase in 2 bit per punto: Re >= 0, Im >= 0), producendo
    IrisCode booleano e maschera di validità (mask == 0 -> True).
    """
    n_theta = iris_norm.shape[1]
    freqs = np.fft.fftfreq(n_theta)
    fo = 1.0 / wavelength
    lg_filter = np.zeros(n_theta, dtype=np.float64)
    pos = freqs > 0
    lg_filter[pos] = np.exp(
        -(np.log(freqs[pos] / fo) ** 2) / (2.0 * (np.log(sigma_on_f) ** 2))
    )

    sub_strip = iris_norm[::row_step, :].astype(np.float64) - 127.5
    sub_valid = (valid_mask[::row_step, ::col_step] == 0)

    spectrum = np.fft.fft(sub_strip, axis=1)
    response = np.fft.ifft(spectrum * lg_filter[None, :], axis=1)[:, ::col_step]

    r_cnt, c_cnt = response.shape
    code = np.empty((r_cnt, c_cnt * 2), dtype=bool)
    code[:, 0::2] = (response.real >= 0.0)
    code[:, 1::2] = (response.imag >= 0.0)

    vmask = np.empty((r_cnt, c_cnt * 2), dtype=bool)
    vmask[:, 0::2] = sub_valid
    vmask[:, 1::2] = sub_valid
    return code, vmask


def compute_masked_hamming_distance_matrix(
    probe_codes: np.ndarray,
    probe_masks: np.ndarray,
    gallery_codes: np.ndarray,
    gallery_masks: np.ndarray,
    max_shift: int = 4,
) -> np.ndarray:
    """
    Calcola la Fractional Hamming Distance mascherata con ricerca del minimo su
    shift circolari orizzontali [-max_shift, +max_shift] per compensare la rotazione.
    """
    n_probe, n_rows, n_cols2 = probe_codes.shape
    n_bits = n_rows * n_cols2

    gc_f = gallery_codes.reshape(-1, n_bits).astype(np.float32)
    gm_f = gallery_masks.reshape(-1, n_bits).astype(np.float32)
    gm_c = gc_f * gm_f

    pc_f_orig = probe_codes.astype(np.float32)
    pm_f_orig = probe_masks.astype(np.float32)

    best_dm = None
    for shift in range(-max_shift, max_shift + 1):
        step = shift * 2
        p_c = np.roll(pc_f_orig, step, axis=2).reshape(n_probe, n_bits)
        p_m = np.roll(pm_f_orig, step, axis=2).reshape(n_probe, n_bits)
        pm_c = p_c * p_m

        denom = p_m @ gm_f.T
        num = (pm_c @ gm_f.T) + (p_m @ gm_c.T) - 2.0 * (pm_c @ gm_c.T)
        hd = np.where(denom > 100.0, num / np.maximum(denom, 1.0), 1.0).astype(np.float32)
        best_dm = hd if best_dm is None else np.minimum(best_dm, hd)

    return best_dm


# ==============================================================================
# 5. ESECUZIONE PIPELINE STEP 2
# ==============================================================================
def _rank1_preview(dist_matrix: np.ndarray, probe_labels: list[str], gallery_labels: list[str]) -> tuple[float, int]:
    nearest_idx = np.argmin(dist_matrix, axis=1)
    correct = sum(
        1 for p_i, g_i in enumerate(nearest_idx)
        if probe_labels[p_i] == gallery_labels[g_i]
    )
    rr = (correct / len(probe_labels)) * 100.0 if probe_labels else 0.0
    return rr, correct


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

    def load_tensors(items: list[dict]):
        strips, masks, labels, sources = [], [], [], []
        for item in items:
            data = np.load(item["tensor_path"])
            strips.append(data["iris_norm"])
            masks.append(data["mask"])
            labels.append(item["class_id"])
            sources.append(item["source_image"])
        return strips, masks, labels, sources

    print("[1/4] Caricamento tensori normalizzati...")
    g_strips, g_masks, gallery_labels, gallery_sources = load_tensors(gallery_items)
    p_strips, p_masks, probe_labels, probe_sources = load_tensors(probe_items)

    gallery_label_set = set(gallery_labels)
    valid_probe_idx = [i for i, lbl in enumerate(probe_labels) if lbl in gallery_label_set]
    if len(valid_probe_idx) < len(probe_labels):
        dropped = len(probe_labels) - len(valid_probe_idx)
        print(f"      [NOTA] Esclusi {dropped} probe senza template in Gallery.")
        p_strips = [p_strips[i] for i in valid_probe_idx]
        p_masks = [p_masks[i] for i in valid_probe_idx]
        probe_labels = [probe_labels[i] for i in valid_probe_idx]
        probe_sources = [probe_sources[i] for i in valid_probe_idx]

    print(f"      Gallery: {len(g_strips)} template | Probe: {len(p_strips)} query")

    def save_dm(filename: str, dist_matrix: np.ndarray, method_name: str):
        out_file = out_dir / filename
        np.savez_compressed(
            out_file,
            distance_matrix=dist_matrix,
            probe_labels=np.array(probe_labels),
            gallery_labels=np.array(gallery_labels),
            probe_sources=np.array(probe_sources),
            gallery_sources=np.array(gallery_sources),
            method_name=np.array(method_name),
        )
        rr, corr = _rank1_preview(dist_matrix, probe_labels, gallery_labels)
        print(f"      -> {method_name}: Rank-1 = {rr:.2f}% ({corr}/{len(probe_labels)}) | salvato in {out_file}")

    # 1. Partitioned LBP Grid (pesato)
    print(f"[2/4] Estrazione Partitioned LBP (grid {CONFIG['n_rows']}x{CONFIG['n_cols']}, pesato)...")
    g_lbp, g_w = zip(*[
        extract_partitioned_lbp(s, m, "grid", CONFIG["n_rows"], CONFIG["n_cols"], CONFIG["hist_bins"])
        for s, m in zip(g_strips, g_masks)
    ])
    p_lbp, p_w = zip(*[
        extract_partitioned_lbp(s, m, "grid", CONFIG["n_rows"], CONFIG["n_cols"], CONFIG["hist_bins"])
        for s, m in zip(p_strips, p_masks)
    ])
    dm_lbp_grid = compute_weighted_chi_square_distance_matrix(
        np.stack(p_lbp), np.stack(p_w),
        np.stack(g_lbp), np.stack(g_w),
        min_valid_ratio=CONFIG["min_block_valid_ratio"],
    )
    save_dm("distance_matrix_lbp_grid.npz", dm_lbp_grid, f"Partitioned LBP Grid ({CONFIG['n_rows']}x{CONFIG['n_cols']})")

    # 2. Partitioned LBP Horizontal (pesato, per confronto su curva CMC)
    print(f"[3/4] Estrazione Partitioned LBP (horizontal {CONFIG['n_rows']}x1, pesato)...")
    gh_lbp, gh_w = zip(*[
        extract_partitioned_lbp(s, m, "horizontal", CONFIG["n_rows"], 1, CONFIG["hist_bins"])
        for s, m in zip(g_strips, g_masks)
    ])
    ph_lbp, ph_w = zip(*[
        extract_partitioned_lbp(s, m, "horizontal", CONFIG["n_rows"], 1, CONFIG["hist_bins"])
        for s, m in zip(p_strips, p_masks)
    ])
    dm_lbp_horiz = compute_weighted_chi_square_distance_matrix(
        np.stack(ph_lbp), np.stack(ph_w),
        np.stack(gh_lbp), np.stack(gh_w),
        min_valid_ratio=CONFIG["min_block_valid_ratio"],
    )
    save_dm("distance_matrix_lbp_horizontal.npz", dm_lbp_horiz, f"Partitioned LBP Horizontal ({CONFIG['n_rows']}x1)")

    # 3. 1D Log-Gabor IrisCode + Fractional Hamming Distance
    print("[4/4] Estrazione 1D Log-Gabor IrisCode + Fractional Hamming Distance...")
    g_codes, g_cmasks = zip(*[
        extract_log_gabor_iriscode(
            s, m,
            row_step=CONFIG["gabor_row_step"],
            col_step=CONFIG["gabor_col_step"],
            wavelength=CONFIG["gabor_wavelength"],
            sigma_on_f=CONFIG["gabor_sigma_on_f"],
        )
        for s, m in zip(g_strips, g_masks)
    ])
    p_codes, p_cmasks = zip(*[
        extract_log_gabor_iriscode(
            s, m,
            row_step=CONFIG["gabor_row_step"],
            col_step=CONFIG["gabor_col_step"],
            wavelength=CONFIG["gabor_wavelength"],
            sigma_on_f=CONFIG["gabor_sigma_on_f"],
        )
        for s, m in zip(p_strips, p_masks)
    ])
    dm_gabor = compute_masked_hamming_distance_matrix(
        np.stack(p_codes), np.stack(p_cmasks),
        np.stack(g_codes), np.stack(g_cmasks),
        max_shift=CONFIG["gabor_max_shift"],
    )
    save_dm("distance_matrix_gabor.npz", dm_gabor, "1D Log-Gabor (Hamming)")
    save_dm("distance_matrix.npz", dm_gabor, "1D Log-Gabor (Hamming)")


if __name__ == "__main__":
    run_step2()
