import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np


# ==============================================================================
# 1. CONFIGURAZIONE STEP 2 (FEATURE EXTRACTION & MATCHING - PIPELINE CONGELATA)
# ==============================================================================
DATASETS = {
    "casia": {
        "name": "CASIA-Iris-Interval",
        "manifest_path": "output_step1_casia/processed_manifest.json",
        "output_dir": "output_step2_casia",
    },
    "mmu": {
        "name": "MMU-Iris-Database",
        "manifest_path": "output_step1_mmu/processed_manifest.json",
        "output_dir": "output_step2_mmu",
    },
}

CONFIG = {
    "manifest_path": "output_step1_casia/processed_manifest.json",
    "output_dir": "output_step2_casia",
    # Configurazione Partitioned LBP (Lezione 10 - Partitioned LBP)
    "partition_mode": "grid",
    "n_rows": 4,
    "n_cols": 16,
    "hist_bins": 32,
    "min_block_valid_ratio": 0.20,
    # Configurazione 1D Log-Gabor Baseline (singola scala)
    "gabor_row_step": 4,
    "gabor_col_step": 2,
    "gabor_wavelength": 16.0,
    "gabor_sigma_on_f": 0.55,
    "gabor_max_shift": 4,
    # Configurazione 1D Log-Gabor Multi-Scala Ottimizzato (smoothing radiale + 3 bande)
    "ms_gabor_wavelengths": (12.0, 18.0, 24.0),
    "ms_gabor_sigma_on_f": 0.50,
    "ms_gabor_radial_sigma": 4.0,
    "ms_gabor_row_step": 4,
    "ms_gabor_col_step": 2,
    "ms_gabor_max_shift": 6,
}


# ==============================================================================
# 2. CALCOLO LBP (LOCAL BINARY PATTERN) PURO IN NUMPY
# ==============================================================================
def compute_lbp_map(gray: np.ndarray) -> np.ndarray:
    """
    Calcola la mappa LBP standard (8 vicini, raggio 1 pixel) vettorializzata in NumPy.
    """
    h, w = gray.shape
    center = gray[1:h-1, 1:w-1]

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

    return np.pad(lbp, pad_width=1, mode="edge")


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
    """
    lbp_map = compute_lbp_map(iris_norm)
    h, w = lbp_map.shape

    if mode == "horizontal":
        rows, cols = n_rows, 1
    elif mode == "vertical":
        rows, cols = 1, n_cols
    else:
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
    non generare falsi match tra iridi con palpebre chiuse nella stessa zona.
    """
    n_probe = probe_blocks.shape[0]
    n_gallery = gallery_blocks.shape[0]
    dist_matrix = np.zeros((n_probe, n_gallery), dtype=np.float32)
    eps = 1e-8

    pw_eff = np.where(probe_weights >= min_valid_ratio, probe_weights, 0.0)
    gw_eff = np.where(gallery_weights >= min_valid_ratio, gallery_weights, 0.0)

    for start in range(0, n_probe, batch_size):
        end = min(start + batch_size, n_probe)
        p_b = probe_blocks[start:end, None, :, :]
        g_all = gallery_blocks[None, :, :, :]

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
# 4. ESTRAZIONE DEL CODICE: 1D LOG-GABOR (SINGOLA E MULTI-SCALA) + HAMMING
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
    Codifica l'iride normalizzata tramite filtro 1D Log-Gabor a singola scala
    (quantizzazione di fase in 2 bit: Re >= 0, Im >= 0).
    """
    return extract_multiscale_log_gabor_iriscode(
        iris_norm=iris_norm,
        valid_mask=valid_mask,
        wavelengths=(wavelength,),
        sigma_on_f=sigma_on_f,
        radial_sigma=0.0,
        row_step=row_step,
        col_step=col_step,
        zero_mean_rows=False,
    )


def extract_multiscale_log_gabor_iriscode(
    iris_norm: np.ndarray,
    valid_mask: np.ndarray,
    wavelengths: tuple[float, ...] = (12.0, 18.0, 24.0),
    sigma_on_f: float = 0.50,
    radial_sigma: float = 4.0,
    row_step: int = 4,
    col_step: int = 2,
    zero_mean_rows: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Codifica l'iride con banco di filtri 1D Log-Gabor multi-scala e smoothing
    Gaussiano radiale preliminare (maggiore robustezza a piccoli scostamenti di
    raggio pupillare/limbus). Concatena le scale lungo l'asse radiale così lo
    shift circolare lungo l'asse angolare riallinea tutte le scale insieme.
    """
    if radial_sigma > 0.0:
        smoothed = cv2.GaussianBlur(iris_norm, (1, 0), sigmaX=0.01, sigmaY=radial_sigma)
    else:
        smoothed = iris_norm

    n_theta = smoothed.shape[1]
    freqs = np.fft.fftfreq(n_theta)
    pos = freqs > 0

    sub_strip = smoothed[::row_step, :].astype(np.float32)
    if zero_mean_rows:
        sub_strip = sub_strip - np.mean(sub_strip, axis=1, keepdims=True)
    else:
        sub_strip = sub_strip - 127.5

    sub_valid = (valid_mask[::row_step, ::col_step] == 0)
    spectrum = np.fft.fft(sub_strip, axis=1)

    codes_all = []
    masks_all = []
    for wl in wavelengths:
        fo = 1.0 / wl
        lg_filter = np.zeros(n_theta, dtype=np.float32)
        lg_filter[pos] = np.exp(
            -(np.log(freqs[pos] / fo) ** 2) / (2.0 * (np.log(sigma_on_f) ** 2))
        )
        response = np.fft.ifft(spectrum * lg_filter[None, :], axis=1)[:, ::col_step]

        r_cnt, c_cnt = response.shape
        code = np.empty((r_cnt, c_cnt * 2), dtype=bool)
        code[:, 0::2] = (response.real >= 0.0)
        code[:, 1::2] = (response.imag >= 0.0)

        vmask = np.empty((r_cnt, c_cnt * 2), dtype=bool)
        vmask[:, 0::2] = sub_valid
        vmask[:, 1::2] = sub_valid

        codes_all.append(code)
        masks_all.append(vmask)

    return np.concatenate(codes_all, axis=0), np.concatenate(masks_all, axis=0)


def compute_masked_hamming_distance_matrix(
    probe_codes: np.ndarray,
    probe_masks: np.ndarray,
    gallery_codes: np.ndarray,
    gallery_masks: np.ndarray,
    max_shift: int = 6,
    min_common_bits: float = 50.0,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Calcola la Fractional Hamming Distance mascherata con ricerca del minimo su
    shift circolari orizzontali [-max_shift, +max_shift] a batch (basso uso RAM).
    """
    n_probe, n_rows, n_cols2 = probe_codes.shape
    n_gallery = gallery_codes.shape[0]
    n_bits = n_rows * n_cols2

    gc_f = gallery_codes.reshape(n_gallery, n_bits).astype(np.float32)
    gm_f = gallery_masks.reshape(n_gallery, n_bits).astype(np.float32)
    gm_c = gc_f * gm_f

    best_dm = np.full((n_probe, n_gallery), 1.0, dtype=np.float32)

    for start in range(0, n_probe, batch_size):
        end = min(start + batch_size, n_probe)
        pc_b = probe_codes[start:end].astype(np.float32)
        pm_b = probe_masks[start:end].astype(np.float32)
        b_sz = end - start

        batch_best = None
        for shift in range(-max_shift, max_shift + 1):
            step = shift * 2
            p_c = np.roll(pc_b, step, axis=2).reshape(b_sz, n_bits)
            p_m = np.roll(pm_b, step, axis=2).reshape(b_sz, n_bits)
            pm_c = p_c * p_m

            denom = p_m @ gm_f.T
            num = (pm_c @ gm_f.T) + (p_m @ gm_c.T) - 2.0 * (pm_c @ gm_c.T)
            hd = np.where(denom > min_common_bits, num / np.maximum(denom, 1.0), 1.0).astype(np.float32)
            batch_best = hd if batch_best is None else np.minimum(batch_best, hd)

        best_dm[start:end, :] = batch_best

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


def run_step2(dataset_key: str = "casia"):
    ds = DATASETS[dataset_key]
    manifest_path = Path(ds["manifest_path"])
    tag = f"[{ds['name']}]"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{tag} Manifest dello Step 1 non trovato in {manifest_path.resolve()}. "
            "Esegui prima step1_prepare_and_segment.py."
        )

    out_dir = Path(ds["output_dir"])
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

    print(f"{tag} [1/6] Caricamento tensori normalizzati...")
    g_strips, g_masks, gallery_labels, gallery_sources = load_tensors(gallery_items)
    p_strips, p_masks, probe_labels, probe_sources = load_tensors(probe_items)

    gallery_label_set = set(gallery_labels)
    valid_probe_idx = [i for i, lbl in enumerate(probe_labels) if lbl in gallery_label_set]
    if len(valid_probe_idx) < len(probe_labels):
        dropped = len(probe_labels) - len(valid_probe_idx)
        print(f"{tag}       [NOTA] Esclusi {dropped} probe senza template in Gallery.")
        p_strips = [p_strips[i] for i in valid_probe_idx]
        p_masks = [p_masks[i] for i in valid_probe_idx]
        probe_labels = [probe_labels[i] for i in valid_probe_idx]
        probe_sources = [probe_sources[i] for i in valid_probe_idx]

    print(f"{tag}       Gallery: {len(g_strips)} template | Probe: {len(p_strips)} query")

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
        print(f"{tag}       -> {method_name}: Rank-1 = {rr:.2f}% ({corr}/{len(probe_labels)}) | salvato in {out_file}")

    # 1. Partitioned LBP Grid (pesato)
    print(f"{tag} [2/6] Estrazione Partitioned LBP (grid {CONFIG['n_rows']}x{CONFIG['n_cols']}, pesato)...")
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

    # 2. Partitioned LBP Horizontal (pesato)
    print(f"{tag} [3/6] Estrazione Partitioned LBP (horizontal {CONFIG['n_rows']}x1, pesato)...")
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

    # 3. Partitioned LBP Vertical (pesato, 1x4 per confronto diretto con Horizontal 4x1)
    print(f"{tag} [4/6] Estrazione Partitioned LBP (vertical 1x{CONFIG['n_rows']}, pesato)...")
    gv_lbp, gv_w = zip(*[
        extract_partitioned_lbp(s, m, "vertical", 1, CONFIG["n_rows"], CONFIG["hist_bins"])
        for s, m in zip(g_strips, g_masks)
    ])
    pv_lbp, pv_w = zip(*[
        extract_partitioned_lbp(s, m, "vertical", 1, CONFIG["n_rows"], CONFIG["hist_bins"])
        for s, m in zip(p_strips, p_masks)
    ])
    dm_lbp_vert = compute_weighted_chi_square_distance_matrix(
        np.stack(pv_lbp), np.stack(pv_w),
        np.stack(gv_lbp), np.stack(gv_w),
        min_valid_ratio=CONFIG["min_block_valid_ratio"],
    )
    save_dm("distance_matrix_lbp_vertical.npz", dm_lbp_vert, f"Partitioned LBP Vertical (1x{CONFIG['n_rows']})")

    # 4. 1D Log-Gabor Singola Scala (baseline)
    print(f"{tag} [5/6] Estrazione 1D Log-Gabor Singola Scala (baseline wl=16)...")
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
    save_dm("distance_matrix_gabor.npz", dm_gabor, "1D Log-Gabor Single-Scale (wl=16)")

    # 5. 1D Log-Gabor Multi-Scala Ottimizzato
    print(f"{tag} [6/6] Estrazione 1D Log-Gabor Multi-Scala {CONFIG['ms_gabor_wavelengths']} (rsig={CONFIG['ms_gabor_radial_sigma']})...")
    gms_codes, gms_cmasks = zip(*[
        extract_multiscale_log_gabor_iriscode(
            s, m,
            wavelengths=CONFIG["ms_gabor_wavelengths"],
            sigma_on_f=CONFIG["ms_gabor_sigma_on_f"],
            radial_sigma=CONFIG["ms_gabor_radial_sigma"],
            row_step=CONFIG["ms_gabor_row_step"],
            col_step=CONFIG["ms_gabor_col_step"],
        )
        for s, m in zip(g_strips, g_masks)
    ])
    pms_codes, pms_cmasks = zip(*[
        extract_multiscale_log_gabor_iriscode(
            s, m,
            wavelengths=CONFIG["ms_gabor_wavelengths"],
            sigma_on_f=CONFIG["ms_gabor_sigma_on_f"],
            radial_sigma=CONFIG["ms_gabor_radial_sigma"],
            row_step=CONFIG["ms_gabor_row_step"],
            col_step=CONFIG["ms_gabor_col_step"],
        )
        for s, m in zip(p_strips, p_masks)
    ])
    dm_ms_gabor = compute_masked_hamming_distance_matrix(
        np.stack(pms_codes), np.stack(pms_cmasks),
        np.stack(gms_codes), np.stack(gms_cmasks),
        max_shift=CONFIG["ms_gabor_max_shift"],
    )
    save_dm("distance_matrix_gabor_multiscale.npz", dm_ms_gabor, "1D Log-Gabor Multi-Scale (12,18,24)")
    save_dm("distance_matrix.npz", dm_ms_gabor, "1D Log-Gabor Multi-Scale (12,18,24)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Feature extraction e matching (CASIA & MMU in parallelo)")
    parser.add_argument("--dataset", choices=["all", "casia", "mmu"], default="all")
    args = parser.parse_args()

    keys = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    if len(keys) == 1:
        run_step2(keys[0])
    else:
        with ProcessPoolExecutor(max_workers=len(keys)) as ex:
            list(ex.map(run_step2, keys))
