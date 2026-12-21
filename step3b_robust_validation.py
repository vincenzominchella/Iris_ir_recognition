import json
import random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from step2_extract_and_match import (
    CONFIG as STEP2_CONFIG,
    compute_masked_hamming_distance_matrix,
    extract_multiscale_log_gabor_iriscode,
)
from step3_evaluate_closed_set import compute_closed_set_cmc


# ==============================================================================
# 1. CONFIGURAZIONE VALIDAZIONE ROBUSTA (MULTI-SPLIT, VERIFICA 1:1, OPEN-SET)
# ==============================================================================
CONFIG = {
    "manifest_path": "output_step1/processed_manifest.json",
    "output_dir": "output_step3",
    # Multi-split Closed-Set
    "n_splits": 5,
    "seeds": [42, 43, 44, 45, 46],
    "gallery_per_class": 2,
    "cmc_max_rank": 30,
    # Verifica 1:1
    "n_thresholds": 1000,
    # Identificazione Open-Set (Watch List)
    "openset_unknown_classes": 100,
    "openset_seeds": [101, 102, 103, 104, 105],
}


# ==============================================================================
# 2. METRICHE VERIFICA 1:1 (FAR, FRR, GAR, EER, ZERO-FAR, ZERO-FRR, AUC, d')
# ==============================================================================
def compute_verification_metrics(
    dist_matrix: np.ndarray,
    labels: np.ndarray,
    n_thresholds: int = 1000,
) -> dict:
    """
    Calcola tutte le metriche di verifica 1:1 sul triangolo superiore (i < j)
    della matrice simmetrica All-against-All (zero duplicati, zero self-match).
    """
    tri_i, tri_j = np.triu_indices(len(labels), k=1)
    pair_dists = dist_matrix[tri_i, tri_j]
    same = (labels[tri_i] == labels[tri_j])

    gen = pair_dists[same]
    imp = pair_dists[~same]

    # Istogramma ad alta risoluzione per calcolare FAR/FRR in O(N) senza memory spike
    lo = float(min(gen.min(), imp.min()))
    hi = float(max(gen.max(), imp.max()))
    edges = np.linspace(lo, hi, n_thresholds + 1)
    thresholds = edges[1:]  # Match se dist < threshold

    gen_hist, _ = np.histogram(gen, bins=edges)
    imp_hist, _ = np.histogram(imp, bins=edges)

    gen_cum = np.cumsum(gen_hist) / float(gen.size)   # GAR(theta) = P(gen < theta)
    imp_cum = np.cumsum(imp_hist) / float(imp.size)   # FAR(theta) = P(imp < theta)

    far = imp_cum
    gar = gen_cum
    frr = 1.0 - gar

    # EER (valore di errore dove FAR == FRR) e soglia theta_EER
    eer_idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)
    eer_th = float(thresholds[eer_idx])

    # Zero-FAR (FRR minimo garantendo FAR == 0)
    zf_idx = np.where(far == 0.0)[0]
    if zf_idx.size > 0:
        zero_far_frr = float(frr[zf_idx[-1]])
        zero_far_th = float(thresholds[zf_idx[-1]])
    else:
        zero_far_frr = float(frr[0])
        zero_far_th = float(thresholds[0])

    # Zero-FRR (FAR minimo garantendo FRR == 0)
    zfrr_idx = np.where(frr == 0.0)[0]
    if zfrr_idx.size > 0:
        zero_frr_far = float(far[zfrr_idx[0]])
        zero_frr_th = float(thresholds[zfrr_idx[0]])
    else:
        zero_frr_far = float(far[-1])
        zero_frr_th = float(thresholds[-1])

    # Punti operativi tipici per il login biometrico
    def operating_point(target_far: float) -> dict:
        valid = np.where(far <= target_far)[0]
        if valid.size == 0:
            return {"threshold": float(thresholds[0]), "far": float(far[0]), "frr": float(frr[0]), "gar": float(gar[0])}
        idx = int(valid[-1])
        return {
            "threshold": float(thresholds[idx]),
            "far_percent": round(float(far[idx]) * 100.0, 4),
            "frr_percent": round(float(frr[idx]) * 100.0, 2),
            "gar_percent": round(float(gar[idx]) * 100.0, 2),
        }

    # AUC tramite regola del trapezio
    far_curve = np.concatenate([[0.0], far, [1.0]])
    gar_curve = np.concatenate([[0.0], gar, [1.0]])
    auc = float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(gar_curve, far_curve))

    # Indice di decidibilità d'
    mu_g, std_g = float(gen.mean()), float(gen.std())
    mu_i, std_i = float(imp.mean()), float(imp.std())
    d_prime = float(abs(mu_i - mu_g) / np.sqrt(0.5 * (std_g ** 2 + std_i ** 2)))

    return {
        "n_genuine_pairs": int(gen.size),
        "n_impostor_pairs": int(imp.size),
        "mu_genuine": round(mu_g, 4),
        "std_genuine": round(std_g, 4),
        "mu_impostor": round(mu_i, 4),
        "std_impostor": round(std_i, 4),
        "d_prime": round(d_prime, 4),
        "auc": round(auc, 6),
        "eer_percent": round(eer * 100.0, 3),
        "eer_threshold": round(eer_th, 4),
        "zero_far_frr_percent": round(zero_far_frr * 100.0, 2),
        "zero_far_threshold": round(zero_far_th, 4),
        "zero_frr_far_percent": round(zero_frr_far * 100.0, 2),
        "zero_frr_threshold": round(zero_frr_th, 4),
        "at_far_0_1_percent": operating_point(0.001),
        "at_far_1_percent": operating_point(0.01),
        "thresholds": thresholds,
        "far": far,
        "frr": frr,
        "gar": gar,
    }


# ==============================================================================
# 3. MULTI-SPLIT CLOSED-SET E IDENTIFICAZIONE OPEN-SET (WATCH LIST)
# ==============================================================================
def run_multisplit_closed_set(
    all_dm: np.ndarray,
    all_labels: np.ndarray,
    seeds: list[int],
    gallery_per_class: int,
) -> dict:
    unique_classes = np.unique(all_labels)
    class_to_indices = {cls: np.where(all_labels == cls)[0].tolist() for cls in unique_classes}

    cmc_list = []
    r1_list, c5_list, c10_list, c20_list, c50_list, dp_list = [], [], [], [], [], []

    for seed in seeds:
        rng = random.Random(seed)
        g_idx, p_idx = [], []
        for cls in unique_classes:
            idxs = list(class_to_indices[cls])
            rng.shuffle(idxs)
            g_idx.extend(idxs[:gallery_per_class])
            p_idx.extend(idxs[gallery_per_class:])

        g_idx_arr = np.array(g_idx)
        p_idx_arr = np.array(p_idx)
        sub_dm = all_dm[np.ix_(p_idx_arr, g_idx_arr)]
        gl = all_labels[g_idx_arr]
        pl = all_labels[p_idx_arr]

        res = compute_closed_set_cmc(sub_dm, pl, gl)
        same = (pl[:, None] == gl[None, :])
        gen = sub_dm[same]
        imp = sub_dm[~same]
        dp = float(abs(imp.mean() - gen.mean()) / np.sqrt(0.5 * (gen.var() + imp.var())))

        cmc_list.append(res["cmc"])
        r1_list.append(res["rank1_rr"] * 100.0)
        c5_list.append(res["cms_5"] * 100.0)
        c10_list.append(res["cms_10"] * 100.0)
        c20_list.append(res["cms_20"] * 100.0)
        c50_list.append(res["cms_50"] * 100.0)
        dp_list.append(dp)

    cmc_mat = np.vstack(cmc_list)
    return {
        "n_splits": len(seeds),
        "seeds": seeds,
        "cmc_mean": cmc_mat.mean(axis=0),
        "cmc_std": cmc_mat.std(axis=0),
        "rank1_mean": round(float(np.mean(r1_list)), 2),
        "rank1_std": round(float(np.std(r1_list)), 2),
        "cms5_mean": round(float(np.mean(c5_list)), 2),
        "cms5_std": round(float(np.std(c5_list)), 2),
        "cms10_mean": round(float(np.mean(c10_list)), 2),
        "cms10_std": round(float(np.std(c10_list)), 2),
        "cms20_mean": round(float(np.mean(c20_list)), 2),
        "cms20_std": round(float(np.std(c20_list)), 2),
        "cms50_mean": round(float(np.mean(c50_list)), 2),
        "cms50_std": round(float(np.std(c50_list)), 2),
        "d_prime_mean": round(float(np.mean(dp_list)), 3),
        "d_prime_std": round(float(np.std(dp_list)), 3),
    }


def run_openset_watchlist(
    all_dm: np.ndarray,
    all_labels: np.ndarray,
    seeds: list[int],
    n_unknown_classes: int,
    gallery_per_class: int,
    thresholds: np.ndarray,
) -> dict:
    unique_classes = np.unique(all_labels)
    class_to_indices = {cls: np.where(all_labels == cls)[0].tolist() for cls in unique_classes}

    dir_runs, fpir_runs = [], []
    for seed in seeds:
        rng = random.Random(seed)
        cls_perm = list(unique_classes)
        rng.shuffle(cls_perm)
        unknown_cls = set(cls_perm[:n_unknown_classes])
        known_cls = cls_perm[n_unknown_classes:]

        g_idx, pg_idx, pn_idx = [], [], []
        for cls in known_cls:
            idxs = list(class_to_indices[cls])
            rng.shuffle(idxs)
            g_idx.extend(idxs[:gallery_per_class])
            pg_idx.extend(idxs[gallery_per_class:])
        for cls in unknown_cls:
            pn_idx.extend(class_to_indices[cls])

        g_arr = np.array(g_idx)
        pg_arr = np.array(pg_idx)
        pn_arr = np.array(pn_idx)
        gl = all_labels[g_arr]

        # Probe iscritti (P_G)
        dm_pg = all_dm[np.ix_(pg_arr, g_arr)]
        best_g_for_pg = np.argmin(dm_pg, axis=1)
        min_d_pg = dm_pg[np.arange(len(pg_arr)), best_g_for_pg]
        correct_pg = (gl[best_g_for_pg] == all_labels[pg_arr])

        # Probe sconosciuti (P_N)
        dm_pn = all_dm[np.ix_(pn_arr, g_arr)]
        min_d_pn = np.min(dm_pn, axis=1)

        dir_curve = np.array([
            np.mean(correct_pg & (min_d_pg < th)) for th in thresholds
        ])
        fpir_curve = np.array([
            np.mean(min_d_pn < th) for th in thresholds
        ])
        dir_runs.append(dir_curve)
        fpir_runs.append(fpir_curve)

    dir_mean = np.mean(dir_runs, axis=0)
    fpir_mean = np.mean(fpir_runs, axis=0)
    fnir_mean = 1.0 - dir_mean

    def op_at_fpir(target: float) -> dict:
        valid = np.where(fpir_mean <= target)[0]
        if valid.size == 0:
            return {"threshold": float(thresholds[0]), "fpir_percent": 0.0, "dir1_percent": 0.0, "fnir_percent": 100.0}
        idx = int(valid[-1])
        return {
            "threshold": round(float(thresholds[idx]), 4),
            "fpir_percent": round(float(fpir_mean[idx]) * 100.0, 2),
            "dir1_percent": round(float(dir_mean[idx]) * 100.0, 2),
            "fnir_percent": round(float(fnir_mean[idx]) * 100.0, 2),
        }

    return {
        "n_splits": len(seeds),
        "known_classes": int(len(unique_classes) - n_unknown_classes),
        "unknown_classes": int(n_unknown_classes),
        "thresholds": thresholds,
        "dir_mean": dir_mean,
        "fpir_mean": fpir_mean,
        "fnir_mean": fnir_mean,
        "at_fpir_1_percent": op_at_fpir(0.01),
        "at_fpir_5_percent": op_at_fpir(0.05),
        "at_fpir_10_percent": op_at_fpir(0.10),
    }


# ==============================================================================
# 4. GRAFICI PER LA RELAZIONE
# ==============================================================================
def save_plots(ms_res: dict, ver: dict, os_res: dict, out_dir: Path, max_k: int):
    # 1. CMC Multi-Split (media ± deviazione standard)
    ranks = np.arange(1, max_k + 1)
    mean_c = ms_res["cmc_mean"][:max_k] * 100.0
    std_c = ms_res["cmc_std"][:max_k] * 100.0
    plt.figure(figsize=(9, 5.2), dpi=150)
    plt.plot(ranks, mean_c, color="#1f77b4", linewidth=2.2,
             label=f"Media {ms_res['n_splits']} split (Rank-1 = {ms_res['rank1_mean']:.2f}% ± {ms_res['rank1_std']:.2f}%)")
    plt.fill_between(ranks, mean_c - std_c, np.minimum(mean_c + std_c, 100.0),
                     color="#1f77b4", alpha=0.22, label="±1 deviazione standard")
    plt.title("Curva CMC Multi-Split (1D Log-Gabor Multi-Scala) – Closed-Set 1:N")
    plt.xlabel("Rank k")
    plt.ylabel("Cumulative Match Score CMS(k) [%]")
    plt.xlim(1, max_k)
    plt.ylim(85, 100.5)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "cmc_multifold_mean_std.png")
    plt.close()

    # 2. Curva ROC (GAR vs FAR)
    plt.figure(figsize=(8.5, 5.5), dpi=150)
    plt.plot(ver["far"] * 100.0, ver["gar"] * 100.0, color="#1f77b4", linewidth=2.2,
             label=f"ROC (AUC = {ver['auc']:.4f})")
    plt.scatter([ver["eer_percent"]], [100.0 - ver["eer_percent"]], color="#d62728", zorder=5,
                label=f"EER = {ver['eer_percent']:.2f}% (θ = {ver['eer_threshold']:.3f})")
    plt.plot([0, 100], [100, 0], linestyle=":", color="gray", alpha=0.7)
    plt.title("Curva ROC – Verifica 1:1 (1D Log-Gabor Multi-Scala)")
    plt.xlabel("FAR – False Acceptance Rate [%]")
    plt.ylabel("GAR = 1 - FRR – Genuine Acceptance Rate [%]")
    plt.xlim(-0.5, 100.0)
    plt.ylim(0.0, 101.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "verification_roc.png")
    plt.close()

    # 3. Curva DET (scala probit / normale deviata)
    valid = (ver["far"] > 1e-5) & (ver["far"] < 0.999) & (ver["frr"] > 1e-5) & (ver["frr"] < 0.999)
    ticks_pct = np.array([0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 80])
    ticks_pos = norm.ppf(ticks_pct / 100.0)
    plt.figure(figsize=(8.2, 6.2), dpi=150)
    plt.plot(norm.ppf(ver["far"][valid]), norm.ppf(ver["frr"][valid]), color="#d62728", linewidth=2.2,
             label=f"1D Log-Gabor Multi-Scala (EER = {ver['eer_percent']:.2f}%)")
    eer_p = norm.ppf(ver["eer_percent"] / 100.0)
    plt.scatter([eer_p], [eer_p], color="black", zorder=5)
    plt.plot([ticks_pos[0], ticks_pos[-1]], [ticks_pos[0], ticks_pos[-1]], linestyle=":", color="gray")
    plt.xticks(ticks_pos, [f"{t:g}%" for t in ticks_pct])
    plt.yticks(ticks_pos, [f"{t:g}%" for t in ticks_pct])
    plt.xlim(ticks_pos[0], ticks_pos[-2])
    plt.ylim(ticks_pos[0], ticks_pos[-2])
    plt.title("Curva DET (Scala Probit) – Verifica 1:1")
    plt.xlabel("FAR [%]")
    plt.ylabel("FRR [%]")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "verification_det.png")
    plt.close()

    # 4. FAR e FRR in funzione della soglia theta
    plt.figure(figsize=(9, 5.2), dpi=150)
    plt.plot(ver["thresholds"], ver["far"] * 100.0, color="#d62728", linewidth=2.0, label="FAR(θ)")
    plt.plot(ver["thresholds"], ver["frr"] * 100.0, color="#1f77b4", linewidth=2.0, label="FRR(θ)")
    plt.axvline(ver["eer_threshold"], color="black", linestyle="--", linewidth=1.3,
                label=f"θ_EER = {ver['eer_threshold']:.3f} (EER = {ver['eer_percent']:.2f}%)")
    plt.axvline(ver["at_far_0_1_percent"]["threshold"], color="#2ca02c", linestyle="-.", linewidth=1.3,
                label=f"θ (FAR≤0.1%) = {ver['at_far_0_1_percent']['threshold']:.3f}")
    plt.title("FAR e FRR al variare della soglia decisionale θ")
    plt.xlabel("Soglia di distanza di Hamming θ")
    plt.ylabel("Tasso di errore [%]")
    plt.xlim(0.15, 0.55)
    plt.ylim(-1, 102)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="center left")
    plt.tight_layout()
    plt.savefig(out_dir / "far_frr_vs_threshold.png")
    plt.close()

    # 5. Open-Set Watch List: DIR(1) vs FPIR
    plt.figure(figsize=(8.8, 5.3), dpi=150)
    plt.plot(os_res["fpir_mean"] * 100.0, os_res["dir_mean"] * 100.0, color="#9467bd", linewidth=2.2,
             label=f"Watch List ({os_res['known_classes']} note / {os_res['unknown_classes']} sconosciute)")
    op1 = os_res["at_fpir_1_percent"]
    op5 = os_res["at_fpir_5_percent"]
    plt.scatter([op1["fpir_percent"]], [op1["dir1_percent"]], color="#2ca02c", zorder=5,
                label=f"FPIR≤1%: DIR(1)={op1['dir1_percent']:.1f}% (θ={op1['threshold']:.3f})")
    plt.scatter([op5["fpir_percent"]], [op5["dir1_percent"]], color="#ff7f0e", zorder=5,
                label=f"FPIR≤5%: DIR(1)={op5['dir1_percent']:.1f}% (θ={op5['threshold']:.3f})")
    plt.title("Identificazione Open-Set (Watch List): DIR(1, θ) vs FPIR(θ)")
    plt.xlabel("FPIR – False Positive Identification Rate [%]")
    plt.ylabel("DIR(1) – Detection & Identification Rate [%]")
    plt.xlim(-0.5, 100.0)
    plt.ylim(0.0, 101.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "openset_dir_fpir.png")
    plt.close()


# ==============================================================================
# 5. ESECUZIONE COMPLETA
# ==============================================================================
def run_robust_validation():
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(CONFIG["manifest_path"], "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_items = manifest["data"]["gallery"] + manifest["data"]["probe"]
    all_labels = np.array([it["class_id"] for it in all_items])

    print(f"[1/4] Estrazione IrisCode 1D Log-Gabor Multi-Scala su {len(all_items)} immagini...")
    codes, masks = zip(*[
        extract_multiscale_log_gabor_iriscode(
            d["iris_norm"],
            d["mask"],
            wavelengths=STEP2_CONFIG["ms_gabor_wavelengths"],
            sigma_on_f=STEP2_CONFIG["ms_gabor_sigma_on_f"],
            radial_sigma=STEP2_CONFIG["ms_gabor_radial_sigma"],
            row_step=STEP2_CONFIG["ms_gabor_row_step"],
            col_step=STEP2_CONFIG["ms_gabor_col_step"],
        )
        for d in (np.load(it["tensor_path"]) for it in all_items)
    ])
    codes_arr = np.stack(codes)
    masks_arr = np.stack(masks)

    print(f"[2/4] Calcolo matrice All-against-All ({len(all_items)} x {len(all_items)})...")
    all_dm = compute_masked_hamming_distance_matrix(
        codes_arr, masks_arr, codes_arr, masks_arr,
        max_shift=STEP2_CONFIG["ms_gabor_max_shift"],
        batch_size=256,
    )
    # Rende la matrice perfettamente simmetrica e azzera la diagonale
    all_dm = np.minimum(all_dm, all_dm.T)
    np.fill_diagonal(all_dm, 0.0)

    print(f"[3/4] Esecuzione Multi-Split ({CONFIG['n_splits']}x), Verifica 1:1 e Open-Set Watch List...")
    ms_res = run_multisplit_closed_set(
        all_dm, all_labels, CONFIG["seeds"], CONFIG["gallery_per_class"]
    )
    ver = compute_verification_metrics(all_dm, all_labels, n_thresholds=CONFIG["n_thresholds"])
    os_thresholds = np.linspace(0.15, 0.52, 371)
    os_res = run_openset_watchlist(
        all_dm, all_labels,
        CONFIG["openset_seeds"],
        CONFIG["openset_unknown_classes"],
        CONFIG["gallery_per_class"],
        os_thresholds,
    )

    print(f"      [Multi-Split Closed-Set ({ms_res['n_splits']} split)]")
    print(f"        Rank-1 RR: {ms_res['rank1_mean']:.2f}% ± {ms_res['rank1_std']:.2f}%")
    print(f"        CMS(5):    {ms_res['cms5_mean']:.2f}% ± {ms_res['cms5_std']:.2f}%")
    print(f"        CMS(10):   {ms_res['cms10_mean']:.2f}% ± {ms_res['cms10_std']:.2f}%")
    print(f"        d':        {ms_res['d_prime_mean']:.3f} ± {ms_res['d_prime_std']:.3f}")
    print(f"      [Verifica 1:1 All-against-All ({ver['n_genuine_pairs']} gen / {ver['n_impostor_pairs']} imp)]")
    print(f"        EER:       {ver['eer_percent']:.2f}% (θ = {ver['eer_threshold']:.4f})")
    print(f"        AUC:       {ver['auc']:.5f} | d': {ver['d_prime']:.3f}")
    print(f"        Zero-FAR:  FRR = {ver['zero_far_frr_percent']:.2f}% (θ = {ver['zero_far_threshold']:.4f})")
    print(f"        Zero-FRR:  FAR = {ver['zero_frr_far_percent']:.2f}% (θ = {ver['zero_frr_threshold']:.4f})")
    print(f"        FAR≤0.1%:  GAR = {ver['at_far_0_1_percent']['gar_percent']:.2f}% (θ = {ver['at_far_0_1_percent']['threshold']:.4f})")
    print(f"        FAR≤1.0%:  GAR = {ver['at_far_1_percent']['gar_percent']:.2f}% (θ = {ver['at_far_1_percent']['threshold']:.4f})")
    print(f"      [Open-Set Watch List ({os_res['known_classes']} note / {os_res['unknown_classes']} sconosciute)]")
    print(f"        FPIR≤1%:   DIR(1) = {os_res['at_fpir_1_percent']['dir1_percent']:.2f}% (θ = {os_res['at_fpir_1_percent']['threshold']:.4f})")
    print(f"        FPIR≤5%:   DIR(1) = {os_res['at_fpir_5_percent']['dir1_percent']:.2f}% (θ = {os_res['at_fpir_5_percent']['threshold']:.4f})")

    print("[4/4] Salvataggio grafici e riepilogo JSON...")
    save_plots(ms_res, ver, os_res, out_dir, CONFIG["cmc_max_rank"])

    summary = {
        "extractor": {
            "name": "1D Log-Gabor Multi-Scale",
            "wavelengths": list(STEP2_CONFIG["ms_gabor_wavelengths"]),
            "sigma_on_f": STEP2_CONFIG["ms_gabor_sigma_on_f"],
            "radial_sigma": STEP2_CONFIG["ms_gabor_radial_sigma"],
            "row_step": STEP2_CONFIG["ms_gabor_row_step"],
            "col_step": STEP2_CONFIG["ms_gabor_col_step"],
            "max_shift": STEP2_CONFIG["ms_gabor_max_shift"],
        },
        "closed_set_multisplit": {
            k: v for k, v in ms_res.items() if k not in {"cmc_mean", "cmc_std"}
        },
        "verification_1_to_1": {
            k: v for k, v in ver.items() if k not in {"thresholds", "far", "frr", "gar"}
        },
        "openset_watchlist": {
            k: v for k, v in os_res.items() if k not in {"thresholds", "dir_mean", "fpir_mean", "fnir_mean"}
        },
    }
    summary_path = out_dir / "robust_validation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Completato! Riepilogo salvato in: {summary_path}")


if __name__ == "__main__":
    run_robust_validation()
