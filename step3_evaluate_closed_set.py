import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# 1. CONFIGURAZIONE STEP 3 (VALUTAZIONE BIOMETRICA CLOSED-SET)
# ==============================================================================
CONFIG = {
    "manifest_path": "output_step1/processed_manifest.json",
    "step2_dir": "output_step2",
    "output_dir": "output_step3",
    "cmc_plot_max_rank": 30,
    "candidate_files": [
        "distance_matrix_gabor_multiscale.npz",
        "distance_matrix_gabor.npz",
        "distance_matrix_lbp_grid.npz",
        "distance_matrix_lbp_vertical.npz",
        "distance_matrix_lbp_horizontal.npz",
        "distance_matrix_mobilenetv3_small.npz",
        "distance_matrix_dinov2_vits14.npz",
    ],
}


# ==============================================================================
# 2. METRICHE CLOSED-SET: CMS(k), CMC E INDICE DI DECIDIBILITÀ (d')
# ==============================================================================
def compute_closed_set_cmc(
    dist_matrix: np.ndarray,
    probe_labels: np.ndarray,
    gallery_labels: np.ndarray,
) -> dict:
    """
    Calcola la curva CMC (Cumulative Match Characteristic) a livello di classe
    (1:N Closed-Set). Per ciascuna classe in Gallery con più template (es. 2),
    la distanza Probe-Classe è il minimo delle distanze verso i template della classe.
    """
    unique_classes = np.unique(gallery_labels)
    n_classes = len(unique_classes)
    n_probes = len(probe_labels)

    # Aggregazione per identità in Gallery: shape (n_probes, n_classes)
    class_dist = np.empty((n_probes, n_classes), dtype=np.float32)
    for c_idx, cls in enumerate(unique_classes):
        cols = (gallery_labels == cls)
        class_dist[:, c_idx] = np.min(dist_matrix[:, cols], axis=1)

    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    true_class_idx = np.array([class_to_idx[lbl] for lbl in probe_labels])

    # Ordina le classi per distanza crescente e trova il rango della classe corretta
    sorted_indices = np.argsort(class_dist, axis=1)
    ranks_found = np.where(sorted_indices == true_class_idx[:, None])[1]  # 0-based

    cmc = np.zeros(n_classes, dtype=np.float64)
    for r in ranks_found:
        cmc[r:] += 1.0
    cmc /= float(n_probes)

    return {
        "n_classes": int(n_classes),
        "n_probes": int(n_probes),
        "cmc": cmc,
        "rank1_rr": float(cmc[0]),
        "cms_5": float(cmc[min(4, n_classes - 1)]),
        "cms_10": float(cmc[min(9, n_classes - 1)]),
        "cms_20": float(cmc[min(19, n_classes - 1)]),
        "cms_50": float(cmc[min(49, n_classes - 1)]),
    }


def compute_score_separation(
    dist_matrix: np.ndarray,
    probe_labels: np.ndarray,
    gallery_labels: np.ndarray,
) -> dict:
    """
    Estrae i punteggi Genuine (stessa classe) e Impostor (classi diverse) dalla
    matrice Probe-against-AllGallery e calcola l'indice di decidibilità d'.
    """
    same_mask = (probe_labels[:, None] == gallery_labels[None, :])
    genuine_scores = dist_matrix[same_mask]
    impostor_scores = dist_matrix[~same_mask]

    mu_gen = float(np.mean(genuine_scores))
    std_gen = float(np.std(genuine_scores))
    mu_imp = float(np.mean(impostor_scores))
    std_imp = float(np.std(impostor_scores))

    denom = np.sqrt(0.5 * (std_gen ** 2 + std_imp ** 2))
    d_prime = float(abs(mu_imp - mu_gen) / denom) if denom > 0 else 0.0

    return {
        "n_genuine_pairs": int(genuine_scores.size),
        "n_impostor_pairs": int(impostor_scores.size),
        "mu_genuine": round(mu_gen, 4),
        "std_genuine": round(std_gen, 4),
        "mu_impostor": round(mu_imp, 4),
        "std_impostor": round(std_imp, 4),
        "d_prime": round(d_prime, 4),
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
    }


# ==============================================================================
# 3. GENERAZIONE GRAFICI E REPORT DI VALUTAZIONE
# ==============================================================================
def plot_cmc_comparison(results: list[dict], max_rank: int, out_path: Path):
    plt.figure(figsize=(9, 5.5), dpi=150)
    ranks = np.arange(1, max_rank + 1)

    for res in results:
        cmc_slice = res["cmc"]["cmc"][:max_rank] * 100.0
        label = f"{res['method']} (Rank-1 = {res['cmc']['rank1_rr']*100:.2f}%)"
        plt.plot(ranks, cmc_slice, marker="o", markersize=3.5, linewidth=2.0, label=label)

    plt.title("Curva CMC (Cumulative Match Characteristic) – Closed-Set 1:N")
    plt.xlabel("Rank k")
    plt.ylabel("Cumulative Match Score CMS(k) [%]")
    plt.xlim(1, max_rank)
    plt.ylim(0, 102)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_score_distributions(sep: dict, method_name: str, out_path: Path):
    plt.figure(figsize=(9, 5), dpi=150)
    plt.hist(
        sep["genuine_scores"], bins=60, density=True, alpha=0.6,
        color="#1f77b4", label=f"Genuine (μ={sep['mu_genuine']:.3f}, σ={sep['std_genuine']:.3f})",
    )
    plt.hist(
        sep["impostor_scores"], bins=60, density=True, alpha=0.6,
        color="#d62728", label=f"Impostor (μ={sep['mu_impostor']:.3f}, σ={sep['std_impostor']:.3f})",
    )
    plt.title(f"Distribuzione Punteggi Genuine vs Impostor – {method_name} (d' = {sep['d_prime']:.2f})")
    plt.xlabel("Distanza")
    plt.ylabel("Densità")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_step3():
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    step2_dir = Path(CONFIG["step2_dir"])

    manifest_path = Path(CONFIG["manifest_path"])
    manifest_stats = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_stats = json.load(f).get("statistics", {})

    # Carichiamo tutte le matrici di confronto disponibili (o fallback su distance_matrix.npz)
    npz_files = [step2_dir / name for name in CONFIG["candidate_files"] if (step2_dir / name).exists()]
    if not npz_files:
        fallback = step2_dir / "distance_matrix.npz"
        if not fallback.exists():
            raise FileNotFoundError(f"Nessuna matrice distanze trovata in {step2_dir.resolve()}.")
        npz_files = [fallback]

    evaluated = []
    print("[1/3] Calcolo metriche Closed-Set (CMC, Rank-1 RR, d')...")
    for npz_path in npz_files:
        data = np.load(npz_path)
        dm = data["distance_matrix"]
        pl = data["probe_labels"]
        gl = data["gallery_labels"]
        method = str(data["method_name"]) if "method_name" in data else npz_path.stem

        cmc_res = compute_closed_set_cmc(dm, pl, gl)
        sep_res = compute_score_separation(dm, pl, gl)
        evaluated.append({
            "file": npz_path.name,
            "method": method,
            "cmc": cmc_res,
            "sep": sep_res,
        })
        print(
            f"      - {method:35s} | Rank-1: {cmc_res['rank1_rr']*100:6.2f}% | "
            f"CMS(5): {cmc_res['cms_5']*100:6.2f}% | CMS(10): {cmc_res['cms_10']*100:6.2f}% | "
            f"d': {sep_res['d_prime']:.2f}"
        )

    # Grafico comparativo CMC
    print("[2/3] Generazione grafici CMC e distribuzioni...")
    max_k = min(CONFIG["cmc_plot_max_rank"], evaluated[0]["cmc"]["n_classes"])
    cmc_plot_path = out_dir / "cmc_comparison.png"
    plot_cmc_comparison(evaluated, max_k, cmc_plot_path)

    # Grafico distribuzioni sul metodo con Rank-1 più alto
    best = max(evaluated, key=lambda x: x["cmc"]["rank1_rr"])
    dist_plot_path = out_dir / "score_distributions.png"
    plot_score_distributions(best["sep"], best["method"], dist_plot_path)

    # Salvataggio summary JSON
    summary_payload = {
        "step1_acquisition_metrics": {
            "fte_gallery": manifest_stats.get("fte_gallery"),
            "fta_probe": manifest_stats.get("fta_probe"),
            "closed_set_post_seg": manifest_stats.get("closed_set_post_seg"),
        },
        "methods": [
            {
                "file": e["file"],
                "method": e["method"],
                "n_classes": e["cmc"]["n_classes"],
                "n_probes": e["cmc"]["n_probes"],
                "rank1_rr_percent": round(e["cmc"]["rank1_rr"] * 100.0, 2),
                "cms_5_percent": round(e["cmc"]["cms_5"] * 100.0, 2),
                "cms_10_percent": round(e["cmc"]["cms_10"] * 100.0, 2),
                "cms_20_percent": round(e["cmc"]["cms_20"] * 100.0, 2),
                "cms_50_percent": round(e["cmc"]["cms_50"] * 100.0, 2),
                "decidability_d_prime": e["sep"]["d_prime"],
                "mu_genuine": e["sep"]["mu_genuine"],
                "std_genuine": e["sep"]["std_genuine"],
                "mu_impostor": e["sep"]["mu_impostor"],
                "std_impostor": e["sep"]["std_impostor"],
            }
            for e in evaluated
        ],
    }

    summary_path = out_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("[3/3] Completato!")
    print(f"      Grafico CMC salvato in:          {cmc_plot_path}")
    print(f"      Distribuzioni salvate in:        {dist_plot_path}")
    print(f"      Riepilogo metriche salvato in:   {summary_path}")


if __name__ == "__main__":
    run_step3()
