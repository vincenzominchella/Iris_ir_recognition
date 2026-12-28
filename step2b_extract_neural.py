"""
Step 2b: Estrazione feature e matching con reti neurali pre-addestrate
(MobileNetV3-Small e DINOv2 ViT-S/14) senza alcun riaddestramento.

Produce due matrici di distanza in output_step2/ nello stesso formato
degli altri metodi dello Step 2, pronte per step3_evaluate_closed_set.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models


# =====================================================================
# CONFIGURAZIONE
# =====================================================================
DATASETS = {
    "casia": {
        "name": "CASIA-Iris-Interval",
        "step1_dir": Path("output_step1_casia"),
        "step2_dir": Path("output_step2_casia"),
    },
    "mmu": {
        "name": "MMU-Iris-Database",
        "step1_dir": Path("output_step1_mmu"),
        "step2_dir": Path("output_step2_mmu"),
    },
}

CONFIG = {
    "manifest_path": Path("output_step1_casia/processed_manifest.json"),
    "step1_dir": Path("output_step1_casia"),
    "step2_dir": Path("output_step2_casia"),
    "ref_dist_path": Path("output_step2_casia/distance_matrix_gabor_multiscale.npz"),
    "shifts": [-6, -3, 0, 3, 6],   # Piccoli spostamenti laterali (come max_shift=6)
    "batch_size": 64,
}


# =====================================================================
# CARICAMENTO DATI ALLINEATO ALLO STEP 1 / STEP 2
# =====================================================================
def _find_npz_path(item: dict, step1_dir: Path) -> Path | None:
    """Trova il percorso del file .npz dentro una voce del manifest."""
    candidate_keys = (
        "tensor_path", "npz_path", "normalized_path",
        "output_path", "tensor_file", "file_path", "path",
    )
    raw = None
    for k in candidate_keys:
        v = item.get(k)
        if isinstance(v, str) and v.endswith(".npz"):
            raw = v
            break
    if raw is None:
        for v in item.values():
            if isinstance(v, str) and v.endswith(".npz"):
                raw = v
                break
    if raw is None:
        return None

    p = Path(raw)
    if p.exists():
        return p
    for base in (step1_dir, step1_dir / "normalized_tensors"):
        alt = base / p.name if not (base / p).exists() else (base / p)
        if alt.exists():
            return alt
    return None


def _find_source(item: dict) -> str | None:
    """Trova il nome/percorso dell'immagine sorgente dentro una voce del manifest."""
    for k in ("source", "source_path", "image_path", "original_path", "input_path", "img_path"):
        v = item.get(k)
        if isinstance(v, str):
            return v
    for v in item.values():
        if isinstance(v, str) and v.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            return v
    return None


def _find_label(item: dict) -> str | None:
    for k in ("label", "class_id", "eye_id", "subject_eye", "class", "identity"):
        v = item.get(k)
        if v is not None:
            return str(v)
    return None


def _collect_records(data_obj):
    """Estrae la lista di record da manifest['data'] qualunque sia la sua struttura."""
    records = []
    if isinstance(data_obj, list):
        for x in data_obj:
            if isinstance(x, dict):
                records.append(x)
    elif isinstance(data_obj, dict):
        for split_key, val in data_obj.items():
            if isinstance(val, list):
                for x in val:
                    if isinstance(x, dict):
                        rec = dict(x)
                        rec.setdefault("split", split_key)
                        records.append(rec)
    return records


def load_dataset_splits():
    """Carica Gallery e Probe nello stesso identico ordine di Log-Gabor."""
    with open(CONFIG["manifest_path"], "r", encoding="utf-8") as f:
        manifest = json.load(f)

    records = _collect_records(manifest["data"])
    if not records:
        raise RuntimeError("Nessun record trovato in processed_manifest.json['data'].")

    # Mappa immagine sorgente -> file .npz normalizzato
    source_to_npz = {}
    name_to_npz = {}
    for rec in records:
        npz_p = _find_npz_path(rec, CONFIG["step1_dir"])
        src = _find_source(rec)
        if npz_p is not None and src is not None:
            source_to_npz[src] = npz_p
            name_to_npz[Path(src).name] = npz_p

    # Se esiste la matrice di Log-Gabor, usiamo il suo ordine esatto (garanzia 100% compatibilità Step 3)
    if CONFIG["ref_dist_path"].exists():
        ref = np.load(CONFIG["ref_dist_path"], allow_pickle=True)
        g_sources = ref["gallery_sources"]
        p_sources = ref["probe_sources"]
        g_labels = ref["gallery_labels"]
        p_labels = ref["probe_labels"]

        def resolve_paths(sources):
            paths = []
            for s in sources:
                s_str = str(s)
                p = source_to_npz.get(s_str) or name_to_npz.get(Path(s_str).name)
                if p is None:
                    # Fallback sul nome file in output_step1/normalized_tensors
                    stem = Path(s_str).stem
                    cand = CONFIG["step1_dir"] / "normalized_tensors" / f"{stem}.npz"
                    if cand.exists():
                        p = cand
                if p is None:
                    raise FileNotFoundError(
                        f"Impossibile trovare il file .npz per '{s_str}'. "
                        f"Esempio voce manifest: {records[0]}"
                    )
                paths.append(p)
            return paths

        g_paths = resolve_paths(g_sources)
        p_paths = resolve_paths(p_sources)
        return g_paths, g_labels, g_sources, p_paths, p_labels, p_sources

    # Fallback se non esiste ref_dist_path
    g_paths, g_labels, g_sources = [], [], []
    p_paths, p_labels, p_sources = [], [], []
    for rec in records:
        if rec.get("status", "success") not in ("success", "ok", True, None):
            continue
        split = str(rec.get("split", "")).lower()
        npz_p = _find_npz_path(rec, CONFIG["step1_dir"])
        src = _find_source(rec)
        lbl = _find_label(rec)
        if npz_p is None:
            continue
        if "gallery" in split:
            g_paths.append(npz_p)
            g_labels.append(lbl)
            g_sources.append(src)
        elif "probe" in split:
            p_paths.append(npz_p)
            p_labels.append(lbl)
            p_sources.append(src)

    return (
        g_paths, np.array(g_labels), np.array(g_sources),
        p_paths, np.array(p_labels), np.array(p_sources),
    )


def load_all_tensors(npz_paths):
    """Legge tutte le strisce iride e le relative maschere in memoria."""
    imgs = []
    valids = []
    for p in npz_paths:
        d = np.load(p)
        iris = d["iris_norm"].astype(np.float32)
        if iris.max() > 1.5:
            iris = iris / 255.0
        mask_bad = d["mask"] > 0.5  # 0=ROI valida, 1=occlusione (ciglia/palpebre)
        valid = ~mask_bad

        # Copriamo le occlusioni con la luminosità media della sola iride pulita
        fill_val = float(iris[valid].mean()) if valid.any() else 0.5
        clean = np.where(mask_bad, fill_val, iris).astype(np.float32)

        imgs.append(clean)
        valids.append(valid.astype(np.float32))

    return np.stack(imgs, axis=0), np.stack(valids, axis=0)


# =====================================================================
# ESTRAZIONE EMBEDDING CON LE DUE RETI
# =====================================================================
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _prepare_batch(imgs_np, valids_np, target_hw, device):
    """Ridimensiona, replica su 3 canali e applica normalizzazione ImageNet."""
    x = torch.from_numpy(imgs_np).unsqueeze(1).to(device)         # (B, 1, 64, 256)
    v = torch.from_numpy(valids_np).unsqueeze(1).to(device)       # (B, 1, 64, 256)

    x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)  # Le reti pre-addestrate vogliono 3 canali RGB

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x, v


@torch.no_grad()
def extract_mobilenet_embeddings(model, imgs_np, valids_np, device, batch_size=64):
    """Estrae una firma da 576 numeri da MobileNetV3-Small usando solo le zone pulite."""
    out_list = []
    n = len(imgs_np)
    for i in range(0, n, batch_size):
        x, v = _prepare_batch(imgs_np[i:i + batch_size], valids_np[i:i + batch_size], (128, 256), device)
        fmap = model.features(x)  # (B, 576, 4, 8)

        # Riduciamo la maschera alla stessa griglia (4x8) per fare media solo sui blocchi puliti
        w = F.interpolate(v, size=fmap.shape[-2:], mode="area")
        w_sum = w.sum(dim=(2, 3))
        masked_avg = (fmap * w).sum(dim=(2, 3)) / w_sum.clamp(min=1e-6)
        plain_avg = fmap.mean(dim=(2, 3))

        emb = torch.where(w_sum > 1e-4, masked_avg, plain_avg)
        emb = F.normalize(emb, p=2, dim=1)
        out_list.append(emb.cpu().numpy())

    return np.concatenate(out_list, axis=0)


@torch.no_grad()
def extract_dinov2_embeddings(model, imgs_np, valids_np, device, batch_size=64):
    """Estrae una firma da 768 numeri da DINOv2 (riassunto globale + dettagli locali puliti)."""
    out_list = []
    n = len(imgs_np)
    # 70x280 mantiene le proporzioni 1:4 della striscia iride ed è multiplo di 14 (patch DINOv2)
    target_hw = (70, 280)
    grid_hw = (target_hw[0] // 14, target_hw[1] // 14)  # 5 x 20 = 100 riquadri

    for i in range(0, n, batch_size):
        x, v = _prepare_batch(imgs_np[i:i + batch_size], valids_np[i:i + batch_size], target_hw, device)
        feats = model.forward_features(x)

        cls_tok = F.normalize(feats["x_norm_clstoken"], p=2, dim=1)          # (B, 384)
        patch_tok = feats["x_norm_patchtokens"]                               # (B, 100, 384)

        w = F.interpolate(v, size=grid_hw, mode="area").flatten(1).unsqueeze(-1)  # (B, 100, 1)
        w_sum = w.sum(dim=1)
        masked_patch = (patch_tok * w).sum(dim=1) / w_sum.clamp(min=1e-6)
        plain_patch = patch_tok.mean(dim=1)

        patch_avg = torch.where(w_sum > 1e-4, masked_patch, plain_patch)
        patch_avg = F.normalize(patch_avg, p=2, dim=1)

        emb = F.normalize(torch.cat([cls_tok, patch_avg], dim=1), p=2, dim=1)  # (B, 768)
        out_list.append(emb.cpu().numpy())

    return np.concatenate(out_list, axis=0)


def compute_shift_invariant_cosine_distance(
    extract_fn, model, g_imgs, g_valids, p_imgs, p_valids, device
):
    """
    Calcola la distanza coseno (0 = identiche, più alto = diverse)
    prendendo il miglior allineamento tra i piccoli shift orizzontali.
    """
    p_emb = extract_fn(model, p_imgs, p_valids, device, CONFIG["batch_size"])

    best_dist = None
    for s in CONFIG["shifts"]:
        if s == 0:
            g_s_imgs, g_s_valids = g_imgs, g_valids
        else:
            g_s_imgs = np.roll(g_imgs, shift=s, axis=2)
            g_s_valids = np.roll(g_valids, shift=s, axis=2)

        g_emb = extract_fn(model, g_s_imgs, g_s_valids, device, CONFIG["batch_size"])
        # Distanza coseno = 1 - prodotto scalare tra vettori normalizzati
        dist_s = (1.0 - np.matmul(p_emb, g_emb.T)).astype(np.float32)

        if best_dist is None:
            best_dist = dist_s
        else:
            best_dist = np.minimum(best_dist, dist_s)

    return np.clip(best_dist, 0.0, 2.0)


def run_and_save(
    model_name, method_label, out_filename, model, extract_fn,
    g_imgs, g_valids, g_labels, g_sources,
    p_imgs, p_valids, p_labels, p_sources,
    device,
):
    print(f"\n--- Avvio {model_name} (device: {device}) ---")
    t0 = time.time()

    # Controllo veloce su 2 immagini: se MPS ha un'operazione non supportata, passa in automatico a CPU
    active_device = device
    try:
        model = model.to(active_device).eval()
        _ = extract_fn(model, g_imgs[:2], g_valids[:2], active_device, batch_size=2)
    except Exception as exc:
        print(f"[Avviso] {active_device} non supporta un'operazione di {model_name} ({exc}). Passo a CPU.")
        active_device = torch.device("cpu")
        model = model.to(active_device).eval()

    dist_matrix = compute_shift_invariant_cosine_distance(
        extract_fn, model, g_imgs, g_valids, p_imgs, p_valids, active_device
    )

    # Anteprima rapida Rank-1 Closed-Set
    best_match_idx = np.argmin(dist_matrix, axis=1)
    rank1 = float(np.mean(g_labels[best_match_idx] == p_labels) * 100.0)
    elapsed = time.time() - t0

    out_path = CONFIG["step2_dir"] / out_filename
    np.savez_compressed(
        out_path,
        distance_matrix=dist_matrix,
        probe_labels=p_labels,
        gallery_labels=g_labels,
        probe_sources=p_sources,
        gallery_sources=g_sources,
        method_name=np.array(method_label),
    )

    print(f"Completato in {elapsed:.1f}s -> salvato in {out_path}")
    print(f"Anteprima Rank-1 RR ({method_label}): {rank1:.2f}%")


# =====================================================================
# MAIN
# =====================================================================
def run_dataset(dataset_key: str, device, mobilenet, dinov2):
    ds = DATASETS[dataset_key]
    CONFIG["step1_dir"] = ds["step1_dir"]
    CONFIG["step2_dir"] = ds["step2_dir"]
    CONFIG["manifest_path"] = ds["step1_dir"] / "processed_manifest.json"
    CONFIG["ref_dist_path"] = ds["step2_dir"] / "distance_matrix_gabor_multiscale.npz"
    CONFIG["step2_dir"].mkdir(parents=True, exist_ok=True)

    print(f"\n=== [{ds['name']}] Caricamento tensori normalizzati dallo Step 1... ===")
    g_paths, g_labels, g_sources, p_paths, p_labels, p_sources = load_dataset_splits()
    print(f"Gallery: {len(g_paths)} immagini | Probe: {len(p_paths)} immagini")

    g_imgs, g_valids = load_all_tensors(g_paths)
    p_imgs, p_valids = load_all_tensors(p_paths)

    run_and_save(
        model_name="MobileNetV3-Small",
        method_label="MobileNetV3-Small (Pretrained)",
        out_filename="distance_matrix_mobilenetv3_small.npz",
        model=mobilenet,
        extract_fn=extract_mobilenet_embeddings,
        g_imgs=g_imgs, g_valids=g_valids, g_labels=g_labels, g_sources=g_sources,
        p_imgs=p_imgs, p_valids=p_valids, p_labels=p_labels, p_sources=p_sources,
        device=device,
    )
    run_and_save(
        model_name="DINOv2 ViT-S/14",
        method_label="DINOv2 ViT-S/14 (Pretrained)",
        out_filename="distance_matrix_dinov2_vits14.npz",
        model=dinov2,
        extract_fn=extract_dinov2_embeddings,
        g_imgs=g_imgs, g_valids=g_valids, g_labels=g_labels, g_sources=g_sources,
        p_imgs=p_imgs, p_valids=p_valids, p_labels=p_labels, p_sources=p_sources,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description="Step 2b: Estrazione neural (CASIA & MMU)")
    parser.add_argument("--dataset", choices=["all", "casia", "mmu"], default="all")
    args = parser.parse_args()

    device = get_device()
    print(f"Dispositivo rilevato: {device}")

    print("\nScaricamento/caricamento MobileNetV3-Small...")
    mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    print("Scaricamento/caricamento DINOv2 (dinov2_vits14)...")
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

    keys = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for k in keys:
        run_dataset(k, device, mobilenet, dinov2)

    print("\nTutto pronto! Ora puoi eseguire step3_evaluate_closed_set.py.")


if __name__ == "__main__":
    main()