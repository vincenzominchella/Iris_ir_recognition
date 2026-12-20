"""
Step 4 - Prototipo minimal di Login Biometrico con Webcam (OpenCV).

Funzionalità:
  - Riquadro guida centrale per l'iride con feedback live di posizionamento
    ("Spostati a DESTRA ->", "<- Spostati a SINISTRA", "Avvicinati", ecc.).
  - Enrollment rapido di un nuovo utente (da tasto [E] in live oppure da CLI --enroll).
  - Riconoscimento Open-Set (1:N con soglia di rifiuto theta calibrata in Step 3b).
  - Schermata di benvenuto ("Bentornato, <Nome>!") con tasto Logout per
    riavviare subito un nuovo tentativo di login.

Uso rapido:
  python step4_webcam_login.py                          # avvia webcam live
  python step4_webcam_login.py --camera 1               # usa altra webcam
  python step4_webcam_login.py --enroll "Mario" --image data/CASIA-Iris-Interval/001/L/S1001L01.jpg
  python step4_webcam_login.py --image data/CASIA-Iris-Interval/001/L/S1001L02.jpg  # test senza webcam
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from step1_prepare_and_segment import (
    CONFIG as STEP1_CONFIG,
    normalize_iris_rubber_sheet,
    segment_iris,
)
from step2_extract_and_match import (
    CONFIG as STEP2_CONFIG,
    compute_masked_hamming_distance_matrix,
    extract_multiscale_log_gabor_iriscode,
)


# ==============================================================================
# 1. CONFIGURAZIONE BASE
# ==============================================================================
CONFIG = {
    "db_dir": "users_db",
    "camera_index": 0,
    # Soglia Open-Set consigliata da step3b_robust_validation.py (FPIR <= 1%)
    "match_threshold": 0.343,
    # Frame stabili consecutivi richiesti per l'auto-riconoscimento live
    "stable_frames_required": 8,
    # Dimensione riquadro guida (in frazione di larghezza/altezza frame)
    "roi_width_frac": 0.50,
    "roi_height_frac": 0.55,
    # Tolleranza di centraggio e dimensione pupilla dentro la ROI (normalizzata 280x320)
    "center_tol_x_px": 26.0,
    "center_tol_y_px": 22.0,
    "min_pupil_radius_px": 26.0,
    "max_pupil_radius_px": 68.0,
    # Durata (secondi) del messaggio "Utente non riconosciuto" prima di tornare in scansione
    "reject_display_seconds": 2.5,
}


# ==============================================================================
# 2. GESTIONE TEMPLATE UTENTI (ENROLLMENT & CARICAMENTO DB LOCALE)
# ==============================================================================
def _db_paths(db_dir: str | Path) -> tuple[Path, Path]:
    root = Path(db_dir)
    tpl_dir = root / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    return root / "gallery.json", tpl_dir


def load_gallery(db_dir: str | Path) -> tuple[list[str], np.ndarray | None, np.ndarray | None]:
    manifest_path, _ = _db_paths(db_dir)
    if not manifest_path.exists():
        return [], None, None

    with open(manifest_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    names, codes, masks = [], [], []
    for entry in entries:
        tpl_path = Path(entry["template_path"])
        if not tpl_path.exists():
            continue
        data = np.load(tpl_path)
        names.append(entry["name"])
        codes.append(data["code"])
        masks.append(data["mask"])

    if not names:
        return [], None, None
    return names, np.stack(codes), np.stack(masks)


def extract_template_from_gray(gray_img: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray] | tuple[None, None, None]:
    """
    Esegue Step 1 (segmentazione + normalizzazione Rubber Sheet + mask) e Step 2
    (1D Log-Gabor Multi-Scala) su una singola immagine occhio in scala di grigi.
    """
    seg = segment_iris(gray_img, use_posterization=STEP1_CONFIG["use_isis_posterization"])
    if not seg["success"]:
        return None, None, None

    norm_strip, noise_mask = normalize_iris_rubber_sheet(
        gray_img=gray_img,
        pupil=seg["pupil"],
        iris=seg["iris"],
        reflection_mask=seg["reflection_mask"],
        norm_h=STEP1_CONFIG["norm_height"],
        norm_w=STEP1_CONFIG["norm_width"],
    )
    code, vmask = extract_multiscale_log_gabor_iriscode(
        norm_strip,
        noise_mask,
        wavelengths=STEP2_CONFIG["ms_gabor_wavelengths"],
        sigma_on_f=STEP2_CONFIG["ms_gabor_sigma_on_f"],
        radial_sigma=STEP2_CONFIG["ms_gabor_radial_sigma"],
        row_step=STEP2_CONFIG["ms_gabor_row_step"],
        col_step=STEP2_CONFIG["ms_gabor_col_step"],
    )
    return seg, code, vmask


def enroll_template(name: str, code: np.ndarray, mask: np.ndarray, db_dir: str | Path) -> Path:
    manifest_path, tpl_dir = _db_paths(db_dir)
    entries = []
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name.strip())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tpl_path = tpl_dir / f"{safe_name}_{stamp}.npz"
    np.savez_compressed(tpl_path, code=code, mask=mask)

    entries.append({
        "name": name.strip(),
        "template_path": tpl_path.as_posix(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    return tpl_path


def identify_template(
    code: np.ndarray,
    mask: np.ndarray,
    gallery_names: list[str],
    gallery_codes: np.ndarray | None,
    gallery_masks: np.ndarray | None,
    threshold: float,
) -> dict:
    if not gallery_names or gallery_codes is None or gallery_masks is None:
        return {"status": "empty_db", "name": None, "distance": None}

    dists = compute_masked_hamming_distance_matrix(
        code[None, ...],
        mask[None, ...],
        gallery_codes,
        gallery_masks,
        max_shift=STEP2_CONFIG["ms_gabor_max_shift"],
    )[0]
    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])
    best_name = gallery_names[best_idx]

    if best_dist < threshold:
        return {"status": "matched", "name": best_name, "distance": best_dist}
    return {"status": "rejected", "name": best_name, "distance": best_dist}


# ==============================================================================
# 3. GUIDA POSIZIONAMENTO IRIDE DENTRO IL RIQUADRO
# ==============================================================================
def get_positioning_feedback(roi_gray: np.ndarray) -> tuple[bool, str, dict | None]:
    """
    Ridimensiona la ROI al formato atteso dalla pipeline (320x280), prova a
    rilevare pupilla/limbus e restituisce indicazioni chiare per centrarsi.
    """
    std_w, std_h = 320, 280
    roi_std = cv2.resize(roi_gray, (std_w, std_h), interpolation=cv2.INTER_AREA)

    mean_brightness = float(np.mean(roi_std))
    if mean_brightness < 35.0:
        return False, "Troppo buio: aumenta luce IR", None

    seg = segment_iris(roi_std, use_posterization=STEP1_CONFIG["use_isis_posterization"])
    if not seg["success"]:
        return False, "Occhio non rilevato: centra la pupilla nel riquadro", None

    xp, yp, rp = seg["pupil"]
    cx, cy = std_w / 2.0, std_h / 2.0
    dx = xp - cx
    dy = yp - cy

    # Verifica prima distanza (dimensione pupilla), poi centraggio X/Y
    if rp < CONFIG["min_pupil_radius_px"]:
        return False, "Avvicinati alla webcam", seg
    if rp > CONFIG["max_pupil_radius_px"]:
        return False, "Allontanati leggermente dalla webcam", seg

    if abs(dx) > CONFIG["center_tol_x_px"]:
        hint = "<- Spostati a SINISTRA" if dx > 0 else "Spostati a DESTRA ->"
        return False, hint, seg
    if abs(dy) > CONFIG["center_tol_y_px"]:
        hint = "Spostati in ALTO ^" if dy > 0 else "Spostati in BASSO v"
        return False, hint, seg

    return True, "Posizione OK! Resta fermo...", seg


# ==============================================================================
# 4. INTERFACCIA GRAFICA OPENCV (LOGIN -> WELCOME -> LOGOUT)
# ==============================================================================
def draw_banner(canvas: np.ndarray, text: str, bg_color: tuple[int, int, int], y: int = 0, height: int = 56):
    cv2.rectangle(canvas, (0, y), (canvas.shape[1], y + height), bg_color, -1)
    cv2.putText(
        canvas, text, (18, y + int(height * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA,
    )


def _put_centered_text(
    canvas: np.ndarray,
    text: str,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(24, (canvas.shape[1] - tw) // 2)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_welcome_screen(user_name: str, distance: float, threshold: float, size: tuple[int, int] = (720, 480)) -> np.ndarray:
    w, h = size
    # Nota: OpenCV usa ordine BGR -> (42, 34, 28) è blu-grigio scuro elegante
    screen = np.full((h, w, 3), (42, 34, 28), dtype=np.uint8)
    cv2.rectangle(screen, (20, 20), (w - 20, h - 20), (95, 205, 110), 3)

    _put_centered_text(screen, "ACCESSO AUTORIZZATO", int(h * 0.23), 0.85, (110, 225, 130), 2)
    _put_centered_text(screen, f"Bentornato, {user_name}!", int(h * 0.46), 1.30, (255, 255, 255), 3)
    _put_centered_text(
        screen,
        f"Hamming Distance: {distance:.4f}  (soglia < {threshold:.3f})",
        int(h * 0.60), 0.62, (215, 205, 195), 1,
    )

    btn_y0, btn_y1 = int(h * 0.75), int(h * 0.87)
    cv2.rectangle(screen, (90, btn_y0), (w - 90, btn_y1), (68, 56, 46), -1)
    cv2.rectangle(screen, (90, btn_y0), (w - 90, btn_y1), (155, 135, 120), 2)
    _put_centered_text(
        screen,
        "[L] / [SPAZIO] Logout (nuovo login)   |   [Q] Esci",
        (btn_y0 + btn_y1) // 2 + 6, 0.55, (245, 242, 238), 1,
    )
    return screen


def run_webcam_loop(db_dir: str, camera_index: int, threshold: float):
    gallery_names, gallery_codes, gallery_masks = load_gallery(db_dir)
    print(f"[DB] Template caricati: {len(gallery_names)} ({len(set(gallery_names))} utenti unici)")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Impossibile aprire la webcam (indice {camera_index}). "
            "Usa --camera <n> oppure --image <path> per testare senza webcam."
        )

    window_name = "Iris IR Login"
    state = "LOGIN"
    stable_count = 0
    matched_user = ""
    matched_dist = 0.0
    reject_until = 0.0
    reject_msg = ""

    print("[INFO] Comandi: [SPAZIO] verifica manuale | [E] registra utente | [L] logout | [Q] esci")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            # Specchia il frame per rendere naturali "Spostati a sinistra/destra"
            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            if state == "WELCOME":
                screen = render_welcome_screen(matched_user, matched_dist, threshold, (max(fw, 720), max(fh, 480)))
                cv2.imshow(window_name, screen)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("l"), ord("L"), ord(" "), 13):  # Logout -> riparte da capo
                    state = "LOGIN"
                    stable_count = 0
                elif key in (ord("q"), ord("Q"), 27):
                    break
                continue

            # Coordinate riquadro guida centrale per l'iride
            rw = int(fw * CONFIG["roi_width_frac"])
            rh = int(fh * CONFIG["roi_height_frac"])
            x0 = (fw - rw) // 2
            y0 = (fh - rh) // 2
            x1, y1 = x0 + rw, y0 + rh

            gray_roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            is_ok, hint, seg = get_positioning_feedback(gray_roi)

            # Disegno sovrimpressioni guidate
            box_color = (50, 220, 90) if is_ok else (0, 180, 255)
            cv2.rectangle(frame, (x0, y0), (x1, y1), box_color, 3)
            # Mirino centrale
            cx_f, cy_f = (x0 + x1) // 2, (y0 + y1) // 2
            cv2.circle(frame, (cx_f, cy_f), int(min(rw, rh) * 0.22), box_color, 1)

            if seg is not None:
                sx, sy = rw / 320.0, rh / 280.0
                xp, yp, rp = seg["pupil"]
                xi, yi, ri = seg["iris"]
                cv2.circle(frame, (int(x0 + xp * sx), int(y0 + yp * sy)), int(rp * sx), (0, 255, 0), 2)
                cv2.circle(frame, (int(x0 + xi * sx), int(y0 + yi * sy)), int(ri * sx), (0, 0, 255), 2)

            now = time.time()
            if now < reject_until:
                draw_banner(frame, reject_msg, (40, 40, 190), y=0)
                stable_count = 0
            else:
                banner_bg = (30, 130, 60) if is_ok else (40, 50, 65)
                draw_banner(frame, hint, banner_bg, y=0)

            footer_txt = (
                f"Utenti registrati: {len(set(gallery_names))} | "
                "[E] Enroll | [SPAZIO] Scatta | [Q] Esci"
            )
            cv2.rectangle(frame, (0, fh - 38), (fw, fh), (25, 28, 34), -1)
            cv2.putText(frame, footer_txt, (14, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 225, 230), 1, cv2.LINE_AA)

            if is_ok and now >= reject_until:
                stable_count += 1
                prog = min(1.0, stable_count / float(CONFIG["stable_frames_required"]))
                cv2.rectangle(frame, (x0, y1 + 8), (x0 + int(rw * prog), y1 + 18), (50, 220, 90), -1)
            else:
                stable_count = 0

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("e"), ord("E")):
                roi_std = cv2.resize(gray_roi, (320, 280), interpolation=cv2.INTER_AREA)
                _, code, vmask = extract_template_from_gray(roi_std)
                if code is None:
                    reject_msg = "Enrollment fallito: iride non segmentata"
                    reject_until = time.time() + CONFIG["reject_display_seconds"]
                else:
                    user_name = input("Inserisci nome utente da registrare: ").strip()
                    if user_name:
                        tpl_path = enroll_template(user_name, code, vmask, db_dir)
                        gallery_names, gallery_codes, gallery_masks = load_gallery(db_dir)
                        print(f"[ENROLL] Salvato template per '{user_name}' in {tpl_path}")
                stable_count = 0
                continue

            trigger_match = (stable_count >= CONFIG["stable_frames_required"]) or (key == ord(" "))
            if trigger_match and now >= reject_until:
                stable_count = 0
                roi_std = cv2.resize(gray_roi, (320, 280), interpolation=cv2.INTER_AREA)
                _, code, vmask = extract_template_from_gray(roi_std)
                if code is None:
                    reject_msg = "Segmentazione fallita: riprova centrando l'occhio"
                    reject_until = time.time() + CONFIG["reject_display_seconds"]
                    continue

                res = identify_template(code, vmask, gallery_names, gallery_codes, gallery_masks, threshold)
                if res["status"] == "empty_db":
                    reject_msg = "DB vuoto! Premi [E] per registrare un utente"
                    reject_until = time.time() + CONFIG["reject_display_seconds"]
                elif res["status"] == "matched":
                    matched_user = res["name"]
                    matched_dist = res["distance"]
                    state = "WELCOME"
                    print(f"[LOGIN OK] Bentornato, {matched_user}! (HD = {matched_dist:.4f} < {threshold:.3f})")
                else:
                    reject_msg = f"Utente non riconosciuto (HD = {res['distance']:.3f} >= {threshold:.3f})"
                    reject_until = time.time() + CONFIG["reject_display_seconds"]
                    print(f"[LOGIN KO] Rifiutato (piu vicino: {res['name']}, HD = {res['distance']:.4f})")
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ==============================================================================
# 5. CLI (SUPPORTO TEST / ENROLLMENT DA FILE IMMAGINE SENZA WEBCAM)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Step 4 - Login biometrico iride con webcam")
    parser.add_argument("--db-dir", default=CONFIG["db_dir"], help="Cartella database utenti (default: users_db)")
    parser.add_argument("--camera", type=int, default=CONFIG["camera_index"], help="Indice webcam OpenCV (default: 0)")
    parser.add_argument("--threshold", type=float, default=CONFIG["match_threshold"], help="Soglia Hamming Open-Set")
    parser.add_argument("--enroll", type=str, default=None, help="Nome utente da registrare da immagine (--image)")
    parser.add_argument("--image", type=str, default=None, help="Percorso immagine occhio per enrollment o test login")
    parser.add_argument("--no-gui", action="store_true", help="Con --image, stampa solo il risultato senza aprire finestre")
    args = parser.parse_args()

    if args.image:
        gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Immagine non trovata o illeggibile: {args.image}")

        seg, code, vmask = extract_template_from_gray(gray)
        if code is None:
            print("[ERRORE] Segmentazione fallita sull'immagine fornita.")
            raise SystemExit(1)

        if args.enroll:
            tpl_path = enroll_template(args.enroll, code, vmask, args.db_dir)
            print(f"[ENROLL OK] Utente '{args.enroll}' registrato -> {tpl_path}")
            return

        gallery_names, gallery_codes, gallery_masks = load_gallery(args.db_dir)
        res = identify_template(code, vmask, gallery_names, gallery_codes, gallery_masks, args.threshold)
        if res["status"] == "empty_db":
            print("[INFO] Nessun utente registrato nel DB.")
        elif res["status"] == "matched":
            print(f"[LOGIN OK] Bentornato, {res['name']}! (HD = {res['distance']:.4f} < {args.threshold:.3f})")
            if not args.no_gui:
                screen = render_welcome_screen(res["name"], res["distance"], args.threshold)
                cv2.imshow("Iris IR Login", screen)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        else:
            print(f"[LOGIN KO] Utente non riconosciuto (piu vicino: {res['name']}, HD = {res['distance']:.4f} >= {args.threshold:.3f})")
        return

    run_webcam_loop(args.db_dir, args.camera, args.threshold)


if __name__ == "__main__":
    main()
