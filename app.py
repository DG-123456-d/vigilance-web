# Vigilance Appli Damien - Version Web (Render + Hugging Face)
import csv
import io
import json
import sqlite3
import threading
import os
import re
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Imports optionnels pour la génération des cartes zoomées infra-départementales (RETEX)
try:
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw
    HAS_IMG_LIBS = True
except Exception:
    HAS_IMG_LIBS = False

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "Damien-G/vigilance-db").strip()
HF_PDF_REPO = os.environ.get("HF_PDF_REPO", "Damien-G/vigilance-v6-pdf").strip()
HF_ZIP_REPO = os.environ.get("HF_ZIP_REPO", "Damien-G/vigilance-hist-zip").strip()
CACHE_DIR = DATA_DIR / "cache_cartes"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_CACHE_BYTES = int(os.environ.get("MAX_CACHE_MB", "150")) * 1024 * 1024
_CACHE_LOCK = threading.Lock()
_PDF_INDEX = []       # Liste triée des chemins relatifs 'YYYY/MM/fichier.pdf'
_PDF_BY_DAY = {}      # 'YYYYMMDD' -> [rel_path, ...]
_PDF_BY_NAME = {}     # 'fichier.pdf' -> rel_path
_ZIP_INDEX = {}       # 'vigilance_yyyy_mm_dd.zip' -> rel_path

DB_PATH = DATA_DIR / "vigilance_v6.db"
DB_HIST_PATH = DATA_DIR / "vigilance_2001_2022.db"
ZIP_HIST_DIR = BASE_DIR / "raw_2001_2022_zip"
PDF_DIR = BASE_DIR / "raw_v6_pdf"
META_DIR = BASE_DIR / "meta"
HIST_END = "2022-11-27"
_HIST_ZIP_CACHE = None
MASQUE_PATH = META_DIR / "masque_departements_v6.npz"
PORT = int(os.environ.get("PORT", "7860"))


def download_db_if_missing(filename: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[OK] {filename} déjà présent ({dest.stat().st_size / (1024*1024):.1f} Mo)")
        return
    url = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main/{filename}"
    print(f"[DL] Téléchargement de {filename} depuis {url} ...", flush=True)
    tmp = dest.with_suffix(".db.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "VigilanceWeb/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[OK] {filename} téléchargé ({dest.stat().st_size / (1024*1024):.1f} Mo)", flush=True)

def _prune_cache_if_needed():
    try:
        files = [p for p in CACHE_DIR.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total <= MAX_CACHE_BYTES:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        for p in files:
            if total <= int(MAX_CACHE_BYTES * 0.75):
                break
            sz = p.stat().st_size
            try:
                p.unlink()
                total -= sz
            except Exception:
                pass
    except Exception:
        pass


def fetch_hf_cached(repo_id: str, rel_path: str, prefix: str) -> Path | None:
    if not repo_id or not rel_path:
        return None
    rel_clean = rel_path.lstrip("/")
    dest = CACHE_DIR / prefix / rel_clean
    if dest.exists() and dest.stat().st_size > 0:
        try:
            os.utime(dest, None)
        except Exception:
            pass
        return dest
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(rel_clean, safe='/')}"
    with _CACHE_LOCK:
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VigilanceWeb/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            _prune_cache_if_needed()
            return dest
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
            return None


def load_remote_indexes():
    global _PDF_INDEX, _PDF_BY_DAY, _PDF_BY_NAME, _ZIP_INDEX
    # Index PDF V6
    if HF_PDF_REPO:
        p = fetch_hf_cached(HF_PDF_REPO, "pdf_index.json", "idx")
        if p and p.exists():
            try:
                _PDF_INDEX = json.loads(p.read_text(encoding="utf-8"))
                _PDF_BY_DAY = {}
                _PDF_BY_NAME = {}
                for rel in _PDF_INDEX:
                    name = rel.rsplit("/", 1)[-1]
                    _PDF_BY_NAME[name] = rel
                    if len(name) >= 8 and name[:8].isdigit():
                        _PDF_BY_DAY.setdefault(name[:8], []).append(rel)
                print(f"[OK] Index PDF distant chargé ({len(_PDF_INDEX)} fichiers)", flush=True)
            except Exception as e:
                print(f"[AVERTISSEMENT] Index PDF illisible : {e}", flush=True)
        # Masque optionnel pour les zooms onglet 6
        if not MASQUE_PATH.exists():
            m = fetch_hf_cached(HF_PDF_REPO, "masque_departements_v6.npz", "idx")
            if m and m.exists():
                META_DIR.mkdir(parents=True, exist_ok=True)
                try:
                    MASQUE_PATH.write_bytes(m.read_bytes())
                    print("[OK] masque_departements_v6.npz récupéré.", flush=True)
                except Exception:
                    pass
    # Index ZIP GIF 2001-2022
    if HF_ZIP_REPO:
        z = fetch_hf_cached(HF_ZIP_REPO, "zip_index.json", "idx")
        if z and z.exists():
            try:
                _ZIP_INDEX = json.loads(z.read_text(encoding="utf-8"))
                print(f"[OK] Index ZIP distant chargé ({len(_ZIP_INDEX)} archives)", flush=True)
            except Exception as e:
                print(f"[AVERTISSEMENT] Index ZIP illisible : {e}", flush=True)


# Paramètres de grille PDF identiques à 05_analyser_infra.py
PDF_SCALE = 3.0
GRID_X = [1292, 1664, 2033, 2399]
GRID_Y = [519, 888, 1257, 1626]
MAP_W = 310
MAP_H = 310
PHEN_TO_GRID = {
    "3": (0, 0),  # Orages
    "2": (0, 1),  # Pluie-inondation
    "1": (1, 0),  # Vent
    "9": (1, 1),  # Vagues-submersion
    "6": (1, 2),  # Canicule
    "5": (2, 0),  # Neige-verglas
    "8": (2, 1),  # Avalanches
    "7": (2, 2),  # Grand Froid
}

_DEP_MASKS_CACHE = None
_SAISON_CACHE = {}  # pdf_name -> {"J": set(phens_hors_periode), "J1": set(phens_hors_periode)}
PHENOMENES_SAISONNIERS = ("6", "7", "8")

COULEURS_NOMS = {-1: "Inconnu / non diffusé", 0: "Hors validité", 1: "Vert", 2: "Jaune", 3: "Orange", 4: "Rouge"}
PHENOMENES = {
    "1": "Vent",
    "2": "Pluie-inondation",
    "3": "Orages",
    "4": "Crues (Vigicrues)",
    "5": "Neige-verglas",
    "6": "Canicule",
    "7": "Grand Froid",
    "8": "Avalanches",
    "9": "Vagues-submersion",
}

PHEN_ID_TO_HIST = {
    "1": "Vent",
    "2": "Pluie-inondation",
    "3": "Orages",
    "4": "Crues",
    "5": "Neige-verglas",
    "6": "Canicule",
    "7": "Grand Froid",
    "8": "Avalanches",
    "9": "Vagues-submersion",
}
HIST_TO_PHEN_ID = {v: k for k, v in PHEN_ID_TO_HIST.items()}

# --- REFERENTIEL ZONES DE DEFENSE (ZDS) & DIR ---
ZDS_DEPS = {
    "ZDS Nord": ["02", "59", "60", "62", "80"],
    "ZDS Île-de-France": ["75", "77", "78", "91", "92", "93", "94", "95"],
    "ZDS Ouest": ["14", "18", "22", "27", "28", "29", "35", "36", "37", "41", "44", "45", "49", "50", "53", "56", "61", "72", "76", "85"],
    "ZDS Est": ["08", "10", "21", "25", "39", "51", "52", "54", "55", "57", "58", "67", "68", "70", "71", "88", "89", "90"],
    "ZDS Sud-Est": ["01", "03", "07", "15", "26", "38", "42", "43", "63", "69", "73", "74"],
    "ZDS Sud-Ouest": ["16", "17", "19", "23", "24", "33", "40", "47", "64", "79", "86", "87"],
    "ZDS Sud": ["04", "05", "06", "09", "11", "12", "13", "2A", "2B", "30", "31", "32", "34", "46", "48", "65", "66", "81", "82", "83", "84"],
}
MIDI_PYRENEES = {"09", "12", "31", "32", "46", "65", "81", "82"}

DEP_TO_ZDS = {}
DEP_TO_DIR = {}
for _zds, _deps in ZDS_DEPS.items():
    for _d in _deps:
        DEP_TO_ZDS[_d] = _zds
        if _zds == "ZDS Nord":
            DEP_TO_DIR[_d] = "DIR N"
        elif _zds == "ZDS Île-de-France":
            DEP_TO_DIR[_d] = "DIR IF"
        elif _zds == "ZDS Ouest":
            DEP_TO_DIR[_d] = "DIR O"
        elif _zds == "ZDS Est":
            DEP_TO_DIR[_d] = "DIR NE"
        elif _zds == "ZDS Sud-Est":
            DEP_TO_DIR[_d] = "DIR CE"
        elif _zds == "ZDS Sud-Ouest":
            DEP_TO_DIR[_d] = "DIR SO"
        elif _zds == "ZDS Sud":
            DEP_TO_DIR[_d] = "DIR SO" if _d in MIDI_PYRENEES else "DIR SE"

LISTE_ZDS = ["ZDS Île-de-France", "ZDS Ouest", "ZDS Nord", "ZDS Est", "ZDS Sud-Est", "ZDS Sud", "ZDS Sud-Ouest"]
LISTE_DIR = ["DIR IF", "DIR O", "DIR N", "DIR NE", "DIR CE", "DIR SE", "DIR SO"]


def get_zds(domain_id: str) -> str:
    base = domain_id[:2] if len(domain_id) == 4 and domain_id.endswith("10") else domain_id
    return DEP_TO_ZDS.get(base, "Autre")


def get_dir(domain_id: str) -> str:
    base = domain_id[:2] if len(domain_id) == 4 and domain_id.endswith("10") else domain_id
    return DEP_TO_DIR.get(base, "Autre")


def match_zone(domain_id: str, zone_filter: str) -> bool:
    if not zone_filter or zone_filter == "ALL":
        return True
    if zone_filter.startswith("ZDS:"):
        return get_zds(domain_id) == zone_filter[4:]
    if zone_filter.startswith("DIR:"):
        return get_dir(domain_id) == zone_filter[4:]
    return True


def parse_custom_deps(deps_str: str):
    if not deps_str:
        return set()
    return {d.strip().upper() for d in deps_str.split(",") if d.strip() and d.strip() != "99"}


def match_territory(domain_id: str, zone: str, custom_deps: set) -> bool:
    base = domain_id[:2] if len(domain_id) == 4 and domain_id.endswith("10") else domain_id
    if base == "99" or base == "FRA":
        return False
    if zone == "CUSTOM":
        return base in custom_deps if custom_deps else True
    return match_zone(base, zone)


def parse_phens(phens_str: str):
    if not phens_str or phens_str == "ALL":
        return ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    return [p.strip() for p in phens_str.split(",") if p.strip() in PHENOMENES]


def paris_offset_hours(dt_utc: datetime) -> int:
    year = dt_utc.year
    mar31 = datetime(year, 3, 31, 1, 0, tzinfo=timezone.utc)
    start_dst = mar31 - timedelta(days=(mar31.weekday() + 1) % 7)
    oct31 = datetime(year, 10, 31, 1, 0, tzinfo=timezone.utc)
    end_dst = oct31 - timedelta(days=(oct31.weekday() + 1) % 7)
    return 2 if start_dst <= dt_utc < end_dst else 1


def local_to_utc(date_str: str, hour_local: int) -> datetime:
    dt_naive = datetime.strptime(f"{date_str} {hour_local:02d}:00:00", "%Y-%m-%d %H:%M:%S")
    cand = dt_naive.replace(tzinfo=timezone.utc) - timedelta(hours=2)
    off = paris_offset_hours(cand)
    return dt_naive.replace(tzinfo=timezone.utc) - timedelta(hours=off)


def utc_str_to_local_str(ts_str: str) -> str:
    if not ts_str:
        return ""
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        dt_loc = dt_utc + timedelta(hours=paris_offset_hours(dt_utc))
        return dt_loc.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ts_str


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_db_hist():
    if not DB_HIST_PATH.exists():
        return None
    conn = sqlite3.connect(DB_HIST_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def read_hist_gif_bytes(zip_name: str, gif_name: str):
    global _HIST_ZIP_CACHE
    if not zip_name or not gif_name:
        return None
    zp = None
    if ZIP_HIST_DIR.exists():
        if _HIST_ZIP_CACHE is None:
            _HIST_ZIP_CACHE = {}
            for p in ZIP_HIST_DIR.rglob("*.zip"):
                _HIST_ZIP_CACHE[p.name.lower()] = p
        zp = _HIST_ZIP_CACHE.get(zip_name.lower())
    if (not zp or not zp.exists()) and _ZIP_INDEX:
        rel = _ZIP_INDEX.get(zip_name.lower())
        if rel:
            zp = fetch_hf_cached(HF_ZIP_REPO, rel, "zip")
    if not zp or not zp.exists():
        return None
    target_low = gif_name.replace("\\", "/").lower()
    target_base = target_low.rsplit("/", 1)[-1]
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            if gif_name in names:
                return zf.read(gif_name)
            for n in names:
                nl = n.replace("\\", "/").lower()
                if nl == target_low or nl.endswith("/" + target_base) or nl == target_base:
                    return zf.read(n)
    except Exception:
        return None
    return None


def get_dep_masks():
    global _DEP_MASKS_CACHE
    if _DEP_MASKS_CACHE is None and HAS_IMG_LIBS and MASQUE_PATH.exists():
        data = np.load(MASQUE_PATH)
        _DEP_MASKS_CACHE = {k: data[k] for k in data.files}
    return _DEP_MASKS_CACHE


def find_pdf_path_by_name(pdf_name: str):
    if not pdf_name:
        return None, None
    if PDF_DIR.exists() and len(pdf_name) >= 6 and pdf_name[:6].isdigit():
        annee, mois = pdf_name[:4], pdf_name[4:6]
        cand = (PDF_DIR / annee / mois / pdf_name).resolve()
        if cand.exists() and str(cand).startswith(str(PDF_DIR.resolve())):
            return cand, f"/pdf/{annee}/{mois}/{urllib.parse.quote(cand.name)}"
    if pdf_name in _PDF_BY_NAME:
        rel = _PDF_BY_NAME[pdf_name]
        p = fetch_hf_cached(HF_PDF_REPO, rel, "pdf")
        return p, f"/pdf/{urllib.parse.quote(rel, safe='/')}"
    return None, None


def find_pdf_for_diffusion(fichier_carte: str, update_time: str):
    if not PDF_DIR.exists():
        # Recherche dans l'index distant Hugging Face
        if _PDF_BY_DAY:
            if fichier_carte and len(fichier_carte) >= 15 and fichier_carte[8] == "_":
                prefix = fichier_carte[:15]
                day_key = prefix[:8]
                for rel in _PDF_BY_DAY.get(day_key, []):
                    name = rel.rsplit("/", 1)[-1]
                    if name.startswith(prefix) and "CARTE_NATIONAL" in name:
                        return name, f"/pdf/{urllib.parse.quote(rel, safe='/')}"
            if update_time:
                try:
                    dt = datetime.fromisoformat(update_time.replace("Z", "+00:00"))
                    day_key = dt.strftime("%Y%m%d")
                    best_rel, best_diff = None, 999999
                    for rel in _PDF_BY_DAY.get(day_key, []):
                        name = rel.rsplit("/", 1)[-1]
                        if "CARTE_NATIONAL" not in name:
                            continue
                        parts = name.split("_")
                        if len(parts) >= 2 and len(parts[1]) == 6:
                            dt_f = datetime.strptime(f"{parts[0]}{parts[1]}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                            diff = abs((dt_f - dt).total_seconds())
                            if diff < best_diff:
                                best_diff = diff
                                best_rel = rel
                    if best_rel and best_diff <= 1800:
                        return best_rel.rsplit("/", 1)[-1], f"/pdf/{urllib.parse.quote(best_rel, safe='/')}"
                except Exception:
                    pass
        return None, None
    if fichier_carte and len(fichier_carte) >= 15 and fichier_carte[8] == "_":
        prefix = fichier_carte[:15]
        annee, mois = prefix[:4], prefix[4:6]
        dossier = PDF_DIR / annee / mois
        if dossier.exists():
            cands = sorted(dossier.glob(f"{prefix}*CARTE_NATIONAL*.pdf"))
            if cands:
                return cands[0].name, f"/pdf/{annee}/{mois}/{urllib.parse.quote(cands[0].name)}"
    if update_time:
        try:
            dt = datetime.fromisoformat(update_time.replace("Z", "+00:00"))
            annee, mois = dt.strftime("%Y"), dt.strftime("%m")
            dossier = PDF_DIR / annee / mois
            if dossier.exists():
                day_prefix = dt.strftime("%Y%m%d_")
                best_f, best_diff = None, 999999
                for f in dossier.glob(f"{day_prefix}*CARTE_NATIONAL*.pdf"):
                    parts = f.name.split("_")
                    if len(parts) >= 2 and len(parts[1]) == 6:
                        dt_f = datetime.strptime(f"{parts[0]}{parts[1]}", "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                        diff = abs((dt_f - dt).total_seconds())
                        if diff < best_diff:
                            best_diff = diff
                            best_f = f
                if best_f and best_diff <= 1800:
                    return best_f.name, f"/pdf/{annee}/{mois}/{urllib.parse.quote(best_f.name)}"
        except Exception:
            pass
    return None, None


def lister_pdfs_jour(date_str: str):
    if not PDF_DIR.exists():
        if _PDF_BY_DAY:
            day_key = date_str.replace("-", "")
            res = []
            for rel in sorted(_PDF_BY_DAY.get(day_key, [])):
                name = rel.rsplit("/", 1)[-1]
                parts = name.split("_")
                hhmmss = parts[1] if len(parts) > 1 else ""
                heure_tu = f"{hhmmss[0:2]}:{hhmmss[2:4]} TU" if len(hhmmss) == 6 else ""
                res.append({"nom": name, "heure_tu": heure_tu, "url": f"/pdf/{urllib.parse.quote(rel, safe='/')}"})
            return res
        return []
    annee, mois, jour = date_str.split("-")
    dossier = PDF_DIR / annee / mois
    if not dossier.exists():
        return []
    prefixe = f"{annee}{mois}{jour}_"
    res = []
    for f in sorted(dossier.glob(f"{prefixe}*.pdf")):
        parts = f.name.split("_")
        hhmmss = parts[1] if len(parts) > 1 else ""
        heure_tu = f"{hhmmss[0:2]}:{hhmmss[2:4]} TU" if len(hhmmss) == 6 else ""
        res.append({
            "nom": f.name,
            "heure_tu": heure_tu,
            "url": f"/pdf/{annee}/{mois}/{urllib.parse.quote(f.name)}",
        })
    return res



def est_hors_periode_calendrier(phen_id: str, date_str: str) -> bool:
    """Fallback calendaire si le PDF local n'est pas disponible."""
    try:
        m = int(date_str[5:7])
        j = int(date_str[8:10])
    except Exception:
        return False
    mj = (m, j)
    if phen_id == "8":  # Avalanches : 1er nov -> 15 juin
        return (6, 16) <= mj <= (10, 31)
    if phen_id == "7":  # Grand Froid : 1er nov -> 31 mars
        return (4, 1) <= mj <= (10, 31)
    if phen_id == "6":  # Canicule : 1er juin -> 15 sept
        return mj < (6, 1) or mj > (9, 15)
    return False


def detecter_hors_periode_pdf(pdf_name: str, date_j: str, date_j1: str):
    """
    Vérifie sur la double carte PDF (Page 1 = J, Page 2 = J+1) si les phénomènes saisonniers
    (6 Canicule, 7 Grand Froid, 8 Avalanches) sont indiqués 'hors période' (vignette sans carte colorée).
    Retourne {"J": set(...), "J1": set(...)}.
    """
    if pdf_name and pdf_name in _SAISON_CACHE:
        return _SAISON_CACHE[pdf_name]

    res = {"J": set(), "J1": set()}
    pdf_path, _ = find_pdf_path_by_name(pdf_name) if pdf_name else (None, None)

    if pdf_path and HAS_IMG_LIBS:
        try:
            scale_fast = 1.0
            ratio = scale_fast / PDF_SCALE
            doc = pdfium.PdfDocument(str(pdf_path))
            try:
                for page_idx, ech in ((0, "J"), (1, "J1")):
                    if page_idx >= len(doc):
                        continue
                    pil_page = doc[page_idx].render(scale=scale_fast).to_pil().convert("RGB")
                    arr = np.array(pil_page)
                    h_img, w_img = arr.shape[:2]
                    for pid in PHENOMENES_SAISONNIERS:
                        row, col = PHEN_TO_GRID[pid]
                        x0 = max(0, int((GRID_X[col] + 8) * ratio))
                        x1 = min(w_img, int((GRID_X[col + 1] - 8) * ratio))
                        y0 = max(0, int((GRID_Y[row] + 65) * ratio))  # Sous le titre de la vignette
                        y1 = min(h_img, int((GRID_Y[row + 1] - 8) * ratio))
                        sub = arr[y0:y1, x0:x1, :]
                        if sub.size == 0:
                            continue
                        r = sub[:, :, 0].astype(np.int16)
                        g = sub[:, :, 1].astype(np.int16)
                        b = sub[:, :, 2].astype(np.int16)
                        # Pixels aux couleurs de la Vigilance (Vert, Jaune, Orange, Rouge)
                        m_vert = (g > 100) & (g - r > 30) & (g - b > 30)
                        m_jaune = (r > 195) & (g > 180) & (b < 110)
                        m_orange = (r > 195) & (g >= 75) & (g <= 180) & (b < 95)
                        m_rouge = (r > 160) & (g < 75) & (b < 75)
                        nb_col = int((m_vert | m_jaune | m_orange | m_rouge).sum())
                        if nb_col < 15:
                            res[ech].add(pid)
            finally:
                doc.close()
            if len(_SAISON_CACHE) > 500:
                _SAISON_CACHE.clear()
            _SAISON_CACHE[pdf_name] = res
            return res
        except Exception:
            pass

    # Fallback calendaire si PDF absent ou illisible
    for pid in PHENOMENES_SAISONNIERS:
        if est_hors_periode_calendrier(pid, date_j):
            res["J"].add(pid)
        if est_hors_periode_calendrier(pid, date_j1):
            res["J1"].add(pid)
    return res


def render_infra_zoom_png(pdf_name: str, echeance: str, phen_id: str, dep: str, view: str = "zoom"):
    """Rend en PNG soit la mini-carte complète du phénomène (view=full), soit le zoom centré sur le département (view=zoom)."""
    if not HAS_IMG_LIBS:
        return None, "Bibliothèques pypdfium2 / pillow / numpy requises."
    pdf_path, _ = find_pdf_path_by_name(pdf_name)
    if not pdf_path:
        return None, f"Fichier PDF introuvable : {pdf_name}"
    if phen_id not in PHEN_TO_GRID:
        return None, f"Phénomène non pris en charge sur la grille : {phen_id}"

    row, col = PHEN_TO_GRID[phen_id]
    page_idx = 0 if echeance == "J" else 1

    if view == "full":
        # Rendu haute résolution (scale=4.5) pour afficher la carte du phénomène en grand et bien nette
        hd_scale = 4.5
        ratio = hd_scale / PDF_SCALE
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            if page_idx >= len(doc):
                page_idx = 0
            pil_page = doc[page_idx].render(scale=hd_scale).to_pil().convert("RGB")
        finally:
            doc.close()
        img_arr = np.array(pil_page)
        x0 = max(0, int((GRID_X[col] + 2) * ratio))
        x1 = min(img_arr.shape[1], int((GRID_X[col + 1] - 2) * ratio))
        y0 = max(0, int((GRID_Y[row] + 2) * ratio))
        y1 = min(img_arr.shape[0], int((GRID_Y[row + 1] - 2) * ratio))
        sub = img_arr[y0:y1, x0:x1, :]
        out_img = Image.fromarray(sub).resize((760, 760), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return buf.getvalue(), None

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        if page_idx >= len(doc):
            page_idx = 0
        pil_page = doc[page_idx].render(scale=PDF_SCALE).to_pil().convert("RGB")
    finally:
        doc.close()

    img_arr = np.array(pil_page)

    # Mode zoom : alignement identique à 05_analyser_infra.py pour superposer le masque du département
    sub_work = img_arr[GRID_Y[row] + 5:GRID_Y[row + 1] - 5, GRID_X[col] + 5:GRID_X[col + 1] - 5, :].copy()
    sub_mask = sub_work.copy()
    sub_mask[:62, :, :] = 255
    sub_mask[:108, 265:, :] = 255
    non_blanc = (sub_mask[:, :, 0] < 220) | (sub_mask[:, :, 1] < 220) | (sub_mask[:, :, 2] < 220)
    ys, xs = np.where(non_blanc)
    if len(ys) < 100:
        out_img = Image.fromarray(sub_work).resize((420, 420), Image.Resampling.LANCZOS)
    else:
        by1 = int(ys.max()) + 1
        bx1 = int(xs.max()) + 1
        by0 = max(0, by1 - MAP_H)
        bx0 = max(0, bx1 - MAP_W)
        crop_aligned = sub_mask[by0:by1, bx0:bx1, :]
        aligned = np.full((MAP_H, MAP_W, 3), 255, dtype=np.uint8)
        ch, cw = crop_aligned.shape[0], crop_aligned.shape[1]
        aligned[MAP_H - ch:MAP_H, MAP_W - cw:MAP_W, :] = crop_aligned

        masks = get_dep_masks()
        base_dep = dep[:2] if (len(dep) == 4 and dep.endswith("10")) else dep
        if masks and base_dep in masks:
            m = masks[base_dep]
            mys, mxs = np.where(m)
            if len(mys) > 0:
                pad = 42
                cy0 = max(0, int(mys.min()) - pad)
                cy1 = min(MAP_H, int(mys.max()) + pad + 1)
                cx0 = max(0, int(mxs.min()) - pad)
                cx1 = min(MAP_W, int(mxs.max()) + pad + 1)
                # Rendre la fenêtre carrée pour un zoom équilibré
                h_box, w_box = cy1 - cy0, cx1 - cx0
                side = max(h_box, w_box, 100)
                mid_y, mid_x = (cy0 + cy1) // 2, (cx0 + cx1) // 2
                cy0 = max(0, min(MAP_H - side, mid_y - side // 2))
                cx0 = max(0, min(MAP_W - side, mid_x - side // 2))
                cy1 = min(MAP_H, cy0 + side)
                cx1 = min(MAP_W, cx0 + side)
                zoomed = aligned[cy0:cy1, cx0:cx1, :]
                out_img = Image.fromarray(zoomed).resize((420, 420), Image.Resampling.NEAREST)
                # Petit repère visuel discret sur la boîte du département
                scale_x = 420.0 / max(1, (cx1 - cx0))
                scale_y = 420.0 / max(1, (cy1 - cy0))
                draw = ImageDraw.Draw(out_img)
                rx0 = int((int(mxs.min()) - cx0) * scale_x) - 3
                ry0 = int((int(mys.min()) - cy0) * scale_y) - 3
                rx1 = int((int(mxs.max()) - cx0) * scale_x) + 3
                ry1 = int((int(mys.max()) - cy0) * scale_y) + 3
                draw.rectangle([rx0, ry0, rx1, ry1], outline=(27, 54, 93), width=2)
            else:
                out_img = Image.fromarray(aligned).resize((420, 420), Image.Resampling.LANCZOS)
        else:
            out_img = Image.fromarray(aligned).resize((420, 420), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue(), None


def api_meta():
    conn = get_db()
    cur = conn.cursor()
    dates = cur.execute("SELECT MIN(date_locale), MAX(date_locale) FROM vigilance_journaliere_max").fetchone()
    doms = cur.execute(
        "SELECT domain_id, domain_name, type_domaine FROM domaines WHERE type_domaine IN ('DEP', 'LITTORAL') AND domain_id != '99' ORDER BY type_domaine, domain_id"
    ).fetchall()
    conn.close()
    d_min = dates[0] or "2022-11-28"
    d_max = dates[1] or "2026-12-26"
    has_hist = False
    hconn = get_db_hist()
    if hconn is not None:
        try:
            hd = hconn.execute("SELECT MIN(date_jour) FROM cartes_gif").fetchone()
            if hd and hd[0] and hd[0] < d_min:
                d_min = hd[0]
            has_hist = True
        finally:
            hconn.close()
    dom_list = []
    for r in doms:
        d = dict(r)
        d["zds"] = get_zds(d["domain_id"])
        d["dir"] = get_dir(d["domain_id"])
        dom_list.append(d)
    return {
        "date_min": d_min,
        "date_max": d_max,
        "has_hist": has_hist,
        "domaines": dom_list,
        "phenomenes": PHENOMENES,
        "zds_list": LISTE_ZDS,
        "dir_list": LISTE_DIR,
    }


def api_calendrier(year: int, mode: str, phens_str: str, zone: str, deps_str: str):
    col = "max_color_j" if mode == "j" else "max_color_j_j1"
    phens = parse_phens(phens_str)
    custom_deps = parse_custom_deps(deps_str)

    conn = get_db()
    bounds = conn.execute("SELECT MIN(date_locale), MAX(date_locale) FROM vigilance_journaliere_max").fetchone()
    d_min = bounds[0] or "2022-11-28"
    d_max = bounds[1] or "2026-12-31"
    hconn = get_db_hist()
    if hconn is not None:
        hd = hconn.execute("SELECT MIN(date_jour) FROM cartes_gif").fetchone()
        if hd and hd[0] and hd[0] < d_min:
            d_min = hd[0]

    start_d = f"{year}-01-01"
    end_d = f"{year}-12-31"

    jours_dispo = set()
    cur_d = datetime(year, 1, 1)
    end_dt = datetime(year, 12, 31)
    while cur_d <= end_dt:
        ds = cur_d.strftime("%Y-%m-%d")
        if d_min <= ds <= d_max:
            jours_dispo.add(ds)
        cur_d += timedelta(days=1)

    jours_couleurs = {ds: 1 for ds in jours_dispo}
    jours_infra = set()

    if phens:
        placeholders = ",".join("?" for _ in phens)
        rows = conn.execute(
            f"""
            SELECT date_locale, domain_id, {col} AS c
            FROM vigilance_journaliere_max
            WHERE date_locale BETWEEN ? AND ?
              AND phenomenon_id IN ({placeholders})
              AND {col} > 1
              AND domain_id != '99'
              AND domain_id != 'FRA'
            """,
            [start_d, end_d] + phens,
        ).fetchall()
        for r in rows:
            if not match_territory(r["domain_id"], zone, custom_deps):
                continue
            ds = r["date_locale"]
            c = r["c"]
            if ds in jours_couleurs and c > jours_couleurs[ds]:
                jours_couleurs[ds] = c

        # Indicateur infra-départemental par jour (si la table existe)
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone()
        if tbl:
            ech_clause = "AND echeance = 'J'" if mode == "j" else ""
            i_rows = conn.execute(
                f"""
                SELECT DISTINCT date_cible, domain_id
                FROM vigilance_infra
                WHERE date_cible BETWEEN ? AND ?
                  AND phenomenon_id IN ({placeholders})
                  AND domain_id != '99'
                  {ech_clause}
                """,
                [start_d, end_d] + phens,
            ).fetchall()
            for r in i_rows:
                if match_territory(r["domain_id"], zone, custom_deps):
                    jours_infra.add(r["date_cible"])

    conn.close()

    if hconn is not None:
        try:
            if start_d <= HIST_END and phens:
                h_end = min(end_d, HIST_END)
                hist_phens = [PHEN_ID_TO_HIST[p] for p in phens if p in PHEN_ID_TO_HIST]
                if hist_phens:
                    ph_q = ",".join("?" for _ in hist_phens)
                    for r in hconn.execute(
                        f"SELECT date_jour, dep, max_color FROM journalier_phen WHERE date_jour BETWEEN ? AND ? AND phen IN ({ph_q})",
                        [start_d, h_end] + hist_phens,
                    ).fetchall():
                        if not match_territory(r["dep"], zone, custom_deps):
                            continue
                        ds = r["date_jour"]
                        if ds in jours_couleurs and r["max_color"] > jours_couleurs[ds]:
                            jours_couleurs[ds] = r["max_color"]
                if len(phens) >= 8:
                    for r in hconn.execute(
                        "SELECT date_jour, dep, max_color FROM journalier_global WHERE date_jour BETWEEN ? AND ? AND max_color = 2",
                        (start_d, h_end),
                    ).fetchall():
                        if not match_territory(r["dep"], zone, custom_deps):
                            continue
                        ds = r["date_jour"]
                        if ds in jours_couleurs and 2 > jours_couleurs[ds]:
                            jours_couleurs[ds] = 2
        finally:
            hconn.close()

    compteurs = {1: 0, 2: 0, 3: 0, 4: 0}
    for c in jours_couleurs.values():
        if c in compteurs:
            compteurs[c] += 1

    return {
        "year": year,
        "date_min": d_min,
        "date_max": d_max,
        "jours": jours_couleurs,
        "jours_infra": sorted(jours_infra),
        "compteurs": {
            "vert": compteurs[1],
            "jaune": compteurs[2],
            "orange": compteurs[3],
            "rouge": compteurs[4],
            "infra": len(jours_infra),
        },
    }


def api_calendrier_jour(date_str: str, phens_str: str, zone: str, deps_str: str):
    phens = set(parse_phens(phens_str))
    custom_deps = parse_custom_deps(deps_str)

    if date_str <= HIST_END:
        hconn = get_db_hist()
        if hconn is None:
            return {"date": date_str, "diffusions": []}
        try:
            hist_phens = {PHEN_ID_TO_HIST[p] for p in phens if p in PHEN_ID_TO_HIST}
            cards = hconn.execute(
                "SELECT id, zip_name, gif_name, ts, max_color, couleurs_non_vert_json FROM cartes_gif WHERE date_jour = ? ORDER BY ts ASC",
                (date_str,),
            ).fetchall()
            nb_bul_day = hconn.execute("SELECT COUNT(*) FROM bulletins_xml WHERE date_jour = ?", (date_str,)).fetchone()[0]
            res_diffs = []
            for card in cards:
                cid = card["id"]
                max_j = 1
                if len(phens) >= 8:
                    try:
                        for d, c in json.loads(card["couleurs_non_vert_json"] or "{}").items():
                            if match_territory(d, zone, custom_deps) and c == 2 and 2 > max_j:
                                max_j = 2
                    except Exception:
                        pass
                for r in hconn.execute("SELECT dep, phen, color FROM diffusions_dep_phen WHERE carte_id = ?", (cid,)).fetchall():
                    if r["phen"] in hist_phens and match_territory(r["dep"], zone, custom_deps) and r["color"] > max_j:
                        max_j = r["color"]
                gif_url = f"/gif/{urllib.parse.quote(card['zip_name'])}/{urllib.parse.quote(card['gif_name'])}"
                res_diffs.append({
                    "snapshot_id": f"HIST:{cid}",
                    "update_local": card["ts"],
                    "heure_locale": card["ts"][11:16] if len(card["ts"]) >= 16 else card["ts"],
                    "max_color_j": max_j,
                    "max_color_j1": 0,
                    "max_color_global": max_j,
                    "infra_j": False,
                    "infra_j1": False,
                    "nb_bulletins": nb_bul_day,
                    "pdf_nom": card["gif_name"],
                    "pdf_url": gif_url,
                    "is_hist": True,
                })
            return {"date": date_str, "diffusions": res_diffs}
        finally:
            hconn.close()

    dt_start_utc = local_to_utc(date_str, 0)
    dt_end_utc = dt_start_utc + timedelta(hours=24)
    q_from = (dt_start_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    q_to = (dt_end_utc + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = get_db()
    has_infra_tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone() is not None

    diffs = conn.execute(
        """
        SELECT snapshot_id, product_datetime, update_time, global_max_color_id,
               commentaire_j, commentaire_j1, fichier_carte
        FROM diffusions
        WHERE update_time >= ? AND update_time <= ? AND fichier_carte IS NOT NULL
        ORDER BY update_time ASC
        """,
        (q_from, q_to),
    ).fetchall()

    res_diffs = []
    for df in diffs:
        upd_loc = utc_str_to_local_str(df["update_time"])
        if not upd_loc.startswith(date_str):
            continue
        sid = df["snapshot_id"]

        brutes = conn.execute(
            """
            SELECT echeance, domain_id, phenomenon_id, color_id
            FROM vigilance_brute
            WHERE snapshot_id = ? AND domain_id != '99' AND domain_id != 'FRA'
            """,
            (sid,),
        ).fetchall()

        max_j = 1
        max_j1 = 1
        for b in brutes:
            if b["phenomenon_id"] not in phens:
                continue
            if not match_territory(b["domain_id"], zone, custom_deps):
                continue
            c = b["color_id"]
            if b["echeance"] == "J" and c > max_j:
                max_j = c
            elif b["echeance"] == "J1" and c > max_j1:
                max_j1 = c

        infra_j = False
        infra_j1 = False
        if has_infra_tbl and phens:
            i_rows = conn.execute(
                "SELECT echeance, domain_id, phenomenon_id FROM vigilance_infra WHERE snapshot_id = ? AND domain_id != '99'",
                (sid,),
            ).fetchall()
            for ir in i_rows:
                if ir["phenomenon_id"] in phens and match_territory(ir["domain_id"], zone, custom_deps):
                    if ir["echeance"] == "J":
                        infra_j = True
                    else:
                        infra_j1 = True

        nb_bul = conn.execute(
            "SELECT COUNT(DISTINCT text_hash) FROM bulletins_liens WHERE snapshot_id = ? AND domain_id != '99'",
            (sid,),
        ).fetchone()[0]

        pdf_nom, pdf_url = find_pdf_for_diffusion(df["fichier_carte"], df["update_time"])

        res_diffs.append({
            "snapshot_id": sid,
            "update_local": upd_loc,
            "heure_locale": upd_loc[11:16] if len(upd_loc) >= 16 else upd_loc,
            "max_color_j": max_j,
            "max_color_j1": max_j1,
            "max_color_global": max(max_j, max_j1),
            "infra_j": infra_j,
            "infra_j1": infra_j1,
            "nb_bulletins": nb_bul,
            "pdf_nom": pdf_nom,
            "pdf_url": pdf_url,
        })

    conn.close()
    return {"date": date_str, "diffusions": res_diffs}


def api_carte_detail(snapshot_id: str, phens_str: str, zone: str, deps_str: str):
    phens_list = parse_phens(phens_str)
    phens = set(phens_list)
    custom_deps = parse_custom_deps(deps_str)

    if snapshot_id.startswith("HIST:"):
        hconn = get_db_hist()
        if hconn is None:
            return {"error": "Base historique 2001-2022 introuvable"}
        vconn = get_db()
        dom_names = {r["domain_id"]: r["domain_name"] for r in vconn.execute("SELECT domain_id, domain_name FROM domaines").fetchall()}
        vconn.close()
        try:
            cid = int(snapshot_id.split(":", 1)[1])
            card = hconn.execute(
                "SELECT id, zip_name, gif_name, ts, date_jour, gabarit, couleurs_non_vert_json FROM cartes_gif WHERE id = ?",
                (cid,),
            ).fetchone()
            if not card:
                return {"error": "Carte historique introuvable"}
            dj = card["date_jour"]
            chrono_j = {pid: [-1] * 24 for pid in phens_list}
            for r in hconn.execute("SELECT heure, dep, phen, color FROM horaire_alerte WHERE date_jour = ?", (dj,)).fetchall():
                pid = HIST_TO_PHEN_ID.get(r["phen"])
                if pid in chrono_j and match_territory(r["dep"], zone, custom_deps):
                    hr = int(r["heure"])
                    if 0 <= hr < 24 and r["color"] > chrono_j[pid][hr]:
                        chrono_j[pid][hr] = r["color"]
            deps_max_j = {}
            par_phen_j = {}
            if len(phens) >= 8:
                try:
                    for d, c in json.loads(card["couleurs_non_vert_json"] or "{}").items():
                        if match_territory(d, zone, custom_deps) and c == 2:
                            deps_max_j[d] = 2
                except Exception:
                    pass
            for r in hconn.execute("SELECT dep, phen, color FROM diffusions_dep_phen WHERE carte_id = ?", (cid,)).fetchall():
                pid = HIST_TO_PHEN_ID.get(r["phen"])
                if pid in phens and match_territory(r["dep"], zone, custom_deps):
                    d, c = r["dep"], r["color"]
                    if c > deps_max_j.get(d, 1):
                        deps_max_j[d] = c
                    par_phen_j.setdefault(pid, {})
                    if c > par_phen_j[pid].get(d, 1):
                        par_phen_j[pid][d] = c
            def fmt_h(dmap):
                items = [{"domain_id": d, "domain_name": dom_names.get(d, d), "color_id": c, "dir": get_dir(d)} for d, c in dmap.items() if c > 1]
                items.sort(key=lambda x: (-x["color_id"], x["domain_id"]))
                return items
            bulletins = []
            for b in hconn.execute("SELECT xml_name, ts, emetteur, phen_norm, deps_alerte, deps_rouge, texte_complet FROM bulletins_xml WHERE date_jour = ? ORDER BY ts ASC", (dj,)).fetchall():
                bulletins.append({
                    "domain_id": b["emetteur"],
                    "domain_name": f"{b['ts']} ({b['phen_norm'] or 'Bulletin'})",
                    "bloc_id": f"XML_{b['emetteur']}",
                    "type_name": b["xml_name"],
                    "hazard_code": "",
                    "risk_code": 4 if (b["deps_rouge"] or "").strip() else 3,
                    "underline_text": f"Départements cités : {b['deps_alerte'] or '—'}",
                    "contenu_texte": b["texte_complet"] or "",
                })
            gif_url = f"/gif/{urllib.parse.quote(card['zip_name'])}/{urllib.parse.quote(card['gif_name'])}"
            return {
                "snapshot_id": snapshot_id, "is_hist": True, "update_local": card["ts"],
                "heure_debut_j": 0, "date_j": dj, "date_j1": "", "pdf_nom": card["gif_name"],
                "pdf_url": gif_url, "gif_url": gif_url,
                "commentaire_j": f"Archive historique 2001-2022 ({card['gabarit']}) — Carte GIF : {card['gif_name']}.",
                "commentaire_j1": "", "chrono_j": chrono_j, "chrono_j1": {}, "hors_periode": [],
                "infra_j": [], "infra_j1": [], "deps_max_j": fmt_h(deps_max_j), "deps_max_j1": [],
                "par_phen_j": {pid: fmt_h(dm) for pid, dm in par_phen_j.items()}, "par_phen_j1": {},
                "bulletins": bulletins,
            }
        finally:
            hconn.close()

    conn = get_db()
    df = conn.execute(
        """
        SELECT snapshot_id, product_datetime, update_time, global_max_color_id,
               commentaire_j, commentaire_j1, fichier_carte
        FROM diffusions
        WHERE snapshot_id = ?
        """,
        (snapshot_id,),
    ).fetchone()

    if not df:
        conn.close()
        return {"error": "Diffusion introuvable"}

    dom_rows = conn.execute("SELECT domain_id, domain_name FROM domaines").fetchall()
    dom_names = {r["domain_id"]: r["domain_name"] for r in dom_rows}

    upd_loc = utc_str_to_local_str(df["update_time"])
    date_j = upd_loc[:10]
    heure_debut_j = int(upd_loc[11:13]) if len(upd_loc) >= 13 and upd_loc[11:13].isdigit() else 0
    date_j1 = (datetime.strptime(date_j, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    pdf_nom, pdf_url = find_pdf_for_diffusion(df["fichier_carte"], df["update_time"])

    brutes = conn.execute(
        """
        SELECT echeance, domain_id, phenomenon_id, begin_time, end_time, color_id
        FROM vigilance_brute
        WHERE snapshot_id = ? AND domain_id != '99' AND domain_id != 'FRA'
        """,
        (snapshot_id,),
    ).fetchall()

    # Détecter les phénomènes saisonniers (6 Canicule, 7 Grand Froid, 8 Avalanches) hors période sur le PDF
    hp_info = detecter_hors_periode_pdf(pdf_nom, date_j, date_j1)
    # Si une vigilance > Vert existe dans le JSON pour ce phénomène, il est forcément actif
    actifs_json_j = {b["phenomenon_id"] for b in brutes if b["echeance"] == "J" and b["color_id"] > 1}
    actifs_json_j1 = {b["phenomenon_id"] for b in brutes if b["echeance"] == "J1" and b["color_id"] > 1}
    hp_j = hp_info["J"] - actifs_json_j
    hp_j1 = hp_info["J1"] - actifs_json_j1

    # Initialiser les chronogrammes uniquement pour les phénomènes actifs (masquer ceux hors période sur J et J+1)
    # 0 = Gris (avant l'heure de diffusion ou hors période), 1 = Vert (dans la validité)
    chrono_j = {}
    chrono_j1 = {}
    hors_periode_masques = []
    for pid in phens_list:
        if pid in hp_j and pid in hp_j1:
            hors_periode_masques.append(PHENOMENES.get(pid, pid))
            continue
        chrono_j[pid] = [0] * 24 if pid in hp_j else [0 if h < heure_debut_j else 1 for h in range(24)]
        chrono_j1[pid] = [0] * 24 if pid in hp_j1 else [1] * 24

    deps_max_j = {}
    deps_max_j1 = {}
    par_phen_j = {}
    par_phen_j1 = {}

    for b in brutes:
        pid = b["phenomenon_id"]
        if pid not in phens:
            continue
        raw_did = b["domain_id"]
        did = raw_did[:2] if (len(raw_did) == 4 and raw_did.endswith("10")) else raw_did
        if not match_territory(did, zone, custom_deps):
            continue

        c = b["color_id"]
        ech = b["echeance"]

        if ech == "J":
            if c > deps_max_j.get(did, 1):
                deps_max_j[did] = c
            if pid not in par_phen_j:
                par_phen_j[pid] = {}
            if c > par_phen_j[pid].get(did, 1):
                par_phen_j[pid][did] = c
        else:
            if c > deps_max_j1.get(did, 1):
                deps_max_j1[did] = c
            if pid not in par_phen_j1:
                par_phen_j1[pid] = {}
            if c > par_phen_j1[pid].get(did, 1):
                par_phen_j1[pid][did] = c

        try:
            t0 = datetime.fromisoformat(b["begin_time"].replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(b["end_time"].replace("Z", "+00:00"))
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=timezone.utc)
            if t1.tzinfo is None:
                t1 = t1.replace(tzinfo=timezone.utc)
            cur = t0.replace(minute=0, second=0, microsecond=0)
            while cur < t1:
                dt_loc = cur + timedelta(hours=paris_offset_hours(cur))
                d_loc = dt_loc.strftime("%Y-%m-%d")
                h_loc = dt_loc.hour
                if d_loc == date_j and pid in chrono_j:
                    if h_loc >= heure_debut_j and c > chrono_j[pid][h_loc]:
                        chrono_j[pid][h_loc] = c
                elif d_loc == date_j1 and pid in chrono_j1:
                    if c > chrono_j1[pid][h_loc]:
                        chrono_j1[pid][h_loc] = c
                cur += timedelta(hours=1)
        except Exception:
            pass

    # Détections infra-départementales sur cette carte (J et J+1)
    infra_j = []
    infra_j1 = []
    has_infra_tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone() is not None
    if has_infra_tbl:
        i_rows = conn.execute(
            """
            SELECT echeance, domain_id, phenomenon_id, infra_level, couleurs_presentes, fichier_pdf
            FROM vigilance_infra
            WHERE snapshot_id = ? AND domain_id != '99'
            ORDER BY infra_level DESC, phenomenon_id ASC, domain_id ASC
            """,
            (snapshot_id,),
        ).fetchall()
        for ir in i_rows:
            if ir["phenomenon_id"] in phens and match_territory(ir["domain_id"], zone, custom_deps):
                item = {
                    "domain_id": ir["domain_id"],
                    "domain_name": dom_names.get(ir["domain_id"], ir["domain_id"]),
                    "phen_id": ir["phenomenon_id"],
                    "phen_nom": PHENOMENES.get(ir["phenomenon_id"], ir["phenomenon_id"]),
                    "infra_level": ir["infra_level"],
                    "couleurs": ir["couleurs_presentes"],
                    "fichier_pdf": ir["fichier_pdf"],
                    "echeance": ir["echeance"],
                }
                if ir["echeance"] == "J":
                    infra_j.append(item)
                else:
                    infra_j1.append(item)

    def format_dep_map(dmap):
        items = [
            {"domain_id": d, "domain_name": dom_names.get(d, d), "color_id": c, "dir": get_dir(d)}
            for d, c in dmap.items() if c > 1
        ]
        items.sort(key=lambda x: (-x["color_id"], x["domain_id"]))
        return items

    bul_rows = conn.execute(
        """
        SELECT b.domain_id, d.domain_name, b.bloc_id, b.type_group, b.type_name,
               b.hazard_code, b.risk_code, t.text_hash, t.underline_text, t.contenu_texte
        FROM bulletins_liens b
        JOIN textes_uniques t ON t.text_hash = b.text_hash
        LEFT JOIN domaines d ON d.domain_id = b.domain_id
        WHERE b.snapshot_id = ? AND b.domain_id != '99'
        GROUP BY b.text_hash, b.bloc_id, b.domain_id
        ORDER BY
            CASE b.bloc_id
                WHEN 'BULLETIN_NATIONAL' THEN 1
                WHEN 'BULLETIN_ZONAL' THEN 2
                ELSE 3
            END,
            b.risk_code DESC,
            b.domain_id ASC
        """,
        (snapshot_id,),
    ).fetchall()
    conn.close()

    bulletins = []
    for r in bul_rows:
        bulletins.append({
            "domain_id": r["domain_id"],
            "domain_name": r["domain_name"] or r["domain_id"],
            "bloc_id": r["bloc_id"],
            "type_name": r["type_name"] or r["type_group"] or "",
            "hazard_code": r["hazard_code"] or "",
            "risk_code": r["risk_code"] or 1,
            "underline_text": r["underline_text"] or "",
            "contenu_texte": r["contenu_texte"] or "",
        })

    return {
        "snapshot_id": snapshot_id,
        "update_local": upd_loc,
        "heure_debut_j": heure_debut_j,
        "date_j": date_j,
        "date_j1": date_j1,
        "pdf_nom": pdf_nom,
        "pdf_url": pdf_url,
        "commentaire_j": df["commentaire_j"] or "",
        "commentaire_j1": df["commentaire_j1"] or "",
        "chrono_j": chrono_j,
        "chrono_j1": chrono_j1,
        "hors_periode": hors_periode_masques,
        "infra_j": infra_j,
        "infra_j1": infra_j1,
        "deps_max_j": format_dep_map(deps_max_j),
        "deps_max_j1": format_dep_map(deps_max_j1),
        "par_phen_j": {pid: format_dep_map(dm) for pid, dm in par_phen_j.items()},
        "par_phen_j1": {pid: format_dep_map(dm) for pid, dm in par_phen_j1.items()},
        "bulletins": bulletins,
    }


def api_jour(date_str: str, phen: str, mode: str, exclure_crues: bool, zone: str):
    if date_str <= HIST_END:
        hconn = get_db_hist()
        if hconn is None:
            return {"date": date_str, "departements": [], "diffusions": [], "pdfs": []}
        vconn = get_db()
        dom_names = {r["domain_id"]: r["domain_name"] for r in vconn.execute("SELECT domain_id, domain_name FROM domaines").fetchall()}
        vconn.close()
        try:
            dep_col, dep_det = {}, {}
            if phen == "ALL":
                q = "SELECT dep, phen, max_color FROM journalier_phen WHERE date_jour = ?" + (" AND phen != 'Crues'" if exclure_crues else "")
                for r in hconn.execute(q, (date_str,)).fetchall():
                    d, c = r["dep"], r["max_color"]
                    if match_zone(d, zone) and c > dep_col.get(d, 1):
                        dep_col[d] = c
                        dep_det.setdefault(d, []).append(f"{HIST_TO_PHEN_ID.get(r['phen'], r['phen'])}:{c}")
                for r in hconn.execute("SELECT dep, max_color FROM journalier_global WHERE date_jour = ? AND max_color = 2", (date_str,)).fetchall():
                    if match_zone(r["dep"], zone) and r["dep"] not in dep_col:
                        dep_col[r["dep"]] = 2
            else:
                hp = PHEN_ID_TO_HIST.get(phen)
                if hp:
                    for r in hconn.execute("SELECT dep, max_color FROM journalier_phen WHERE date_jour = ? AND phen = ?", (date_str, hp)).fetchall():
                        if match_zone(r["dep"], zone) and r["max_color"] > dep_col.get(r["dep"], 1):
                            dep_col[r["dep"]] = r["max_color"]
            deps_f = [{"domain_id": d, "domain_name": dom_names.get(d, d), "type_domaine": "DEP", "color_id": c,
                       "details": ",".join(dep_det.get(d, [])), "zds": get_zds(d), "dir": get_dir(d)}
                      for d, c in dep_col.items() if c > 1]
            deps_f.sort(key=lambda x: (-x["color_id"], x["domain_id"]))
            cards = hconn.execute("SELECT id, zip_name, gif_name, ts, max_color FROM cartes_gif WHERE date_jour = ? ORDER BY ts ASC", (date_str,)).fetchall()
            pdfs = [{"nom": c["gif_name"], "heure_tu": c["ts"][11:16] + " (GIF)", "url": f"/gif/{urllib.parse.quote(c['zip_name'])}/{urllib.parse.quote(c['gif_name'])}"} for c in cards]
            diffs = [{"snapshot_id": f"HIST:{c['id']}", "update_local": c["ts"], "product_local": c["ts"], "global_max_color_id": c["max_color"], "commentaire_j": f"Carte GIF archivée ({c['gif_name']})", "commentaire_j1": ""} for c in cards]
            return {"date": date_str, "departements": deps_f, "diffusions": diffs, "pdfs": pdfs}
        finally:
            hconn.close()
    col = "max_color_j" if mode == "j" else "max_color_j_j1"
    conn = get_db()
    cur = conn.cursor()

    if phen == "ALL":
        crues_clause = "AND v.phenomenon_id != '4'" if exclure_crues else ""
        rows = cur.execute(
            f"""
            SELECT v.domain_id, d.domain_name, d.type_domaine, MAX(v.{col}) AS color_id,
                   GROUP_CONCAT(v.phenomenon_id || ':' || v.{col}) AS details
            FROM vigilance_journaliere_max v
            LEFT JOIN domaines d ON d.domain_id = v.domain_id
            WHERE v.date_locale = ? AND v.{col} > 1 AND v.domain_id != '99' {crues_clause}
            GROUP BY v.domain_id
            ORDER BY color_id DESC, v.domain_id ASC
            """,
            (date_str,),
        ).fetchall()
    else:
        rows = cur.execute(
            f"""
            SELECT v.domain_id, d.domain_name, d.type_domaine, v.{col} AS color_id,
                   (v.phenomenon_id || ':' || v.{col}) AS details
            FROM vigilance_journaliere_max v
            LEFT JOIN domaines d ON d.domain_id = v.domain_id
            WHERE v.date_locale = ? AND v.phenomenon_id = ? AND v.{col} > 1 AND v.domain_id != '99'
            ORDER BY color_id DESC, v.domain_id ASC
            """,
            (date_str, phen),
        ).fetchall()

    diffs = cur.execute(
        """
        SELECT snapshot_id, product_datetime, update_time, global_max_color_id, commentaire_j, commentaire_j1
        FROM diffusions
        WHERE substr(product_datetime, 1, 10) = ? OR substr(update_time, 1, 10) = ?
        ORDER BY update_time ASC
        """,
        (date_str, date_str),
    ).fetchall()
    conn.close()

    deps_filtrees = []
    for r in rows:
        d = dict(r)
        if not match_zone(d["domain_id"], zone):
            continue
        d["zds"] = get_zds(d["domain_id"])
        d["dir"] = get_dir(d["domain_id"])
        deps_filtrees.append(d)

    diff_list = []
    for r in diffs:
        diff_list.append({
            "snapshot_id": r["snapshot_id"],
            "update_local": utc_str_to_local_str(r["update_time"]),
            "product_local": utc_str_to_local_str(r["product_datetime"]),
            "global_max_color_id": r["global_max_color_id"],
            "commentaire_j": r["commentaire_j"] or "",
            "commentaire_j1": r["commentaire_j1"] or "",
        })

    return {
        "date": date_str,
        "departements": deps_filtrees,
        "diffusions": diff_list,
        "pdfs": lister_pdfs_jour(date_str),
    }


def api_jour_dep(date_str: str, dep: str, mode: str, exclure_crues: bool):
    if date_str <= HIST_END:
        hconn = get_db_hist()
        if hconn is None:
            return {"date": date_str, "dep": dep, "chronologie": {}}
        try:
            q = "SELECT heure, phen, color FROM horaire_alerte WHERE date_jour = ? AND dep = ?" + (" AND phen != 'Crues'" if exclure_crues else "")
            par_phen = {}
            for r in hconn.execute(q, (date_str, dep)).fetchall():
                pid = HIST_TO_PHEN_ID.get(r["phen"], r["phen"])
                par_phen.setdefault(pid, [-1] * 24)
                h = int(r["heure"])
                if 0 <= h < 24 and r["color"] > par_phen[pid][h]:
                    par_phen[pid][h] = r["color"]
            return {"date": date_str, "dep": dep, "chronologie": par_phen}
        finally:
            hconn.close()
    col = "max_color_j" if mode == "j" else "max_color_j_j1"
    crues_clause = "AND phenomenon_id != '4'" if exclure_crues else ""
    conn = get_db()
    rows = conn.execute(
        f"""
        SELECT heure_utc, phenomenon_id, {col} AS color_id, nb_diffusions
        FROM vigilance_horaire_max
        WHERE date_locale = ? AND domain_id = ? AND {col} > 1 {crues_clause}
        ORDER BY heure_utc ASC, phenomenon_id ASC
        """,
        (date_str, dep),
    ).fetchall()
    conn.close()

    par_phen = {}
    for r in rows:
        dt_utc = datetime.fromisoformat(r["heure_utc"].replace("Z", "+00:00"))
        dt_loc = dt_utc + timedelta(hours=paris_offset_hours(dt_utc))
        h_loc = dt_loc.hour
        pid = r["phenomenon_id"]
        if pid not in par_phen:
            par_phen[pid] = [1] * 24
        if r["color_id"] > par_phen[pid][h_loc]:
            par_phen[pid][h_loc] = r["color_id"]

    return {"date": date_str, "dep": dep, "chronologie": par_phen}


def api_stats(start_date: str, end_date: str, phen: str, mode: str, min_color: int, only_touched: bool, exclure_crues: bool, zone: str):
    col = "max_color_j" if mode == "j" else "max_color_j_j1"
    conn = get_db()
    cur = conn.cursor()

    d0 = datetime.strptime(start_date, "%Y-%m-%d")
    d1 = datetime.strptime(end_date, "%Y-%m-%d")
    if (d1 - d0).days > 400:
        d1 = d0 + timedelta(days=400)
        end_date = d1.strftime("%Y-%m-%d")

    dates = []
    curr = d0
    while curr <= d1:
        dates.append(curr.strftime("%Y-%m-%d"))
        curr += timedelta(days=1)

    type_filter = "('LITTORAL')" if phen == "9" else "('DEP')"
    all_doms = cur.execute(
        f"SELECT domain_id, domain_name FROM domaines WHERE type_domaine IN {type_filter} ORDER BY domain_id"
    ).fetchall()
    dom_names = {
        r["domain_id"]: r["domain_name"]
        for r in all_doms
        if r["domain_id"] != "99" and match_zone(r["domain_id"], zone)
    }

    if phen == "ALL":
        crues_clause = "AND phenomenon_id != '4'" if exclure_crues else ""
        rows = [
            (r["date_locale"], r["domain_id"], r["c"])
            for r in cur.execute(
                f"""
                SELECT date_locale, domain_id, MAX({col}) AS c
                FROM vigilance_journaliere_max
                WHERE date_locale BETWEEN ? AND ? AND {col} >= ? {crues_clause}
                GROUP BY date_locale, domain_id
                """,
                (start_date, end_date, min_color),
            ).fetchall()
        ]
    else:
        rows = [
            (r["date_locale"], r["domain_id"], r["c"])
            for r in cur.execute(
                f"""
                SELECT date_locale, domain_id, {col} AS c
                FROM vigilance_journaliere_max
                WHERE date_locale BETWEEN ? AND ? AND phenomenon_id = ? AND {col} >= ?
                """,
                (start_date, end_date, phen, min_color),
            ).fetchall()
        ]

    conn.close()

    # Raccordement historique 2001-2022 (<= HIST_END)
    if start_date <= HIST_END:
        hconn = get_db_hist()
        if hconn is not None:
            try:
                h_end = min(end_date, HIST_END)
                hist_map = {}  # (date_jour, domain_id) -> max_color
                if phen == "ALL":
                    q = "SELECT date_jour, dep, MAX(max_color) AS c FROM journalier_phen WHERE date_jour BETWEEN ? AND ? AND max_color >= ?"
                    if exclure_crues:
                        q += " AND phen != 'Crues'"
                    q += " GROUP BY date_jour, dep"
                    for r in hconn.execute(q, (start_date, h_end, max(3, min_color))).fetchall():
                        hist_map[(r["date_jour"], r["dep"])] = r["c"]
                    if min_color <= 2:
                        for r in hconn.execute(
                            "SELECT date_jour, dep FROM journalier_global WHERE date_jour BETWEEN ? AND ? AND max_color = 2",
                            (start_date, h_end),
                        ).fetchall():
                            k = (r["date_jour"], r["dep"])
                            if k not in hist_map:
                                hist_map[k] = 2
                else:
                    hp = PHEN_ID_TO_HIST.get(phen)
                    if hp:
                        for r in hconn.execute(
                            "SELECT date_jour, dep, max_color AS c FROM journalier_phen WHERE date_jour BETWEEN ? AND ? AND phen = ? AND max_color >= ?",
                            (start_date, h_end, hp, min_color),
                        ).fetchall():
                            did = r["dep"]
                            if phen == "9" and (did + "10") in dom_names:
                                did = did + "10"
                            k = (r["date_jour"], did)
                            if r["c"] > hist_map.get(k, 0):
                                hist_map[k] = r["c"]
                for (dt_s, did), c in hist_map.items():
                    rows.append((dt_s, did, c))
            finally:
                hconn.close()

    matrice = {}
    par_jour = {d: {2: 0, 3: 0, 4: 0} for d in dates}
    dir_jour_max = {k: {} for k in LISTE_DIR}
    zds_jour_max = {k: {} for k in LISTE_ZDS}
    dir_jdep = {k: {2: 0, 3: 0, 4: 0} for k in LISTE_DIR}
    zds_jdep = {k: {2: 0, 3: 0, 4: 0} for k in LISTE_ZDS}

    for dt_s, did, c in rows:
        if did not in dom_names:
            continue
        if did not in matrice:
            matrice[did] = {}
        matrice[did][dt_s] = c
        if dt_s in par_jour and c in (2, 3, 4):
            par_jour[dt_s][c] += 1

            d_dir = get_dir(did)
            if d_dir in dir_jour_max:
                dir_jdep[d_dir][c] += 1
                if c > dir_jour_max[d_dir].get(dt_s, 1):
                    dir_jour_max[d_dir][dt_s] = c

            d_zds = get_zds(did)
            if d_zds in zds_jour_max:
                zds_jdep[d_zds][c] += 1
                if c > zds_jour_max[d_zds].get(dt_s, 1):
                    zds_jour_max[d_zds][dt_s] = c

    classement = []
    for did in dom_names.keys():
        d_map = matrice.get(did, {})
        nb_r = sum(1 for v in d_map.values() if v == 4)
        nb_o = sum(1 for v in d_map.values() if v == 3)
        nb_j = sum(1 for v in d_map.values() if v == 2)
        tot = nb_r + nb_o + nb_j
        if only_touched and tot == 0:
            continue
        classement.append({
            "domain_id": did,
            "domain_name": dom_names[did],
            "dir": get_dir(did),
            "zds": get_zds(did),
            "rouge": nb_r,
            "orange": nb_o,
            "jaune": nb_j,
            "orange_rouge": nb_r + nb_o,
            "total": tot,
            "jours": d_map,
        })

    classement.sort(key=lambda x: (-x["rouge"], -x["orange"], -x["jaune"], x["domain_id"]))
    synthese_jours = [
        {"date": d, "rouge": par_jour[d][4], "orange": par_jour[d][3], "jaune": par_jour[d][2]}
        for d in dates
    ]

    def build_zone_summary(keys, jour_max_map, jdep_map):
        out = []
        for k in keys:
            jm = jour_max_map[k]
            jr = sum(1 for v in jm.values() if v == 4)
            jo = sum(1 for v in jm.values() if v == 3)
            jj = sum(1 for v in jm.values() if v == 2)
            out.append({
                "zone": k,
                "jours_rouge": jr,
                "jours_orange": jo,
                "jours_jaune": jj,
                "jours_orange_rouge": jr + jo,
                "jdep_rouge": jdep_map[k][4],
                "jdep_orange": jdep_map[k][3],
                "jdep_jaune": jdep_map[k][2],
            })
        return out

    return {
        "start": start_date,
        "end": end_date,
        "dates": dates,
        "classement": classement,
        "synthese_jours": synthese_jours,
        "synthese_dir": build_zone_summary(LISTE_DIR, dir_jour_max, dir_jdep),
        "synthese_zds": build_zone_summary(LISTE_ZDS, zds_jour_max, zds_jdep),
    }


def api_search(q: str, dep: str, phen: str, risk: str, bloc: str, start_date: str, end_date: str):
    conn = get_db()
    params = []
    where = []

    if q.strip():
        sql_base = """
            SELECT b.product_datetime, b.domain_id, d.domain_name, b.bloc_id, b.type_group,
                   b.type_name, b.hazard_code, b.term_names, b.risk_code,
                   t.underline_text, t.contenu_texte
            FROM textes_fts f
            JOIN textes_uniques t ON t.text_hash = f.text_hash
            JOIN bulletins_liens b ON b.text_hash = t.text_hash
            LEFT JOIN domaines d ON d.domain_id = b.domain_id
        """
        terms = [t for t in re.findall(r"[\w]+", q.strip(), flags=re.UNICODE) if len(t) > 0]
        if terms:
            fts_q = " AND ".join(f'"{t}"*' for t in terms)
            where.append("textes_fts MATCH ?")
            params.append(fts_q)
    else:
        sql_base = """
            SELECT b.product_datetime, b.domain_id, d.domain_name, b.bloc_id, b.type_group,
                   b.type_name, b.hazard_code, b.term_names, b.risk_code,
                   t.underline_text, t.contenu_texte
            FROM bulletins_liens b
            JOIN textes_uniques t ON t.text_hash = b.text_hash
            LEFT JOIN domaines d ON d.domain_id = b.domain_id
        """

    where.append("b.domain_id != '99'")
    if dep and dep != "ALL":
        where.append("b.domain_id = ?")
        params.append(dep)
    if phen and phen != "ALL":
        where.append("b.hazard_code = ?")
        params.append(phen)
    if risk and risk != "ALL":
        where.append("b.risk_code >= ?")
        params.append(int(risk))
    if bloc and bloc != "ALL":
        where.append("b.bloc_id = ?")
        params.append(bloc)
    if start_date:
        where.append("substr(b.product_datetime, 1, 10) >= ?")
        params.append(start_date)
    if end_date:
        where.append("substr(b.product_datetime, 1, 10) <= ?")
        params.append(end_date)

    sql = sql_base
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " GROUP BY b.snapshot_id, b.text_hash ORDER BY b.product_datetime DESC LIMIT 100"

    try:
        rows = conn.execute(sql, params).fetchall()
    except Exception as e:
        conn.close()
        return {"error": str(e), "resultats": []}

    conn.close()
    res = []
    for r in rows:
        res.append({
            "date_locale": utc_str_to_local_str(r["product_datetime"]),
            "domain_id": r["domain_id"],
            "domain_name": r["domain_name"] or r["domain_id"],
            "bloc_id": r["bloc_id"],
            "type_group": r["type_group"],
            "type_name": r["type_name"],
            "hazard_code": r["hazard_code"],
            "term_names": r["term_names"],
            "risk_code": r["risk_code"],
            "underline_text": r["underline_text"] or "",
            "contenu_texte": r["contenu_texte"] or "",
        })
    # Raccordement recherche plein texte 2001-2022 (bulletins_xml / bulletins_fts)
    if (not start_date or start_date <= HIST_END) and bloc != "BULLETIN_DEPARTEMENTAL":
        hconn = get_db_hist()
        if hconn is not None:
            try:
                h_where = []
                h_params = []
                if q.strip():
                    h_sql = """
                        SELECT b.ts, b.emetteur, b.xml_name, b.phen_norm, b.deps_alerte, b.deps_rouge, b.texte_complet
                        FROM bulletins_fts f
                        JOIN bulletins_xml b ON b.id = f.rowid
                    """
                    h_terms = [t for t in re.findall(r"[\w]+", q.strip(), flags=re.UNICODE) if len(t) > 0]
                    if h_terms:
                        h_fts_q = " AND ".join(f'"{t}"*' for t in h_terms)
                        h_where.append("bulletins_fts MATCH ?")
                        h_params.append(h_fts_q)
                else:
                    h_sql = """
                        SELECT ts, emetteur, xml_name, phen_norm, deps_alerte, deps_rouge, texte_complet
                        FROM bulletins_xml
                    """
                if dep and dep != "ALL":
                    base_d = dep[:2] if (len(dep) == 4 and dep.endswith("10")) else dep
                    h_where.append("(',' || COALESCE(deps_alerte,'') || ',' LIKE ? OR ',' || COALESCE(deps_rouge,'') || ',' LIKE ?)")
                    h_params.extend([f"%,{base_d},%", f"%,{base_d},%"])
                if phen and phen != "ALL":
                    hp = PHEN_ID_TO_HIST.get(phen)
                    if hp:
                        h_where.append("COALESCE(phen_norm,'') LIKE ?")
                        h_params.append(f"%{hp}%")
                if risk == "4":
                    h_where.append("COALESCE(deps_rouge,'') != ''")
                if bloc == "BULLETIN_NATIONAL":
                    h_where.append("emetteur = 'CNP'")
                elif bloc == "BULLETIN_ZONAL":
                    h_where.append("emetteur != 'CNP'")
                if start_date:
                    h_where.append("date_jour >= ?")
                    h_params.append(start_date)
                if end_date:
                    h_where.append("date_jour <= ?")
                    h_params.append(min(end_date, HIST_END))
                if h_where:
                    h_sql += " WHERE " + " AND ".join(h_where)
                h_sql += " ORDER BY ts DESC LIMIT 100"
                for hr in hconn.execute(h_sql, h_params).fetchall():
                    rk = 4 if (hr["deps_rouge"] or "").strip() else 3
                    p_first = (hr["phen_norm"] or "").split(",")[0].strip()
                    res.append({
                        "date_locale": hr["ts"],
                        "domain_id": hr["emetteur"],
                        "domain_name": f"Archive 2001-2022 ({hr['phen_norm'] or 'Bulletin'})",
                        "bloc_id": "BULLETIN_NATIONAL" if hr["emetteur"] == "CNP" else "BULLETIN_ZONAL",
                        "type_group": "XML_2001_2022",
                        "type_name": hr["xml_name"],
                        "hazard_code": HIST_TO_PHEN_ID.get(p_first, ""),
                        "term_names": hr["deps_alerte"] or "",
                        "risk_code": rk,
                        "underline_text": f"Départements cités : {hr['deps_alerte'] or '—'}" + (f" | Rouge : {hr['deps_rouge']}" if (hr['deps_rouge'] or '').strip() else ""),
                        "contenu_texte": hr["texte_complet"] or "",
                    })
            except Exception:
                pass
            finally:
                hconn.close()

    res.sort(key=lambda x: x.get("date_locale", ""), reverse=True)
    return {"resultats": res[:100]}


def api_evolution(date_str: str, hour_str: str, dep: str, phen: str):
    conn = get_db()

    if hour_str == "ALL":
        target_start_utc = local_to_utc(date_str, 0)
        target_end_utc = target_start_utc + timedelta(hours=24)
        ref_utc = target_start_utc
    else:
        h_int = int(hour_str)
        target_start_utc = local_to_utc(date_str, h_int)
        target_end_utc = target_start_utc + timedelta(hours=1)
        ref_utc = target_start_utc

    search_from = (target_start_utc - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    search_to = target_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    all_diffs = conn.execute(
        """
        SELECT snapshot_id, product_datetime, update_time
        FROM diffusions
        WHERE update_time >= ? AND update_time <= ? AND fichier_carte IS NOT NULL
        ORDER BY update_time ASC
        """,
        (search_from, search_to),
    ).fetchall()

    brutes = conn.execute(
        """
        SELECT snapshot_id, echeance, begin_time, end_time, color_id
        FROM vigilance_brute
        WHERE domain_id = ? AND phenomenon_id = ?
          AND begin_time < ? AND end_time > ?
        """,
        (dep, phen, target_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), target_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
    ).fetchall()
    conn.close()

    par_snap = {}
    for r in brutes:
        sid = r["snapshot_id"]
        c = r["color_id"]
        ech = r["echeance"]
        if sid not in par_snap or c > par_snap[sid]["color_id"]:
            par_snap[sid] = {"color_id": c, "echeance": ech}

    j_moins_1_6h_utc = local_to_utc((datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d"), 5)

    timeline = []
    for d in all_diffs:
        upd_str = d["update_time"]
        dt_upd = datetime.fromisoformat(upd_str.replace("Z", "+00:00"))
        if dt_upd < j_moins_1_6h_utc:
            continue
        sid = d["snapshot_id"]
        info = par_snap.get(sid)
        c_id = info["color_id"] if info else 1
        dt_upd_loc = dt_upd + timedelta(hours=paris_offset_hours(dt_upd))
        date_upd_loc = dt_upd_loc.strftime("%Y-%m-%d")
        ech_deduite = info["echeance"] if info else ("J" if date_upd_loc == date_str else "J1")
        delta_h = round((ref_utc - dt_upd).total_seconds() / 3600.0, 1)

        timeline.append({
            "snapshot_id": sid,
            "update_local": dt_upd_loc.strftime("%Y-%m-%d %H:%M"),
            "echeance": ech_deduite,
            "color_id": c_id,
            "color_name": COULEURS_NOMS[c_id],
            "anticipation_h": delta_h,
        })

    anticipation = {}
    for niv, nom in [(2, "Jaune"), (3, "Orange"), (4, "Rouge")]:
        premiere = next((t for t in timeline if t["color_id"] >= niv), None)
        if premiere:
            anticipation[nom] = {
                "update_local": premiere["update_local"],
                "echeance": premiere["echeance"],
                "anticipation_h": premiere["anticipation_h"],
            }

    transitions = []
    for t in timeline:
        if not transitions or transitions[-1]["color_id"] != t["color_id"]:
            transitions.append(t)

    hausses = 0
    baisses = 0
    inversions = 0
    dernier_sens = 0
    for i in range(1, len(transitions)):
        diff = transitions[i]["color_id"] - transitions[i - 1]["color_id"]
        sens = 1 if diff > 0 else -1
        if sens == 1:
            hausses += 1
        else:
            baisses += 1
        if dernier_sens != 0 and sens != dernier_sens:
            inversions += 1
        dernier_sens = sens

    instabilite = inversions >= 1 and (hausses >= 1 and baisses >= 1)

    return {
        "date": date_str,
        "hour": hour_str,
        "dep": dep,
        "phen": phen,
        "timeline": timeline,
        "transitions": transitions,
        "anticipation": anticipation,
        "stats_continuite": {
            "nb_diffusions": len(timeline),
            "nb_changements": max(0, len(transitions) - 1),
            "hausses": hausses,
            "baisses": baisses,
            "inversions": inversions,
            "instabilite": instabilite,
        },
    }


def api_infra(start_date: str, end_date: str, phen: str, type_infra: str, min_level: int, zone: str):
    conn = get_db()
    tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone()
    if not tbl:
        conn.close()
        return {"ready": False, "message": "La table vigilance_infra n'existe pas encore. Lancez d'abord : python 05_analyser_infra.py --all"}

    def pct(num, den):
        if not den:
            return 0.0
        return round(min(100.0, 100.0 * num / den), 1)

    where = ["date_cible BETWEEN ? AND ?", "infra_level >= ?", "domain_id != '99'"]
    params = [start_date, end_date, min_level]
    if phen and phen != "ALL":
        where.append("phenomenon_id = ?")
        params.append(phen)
    if type_infra and type_infra != "ALL":
        where.append("type_infra = ?")
        params.append(type_infra)

    raw_infra = conn.execute(
        f"""
        SELECT date_cible, domain_id, phenomenon_id, type_infra, infra_level,
               echeance, update_time, fichier_pdf, couleurs_presentes
        FROM vigilance_infra
        WHERE {' AND '.join(where)}
        ORDER BY date_cible DESC, infra_level DESC, domain_id ASC, update_time ASC
        """,
        params,
    ).fetchall()

    # Dénominateur : vigilances journalières (vigilance_journaliere_max, max_color_j_j1)
    d_where = ["date_locale BETWEEN ? AND ?", "max_color_j_j1 >= ?", "phenomenon_id != '4'", "domain_id != '99'", "domain_id != 'FRA'"]
    d_params = [start_date, end_date, min_level]
    if phen and phen != "ALL":
        d_where.append("phenomenon_id = ?")
        d_params.append(phen)
    if type_infra == "libre":
        d_where.append("phenomenon_id IN ('1','2','3','5','6','7')")
        d_where.append("date_locale >= '2026-09-01'")
    elif type_infra == "fixe":
        d_where.append("phenomenon_id IN ('8','9')")
    else:
        d_where.append("(phenomenon_id IN ('8','9') OR date_locale >= '2026-09-01')")

    denom_rows = conn.execute(
        f"""
        SELECT date_locale, domain_id, phenomenon_id, max_color_j_j1
        FROM vigilance_journaliere_max
        WHERE {' AND '.join(d_where)}
        """,
        d_params,
    ).fetchall()

    dom_rows = conn.execute("SELECT domain_id, domain_name FROM domaines").fetchall()
    dom_names = {r["domain_id"]: r["domain_name"] for r in dom_rows}
    conn.close()

    # Dénominateur
    denom_phen = {}
    denom_dep = {}
    jours_carte_vigi = {2: set(), 3: set(), 4: set(), "all": set()}
    denom_vus = set()

    for r in denom_rows:
        raw_did = r["domain_id"]
        did = raw_did[:2] if (len(raw_did) == 4 and raw_did.endswith("10")) else raw_did
        if not match_zone(did, zone):
            continue
        dt = r["date_locale"]
        pid = r["phenomenon_id"]
        c = r["max_color_j_j1"]
        cle = (dt, did, pid)
        if cle in denom_vus:
            continue
        denom_vus.add(cle)

        if pid not in denom_phen:
            denom_phen[pid] = {2: 0, 3: 0, 4: 0, "tot": 0}
        denom_phen[pid][c] += 1
        denom_phen[pid]["tot"] += 1

        if did not in denom_dep:
            denom_dep[did] = {2: 0, 3: 0, 4: 0, "tot": 0}
        denom_dep[did][c] += 1
        denom_dep[did]["tot"] += 1

        jours_carte_vigi[c].add(dt)
        jours_carte_vigi["all"].add(dt)

    # Regrouper les détections infra-départementales par (date_cible, domain_id, phenomenon_id)
    # tout en gardant la liste de chaque diffusion PDF (J / J+1) pour le zoom RETEX !
    grouped = {}
    for r in raw_infra:
        did = r["domain_id"]
        if not match_zone(did, zone):
            continue
        cle = (r["date_cible"], did, r["phenomenon_id"])
        if cle not in grouped:
            grouped[cle] = {
                "date": r["date_cible"],
                "domain_id": did,
                "domain_name": dom_names.get(did, did),
                "dir": get_dir(did),
                "zds": get_zds(did),
                "phen_id": r["phenomenon_id"],
                "phen_nom": PHENOMENES.get(r["phenomenon_id"], r["phenomenon_id"]),
                "type_infra": r["type_infra"],
                "infra_level": r["infra_level"],
                "anticipe_j1": r["echeance"] == "J1",
                "first_update": r["update_time"] or "",
                "couleurs_set": {r["couleurs_presentes"]},
                "diffusions": [],
            }
        g = grouped[cle]
        if r["infra_level"] > g["infra_level"]:
            g["infra_level"] = r["infra_level"]
        if r["echeance"] == "J1":
            g["anticipe_j1"] = True
        if r["update_time"] and (not g["first_update"] or r["update_time"] < g["first_update"]):
            g["first_update"] = r["update_time"]
        g["couleurs_set"].add(r["couleurs_presentes"])

        _, pdf_url = find_pdf_path_by_name(r["fichier_pdf"])
        g["diffusions"].append({
            "fichier_pdf": r["fichier_pdf"],
            "pdf_url": pdf_url,
            "echeance": r["echeance"],
            "update_local": utc_str_to_local_str(r["update_time"]),
            "infra_level": r["infra_level"],
            "couleurs": r["couleurs_presentes"],
        })

    episodes = sorted(grouped.values(), key=lambda x: (x["date"], x["infra_level"]), reverse=True)

    par_phen = {}
    par_dep = {}
    par_jour = {}
    jours_carte_infra = {2: set(), 3: set(), 4: set(), "all": set()}
    details = []
    tot_j1 = 0

    for ep in episodes:
        did = ep["domain_id"]
        pid = ep["phen_id"]
        lvl = ep["infra_level"]
        dt = ep["date"]
        j1 = ep["anticipe_j1"]
        if j1:
            tot_j1 += 1

        jours_carte_infra[lvl].add(dt)
        jours_carte_infra["all"].add(dt)

        if pid not in par_phen:
            par_phen[pid] = {
                "phen_id": pid, "nom": ep["phen_nom"], "type": ep["type_infra"],
                "rouge": 0, "orange": 0, "jaune": 0, "j1": 0, "total": 0
            }
        par_phen[pid]["total"] += 1
        if j1:
            par_phen[pid]["j1"] += 1
        if lvl == 4:
            par_phen[pid]["rouge"] += 1
        elif lvl == 3:
            par_phen[pid]["orange"] += 1
        elif lvl == 2:
            par_phen[pid]["jaune"] += 1

        if did not in par_dep:
            par_dep[did] = {
                "domain_id": did, "domain_name": ep["domain_name"],
                "dir": ep["dir"], "zds": ep["zds"],
                "rouge": 0, "orange": 0, "jaune": 0, "j1": 0, "total": 0
            }
        par_dep[did]["total"] += 1
        if j1:
            par_dep[did]["j1"] += 1
        if lvl == 4:
            par_dep[did]["rouge"] += 1
        elif lvl == 3:
            par_dep[did]["orange"] += 1
        elif lvl == 2:
            par_dep[did]["jaune"] += 1

        if dt not in par_jour:
            par_jour[dt] = {"date": dt, "rouge": 0, "orange": 0, "jaune": 0}
        if lvl == 4:
            par_jour[dt]["rouge"] += 1
        elif lvl == 3:
            par_jour[dt]["orange"] += 1
        elif lvl == 2:
            par_jour[dt]["jaune"] += 1

        if len(details) < 300:
            details.append({
                "date": dt,
                "domain_id": did,
                "domain_name": ep["domain_name"],
                "dir": ep["dir"],
                "phen_id": pid,
                "phen_nom": ep["phen_nom"],
                "type_infra": ep["type_infra"],
                "infra_level": lvl,
                "anticipe_j1": j1,
                "first_update_local": utc_str_to_local_str(ep["first_update"]),
                "couleurs": ", ".join(sorted(ep["couleurs_set"])),
                "diffusions": ep["diffusions"],
            })

    for pid, p in par_phen.items():
        dp = denom_phen.get(pid, {2: 0, 3: 0, 4: 0, "tot": 0})
        p["vigi_rouge"] = dp[4]
        p["vigi_orange"] = dp[3]
        p["vigi_jaune"] = dp[2]
        p["vigi_total"] = dp["tot"]
        p["pct_rouge"] = pct(p["rouge"], dp[4])
        p["pct_orange"] = pct(p["orange"], dp[3])
        p["pct_jaune"] = pct(p["jaune"], dp[2])
        p["pct_total"] = pct(p["total"], dp["tot"])

    for did, d in par_dep.items():
        dd = denom_dep.get(did, {2: 0, 3: 0, 4: 0, "tot": 0})
        d["vigi_rouge"] = dd[4]
        d["vigi_orange"] = dd[3]
        d["vigi_jaune"] = dd[2]
        d["vigi_total"] = dd["tot"]
        d["pct_rouge"] = pct(d["rouge"], dd[4])
        d["pct_orange"] = pct(d["orange"], dd[3])
        d["pct_jaune"] = pct(d["jaune"], dd[2])
        d["pct_total"] = pct(d["total"], dd["tot"])

    classement_dep = sorted(par_dep.values(), key=lambda x: (-x["rouge"], -x["orange"], -x["jaune"], x["domain_id"]))
    synthese_phen = sorted(par_phen.values(), key=lambda x: (-x["total"], x["phen_id"]))
    synthese_jours = sorted(par_jour.values(), key=lambda x: x["date"])

    tot_cas = sum(x["total"] for x in synthese_phen)
    tot_vigi = sum(v["tot"] for v in denom_phen.values())
    pct_j1 = round(100.0 * tot_j1 / tot_cas, 1) if tot_cas else 0.0

    bilan_carte = {
        "jours_vigi": len(jours_carte_vigi["all"]),
        "jours_infra": len(jours_carte_infra["all"]),
        "pct_jours": pct(len(jours_carte_infra["all"]), len(jours_carte_vigi["all"])),
        "jours_vigi_rouge": len(jours_carte_vigi[4]),
        "jours_infra_rouge": len(jours_carte_infra[4]),
        "pct_rouge": pct(len(jours_carte_infra[4]), len(jours_carte_vigi[4])),
        "jours_vigi_orange": len(jours_carte_vigi[3]),
        "jours_infra_orange": len(jours_carte_infra[3]),
        "pct_orange": pct(len(jours_carte_infra[3]), len(jours_carte_vigi[3])),
        "jours_vigi_jaune": len(jours_carte_vigi[2]),
        "jours_infra_jaune": len(jours_carte_infra[2]),
        "pct_jaune": pct(len(jours_carte_infra[2]), len(jours_carte_vigi[2])),
    }

    return {
        "ready": True,
        "start": start_date,
        "end": end_date,
        "has_img_libs": HAS_IMG_LIBS,
        "kpis": {
            "total_cas": tot_cas,
            "total_vigi": tot_vigi,
            "pct_global": pct(tot_cas, tot_vigi),
            "rouge": sum(x["rouge"] for x in synthese_phen),
            "orange": sum(x["orange"] for x in synthese_phen),
            "jaune": sum(x["jaune"] for x in synthese_phen),
            "pct_anticipe_j1": pct_j1,
        },
        "bilan_carte": bilan_carte,
        "synthese_phen": synthese_phen,
        "classement_dep": classement_dep,
        "synthese_jours": synthese_jours,
        "details": details,
    }




def api_infra_calendrier(year: int, phen: str, type_infra: str, min_level: int, zone: str, dep: str = "ALL"):
    conn = get_db()
    bounds = conn.execute("SELECT MIN(date_locale), MAX(date_locale) FROM vigilance_journaliere_max").fetchone()
    d_min = bounds[0] or "2022-11-28"
    d_max = bounds[1] or "2026-12-31"

    start_d = f"{year}-01-01"
    end_d = f"{year}-12-31"

    jours_dispo = set()
    cur_d = datetime(year, 1, 1)
    end_dt = datetime(year, 12, 31)
    while cur_d <= end_dt:
        ds = cur_d.strftime("%Y-%m-%d")
        if d_min <= ds <= d_max:
            jours_dispo.add(ds)
        cur_d += timedelta(days=1)

    jours_vigi = {ds: 1 for ds in jours_dispo}
    jours_infra = {}  # date -> max infra_level (2..4)
    jours_infra_nb = {}  # date -> nb cas infra

    # Fond de couleurs Vigilance (J + J+1) sur le même périmètre
    p_where = ["date_locale BETWEEN ? AND ?", "max_color_j_j1 > 1", "phenomenon_id != '4'", "domain_id != '99'", "domain_id != 'FRA'"]
    p_params = [start_d, end_d]
    if phen and phen != "ALL":
        p_where.append("phenomenon_id = ?")
        p_params.append(phen)
    elif type_infra == "libre":
        p_where.append("phenomenon_id IN ('1','2','3','5','6','7')")
    elif type_infra == "fixe":
        p_where.append("phenomenon_id IN ('8','9')")

    for r in conn.execute(
        f"SELECT date_locale, domain_id, max_color_j_j1 AS c FROM vigilance_journaliere_max WHERE {' AND '.join(p_where)}",
        p_params,
    ).fetchall():
        base_d = r["domain_id"][:2] if (len(r["domain_id"]) == 4 and r["domain_id"].endswith("10")) else r["domain_id"]
        if dep and dep != "ALL":
            if base_d != dep:
                continue
        elif not match_zone(r["domain_id"], zone):
            continue
        ds = r["date_locale"]
        if ds in jours_vigi and r["c"] > jours_vigi[ds]:
            jours_vigi[ds] = r["c"]

    # Détections infra-départementales sur l'année
    tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone()
    if tbl:
        i_where = ["date_cible BETWEEN ? AND ?", "infra_level >= ?", "domain_id != '99'"]
        i_params = [start_d, end_d, min_level]
        if phen and phen != "ALL":
            i_where.append("phenomenon_id = ?")
            i_params.append(phen)
        if type_infra and type_infra != "ALL":
            i_where.append("type_infra = ?")
            i_params.append(type_infra)

        vus_cas = set()
        for r in conn.execute(
            f"SELECT date_cible, domain_id, phenomenon_id, infra_level FROM vigilance_infra WHERE {' AND '.join(i_where)}",
            i_params,
        ).fetchall():
            if not match_zone(r["domain_id"], zone):
                continue
            ds = r["date_cible"]
            lvl = r["infra_level"]
            if lvl > jours_infra.get(ds, 0):
                jours_infra[ds] = lvl
            cle = (ds, r["domain_id"], r["phenomenon_id"])
            if cle not in vus_cas:
                vus_cas.add(cle)
                jours_infra_nb[ds] = jours_infra_nb.get(ds, 0) + 1

    conn.close()
    return {
        "year": year,
        "jours_vigi": jours_vigi,
        "jours_infra": jours_infra,
        "jours_infra_nb": jours_infra_nb,
        "nb_jours_infra": len(jours_infra),
    }


def api_infra_jour_cartes(date_str: str, phen: str, type_infra: str, min_level: int, zone: str):
    """Retourne toutes les cartes phénomène (PDF + échéance + phénomène) ayant de l'infra-départemental pour une date cible."""
    conn = get_db()
    tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='vigilance_infra'").fetchone()
    if not tbl:
        conn.close()
        return {"date": date_str, "cartes": []}

    dom_names = {r["domain_id"]: r["domain_name"] for r in conn.execute("SELECT domain_id, domain_name FROM domaines").fetchall()}

    where = ["date_cible = ?", "infra_level >= ?", "domain_id != '99'"]
    params = [date_str, min_level]
    if phen and phen != "ALL":
        where.append("phenomenon_id = ?")
        params.append(phen)
    if type_infra and type_infra != "ALL":
        where.append("type_infra = ?")
        params.append(type_infra)

    rows = conn.execute(
        f"""
        SELECT fichier_pdf, update_time, echeance, phenomenon_id, type_infra,
               domain_id, infra_level, couleurs_presentes
        FROM vigilance_infra
        WHERE {' AND '.join(where)}
        ORDER BY update_time ASC, echeance ASC, phenomenon_id ASC, infra_level DESC, domain_id ASC
        """,
        params,
    ).fetchall()
    conn.close()

    # Regrouper par carte (fichier_pdf, echeance, phenomenon_id)
    cartes_map = {}
    for r in rows:
        if not match_zone(r["domain_id"], zone):
            continue
        cle = (r["fichier_pdf"], r["echeance"], r["phenomenon_id"])
        if cle not in cartes_map:
            _, pdf_url = find_pdf_path_by_name(r["fichier_pdf"])
            cartes_map[cle] = {
                "fichier_pdf": r["fichier_pdf"],
                "pdf_url": pdf_url,
                "update_local": utc_str_to_local_str(r["update_time"]),
                "echeance": r["echeance"],
                "phen_id": r["phenomenon_id"],
                "phen_nom": PHENOMENES.get(r["phenomenon_id"], r["phenomenon_id"]),
                "type_infra": r["type_infra"],
                "max_level": r["infra_level"],
                "departements": [],
            }
        c_obj = cartes_map[cle]
        if r["infra_level"] > c_obj["max_level"]:
            c_obj["max_level"] = r["infra_level"]
        c_obj["departements"].append({
            "domain_id": r["domain_id"],
            "domain_name": dom_names.get(r["domain_id"], r["domain_id"]),
            "infra_level": r["infra_level"],
            "couleurs": r["couleurs_presentes"],
        })

    return {"date": date_str, "cartes": list(cartes_map.values())}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Vigilance Appli Damien</title>
<style>
  :root {
    --bg: #f5f6f8; --card: #ffffff; --text: #1e293b; --muted: #556070; --border: #d8dee6; --primary: #1b4f72;
    /* Couleurs officielles de la Vigilance */
    --v-vert: #31aa35;
    --v-jaune: #fff600;
    --v-orange: #ffb82b;
    --v-rouge: #cc0000;
    --v-gris: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body { font-family: Arial, "Segoe UI", sans-serif; margin: 0; background: var(--bg); color: var(--text); font-size: 13px; }
  header { background: #1b365d; color: #ffffff; padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: 0.2px; }
  header span { font-size: 12px; color: #cbd5e1; }
  nav { background: #ffffff; border-bottom: 1px solid var(--border); padding: 0 24px; display: flex; gap: 4px; flex-wrap: wrap; }
  nav button {
    background: none; border: none; padding: 12px 15px; font-size: 13px; font-weight: 600; color: var(--muted);
    cursor: pointer; border-bottom: 3px solid transparent;
  }
  nav button:hover { color: var(--text); background: #f8fafc; }
  nav button.active { color: var(--primary); border-bottom-color: var(--primary); }
  .subnav { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; background: #eef2f6; padding: 6px 10px; border-radius: 4px; border: 1px solid var(--border); }
  .subnav button { background: #ffffff; border: 1px solid #cbd5e1; padding: 6px 13px; border-radius: 3px; font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; }
  .subnav button:hover { color: var(--text); background: #f8fafc; }
  .subnav button.active { background: var(--primary); color: #ffffff; border-color: var(--primary); }
  main { max-width: 1500px; margin: 16px auto; padding: 0 20px; }
  .tab { display: none; }
  .tab.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 4px; padding: 16px; margin-bottom: 16px; }
  .card h3 { margin: 0 0 12px 0; font-size: 14px; font-weight: 700; color: #1b365d; border-bottom: 1px solid #eef2f6; padding-bottom: 6px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end; }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field label { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; }
  .date-wrap { display: inline-flex; align-items: center; gap: 3px; }
  .btn-cal-pick {
    background: #f1f5f9; border: 1px solid #94a3b8; border-radius: 3px; padding: 5px 7px;
    cursor: pointer; font-size: 12px; color: #1b365d; font-weight: 700; line-height: 1;
  }
  .btn-cal-pick:hover { background: #dbeafe; border-color: #1b4f72; }
  .check-field { display: flex; align-items: center; gap: 6px; padding: 6px 0; font-size: 12px; font-weight: 600; color: var(--text); }
  input[type=date], input[type=text], select { padding: 6px 8px; border: 1px solid #b8c2cc; border-radius: 3px; font-size: 13px; background: white; }
  button.btn {
    background: var(--primary); color: white; border: none; padding: 7px 14px; border-radius: 3px;
    font-size: 13px; font-weight: 600; cursor: pointer;
  }
  button.btn:hover { background: #154360; }
  button.btn-sec { background: #2e6b4e; }
  button.btn-sec:hover { background: #23533c; }
  button.btn-sm { padding: 4px 10px; font-size: 11px; background: #475569; }
  /* Couleurs officielles de la Vigilance : Badges et Cellules */
  .badge { display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 11px; font-weight: 700; }
  .b-1 { background: #f6efe2; color: #7c6a4d; border: 1px dashed #c8b89a; }
  .b0 { background: var(--v-gris); color: #475569; border: 1px solid #cbd5e1; }
  .b1 { background: var(--v-vert); color: #ffffff; border: 1px solid #258729; }
  .b2 { background: var(--v-jaune); color: #2b2400; border: 1px solid #d4cc00; }
  .b3 { background: var(--v-orange); color: #2b1a00; border: 1px solid #d99614; }
  .b4 { background: var(--v-rouge); color: #ffffff; border: 1px solid #990000; }
  .cell-1 { background: #f6efe2; color: #7c6a4d; border: 1px dashed #d6c8ae; }
  .cell0 { background: var(--v-gris); color: #64748b; }
  .cell1 { background: var(--v-vert); color: #ffffff; }
  .cell2 { background: var(--v-jaune); color: #2b2400; font-weight: 700; }
  .cell3 { background: var(--v-orange); color: #2b1a00; font-weight: 700; }
  .cell4 { background: var(--v-rouge); color: #ffffff; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; }
  th { background: #eef2f6; font-weight: 700; color: #1e293b; position: sticky; top: 0; z-index: 2; }
  td.num, th.num { text-align: right; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .scroll-x { overflow-x: auto; max-height: 520px; overflow-y: auto; }
  .dep-chip {
    display: inline-block; padding: 5px 9px; border-radius: 3px;
    margin: 3px; cursor: pointer; font-size: 12px; font-weight: 600; border: 1px solid rgba(0,0,0,0.16);
  }
  .dep-chip:hover { opacity: 0.88; }
  /* Chronogramme 24h (Onglet 2) */
  .hour-bar { display: grid; grid-template-columns: 155px repeat(24, 1fr); gap: 2px; align-items: center; margin-bottom: 3px; }
  .hour-cell { height: 22px; text-align: center; font-size: 10px; line-height: 22px; border: 1px solid rgba(0,0,0,0.08); }
  /* Chronogramme 48h côte à côte J | J+1 (Onglet 1) */
  .chrono48-wrap { overflow-x: auto; }
  .chrono48-grid { display: grid; grid-template-columns: 138px repeat(24, minmax(17px, 1fr)) 5px repeat(24, minmax(17px, 1fr)); gap: 1px; align-items: center; margin-bottom: 2px; }
  .chrono48-cell { height: 21px; text-align: center; font-size: 9px; line-height: 21px; border: 1px solid rgba(0,0,0,0.07); }
  .chrono48-sep { background: #1b365d; height: 21px; }
  .chrono48-hdr-j { grid-column: 2 / 26; text-align: center; background: #1b365d; color: #fff; font-size: 11px; font-weight: 700; padding: 3px 0; border-radius: 2px; }
  .chrono48-hdr-j1 { grid-column: 27 / 51; text-align: center; background: #2c5e8a; color: #fff; font-size: 11px; font-weight: 700; padding: 3px 0; border-radius: 2px; }
  .kpi-row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
  .kpi { background: #ffffff; border: 1px solid var(--border); border-radius: 4px; padding: 10px 14px; min-width: 175px; }
  .kpi .k-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .kpi .k-val { font-size: 17px; font-weight: 700; margin-top: 3px; color: #1b365d; }
  .matrice-table th, .matrice-table td { text-align: center; padding: 3px 4px; font-size: 11px; white-space: nowrap; }
  .matrice-table td.dep-col, .matrice-table th.dep-col { text-align: left; position: sticky; left: 0; background: white; z-index: 3; min-width: 175px; }
  .matrice-table th.dep-col { background: #eef2f6; z-index: 4; }
  .bulletin-box { border: 1px solid var(--border); border-radius: 4px; padding: 10px 12px; margin-bottom: 8px; background: #ffffff; }
  .bulletin-text { white-space: pre-wrap; font-size: 12px; line-height: 1.45; margin-top: 6px; color: #334155; }
  .cont-alert { padding: 10px 14px; border-radius: 4px; font-weight: 700; margin-bottom: 14px; font-size: 13px; }
  .cont-instab { background: #fdf2f2; border: 1px solid #e5989b; color: #922b21; }
  .cont-stable { background: #eef9f0; border: 1px solid #7bc67e; color: #1b5e20; }
  .pdf-link { display: inline-block; padding: 5px 9px; margin: 3px; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 3px; color: #1b4f72; text-decoration: none; font-size: 12px; font-weight: 600; }
  .pdf-link:hover { background: #e2e8f0; }
  canvas.chart { width: 100%; height: 290px; background: #ffffff; border: 1px solid #e2e8f0; display: block; }
  .help-tip {
    display: inline-block; width: 15px; height: 15px; line-height: 15px; text-align: center;
    background: #64748b; color: #ffffff; border-radius: 50%; font-size: 10px; font-weight: 700;
    cursor: help; margin-left: 4px; position: relative; vertical-align: middle;
  }
  .help-tip:hover::after {
    content: attr(data-tip);
    position: absolute; bottom: 130%; left: 50%; transform: translateX(-50%);
    background: #1e293b; color: #ffffff; padding: 7px 10px; border-radius: 4px;
    font-size: 11px; font-weight: 400; text-transform: none; white-space: normal;
    width: 240px; text-align: left; line-height: 1.35; z-index: 999;
    box-shadow: 0 3px 8px rgba(0,0,0,0.22); pointer-events: none;
  }
  .guide-box {
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #1b4f72;
    border-radius: 4px; padding: 14px 18px; margin-bottom: 16px; display: none;
  }
  .guide-box.open { display: block; }
  .guide-box h4 { margin: 0 0 8px 0; color: #1b365d; font-size: 14px; }
  .guide-box ul { margin: 4px 0 0 18px; padding: 0; line-height: 1.5; }
  .btn-help { background: #334155; color: #fff; border: 1px solid #64748b; padding: 5px 11px; border-radius: 3px; font-size: 12px; font-weight: 600; cursor: pointer; margin-left: 12px; }
  .btn-help:hover { background: #475569; }

  /* Calendrier annuel & Pastille 'i' infra-départemental */
  .cal-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  @media (max-width: 1150px) { .cal-grid { grid-template-columns: repeat(3, 1fr); } }
  @media (max-width: 820px) { .cal-grid { grid-template-columns: repeat(2, 1fr); } }
  .cal-month { border: 1px solid #cbd5e1; border-radius: 4px; background: #fff; padding: 8px; }
  .cal-month-title { text-align: center; font-weight: 700; color: #1b365d; font-size: 12px; margin-bottom: 6px; text-transform: uppercase; }
  .cal-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
  .cal-table th { font-size: 10px; padding: 2px; text-align: center; background: #f8fafc; color: #64748b; border: none; position: static; }
  .cal-table td { text-align: center; padding: 2px 1px; font-size: 11px; border: 1px solid #e2e8f0; cursor: pointer; height: 26px; position: relative; }
  .cal-table td.cal-empty { background: #ffffff; border: none; cursor: default; }
  .cal-table td.cal-nodata { background: var(--v-gris); color: #94a3b8; cursor: default; }
  .cal-table td.cal-c1 { background: var(--v-vert); color: #ffffff; }
  .cal-table td.cal-c2 { background: var(--v-jaune); color: #2b2400; font-weight: 700; }
  .cal-table td.cal-c3 { background: var(--v-orange); color: #2b1a00; font-weight: 700; }
  .cal-table td.cal-c4 { background: var(--v-rouge); color: #ffffff; font-weight: 700; }
  .cal-table td.cal-selected { outline: 2.5px solid #1b365d; outline-offset: -2px; }
  .cal-table td:not(.cal-empty):not(.cal-nodata):hover { opacity: 0.85; }
  .infra-tag {
    position: absolute; top: 1px; right: 1px; font-size: 8px; font-weight: 900; line-height: 10px;
    width: 10px; height: 10px; border-radius: 50%; background: #1b365d; color: #ffffff;
    text-align: center; pointer-events: none;
  }
  .infra-inline {
    display: inline-block; font-size: 9px; font-weight: 900; line-height: 13px;
    width: 13px; height: 13px; border-radius: 50%; background: #1b365d; color: #ffffff;
    text-align: center; vertical-align: middle; margin-left: 2px;
  }
  .phen-checks { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .phen-pill { display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border: 1px solid #cbd5e1; border-radius: 3px; background: #f8fafc; font-size: 12px; cursor: pointer; }
  .phen-pill input { margin: 0; }
  .dep-multi-box { max-height: 135px; overflow-y: auto; border: 1px solid #cbd5e1; border-radius: 3px; padding: 6px; background: #fff; display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 3px; margin-top: 6px; }
  .dep-multi-box label { font-size: 11px; display: flex; align-items: center; gap: 4px; cursor: pointer; }
  .diff-btn { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; margin: 3px; border: 1px solid #cbd5e1; border-radius: 4px; background: #f8fafc; cursor: pointer; font-size: 12px; font-weight: 600; color: #1e293b; }
  .diff-btn:hover { background: #e2e8f0; }
  .diff-btn.active { border-color: #1b365d; background: #e6eff8; box-shadow: inset 0 0 0 1px #1b365d; }
  .bul-btn { display: inline-block; padding: 5px 10px; margin: 3px; border: 1px solid #cbd5e1; border-radius: 3px; background: #fff; cursor: pointer; font-size: 12px; text-align: left; }
  .bul-btn:hover { background: #f1f5f9; }
  .bul-btn.active { border-color: #1b365d; background: #e6eff8; font-weight: 700; }
  .pdf-frame { width: 100%; height: 640px; border: 1px solid #cbd5e1; border-radius: 3px; background: #f8fafc; }

  /* Popup Calendrier Coloré réutilisable sur tous les onglets */
  .cal-modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.45);
    z-index: 2000; align-items: center; justify-content: center;
  }
  .cal-modal-bg.open { display: flex; }
  .cal-modal {
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 16px;
    width: 390px; max-width: 95vw; box-shadow: 0 12px 32px rgba(0,0,0,0.28);
  }
  .cal-modal-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .cal-modal-nav { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 10px; }

  /* Visionneuse Zoom RETEX infra-départemental */
  .zoom-modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.55);
    z-index: 2100; align-items: center; justify-content: center; padding: 16px;
  }
  .zoom-modal-bg.open { display: flex; }
  .zoom-modal {
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 18px;
    width: 1220px; max-width: 98vw; max-height: 95vh; overflow-y: auto;
    box-shadow: 0 14px 36px rgba(0,0,0,0.35);
  }
  .zoom-img-box { text-align: center; border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px; background: #f8fafc; }
  .zoom-img-box img { max-width: 100%; height: auto; border: 1px solid #e2e8f0; background: #fff; }
</style>
</head>
<body>
<header>
  <h1>Vigilance Appli Damien — Archives &amp; Statistiques (Hexagone)</h1>
  <div><span id="meta-info">Chargement...</span><button class="btn-help" onclick="toggleGuide()">? Guide utilisateur</button></div>
</header>

<nav>
  <button class="active" id="nav-g1" onclick="showGroup('g1', this)">1. Explorer une date</button>
  <button id="nav-g2" onclick="showGroup('g2', this)">2. Bilans &amp; Statistiques</button>
  <button id="nav-g3" onclick="showGroup('g3', this)">3. Infra-départemental</button>
  <button id="nav-g4" onclick="showGroup('g4', this)">4. Recherche Bulletins</button>
</nav>

<main>
  <div id="guide-box" class="guide-box">
    <h4>Guide utilisateur — Vigilance Appli Damien (Archives 2001–2026)</h4>
    <p style="margin:4px 0 8px 0; color:#334155">Cette application regroupe en continu les archives historiques de la Vigilance météorologique (2001–2022, cartes GIF et bulletins XML) et les archives Vigilance V6 (depuis le 28/11/2022, cartes PDF, chronogrammes horaires J/J+1 et infra-départemental).</p>
    <ul>
      <li><strong>1. Explorer une date :</strong> tout ce qui part d'une journée précise, organisé en 3 vues :
        <ul>
          <li><em>Calendrier &amp; Cartes :</em> calendrier annuel (12 mois) aux couleurs officielles de la Vigilance, avec pastille <strong>i</strong> pour l'infra-départemental. Filtres par territoire (Hexagone, DIR, ZDS ou sélection libre de départements) et par phénomènes. En cliquant sur un jour puis sur une diffusion, vous accédez au chronogramme 48h (J | J+1), au commentaire carte nationale, à la carte PDF/GIF, aux zooms infra-départementaux et aux bulletins de suivi.</li>
          <li><em>Synthèse d'une journée :</em> vue condensée de tous les départements touchés sur une date, avec chronologie horaire par département au clic et liste des cartes archivées.</li>
          <li><em>Film d'une Vigilance :</em> (données depuis nov. 2022) déroule toutes les cartes diffusées depuis la veille jusqu'à une date/heure cible pour visualiser l'anticipation et les éventuels changements de couleur.</li>
        </ul>
      </li>
      <li><strong>2. Bilans &amp; Statistiques :</strong> toutes les analyses chiffrées et graphiques, en 2 vues :
        <ul>
          <li><em>Période libre :</em> graphiques exportables en PNG (départements/jour, Top 15, camembert par phénomène), synthèses par DIR et par Zone de Défense (ZDS), classement des départements, matrice Jour × Département et exports CSV.</li>
          <li><em>Pluriannuel &amp; Records (2001–2026) :</em> variabilité annuelle sur 25 ans, bilan cumulé par phénomène, classement des départements et records (premier/dernier Rouge, journée record, année record).</li>
        </ul>
      </li>
      <li><strong>3. Infra-départemental :</strong> dédié à la Vigilance infra-départementale (zones libres depuis le 01/09/2026 ; zones fixes Avalanches et Vagues-submersion depuis le 28/11/2022), en 2 vues :
        <ul>
          <li><em>Calendrier &amp; Cartes :</em> calendrier annuel des journées concernées (repère <strong>i</strong>) et visionneuse grand format avec zoom centré sur chaque département.</li>
          <li><em>Statistiques :</em> bilans en pourcentage à l'échelle de la carte, par phénomène et par département, graphique quotidien, tableau détaillé et exports CSV.</li>
        </ul>
      </li>
      <li><strong>4. Recherche Bulletins :</strong> moteur de recherche plein texte dans l'ensemble des bulletins nationaux, zonaux et départementaux (2001–2026), filtrable par mots-clés, département, phénomène, niveau de risque et période.</li>
    </ul>
    <p style="margin:8px 0 0 0; font-size:12px; color:#475569"><strong>Légende des chronogrammes :</strong> <span class="badge b1">Vert</span> <span class="badge b2">Jaune</span> <span class="badge b3">Orange</span> <span class="badge b4">Rouge</span> · <span class="badge b0">Gris</span> = avant l'heure de diffusion (hors validité) · <span class="badge b-1">Beige</span> = statut inconnu ou non diffusé (archives 2001–2022).</p>
  </div>

  <!-- SOUS-ONGLETS PAR GROUPE -->
  <div id="subnav-g1" class="subnav">
    <button class="active" onclick="showTab('tab-cal', this)">Calendrier &amp; Cartes</button>
    <button onclick="showTab('tab-jour', this)">Synthèse d'une journée</button>
    <button onclick="showTab('tab-evol', this)">Film d'une Vigilance</button>
  </div>
  <div id="subnav-g2" class="subnav" style="display:none">
    <button class="active" onclick="showTab('tab-stats', this)">Période libre</button>
    <button onclick="showTab('tab-pluri', this); chargerPluriannuel()">Pluriannuel &amp; Records (2001–2026)</button>
  </div>
  <div id="subnav-g3" class="subnav" style="display:none">
    <button class="active" onclick="setInfraSubView('cal', this)">Calendrier &amp; Cartes</button>
    <button onclick="setInfraSubView('stats', this)">Statistiques</button>
  </div>

  <!-- ONGLET 1 : CALENDRIER ANNUEL & EXPLORATEUR DE CARTES -->
  <section id="tab-cal" class="tab active">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Année civile</label><select id="c-year" onchange="chargerCalendrier()"></select></div>
        <div class="field"><label>Agrégation <span class="help-tip" data-tip="Jour J uniquement : couleur max confirmée le jour même. Jour J + J+1 : inclut aussi les couleurs annoncées la veille à J+1.">?</span></label>
          <select id="c-mode" onchange="chargerCalendrier()">
            <option value="j">Jour J uniquement</option>
            <option value="jj1">Jour J + J+1</option>
          </select>
        </div>
        <div class="field"><label>Territoire</label><select id="c-zone" onchange="onCalZoneChange()"></select></div>
        <button class="btn" onclick="chargerCalendrier()">Actualiser le calendrier</button>
      </div>

      <div id="c-custom-deps-wrap" style="display:none; margin-top:10px; padding-top:8px; border-top:1px solid #e2e8f0">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px">
          <strong style="font-size:12px; color:#1b365d">Sélection libre de départements (1 ou plusieurs parmi les 96) :</strong>
          <div>
            <input type="text" id="c-dep-filter" placeholder="Filtrer (ex: 83, Var, 34...)" oninput="filtrerDepsCal()" style="padding:3px 7px; font-size:12px; width:190px">
            <button class="btn btn-sm" onclick="toggleAllCustomDeps(true)">Tout cocher</button>
            <button class="btn btn-sm" onclick="toggleAllCustomDeps(false)">Tout décocher</button>
          </div>
        </div>
        <div id="c-custom-deps" class="dep-multi-box"></div>
      </div>

      <div style="margin-top:10px; padding-top:8px; border-top:1px solid #e2e8f0">
        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px">
          <strong style="font-size:12px; color:#1b365d">Phénomènes pris en compte (choix multiple) :</strong>
          <button class="btn btn-sm" onclick="setCalPhens('no_crues')">8 météo (hors Crues)</button>
          <button class="btn btn-sm" onclick="setCalPhens('all')">Tous (avec Crues)</button>
          <button class="btn btn-sm" onclick="setCalPhens('none')">Aucun</button>
        </div>
        <div id="c-phens" class="phen-checks"></div>
      </div>
    </div>

    <div class="kpi-row" id="c-kpis"></div>

    <div class="card">
      <h3>
        <span id="c-cal-title">Calendrier annuel (cliquez sur une journée pour afficher ses cartes)</span>
        <span style="font-size:11px; font-weight:400; color:#475569">
          <span class="badge b1">Vert</span>
          <span class="badge b2">Jaune</span>
          <span class="badge b3">Orange</span>
          <span class="badge b4">Rouge</span>
          <span class="badge b0">Pas de données</span>
          <span style="margin-left:6px"><span class="infra-inline">i</span> Infra-départemental diffusé</span>
        </span>
      </h3>
      <div id="c-grid" class="cal-grid"></div>
    </div>

    <div class="card" id="c-jour-card" style="display:none">
      <h3 id="c-jour-title">Cartes diffusées</h3>
      <div id="c-jour-diffs"></div>
    </div>

    <div id="c-detail-wrap" style="display:none">
      <div class="card">
        <h3>
          <span id="c-det-title">Détail de la carte</span>
          <div style="display:flex; gap:8px; align-items:center">
            <a id="c-pdf-open" class="pdf-link" href="#" target="_blank" style="display:none">Ouvrir le PDF en plein écran</a>
            <button class="btn btn-sm" id="c-pdf-toggle" onclick="togglePdfFrame()">Masquer / Afficher la carte PDF</button>
          </div>
        </h3>

        <!-- Filtre rapide de phénomènes au niveau de la carte -->
        <div style="margin-bottom:12px; padding:8px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:3px">
          <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px">
            <strong style="font-size:12px; color:#1b365d">Filtrer les chronogrammes et la carte par phénomène :</strong>
            <button class="btn btn-sm" onclick="setDetPhens('sync')">Idem calendrier</button>
            <button class="btn btn-sm" onclick="setDetPhens('no_crues')">8 météo</button>
            <button class="btn btn-sm" onclick="setDetPhens('all')">Tous</button>
            <button class="btn btn-sm" onclick="setDetPhens('none')">Aucun</button>
          </div>
          <div id="c-det-phens" class="phen-checks"></div>
        </div>

        <!-- 1. CHRONOGRAMME HEURE PAR HEURE EN PREMIER (J et J+1 COTE A COTE) -->
        <h3 style="margin-top:4px">
          <span>Chronogramme heure par heure — Jour J et Jour J+1 côte à côte (heure légale de Paris)</span>
          <span style="font-size:11px; font-weight:400; color:#475569">
            <span class="badge b-1">Inconnu / non diffusé</span>
            <span class="badge b0">Avant diffusion (hors validité)</span>
            <span class="badge b1">Vert</span>
            <span class="badge b2">Jaune</span>
            <span class="badge b3">Orange</span>
            <span class="badge b4">Rouge</span>
          </span>
        </h3>
        <div id="c-det-chrono" class="chrono48-wrap" style="margin-bottom:14px"></div>

        <!-- 2. COMMENTAIRE CARTE NATIONALE -->
        <div id="c-det-comments" style="margin-bottom:12px"></div>

        <!-- 3. INFRA-DEPARTEMENTAL SUR CETTE CARTE (AVEC ZOOM DIRECT) -->
        <div id="c-det-infra" style="margin-bottom:12px"></div>

        <!-- 4. DOUBLE CARTE PDF INTEGREE -->
        <div id="c-pdf-box" style="margin-bottom:14px"></div>

        <!-- 5. SYNTHESE DEPARTEMENTS (COULEUR MAX ET PAR PHENOMENE) -->
        <h3 style="margin-top:14px">Synthèse des départements (couleur max et détail par phénomène)</h3>
        <div id="c-det-deps"></div>
      </div>

      <!-- 6. BULLETINS DE SUIVI CLIQUABLES -->
      <div class="card">
        <h3 id="c-bul-title">Bulletins de suivi émis avec cette carte (cliquer pour afficher le texte)</h3>
        <div id="c-bul-list"></div>
        <div id="c-bul-viewer" style="margin-top:12px"></div>
      </div>
    </div>
  </section>

  <!-- ONGLET 2 : JOURNEE AGREGEE -->
  <section id="tab-jour" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Date (heure locale)</label>
          <div class="date-wrap">
            <input type="date" id="j-date" value="2024-01-02">
            <button class="btn-cal-pick" title="Choisir dans le calendrier coloré" onclick="openColoredPicker('j-date', 'jour')">📅</button>
          </div>
        </div>
        <div class="field"><label>Territoire (DIR / ZDS)</label><select id="j-zone"></select></div>
        <div class="field"><label>Phénomène</label><select id="j-phen"></select></div>
        <div class="field"><label>Agrégation</label>
          <select id="j-mode">
            <option value="j">Jour J uniquement</option>
            <option value="jj1">Jour J + J+1</option>
          </select>
        </div>
        <label class="check-field"><input type="checkbox" id="j-excl-crues" checked> Exclure les Crues (8 phénomènes météo)</label>
        <button class="btn" onclick="chargerJour()">Afficher</button>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Départements en Vigilance (cliquer pour la chronologie horaire)</h3>
        <div id="j-deps"></div>
      </div>
      <div class="card">
        <h3>Cartes PDF archivées &amp; Commentaires</h3>
        <div id="j-pdfs" style="margin-bottom:12px"></div>
        <div id="j-diffs"></div>
      </div>
    </div>

    <div class="card" id="j-chrono-card" style="display:none">
      <h3 id="j-chrono-title">Chronologie horaire</h3>
      <div id="j-chrono"></div>
    </div>
  </section>

  <!-- ONGLET 3 : BILANS, TABLEAUX & GRAPHIQUES -->
  <section id="tab-stats" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Date début</label>
          <div class="date-wrap">
            <input type="date" id="s-start" value="2026-06-01">
            <button class="btn-cal-pick" title="Calendrier coloré" onclick="openColoredPicker('s-start', 'stats')">📅</button>
          </div>
        </div>
        <div class="field"><label>Date fin</label>
          <div class="date-wrap">
            <input type="date" id="s-end" value="2026-08-31">
            <button class="btn-cal-pick" title="Calendrier coloré" onclick="openColoredPicker('s-end', 'stats')">📅</button>
          </div>
        </div>
        <div class="field"><label>Territoire (DIR / ZDS)</label><select id="s-zone"></select></div>
        <div class="field"><label>Phénomène</label><select id="s-phen"></select></div>
        <div class="field"><label>Mode</label>
          <select id="s-mode">
            <option value="j">Jour J uniquement</option>
            <option value="jj1">Jour J + J+1</option>
          </select>
        </div>
        <div class="field"><label>Niveau min.</label>
          <select id="s-min">
            <option value="2">Jaune et +</option>
            <option value="3">Orange et +</option>
            <option value="4">Rouge uniquement</option>
          </select>
        </div>
        <div class="field"><label>Affichage</label>
          <select id="s-touched">
            <option value="1">Dép. touchés uniquement</option>
            <option value="0">Tous les dép. du périmètre</option>
          </select>
        </div>
        <label class="check-field"><input type="checkbox" id="s-excl-crues" checked> Exclure les Crues</label>
        <button class="btn" onclick="chargerStats()">Calculer</button>
        <button class="btn btn-sec" onclick="exportCSV('classement')">CSV Classement</button>
        <button class="btn btn-sec" onclick="exportCSV('matrice')">CSV Matrice</button>
        <button class="btn btn-sec" onclick="exportCSV('zones')">CSV DIR / ZDS</button>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3><span>Nombre de départements par jour</span><button class="btn btn-sm" onclick="downloadCanvas('chart-jours', 'vigilance_par_jour.png')">Exporter PNG</button></h3>
        <canvas id="chart-jours" class="chart" width="680" height="290"></canvas>
      </div>
      <div class="card">
        <h3><span>Top 15 départements (nombre de jours)</span><button class="btn btn-sm" onclick="downloadCanvas('chart-top', 'top15_departements.png')">Exporter PNG</button></h3>
        <canvas id="chart-top" class="chart" width="680" height="290"></canvas>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Synthèse par DIR <span class="help-tip" data-tip="Jours : nombre de jours où au moins un département de la DIR a atteint cette couleur. Jours-Dép. : somme des jours cumulés sur l'ensemble des départements de la DIR.">?</span></h3>
        <table>
          <thead><tr><th>DIR</th><th class="num">Jours Rouge</th><th class="num">Jours Orange</th><th class="num">Jours Jaune</th><th class="num">Jours O+R</th><th class="num">Jours-Dép. Orange</th><th class="num">Jours-Dép. Rouge</th></tr></thead>
          <tbody id="s-dir"></tbody>
        </table>
      </div>
      <div class="card">
        <h3>Synthèse par Zone de Défense (ZDS)</h3>
        <table>
          <thead><tr><th>Zone de Défense</th><th class="num">Jours Rouge</th><th class="num">Jours Orange</th><th class="num">Jours Jaune</th><th class="num">Jours O+R</th><th class="num">Jours-Dép. Orange</th><th class="num">Jours-Dép. Rouge</th></tr></thead>
          <tbody id="s-zds"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3><span>Classement des départements (nombre de jours sur la période)</span><select id="s-sort-cls" onchange="renderStatsClassement()" style="font-size:12px; padding:3px 7px"><option value="sev">Tri : Sévérité (pire en premier)</option><option value="num">Tri : Numéro de dép. (01 → 2A/2B → 95)</option><option value="dir">Tri : Par DIR (IF, O, N, NE, CE, SE, SO)</option><option value="zds">Tri : Par Zone de Défense (ZDS)</option><option value="nom">Tri : Ordre alphabétique</option></select></h3>
      <div class="scroll-x" style="max-height:340px">
        <table>
          <thead><tr><th class="num">Rang</th><th>Code</th><th>Département</th><th>DIR</th><th>ZDS</th><th class="num">Rouge</th><th class="num">Orange</th><th class="num">Jaune</th><th class="num">Orange + Rouge</th><th class="num">Total</th></tr></thead>
          <tbody id="s-classement"></tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3><span>Répartition par phénomène (camembert O+R)</span><button class="btn btn-sm" onclick="downloadCanvas('chart-camembert', 'camembert_phenomenes.png')">Exporter PNG</button></h3>
        <canvas id="chart-camembert" class="chart" width="680" height="290"></canvas>
      </div>
      <div class="card">
        <h3>Synthèse par phénomène (jours concernés &amp; jours-départements)</h3>
        <table>
          <thead><tr><th>Phénomène</th><th class="num">Jours O+R</th><th class="num">J-Dép. Rouge</th><th class="num">J-Dép. Orange</th><th class="num">J-Dép. Jaune</th></tr></thead>
          <tbody id="s-phen-tbl"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3><span>Matrice Jour × Département (couleur max journalière)</span><select id="s-sort-mat" onchange="renderStatsMatrice()" style="font-size:12px; padding:3px 7px"><option value="sev">Tri : Sévérité (pire en premier)</option><option value="num">Tri : Numéro de dép. (01 → 2A/2B → 95)</option><option value="dir">Tri : Par DIR (IF, O, N, NE, CE, SE, SO)</option><option value="zds">Tri : Par Zone de Défense (ZDS)</option><option value="nom">Tri : Ordre alphabétique</option></select></h3>
      <div class="scroll-x" id="s-matrice"></div>
    </div>
  </section>

  <!-- ONGLET 4 : RECHERCHE BULLETINS -->
  <section id="tab-search" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field" style="flex:1; min-width:220px"><label>Mots-clés dans le texte</label><input type="text" id="r-q" placeholder="Ex: grêle, rafales, 40 degrés..."></div>
        <div class="field"><label>Département</label><select id="r-dep"></select></div>
        <div class="field"><label>Phénomène</label><select id="r-phen"></select></div>
        <div class="field"><label>Niveau min.</label>
          <select id="r-risk">
            <option value="ALL">Tous</option>
            <option value="2">Jaune et +</option>
            <option value="3">Orange et +</option>
            <option value="4">Rouge</option>
          </select>
        </div>
        <div class="field"><label>Type bulletin</label>
          <select id="r-bloc">
            <option value="ALL">Tous</option>
            <option value="BULLETIN_NATIONAL">National</option>
            <option value="BULLETIN_ZONAL">Zonal</option>
            <option value="BULLETIN_DEPARTEMENTAL">Départemental</option>
          </select>
        </div>
        <div class="field"><label>Du</label>
          <div class="date-wrap">
            <input type="date" id="r-start">
            <button class="btn-cal-pick" title="Calendrier coloré" onclick="openColoredPicker('r-start', 'search')">📅</button>
          </div>
        </div>
        <div class="field"><label>Au</label>
          <div class="date-wrap">
            <input type="date" id="r-end">
            <button class="btn-cal-pick" title="Calendrier coloré" onclick="openColoredPicker('r-end', 'search')">📅</button>
          </div>
        </div>
        <button class="btn" onclick="chargerRecherche()">Rechercher</button>
      </div>
    </div>
    <div id="r-results"></div>
  </section>

  <!-- ONGLET 5 : EVOLUTION DES COULEURS -->
  <section id="tab-evol" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Date cible (heure locale)</label>
          <div class="date-wrap">
            <input type="date" id="y-date" value="2024-01-02">
            <button class="btn-cal-pick" title="Calendrier coloré" onclick="openColoredPicker('y-date', 'evol')">📅</button>
          </div>
        </div>
        <div class="field"><label>Heure cible (locale) <span class="help-tip" data-tip="Choisissez une heure précise (ex. 12h00 locales) pour suivre l'évolution des couleurs diffusées pour cet instant, ou Toute la journée pour la couleur max du jour.">?</span></label>
          <select id="y-hour">
            <option value="ALL">Toute la journée (couleur max)</option>
          </select>
        </div>
        <div class="field"><label>Département</label><select id="y-dep"></select></div>
        <div class="field"><label>Phénomène</label><select id="y-phen"></select></div>
        <button class="btn" onclick="chargerEvolution()">Afficher le film</button>
        <span style="font-size:11px; color:#64748b; align-self:center"><em>(Données horaires depuis nov. 2022)</em></span>
      </div>
    </div>
    <div id="y-output"></div>
  </section>

  <!-- ONGLET 6 : INFRA-DEPARTEMENTAL -->
  <section id="tab-infra" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Date début</label>
          <div class="date-wrap">
            <input type="date" id="i-start" value="2026-09-01">
            <button class="btn-cal-pick" title="Calendrier coloré (avec repère i infra-départemental)" onclick="openColoredPicker('i-start', 'infra')">📅</button>
          </div>
        </div>
        <div class="field"><label>Date fin</label>
          <div class="date-wrap">
            <input type="date" id="i-end" value="2026-12-31">
            <button class="btn-cal-pick" title="Calendrier coloré (avec repère i infra-départemental)" onclick="openColoredPicker('i-end', 'infra')">📅</button>
          </div>
        </div>
        <div class="field"><label>Territoire (DIR / ZDS)</label><select id="i-zone"></select></div>
        <div class="field"><label>Phénomène</label><select id="i-phen"></select></div>
        <div class="field"><label>Type d'infra-départemental <span class="help-tip" data-tip="Zones libres : Vent, Pluie-inondation, Orages, Neige-verglas (depuis 09/2026). Zones fixes : Avalanches et Vagues-submersion (depuis 11/2022).">?</span></label>
          <select id="i-type">
            <option value="ALL">Tous (libres + fixes)</option>
            <option value="libre">Zones libres uniquement</option>
            <option value="fixe">Zones fixes (Avalanches / Vagues)</option>
          </select>
        </div>
        <div class="field"><label>Niveau infra min. <span class="help-tip" data-tip="Qualifié par la couleur la plus élevée présente dans le département (ex. Rouge + Orange = Infra Rouge).">?</span></label>
          <select id="i-min">
            <option value="2">Infra Jaune et +</option>
            <option value="3">Infra Orange et +</option>
            <option value="4">Infra Rouge uniquement</option>
          </select>
        </div>
        <button class="btn" onclick="chargerInfra()">Calculer</button>
        <button class="btn btn-sec" onclick="exportInfraCSV('synthese')">CSV Phénomènes &amp; Carte (%)</button>
        <button class="btn btn-sec" onclick="exportInfraCSV('classement')">CSV Classement Dép. (%)</button>
        <button class="btn btn-sec" onclick="exportInfraCSV('details')">CSV Détail Épisodes</button>
      </div>
    </div>

    <div id="i-msg"></div>

    <div id="i-sub-cal">
    <!-- CALENDRIER ANNUEL CIVIL INFRA-DEPARTEMENTAL (12 MOIS) -->
    <div class="card">
      <h3>
        <span>Calendrier annuel infra-départemental (cliquez sur un jour avec <span class="infra-inline">i</span> pour afficher ses cartes en grand)</span>
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-weight:400">
          <label style="font-size:12px; font-weight:700; color:#1b365d">Année civile :</label>
          <select id="i-cal-year" onchange="chargerCalendrierInfra()" style="padding:3px 7px; font-size:12px"></select>
          <button class="btn btn-sm" onclick="appliquerAnneeInfraAuxStats()">Appliquer cette année aux stats</button>
          <label style="font-size:11px; display:inline-flex; align-items:center; gap:4px; cursor:pointer">
            <input type="checkbox" id="i-cal-only" onchange="renderCalendrierInfra()"> Mettre en avant uniquement les jours avec infra-dép.
          </label>
        </div>
      </h3>
      <div id="i-cal-info" style="font-size:12px; color:#475569; margin-bottom:8px"></div>
      <div id="i-cal-grid" class="cal-grid"></div>
    </div>

    <!-- VISIONNEUSE RETEX EN GRAND DES CARTES INFRA-DEPARTEMENTALES DU JOUR CLIQUE -->
    <div class="card" id="i-viewer-card" style="display:none">
      <h3>
        <span id="i-viewer-title">Cartes infra-départementales du ...</span>
        <div>
          <a id="i-viewer-pdf" class="pdf-link" href="#" target="_blank" style="display:none">Ouvrir la double carte PDF complète</a>
          <button class="btn btn-sm" onclick="document.getElementById('i-viewer-card').style.display='none'">Masquer</button>
        </div>
      </h3>
      <div id="i-viewer-btns" style="margin-bottom:10px"></div>
      <div id="i-viewer-deps" style="margin-bottom:12px"></div>
      <div style="display:grid; grid-template-columns: 1.35fr 1fr; gap:16px; align-items:start">
        <div class="zoom-img-box">
          <div id="i-viewer-full-lbl" style="font-weight:700; color:#1b365d; margin-bottom:6px; font-size:13px">Carte du phénomène en grand (extraite du PDF)</div>
          <img id="i-viewer-img-full" src="" alt="Carte phénomène en grand" style="width:100%; max-width:760px">
        </div>
        <div class="zoom-img-box">
          <div id="i-viewer-zoom-lbl" style="font-weight:700; color:#1b365d; margin-bottom:6px; font-size:13px">Zoom centré sur le département (cliquer un département ci-dessus)</div>
          <img id="i-viewer-img-zoom" src="" alt="Zoom département" style="width:100%; max-width:520px">
        </div>
      </div>
    </div>

    </div><!-- /i-sub-cal -->

    <div id="i-sub-stats" style="display:none">
    <div id="i-content" style="display:none">
      <div class="kpi-row" id="i-kpis"></div>

      <div class="card">
        <h3>Bilan à l'échelle de la carte (journées avec au moins 1 département en infra-départemental / journées en Vigilance)</h3>
        <table>
          <thead><tr><th>Niveau</th><th class="num">Jours avec Vigilance</th><th class="num">Jours avec Infra-départemental</th><th class="num">Taux (%)</th></tr></thead>
          <tbody id="i-carte-tbl"></tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Synthèse par phénomène (% par rapport aux cas de Vigilance)</h3>
          <table>
            <thead><tr><th>Phénomène</th><th>Type</th><th class="num">Infra Rouge (%)</th><th class="num">Infra Orange (%)</th><th class="num">Infra Jaune (%)</th><th class="num">Total (%)</th><th class="num">Anticipé J+1</th></tr></thead>
            <tbody id="i-phen-tbl"></tbody>
          </table>
        </div>
        <div class="card">
          <h3><span>Évolution quotidienne (cas infra-départementaux / jour)</span><button class="btn btn-sm" onclick="downloadCanvas('chart-infra', 'infra_departemental_par_jour.png')">Exporter PNG</button></h3>
          <canvas id="chart-infra" class="chart" width="680" height="290"></canvas>
        </div>
      </div>

      <div class="card">
        <h3><span>Classement des départements (jours-phénomènes en infra-départemental et % par rapport aux Vigilances du département)</span><select id="i-sort-dep" onchange="renderInfraDepTable()" style="font-size:12px; padding:3px 7px"><option value="sev">Tri : Sévérité (pire en premier)</option><option value="num">Tri : Numéro de dép. (01 → 2A/2B → 95)</option><option value="dir">Tri : Par DIR (IF, O, N, NE, CE, SE, SO)</option><option value="zds">Tri : Par Zone de Défense (ZDS)</option><option value="nom">Tri : Ordre alphabétique</option></select></h3>
        <div class="scroll-x" style="max-height:340px">
          <table>
            <thead><tr><th class="num">Rang</th><th>Code</th><th>Département</th><th>DIR</th><th>ZDS</th><th class="num">Infra Rouge</th><th class="num">Infra Orange</th><th class="num">Infra Jaune</th><th class="num">Total Infra</th><th class="num">Total Vigi</th><th class="num">Taux Infra (%)</th><th class="num">Anticipé J+1</th></tr></thead>
            <tbody id="i-dep-tbl"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3>Détail des cas infra-départementaux détectés — Cartes &amp; Zooms (300 plus récents)</h3>
        <div class="scroll-x" style="max-height:420px">
          <table>
            <thead><tr><th>Date cible</th><th>Dép.</th><th>DIR</th><th>Phénomène</th><th>Type</th><th>Niveau Infra</th><th>Couleurs</th><th>Anticipé J+1</th><th>1ère diffusion (locale)</th><th>Carte &amp; Zoom</th></tr></thead>
            <tbody id="i-det-tbl"></tbody>
          </table>
        </div>
      </div>
    </div>
    </div><!-- /i-sub-stats -->
  </section>
  <!-- ONGLET 7 : RECORDS & PLURIANNUEL -->
  <section id="tab-pluri" class="tab">
    <div class="card">
      <div class="controls">
        <div class="field"><label>Territoire (DIR / ZDS)</label><select id="p-zone"></select></div>
        <div class="field"><label>Département (optionnel)</label><select id="p-dep"></select></div>
        <div class="field"><label>Phénomène</label><select id="p-phen"></select></div>
        <div class="field"><label>Mode V6</label>
          <select id="p-mode">
            <option value="j">Jour J uniquement</option>
            <option value="jj1">Jour J + J+1</option>
          </select>
        </div>
        <label class="check-field"><input type="checkbox" id="p-excl-crues" checked> Exclure les Crues</label>
        <button class="btn" onclick="chargerPluriannuel()">Actualiser</button>
        <button class="btn btn-sec" onclick="downloadCanvas('chart-var-annuelle', 'variabilite_annuelle_2001_2026.png')">PNG Variabilité annuelle</button>
      </div>
    </div>
    <div class="kpi-row" id="p-kpis"></div>
    <div class="card">
      <h3>Variabilité annuelle tous aléas (Jaune / Orange / Rouge)</h3>
      <canvas id="chart-var-annuelle" class="chart" width="1360" height="310"></canvas>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>Bilan par phénomène (2001–2026)</h3>
        <table>
          <thead><tr><th>Phénomène</th><th class="num">Jours O+R</th><th class="num">J-Dép. Rouge</th><th class="num">J-Dép. Orange</th><th class="num">J-Dép. Jaune</th></tr></thead>
          <tbody id="p-phen-tbl"></tbody>
        </table>
      </div>
      <div class="card">
        <h3><span>Départements (2001–2026)</span><select id="p-sort-dep" onchange="renderPluriDepTable()" style="font-size:12px; padding:3px 7px"><option value="sev">Tri : Sévérité (pire en premier)</option><option value="num">Tri : Numéro de dép. (01 → 2A/2B → 95)</option><option value="dir">Tri : Par DIR (IF, O, N, NE, CE, SE, SO)</option><option value="zds">Tri : Par Zone de Défense (ZDS)</option><option value="nom">Tri : Ordre alphabétique</option></select></h3>
        <div class="scroll-x" style="max-height:360px">
          <table>
            <thead><tr><th>Code</th><th>Département</th><th>DIR</th><th class="num">Rouge</th><th class="num">Orange</th><th class="num">Jaune</th></tr></thead>
            <tbody id="p-top-rouge"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<!-- POPUP CALENDRIER COLORE REUTILISABLE SUR TOUS LES ONGLETS -->
<div id="cal-modal-bg" class="cal-modal-bg" onclick="if(event.target===this) closeColoredPicker()">
  <div class="cal-modal">
    <div class="cal-modal-hdr">
      <strong style="color:#1b365d; font-size:14px">Sélectionner une date (couleurs Vigilance)</strong>
      <button class="btn btn-sm" onclick="closeColoredPicker()">Fermer</button>
    </div>
    <div class="cal-modal-nav">
      <button class="btn btn-sm" onclick="shiftPickerMonth(-1)">◀ Mois préc.</button>
      <div style="display:flex; gap:6px; align-items:center">
        <select id="pk-month" onchange="renderPickerMonth()"></select>
        <select id="pk-year" onchange="loadPickerYear()"></select>
      </div>
      <button class="btn btn-sm" onclick="shiftPickerMonth(1)">Mois suiv. ▶</button>
    </div>
    <div id="pk-grid"></div>
    <div style="margin-top:8px; font-size:11px; color:#475569; text-align:center">
      <span class="badge b1">Vert</span>
      <span class="badge b2">Jaune</span>
      <span class="badge b3">Orange</span>
      <span class="badge b4">Rouge</span>
      <span style="margin-left:5px"><span class="infra-inline">i</span> Infra-dép.</span>
    </div>
  </div>
</div>

<!-- POPUP ZOOM RETEX INFRA-DEPARTEMENTAL -->
<div id="zoom-modal-bg" class="zoom-modal-bg" onclick="if(event.target===this) closeInfraZoom()">
  <div class="zoom-modal">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px; border-bottom:1px solid #e2e8f0; padding-bottom:8px">
      <strong id="zm-title" style="color:#1b365d; font-size:15px">Zoom infra-départemental</strong>
      <div>
        <a id="zm-pdf-link" class="pdf-link" href="#" target="_blank" style="display:none">Ouvrir la double carte PDF complète</a>
        <button class="btn btn-sm" onclick="closeInfraZoom()">Fermer</button>
      </div>
    </div>
    <div id="zm-diffs" style="margin-bottom:12px"></div>
    <div style="display:grid; grid-template-columns: 1.35fr 1fr; gap:16px; align-items:start">
      <div class="zoom-img-box">
        <div style="font-weight:700; color:#1b365d; margin-bottom:6px; font-size:13px">Carte du phénomène en grand (extraite du PDF)</div>
        <img id="zm-img-full" src="" alt="Carte phénomène en grand" style="width:100%; max-width:760px">
      </div>
      <div class="zoom-img-box">
        <div style="font-weight:700; color:#1b365d; margin-bottom:6px; font-size:13px">Zoom centré sur le département (encadré bleu)</div>
        <img id="zm-img-zoom" src="" alt="Zoom département" style="width:100%; max-width:520px">
      </div>
    </div>
  </div>
</div>

<script>
const COUL = {"-1": "Inconnu / non diffusé", 0: "Hors validité", 1: "Vert", 2: "Jaune", 3: "Orange", 4: "Rouge"};
const V_COL = {0: "#e2e8f0", 1: "#31aa35", 2: "#fff600", 3: "#ffb82b", 4: "#cc0000"};
const MOIS_NOMS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"];
let META = null;
let INFRA_DETAILS_CACHE = [];


const DIR_ORDER = ["DIR IF", "DIR O", "DIR N", "DIR NE", "DIR CE", "DIR SE", "DIR SO"];
const ZDS_ORDER = ["ZDS Île-de-France", "ZDS Ouest", "ZDS Nord", "ZDS Est", "ZDS Sud-Est", "ZDS Sud", "ZDS Sud-Ouest"];
let STATS_DATA_CACHE = null;
let INFRA_DEP_CACHE = [];
let PLURI_DEP_CACHE = [];

function depSortKey(code) {
  let s = String(code || "").toUpperCase();
  if (s.length === 4 && s.endsWith("10")) s = s.slice(0, 2);
  if (s === "2A") return 20.1;
  if (s === "2B") return 20.2;
  const n = parseInt(s, 10);
  return isNaN(n) ? 999 : n;
}

function sortDepRows(rows, mode, codeField="domain_id", nameField="domain_name") {
  const arr = (rows || []).slice();
  arr.sort((a, b) => {
    const ka = depSortKey(a[codeField]);
    const kb = depSortKey(b[codeField]);
    if (mode === "num") return ka - kb;
    if (mode === "nom") return String(a[nameField] || "").localeCompare(String(b[nameField] || ""), "fr");
    if (mode === "dir") {
      const ia = DIR_ORDER.indexOf(a.dir); const ib = DIR_ORDER.indexOf(b.dir);
      const da = ia === -1 ? 99 : ia; const db = ib === -1 ? 99 : ib;
      if (da !== db) return da - db;
      return ka - kb;
    }
    if (mode === "zds") {
      const ia = ZDS_ORDER.indexOf(a.zds); const ib = ZDS_ORDER.indexOf(b.zds);
      const za = ia === -1 ? 99 : ia; const zb = ib === -1 ? 99 : ib;
      if (za !== zb) return za - zb;
      return ka - kb;
    }
    // Par défaut : sévérité décroissante (Rouge, Orange, Jaune, puis numéro)
    if ((b.rouge || 0) !== (a.rouge || 0)) return (b.rouge || 0) - (a.rouge || 0);
    if ((b.orange || 0) !== (a.orange || 0)) return (b.orange || 0) - (a.orange || 0);
    if ((b.jaune || 0) !== (a.jaune || 0)) return (b.jaune || 0) - (a.jaune || 0);
    return ka - kb;
  });
  return arr;
}

function renderStatsClassement() {
  if (!STATS_DATA_CACHE) return;
  const mode = document.getElementById("s-sort-cls") ? document.getElementById("s-sort-cls").value : "sev";
  const rows = sortDepRows(STATS_DATA_CACHE.classement, mode, "domain_id", "domain_name");
  document.getElementById("s-classement").innerHTML = rows.map((row, idx) => `
    <tr>
      <td class="num">${idx + 1}</td>
      <td><strong>${row.domain_id}</strong></td>
      <td>${row.domain_name}</td>
      <td>${row.dir}</td>
      <td>${row.zds}</td>
      <td class="num ${row.rouge ? 'cell4' : ''}">${row.rouge}</td>
      <td class="num ${row.orange ? 'cell3' : ''}">${row.orange}</td>
      <td class="num ${row.jaune ? 'cell2' : ''}">${row.jaune}</td>
      <td class="num"><strong>${row.orange_rouge}</strong></td>
      <td class="num">${row.total}</td>
    </tr>
  `).join("");
}

function renderStatsMatrice() {
  if (!STATS_DATA_CACHE) return;
  const mode = document.getElementById("s-sort-mat") ? document.getElementById("s-sort-mat").value : "sev";
  const rows = sortDepRows(STATS_DATA_CACHE.classement, mode, "domain_id", "domain_name");
  const dates = STATS_DATA_CACHE.dates || [];
  let mHtml = `<table class="matrice-table"><thead><tr><th class="dep-col">Département</th>` +
    dates.map(d => `<th title="${d}">${d.slice(8,10)}/${d.slice(5,7)}</th>`).join("") +
    `</tr></thead><tbody>`;
  for (const row of rows) {
    mHtml += `<tr><td class="dep-col"><strong>${row.domain_id}</strong> ${row.domain_name} (${row.dir})</td>` +
      dates.map(d => {
        const c = row.jours[d] || 1;
        return `<td class="cell${c}" title="${row.domain_id} ${row.domain_name} le ${d} : ${COUL[c]}">${c > 1 ? COUL[c][0] : ''}</td>`;
      }).join("") +
      `</tr>`;
  }
  mHtml += `</tbody></table>`;
  document.getElementById("s-matrice").innerHTML = mHtml;
}

function renderInfraDepTable() {
  const mode = document.getElementById("i-sort-dep") ? document.getElementById("i-sort-dep").value : "sev";
  const rows = sortDepRows(INFRA_DEP_CACHE, mode, "domain_id", "domain_name");
  const fmtPct = (n, d, p) => d ? `${n} <span style="opacity:0.85;font-weight:400">(${p}%)</span>` : `${n}`;
  document.getElementById("i-dep-tbl").innerHTML = rows.map((d, idx) => `
    <tr>
      <td class="num">${idx + 1}</td>
      <td><strong>${d.domain_id}</strong></td>
      <td>${d.domain_name}</td>
      <td>${d.dir}</td>
      <td>${d.zds}</td>
      <td class="num ${d.rouge ? 'cell4' : ''}">${fmtPct(d.rouge, d.vigi_rouge, d.pct_rouge)}</td>
      <td class="num ${d.orange ? 'cell3' : ''}">${fmtPct(d.orange, d.vigi_orange, d.pct_orange)}</td>
      <td class="num ${d.jaune ? 'cell2' : ''}">${fmtPct(d.jaune, d.vigi_jaune, d.pct_jaune)}</td>
      <td class="num"><strong>${d.total}</strong></td>
      <td class="num">${d.vigi_total}</td>
      <td class="num"><strong>${d.pct_total} %</strong></td>
      <td class="num">${d.j1}</td>
    </tr>
  `).join("");
}

function renderPluriDepTable() {
  const mode = document.getElementById("p-sort-dep") ? document.getElementById("p-sort-dep").value : "sev";
  const rows = sortDepRows(PLURI_DEP_CACHE, mode, "dep", "nom");
  document.getElementById("p-top-rouge").innerHTML = rows.map(d =>
    `<tr><td><strong>${d.dep}</strong></td><td>${d.nom}</td><td>${d.dir || ''}</td><td class="num ${d.rouge ? 'cell4' : ''}">${d.rouge}</td><td class="num ${d.orange ? 'cell3' : ''}">${d.orange}</td><td class="num ${d.jaune ? 'cell2' : ''}">${d.jaune}</td></tr>`
  ).join("");
}

function toggleGuide() { document.getElementById("guide-box").classList.toggle("open"); }

function showTab(id, btn) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  if (btn && btn.parentElement && btn.parentElement.classList.contains('subnav')) {
    btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  }
}

function showGroup(groupId, navBtn) {
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  if (navBtn) navBtn.classList.add('active');
  ['subnav-g1', 'subnav-g2', 'subnav-g3'].forEach(sid => {
    const el = document.getElementById(sid);
    if (el) el.style.display = (sid === 'subnav-' + groupId) ? 'flex' : 'none';
  });
  if (groupId === 'g1') {
    const firstBtn = document.querySelector('#subnav-g1 button');
    showTab('tab-cal', firstBtn);
  } else if (groupId === 'g2') {
    const firstBtn = document.querySelector('#subnav-g2 button');
    showTab('tab-stats', firstBtn);
  } else if (groupId === 'g3') {
    showTab('tab-infra', null);
    const firstBtn = document.querySelector('#subnav-g3 button');
    setInfraSubView('cal', firstBtn);
  } else if (groupId === 'g4') {
    showTab('tab-search', null);
  }
}

function setInfraSubView(view, btn) {
  if (btn && btn.parentElement) {
    btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  }
  const calDiv = document.getElementById('i-sub-cal');
  const stDiv = document.getElementById('i-sub-stats');
  if (calDiv) calDiv.style.display = (view === 'cal') ? 'block' : 'none';
  if (stDiv) stDiv.style.display = (view === 'stats') ? 'block' : 'none';
  if (view === 'stats' && document.getElementById('i-content').style.display === 'none') {
    chargerInfra();
  }
}

function fillSelect(el, options, includeAll=true, allLabel="Tous") {
  el.innerHTML = "";
  if (includeAll) {
    const o = document.createElement("option");
    o.value = "ALL"; o.textContent = allLabel;
    el.appendChild(o);
  }
  for (const [val, lbl] of options) {
    const o = document.createElement("option");
    o.value = val; o.textContent = lbl;
    el.appendChild(o);
  }
}

function fillZoneSelect(el) {
  el.innerHTML = "";
  const oAll = document.createElement("option");
  oAll.value = "ALL"; oAll.textContent = "Hexagone et Corse";
  el.appendChild(oAll);

  const gDir = document.createElement("optgroup");
  gDir.label = "Directions Interrégionales (DIR)";
  META.dir_list.forEach(d => {
    const o = document.createElement("option");
    o.value = "DIR:" + d; o.textContent = d;
    gDir.appendChild(o);
  });
  el.appendChild(gDir);

  const gZds = document.createElement("optgroup");
  gZds.label = "Zones de Défense et de Sécurité (ZDS)";
  META.zds_list.forEach(z => {
    const o = document.createElement("option");
    o.value = "ZDS:" + z; o.textContent = z;
    gZds.appendChild(o);
  });
  el.appendChild(gZds);
}

async function init() {
  const r = await fetch("/api/meta");
  META = await r.json();
  document.getElementById("meta-info").textContent = `Base Vigilance : ${META.date_min} au ${META.date_max}`;

  fillZoneSelect(document.getElementById("j-zone"));
  fillZoneSelect(document.getElementById("s-zone"));
  fillZoneSelect(document.getElementById("i-zone"));

  const phenOpts = Object.entries(META.phenomenes).map(([k, v]) => [k, `${k} - ${v}`]);
  fillSelect(document.getElementById("j-phen"), phenOpts, true, "Tous phénomènes");
  fillSelect(document.getElementById("s-phen"), phenOpts, true, "Tous phénomènes");
  fillSelect(document.getElementById("r-phen"), phenOpts, true, "Tous phénomènes");
  fillSelect(document.getElementById("i-phen"), phenOpts.filter(([k]) => k !== "4"), true, "Tous phénomènes météo");
  fillSelect(document.getElementById("y-phen"), phenOpts, false);
  document.getElementById("y-phen").value = "6";

  const depOpts = META.domaines.map(d => [d.domain_id, `${d.domain_id} - ${d.domain_name}`]);
  fillSelect(document.getElementById("r-dep"), depOpts, true, "Tous domaines");
  fillSelect(document.getElementById("y-dep"), depOpts, false);
  document.getElementById("y-dep").value = "26";

  const yHour = document.getElementById("y-hour");
  for (let h = 0; h < 24; h++) {
    const o = document.createElement("option");
    o.value = String(h);
    o.textContent = `${String(h).padStart(2, '0')}h00 locales`;
    yHour.appendChild(o);
  }
  yHour.value = "12";

  initColoredPickerUI();
  initCalendrierUI();
  initInfraCalendrierUI();
  chargerJour();
}

/* =====================================================================
   POPUP CALENDRIER COLORE REUTILISABLE SUR TOUS LES ONGLETS
   ===================================================================== */
let PK_TARGET_INPUT = null;
let PK_CONTEXT = "jour";
let PK_YEAR = 2026;
let PK_MONTH = 0;
let PK_DATA = null;

function initColoredPickerUI() {
  const mSel = document.getElementById("pk-month");
  mSel.innerHTML = MOIS_NOMS.map((m, i) => `<option value="${i}">${m}</option>`).join("");
  const yMin = parseInt(META.date_min.slice(0, 4), 10) || 2022;
  const yMax = parseInt(META.date_max.slice(0, 4), 10) || 2026;
  const ySel = document.getElementById("pk-year");
  ySel.innerHTML = "";
  for (let y = yMax; y >= yMin; y--) {
    const o = document.createElement("option");
    o.value = String(y); o.textContent = String(y);
    ySel.appendChild(o);
  }
}

function getPickerFilterParams(ctx) {
  let mode = "j", phens = "1,2,3,5,6,7,8,9", zone = "ALL", deps = "";
  if (ctx === "jour") {
    mode = document.getElementById("j-mode").value;
    zone = document.getElementById("j-zone").value;
    const p = document.getElementById("j-phen").value;
    const excl = document.getElementById("j-excl-crues").checked;
    phens = (p !== "ALL") ? p : (excl ? "1,2,3,5,6,7,8,9" : "1,2,3,4,5,6,7,8,9");
  } else if (ctx === "stats") {
    mode = document.getElementById("s-mode").value;
    zone = document.getElementById("s-zone").value;
    const p = document.getElementById("s-phen").value;
    const excl = document.getElementById("s-excl-crues").checked;
    phens = (p !== "ALL") ? p : (excl ? "1,2,3,5,6,7,8,9" : "1,2,3,4,5,6,7,8,9");
  } else if (ctx === "search") {
    const d = document.getElementById("r-dep").value;
    if (d !== "ALL") { zone = "CUSTOM"; deps = d; }
    const p = document.getElementById("r-phen").value;
    phens = (p !== "ALL") ? p : "1,2,3,4,5,6,7,8,9";
  } else if (ctx === "evol") {
    zone = "CUSTOM";
    deps = document.getElementById("y-dep").value;
    phens = document.getElementById("y-phen").value;
    mode = "jj1";
  } else if (ctx === "infra") {
    mode = "jj1";
    zone = document.getElementById("i-zone").value;
    const p = document.getElementById("i-phen").value;
    phens = (p !== "ALL") ? p : "1,2,3,5,6,7,8,9";
  }
  return { mode, phens, zone, deps };
}

async function openColoredPicker(inputId, ctx) {
  PK_TARGET_INPUT = inputId;
  PK_CONTEXT = ctx;
  const val = document.getElementById(inputId).value;
  const ref = (val && val.length === 10) ? val : META.date_max;
  PK_YEAR = parseInt(ref.slice(0, 4), 10);
  PK_MONTH = parseInt(ref.slice(5, 7), 10) - 1;
  document.getElementById("pk-year").value = String(PK_YEAR);
  document.getElementById("pk-month").value = String(PK_MONTH);
  document.getElementById("cal-modal-bg").classList.add("open");
  await loadPickerYear();
}

function closeColoredPicker() {
  document.getElementById("cal-modal-bg").classList.remove("open");
}

async function loadPickerYear() {
  PK_YEAR = parseInt(document.getElementById("pk-year").value, 10);
  const { mode, phens, zone, deps } = getPickerFilterParams(PK_CONTEXT);
  document.getElementById("pk-grid").innerHTML = "<p style='text-align:center;color:#64748b'>Chargement des couleurs...</p>";
  const r = await fetch(`/api/calendrier?year=${PK_YEAR}&mode=${mode}&phens=${encodeURIComponent(phens)}&zone=${encodeURIComponent(zone)}&deps=${encodeURIComponent(deps)}`);
  PK_DATA = await r.json();
  renderPickerMonth();
}

function shiftPickerMonth(delta) {
  let m = parseInt(document.getElementById("pk-month").value, 10) + delta;
  let y = PK_YEAR;
  if (m < 0) { m = 11; y--; }
  if (m > 11) { m = 0; y++; }
  const ySel = document.getElementById("pk-year");
  const validYears = Array.from(ySel.options).map(o => parseInt(o.value, 10));
  if (!validYears.includes(y)) return;
  PK_MONTH = m;
  document.getElementById("pk-month").value = String(m);
  if (y !== PK_YEAR) {
    ySel.value = String(y);
    loadPickerYear();
  } else {
    renderPickerMonth();
  }
}

function renderPickerMonth() {
  if (!PK_DATA) return;
  PK_MONTH = parseInt(document.getElementById("pk-month").value, 10);
  const infraSet = new Set(PK_DATA.jours_infra || []);
  const curVal = PK_TARGET_INPUT ? document.getElementById(PK_TARGET_INPUT).value : "";
  const firstDay = new Date(PK_YEAR, PK_MONTH, 1);
  const startDow = (firstDay.getDay() + 6) % 7;
  const nbDays = new Date(PK_YEAR, PK_MONTH + 1, 0).getDate();

  let html = `<table class="cal-table"><thead><tr><th>Lu</th><th>Ma</th><th>Me</th><th>Je</th><th>Ve</th><th>Sa</th><th>Di</th></tr></thead><tbody><tr>`;
  for (let i = 0; i < startDow; i++) html += `<td class="cal-empty"></td>`;
  let dow = startDow;
  for (let d = 1; d <= nbDays; d++) {
    if (dow === 7) { html += `</tr><tr>`; dow = 0; }
    const ds = `${PK_YEAR}-${String(PK_MONTH + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
    const c = PK_DATA.jours[ds];
    const hasInf = infraSet.has(ds);
    if (!c) {
      html += `<td class="cal-nodata">${d}</td>`;
    } else {
      const sel = (ds === curVal) ? " cal-selected" : "";
      const tip = `${ds} : ${COUL[c]}${hasInf ? ' · Infra-départemental' : ''}`;
      html += `<td class="cal-c${c}${sel}" title="${tip}" onclick="selectPickerDate('${ds}')">${d}${hasInf ? '<span class="infra-tag">i</span>' : ''}</td>`;
    }
    dow++;
  }
  while (dow < 7) { html += `<td class="cal-empty"></td>`; dow++; }
  html += `</tr></tbody></table>`;
  document.getElementById("pk-grid").innerHTML = html;
}

function selectPickerDate(ds) {
  if (PK_TARGET_INPUT) {
    document.getElementById(PK_TARGET_INPUT).value = ds;
  }
  closeColoredPicker();
}

/* =====================================================================
   POPUP ZOOM RETEX INFRA-DEPARTEMENTAL
   ===================================================================== */
let ZM_EPISODE = null;

function openInfraZoomFromDetails(idx) {
  const ep = INFRA_DETAILS_CACHE[idx];
  if (!ep || !ep.diffusions || !ep.diffusions.length) return;
  openInfraZoom(ep);
}

function openInfraZoomSingle(item) {
  openInfraZoom({
    date: item.date || "",
    domain_id: item.domain_id,
    domain_name: item.domain_name,
    phen_id: item.phen_id,
    phen_nom: item.phen_nom,
    diffusions: [{
      fichier_pdf: item.fichier_pdf,
      pdf_url: item.pdf_url || "",
      echeance: item.echeance,
      update_local: item.update_local || "",
      infra_level: item.infra_level,
      couleurs: item.couleurs,
    }]
  });
}

function openInfraZoom(ep) {
  ZM_EPISODE = ep;
  document.getElementById("zm-title").textContent =
    `Infra-départemental — ${ep.domain_id} ${ep.domain_name} | ${ep.phen_nom} (${ep.date})`;
  document.getElementById("zm-diffs").innerHTML =
    `<div style="font-size:12px; margin-bottom:4px; color:#475569"><strong>Diffusions avec infra-départemental (${ep.diffusions.length}) — cliquez pour visualiser chaque carte :</strong></div>` +
    ep.diffusions.map((df, i) => `
      <button class="diff-btn" id="zm-btn-${i}" onclick="showInfraZoomDiff(${i})">
        <span>${df.update_local || df.fichier_pdf}</span>
        <span class="badge b${df.infra_level}">${df.echeance === 'J1' ? 'J+1' : 'Jour J'} · Infra ${COUL[df.infra_level]}</span>
        <span style="font-size:11px; color:#475569">(${df.couleurs})</span>
      </button>
    `).join("");

  document.getElementById("zoom-modal-bg").classList.add("open");
  showInfraZoomDiff(0);
}

function showInfraZoomDiff(idx) {
  if (!ZM_EPISODE || !ZM_EPISODE.diffusions[idx]) return;
  document.querySelectorAll("#zm-diffs .diff-btn").forEach(b => b.classList.remove("active"));
  const b = document.getElementById(`zm-btn-${idx}`);
  if (b) b.classList.add("active");

  const df = ZM_EPISODE.diffusions[idx];
  const baseQ = `pdf=${encodeURIComponent(df.fichier_pdf)}&echeance=${encodeURIComponent(df.echeance)}&phen=${encodeURIComponent(ZM_EPISODE.phen_id)}&dep=${encodeURIComponent(ZM_EPISODE.domain_id)}`;
  document.getElementById("zm-img-zoom").src = `/api/infra_zoom?${baseQ}&view=zoom`;
  document.getElementById("zm-img-full").src = `/api/infra_zoom?${baseQ}&view=full`;

  const pdfL = document.getElementById("zm-pdf-link");
  if (df.pdf_url) {
    pdfL.href = df.pdf_url;
    pdfL.style.display = "inline-block";
  } else {
    pdfL.style.display = "none";
  }
}

function closeInfraZoom() {
  document.getElementById("zoom-modal-bg").classList.remove("open");
}

/* =====================================================================
   ONGLET 1 : CALENDRIER ANNUEL & CARTES
   ===================================================================== */
let CAL_SELECTED_DATE = null;
let CAL_CURRENT_SNAP = null;
let CAL_CURRENT_BULLETINS = [];

function initCalendrierUI() {
  const yMin = parseInt(META.date_min.slice(0, 4), 10) || 2022;
  const yMax = parseInt(META.date_max.slice(0, 4), 10) || 2026;
  const ySel = document.getElementById("c-year");
  ySel.innerHTML = "";
  for (let y = yMax; y >= yMin; y--) {
    const o = document.createElement("option");
    o.value = String(y); o.textContent = String(y);
    ySel.appendChild(o);
  }
  ySel.value = String(yMax);

  const zSel = document.getElementById("c-zone");
  fillZoneSelect(zSel);
  const oCustom = document.createElement("option");
  oCustom.value = "CUSTOM";
  oCustom.textContent = "Sélection libre (1 ou plusieurs départements)...";
  zSel.insertBefore(oCustom, zSel.children[1]);

  const depsOnly = META.domaines.filter(d => d.type_domaine === "DEP" && d.domain_id !== "99");
  document.getElementById("c-custom-deps").innerHTML = depsOnly.map(d =>
    `<label data-search="${(d.domain_id + ' ' + d.domain_name).toLowerCase()}"><input type="checkbox" class="c-dep-cb" value="${d.domain_id}" onchange="chargerCalendrier()"> ${d.domain_id} ${d.domain_name}</label>`
  ).join("");

  const buildPhenChecks = (containerId, cls, onchg) => {
    document.getElementById(containerId).innerHTML = Object.entries(META.phenomenes).map(([k, v]) => {
      const chk = k !== "4" ? "checked" : "";
      return `<label class="phen-pill"><input type="checkbox" class="${cls}" value="${k}" ${chk} onchange="${onchg}"> ${v}</label>`;
    }).join("");
  };
  buildPhenChecks("c-phens", "c-phen-cb", "chargerCalendrier()");
  buildPhenChecks("c-det-phens", "c-det-phen-cb", "rechargerCarteDetail()");

  chargerCalendrier();
}

function onCalZoneChange() {
  const z = document.getElementById("c-zone").value;
  document.getElementById("c-custom-deps-wrap").style.display = (z === "CUSTOM") ? "block" : "none";
  chargerCalendrier();
}

function filtrerDepsCal() {
  const q = document.getElementById("c-dep-filter").value.toLowerCase().trim();
  document.querySelectorAll("#c-custom-deps label").forEach(lbl => {
    lbl.style.display = (!q || lbl.dataset.search.includes(q)) ? "flex" : "none";
  });
}

function toggleAllCustomDeps(state) {
  document.querySelectorAll(".c-dep-cb").forEach(cb => { cb.checked = state; });
  chargerCalendrier();
}

function setCalPhens(mode) {
  document.querySelectorAll(".c-phen-cb").forEach(cb => {
    if (mode === "all") cb.checked = true;
    else if (mode === "none") cb.checked = false;
    else cb.checked = (cb.value !== "4");
  });
  chargerCalendrier();
}

function setDetPhens(mode) {
  const calChecked = new Set(Array.from(document.querySelectorAll(".c-phen-cb:checked")).map(c => c.value));
  document.querySelectorAll(".c-det-phen-cb").forEach(cb => {
    if (mode === "sync") cb.checked = calChecked.has(cb.value);
    else if (mode === "all") cb.checked = true;
    else if (mode === "none") cb.checked = false;
    else cb.checked = (cb.value !== "4");
  });
  rechargerCarteDetail();
}

function getCalParams() {
  const phens = Array.from(document.querySelectorAll(".c-phen-cb:checked")).map(c => c.value).join(",");
  const zone = document.getElementById("c-zone").value;
  const deps = (zone === "CUSTOM")
    ? Array.from(document.querySelectorAll(".c-dep-cb:checked")).map(c => c.value).join(",")
    : "";
  return { phens, zone, deps };
}

async function chargerCalendrier() {
  const year = document.getElementById("c-year").value;
  const mode = document.getElementById("c-mode").value;
  const { phens, zone, deps } = getCalParams();

  const r = await fetch(`/api/calendrier?year=${year}&mode=${mode}&phens=${encodeURIComponent(phens)}&zone=${encodeURIComponent(zone)}&deps=${encodeURIComponent(deps)}`);
  const data = await r.json();
  const infraSet = new Set(data.jours_infra || []);

  const k = data.compteurs;
  document.getElementById("c-kpis").innerHTML = `
    <div class="kpi"><div class="k-label">Jours Rouge (${year})</div><div class="k-val" style="color:#cc0000">${k.rouge}</div></div>
    <div class="kpi"><div class="k-label">Jours Orange (${year})</div><div class="k-val" style="color:#b87800">${k.orange}</div></div>
    <div class="kpi"><div class="k-label">Jours Jaune (${year})</div><div class="k-val" style="color:#8a8000">${k.jaune}</div></div>
    <div class="kpi"><div class="k-label">Jours Vert (${year})</div><div class="k-val" style="color:#31aa35">${k.vert}</div></div>
    <div class="kpi"><div class="k-label">Jours avec Infra-dép. (i)</div><div class="k-val" style="color:#1b365d">${k.infra}</div></div>
  `;

  document.getElementById("c-cal-title").textContent = `Calendrier annuel ${year} (cliquez sur une journée pour afficher ses cartes)`;

  const yNum = parseInt(year, 10);
  let html = "";
  for (let m = 0; m < 12; m++) {
    html += `<div class="cal-month"><div class="cal-month-title">${MOIS_NOMS[m]} ${year}</div>`;
    html += `<table class="cal-table"><thead><tr><th>Lu</th><th>Ma</th><th>Me</th><th>Je</th><th>Ve</th><th>Sa</th><th>Di</th></tr></thead><tbody><tr>`;
    const firstDay = new Date(yNum, m, 1);
    const startDow = (firstDay.getDay() + 6) % 7;
    const nbDays = new Date(yNum, m + 1, 0).getDate();
    for (let i = 0; i < startDow; i++) html += `<td class="cal-empty"></td>`;
    let dow = startDow;
    for (let d = 1; d <= nbDays; d++) {
      if (dow === 7) { html += `</tr><tr>`; dow = 0; }
      const ds = `${year}-${String(m + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
      const c = data.jours[ds];
      const hasInf = infraSet.has(ds);
      if (!c) {
        html += `<td class="cal-nodata" title="${ds} : pas de données">${d}</td>`;
      } else {
        const selCls = (ds === CAL_SELECTED_DATE) ? " cal-selected" : "";
        const tip = `${ds} : ${COUL[c]}${hasInf ? ' · Infra-départemental diffusé' : ''}`;
        html += `<td class="cal-c${c}${selCls}" data-date="${ds}" title="${tip}" onclick="selectionnerJourCal('${ds}', this)">${d}${hasInf ? '<span class="infra-tag">i</span>' : ''}</td>`;
      }
      dow++;
    }
    while (dow < 7) { html += `<td class="cal-empty"></td>`; dow++; }
    html += `</tr></tbody></table></div>`;
  }
  document.getElementById("c-grid").innerHTML = html;
}

async function selectionnerJourCal(dateStr, tdEl) {
  CAL_SELECTED_DATE = dateStr;
  document.querySelectorAll(".cal-table td.cal-selected").forEach(el => el.classList.remove("cal-selected"));
  if (tdEl) tdEl.classList.add("cal-selected");

  const { phens, zone, deps } = getCalParams();
  const r = await fetch(`/api/calendrier_jour?date=${dateStr}&phens=${encodeURIComponent(phens)}&zone=${encodeURIComponent(zone)}&deps=${encodeURIComponent(deps)}`);
  const data = await r.json();

  const card = document.getElementById("c-jour-card");
  card.style.display = "block";
  document.getElementById("c-jour-title").textContent = `Cartes diffusées le ${dateStr} (${data.diffusions.length} diffusion(s))`;

  if (!data.diffusions.length) {
    document.getElementById("c-jour-diffs").innerHTML = "<p style='color:#64748b'>Aucune carte trouvée pour cette journée.</p>";
    document.getElementById("c-detail-wrap").style.display = "none";
    return;
  }

  document.getElementById("c-jour-diffs").innerHTML = data.diffusions.map((df, idx) => `
    <button class="diff-btn" id="diff-btn-${idx}" onclick="selectionnerCarte('${df.snapshot_id}', ${idx})">
      <span>${df.heure_locale} (locale)</span>
      <span class="badge b${df.max_color_j}" title="Couleur max Jour J">J : ${COUL[df.max_color_j]}${df.infra_j ? '<span class="infra-inline">i</span>' : ''}</span>
      <span class="badge b${df.max_color_j1}" title="Couleur max Jour J+1">J+1 : ${COUL[df.max_color_j1]}${df.infra_j1 ? '<span class="infra-inline">i</span>' : ''}</span>
      ${df.nb_bulletins ? `<span style="font-size:11px;color:#475569">(${df.nb_bulletins} bul.)</span>` : ""}
    </button>
  `).join("");

  setDetPhens('sync');
  selectionnerCarte(data.diffusions[0].snapshot_id, 0);
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function selectionnerCarte(snapshotId, idx) {
  CAL_CURRENT_SNAP = snapshotId;
  document.querySelectorAll("#c-jour-diffs .diff-btn").forEach(b => b.classList.remove("active"));
  const btn = document.getElementById(`diff-btn-${idx}`);
  if (btn) btn.classList.add("active");
  rechargerCarteDetail();
}

function togglePdfFrame() {
  const box = document.getElementById("c-pdf-box");
  box.style.display = (box.style.display === "none") ? "block" : "none";
}

async function rechargerCarteDetail() {
  if (!CAL_CURRENT_SNAP) return;
  const detPhens = Array.from(document.querySelectorAll(".c-det-phen-cb:checked")).map(c => c.value).join(",");
  const { zone, deps } = getCalParams();

  const r = await fetch(`/api/carte_detail?snapshot_id=${encodeURIComponent(CAL_CURRENT_SNAP)}&phens=${encodeURIComponent(detPhens)}&zone=${encodeURIComponent(zone)}&deps=${encodeURIComponent(deps)}`);
  const data = await r.json();
  if (data.error) return;

  document.getElementById("c-detail-wrap").style.display = "block";
  document.getElementById("c-det-title").textContent = `Carte diffusée le ${data.update_local} (J : ${data.date_j} | J+1 : ${data.date_j1})`;

  // 1. CHRONOGRAMME 48H COTE A COTE (J | J+1) EN PREMIER
  const allKeys = Object.keys(data.chrono_j).sort();
  if (!allKeys.length) {
    document.getElementById("c-det-chrono").innerHTML = "<p style='color:#64748b'>Sélectionnez au moins un phénomène ci-dessus.</p>";
  } else {
    let ch = `<div class="chrono48-grid">
      <div></div>
      <div class="chrono48-hdr-j">Jour J : ${data.date_j} (à partir de ${String(data.heure_debut_j).padStart(2,'0')}h)</div>
      <div class="chrono48-sep"></div>
      <div class="chrono48-hdr-j1">${data.is_hist ? "Jour J+1 : non diffusé avant V6" : "Jour J+1 : " + data.date_j1 + " (00h à 23h)"}</div>
    </div>`;
    ch += `<div class="chrono48-grid"><div style="font-weight:700;font-size:11px">Phénomène</div>` +
      Array.from({length:24}, (_, i) => `<div style="text-align:center;font-size:9px;color:#475569">${String(i).padStart(2,'0')}</div>`).join("") +
      `<div class="chrono48-sep"></div>` +
      Array.from({length:24}, (_, i) => `<div style="text-align:center;font-size:9px;color:#475569">${String(i).padStart(2,'0')}</div>`).join("") +
      `</div>`;

    for (const pid of allKeys) {
      const pnom = META.phenomenes[pid] || pid;
      const arrJ = data.chrono_j[pid] || Array(24).fill(data.is_hist ? -1 : 0);
      const arrJ1 = data.chrono_j1[pid] || Array(24).fill(data.is_hist ? -1 : 1);
      ch += `<div class="chrono48-grid"><div style="font-size:11px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${pnom}">${pnom}</div>` +
        arrJ.map((c, h) => `<div class="chrono48-cell cell${c}" title="${pnom} · J ${String(h).padStart(2,'0')}h : ${COUL[c]}">${c > 1 ? COUL[c][0] : ''}</div>`).join("") +
        `<div class="chrono48-sep"></div>` +
        arrJ1.map((c, h) => `<div class="chrono48-cell cell${c}" title="${pnom} · J+1 ${String(h).padStart(2,'0')}h : ${COUL[c]}">${c > 1 ? COUL[c][0] : ''}</div>`).join("") +
        `</div>`;
    }
    if (data.is_hist) {
      ch += `<div style="margin-top:6px; font-size:11px; color:#7c6a4d"><em>Archive 2001–2022 : les cases beiges indiquent un statut non diffusé ou non reconstitué (seules les vigilances Orange/Rouge attestées par les bulletins XML/cartes sont colorées ; l'échéance J+1 n'existait pas).</em></div>`;
    }
    if (data.hors_periode && data.hors_periode.length) {
      ch += `<div style="margin-top:6px; font-size:11px; color:#64748b"><em>Phénomène(s) hors période sur cette carte (non affichés) : ${data.hors_periode.join(", ")}.</em></div>`;
    }
    document.getElementById("c-det-chrono").innerHTML = ch;
  }

  // 2. COMMENTAIRE CARTE NATIONALE
  let comHtml = "";
  if (data.commentaire_j || data.commentaire_j1) {
    comHtml = `<div style="background:#f8fafc; border:1px solid #cbd5e1; border-left:4px solid #1b365d; border-radius:3px; padding:10px 12px">
      <div style="font-weight:700; color:#1b365d; margin-bottom:4px">Commentaire carte nationale</div>
      ${data.commentaire_j ? `<div style="white-space:pre-wrap"><strong>Jour J :</strong> ${data.commentaire_j}</div>` : ""}
      ${data.commentaire_j1 ? `<div style="white-space:pre-wrap; margin-top:4px"><strong>Jour J+1 :</strong> ${data.commentaire_j1}</div>` : ""}
    </div>`;
  } else {
    comHtml = `<div style="color:#64748b; font-size:12px">Aucun commentaire carte nationale pour cette diffusion.</div>`;
  }
  document.getElementById("c-det-comments").innerHTML = comHtml;

  // 3. INFRA-DEPARTEMENTAL DETECTE SUR CETTE CARTE (CLIC -> ZOOM DEPARTEMENT)
  const infDiv = document.getElementById("c-det-infra");
  const allInf = [...(data.infra_j || []), ...(data.infra_j1 || [])];
  if (allInf.length) {
    window._CAL_INFRA_ITEMS = allInf.map(it => ({...it, date: it.echeance === 'J' ? data.date_j : data.date_j1, update_local: data.update_local, pdf_url: data.pdf_url}));
    infDiv.innerHTML = `<div style="background:#fef9e7; border:1px solid #d4ac0d; border-left:4px solid #1b365d; border-radius:3px; padding:10px 12px">
      <div style="font-weight:700; color:#1b365d; margin-bottom:6px">Vigilance infra-départementale détectée sur cette carte (cliquer pour zoomer sur le département) :</div>` +
      window._CAL_INFRA_ITEMS.map((it, idx) =>
        `<span class="dep-chip cell${it.infra_level}" onclick="openInfraZoomSingle(window._CAL_INFRA_ITEMS[${idx}])">${it.echeance === 'J1' ? 'J+1' : 'J'} · ${it.domain_id} ${it.domain_name} · ${it.phen_nom} (${it.couleurs}) 🔍</span>`
      ).join("") + `</div>`;
  } else {
    infDiv.innerHTML = "";
  }

  // 4. PDF INTEGRE
  const pdfLink = document.getElementById("c-pdf-open");
  const pdfBox = document.getElementById("c-pdf-box");
  if (data.pdf_url) {
    pdfLink.href = data.pdf_url;
    pdfLink.style.display = "inline-block";
    if (data.is_hist) {
      pdfBox.innerHTML = `<div style="text-align:center;background:#fff;border:1px solid #cbd5e1;border-radius:3px;padding:8px"><img src="${data.pdf_url}" alt="Carte historique" style="max-width:100%;height:auto"></div>`;
    } else {
      pdfBox.innerHTML = `<iframe class="pdf-frame" src="${data.pdf_url}#view=FitH"></iframe>`;
    }
  } else {
    pdfLink.style.display = "none";
    pdfBox.innerHTML = "<p style='color:#64748b'>Carte PDF non incluse sur l'hébergement web (bases SQLite 2001–2026 actives : chronogrammes, synthèses, bilans et bulletins consultables ci-dessus).</p>";
  }

  // 5. SYNTHESE DEPARTEMENTS
  const renderDepChips = (list) => list.length
    ? list.map(d => `<span class="dep-chip cell${d.color_id}" style="cursor:default">${d.domain_id} ${d.domain_name}</span>`).join("")
    : `<span class="badge b1">Vert</span>`;

  let depsHtml = `<div class="grid-2">
    <div><strong>Couleur max — Jour J (${data.date_j})</strong><div style="margin-top:4px">${renderDepChips(data.deps_max_j)}</div></div>
    <div><strong>Couleur max — Jour J+1 (${data.date_j1})</strong><div style="margin-top:4px">${renderDepChips(data.deps_max_j1)}</div></div>
  </div>`;

  const allPids = Array.from(new Set([...Object.keys(data.par_phen_j), ...Object.keys(data.par_phen_j1)])).sort();
  if (allPids.length) {
    depsHtml += `<div style="margin-top:12px"><strong>Détail par phénomène :</strong><table><thead><tr><th style="width:160px">Phénomène</th><th>Jour J (${data.date_j})</th><th>Jour J+1 (${data.date_j1})</th></tr></thead><tbody>`;
    for (const pid of allPids) {
      depsHtml += `<tr><td><strong>${META.phenomenes[pid] || pid}</strong></td><td>${renderDepChips(data.par_phen_j[pid] || [])}</td><td>${renderDepChips(data.par_phen_j1[pid] || [])}</td></tr>`;
    }
    depsHtml += `</tbody></table></div>`;
  }
  document.getElementById("c-det-deps").innerHTML = depsHtml;

  // 6. BULLETINS DE SUIVI
  CAL_CURRENT_BULLETINS = data.bulletins || [];
  document.getElementById("c-bul-title").textContent = `Bulletins de suivi émis avec cette carte (${CAL_CURRENT_BULLETINS.length} bulletin(s))`;
  const bulList = document.getElementById("c-bul-list");
  const bulView = document.getElementById("c-bul-viewer");
  if (!CAL_CURRENT_BULLETINS.length) {
    bulList.innerHTML = "<span style='color:#64748b;font-size:12px'>Aucun bulletin de suivi associé à cette diffusion.</span>";
    bulView.innerHTML = "";
  } else {
    bulList.innerHTML = CAL_CURRENT_BULLETINS.map((b, i) => {
      const pLbl = b.hazard_code ? ` · ${META.phenomenes[b.hazard_code] || b.hazard_code}` : "";
      const bType = b.bloc_id.replace("BULLETIN_", "");
      return `<button class="bul-btn" id="bul-btn-${i}" onclick="afficherBulletinCal(${i})">
        <span class="badge b${b.risk_code}">${COUL[b.risk_code] || ''}</span>
        <strong>${bType}</strong> — ${b.domain_id} ${b.domain_name}${pLbl}
      </button>`;
    }).join("");
    afficherBulletinCal(0);
  }
}

function afficherBulletinCal(idx) {
  document.querySelectorAll(".bul-btn").forEach(b => b.classList.remove("active"));
  const btn = document.getElementById(`bul-btn-${idx}`);
  if (btn) btn.classList.add("active");
  const b = CAL_CURRENT_BULLETINS[idx];
  if (!b) return;
  const pNom = b.hazard_code ? (META.phenomenes[b.hazard_code] || b.hazard_code) : "";
  document.getElementById("c-bul-viewer").innerHTML = `
    <div class="bulletin-box">
      <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px">
        <div><strong>${b.bloc_id}</strong> — ${b.domain_id} ${b.domain_name} ${b.type_name ? '(' + b.type_name + ')' : ''}</div>
        <div>
          ${pNom ? `<span class="badge b1">${pNom}</span>` : ''}
          <span class="badge b${b.risk_code}">${COUL[b.risk_code] || ''}</span>
        </div>
      </div>
      ${b.underline_text ? `<div style="margin-top:6px; text-decoration:underline; font-weight:700">${b.underline_text}</div>` : ''}
      <div class="bulletin-text">${b.contenu_texte}</div>
    </div>
  `;
}

/* =====================================================================
   ONGLET 2 : JOURNEE AGREGEE
   ===================================================================== */
async function chargerJour() {
  const date = document.getElementById("j-date").value;
  const phen = document.getElementById("j-phen").value;
  const mode = document.getElementById("j-mode").value;
  const excl = document.getElementById("j-excl-crues").checked ? "1" : "0";
  const zone = encodeURIComponent(document.getElementById("j-zone").value);
  const r = await fetch(`/api/jour?date=${date}&phen=${phen}&mode=${mode}&exclure_crues=${excl}&zone=${zone}`);
  const data = await r.json();

  const depDiv = document.getElementById("j-deps");
  if (!data.departements.length) {
    depDiv.innerHTML = "<p style='color:#64748b'>Aucun département en Vigilance pour ces critères.</p>";
  } else {
    depDiv.innerHTML = data.departements.map(d =>
      `<span class="dep-chip cell${d.color_id}" onclick="chargerChrono('${date}','${d.domain_id}','${(d.domain_name||'').replace(/'/g,"\\'")}')">${d.domain_id} ${d.domain_name || ''}</span>`
    ).join("");
  }

  const pdfDiv = document.getElementById("j-pdfs");
  if (data.pdfs.length) {
    pdfDiv.innerHTML = "<strong>PDF archivés disponibles :</strong><br>" +
      data.pdfs.map(p => `<a class="pdf-link" href="${p.url}" target="_blank">PDF ${p.heure_tu || p.nom}</a>`).join("");
  } else {
    pdfDiv.innerHTML = "<span style='color:#64748b;font-size:12px'>Aucun PDF local trouvé pour cette date.</span>";
  }

  const diffDiv = document.getElementById("j-diffs");
  if (!data.diffusions.length) {
    diffDiv.innerHTML = "";
  } else {
    diffDiv.innerHTML = "<strong>Diffusions du jour :</strong>" + data.diffusions.map(df => `
      <div class="bulletin-box" style="margin-top:6px">
        <div><strong>${df.update_local}</strong> <span class="badge b${df.global_max_color_id}">${COUL[df.global_max_color_id] || ''}</span></div>
        ${df.commentaire_j ? `<div class="bulletin-text"><em>J :</em> ${df.commentaire_j}</div>` : ""}
        ${df.commentaire_j1 ? `<div class="bulletin-text"><em>J+1 :</em> ${df.commentaire_j1}</div>` : ""}
      </div>
    `).join("");
  }
  document.getElementById("j-chrono-card").style.display = "none";
}

async function chargerChrono(date, dep, nom) {
  const mode = document.getElementById("j-mode").value;
  const excl = document.getElementById("j-excl-crues").checked ? "1" : "0";
  const r = await fetch(`/api/jour_dep?date=${date}&dep=${dep}&mode=${mode}&exclure_crues=${excl}`);
  const data = await r.json();
  document.getElementById("j-chrono-card").style.display = "block";
  document.getElementById("j-chrono-title").textContent = `Chronologie horaire — ${dep} ${nom} (${date}, heure locale)`;

  let html = `<div class="hour-bar"><div><strong>Phénomène</strong></div>` +
    Array.from({length:24}, (_, i) => `<div style="text-align:center;font-size:11px;color:#64748b">${String(i).padStart(2,'0')}h</div>`).join("") +
    `</div>`;

  for (const [pid, heures] of Object.entries(data.chronologie)) {
    const pnom = META.phenomenes[pid] || pid;
    html += `<div class="hour-bar"><div style="font-size:12px;font-weight:600">${pnom}</div>` +
      heures.map(c => `<div class="hour-cell cell${c}" title="${pnom}: ${COUL[c]}">${c > 1 ? COUL[c][0] : ''}</div>`).join("") +
      `</div>`;
  }
  document.getElementById("j-chrono").innerHTML = html;
}

/* =====================================================================
   ONGLET 3 : BILANS, TABLEAUX & GRAPHIQUES
   ===================================================================== */
function drawChartJours(synthese) {
  const canvas = document.getElementById("chart-jours");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  const padL = 45, padR = 16, padT = 26, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(5, ...synthese.map(d => d.rouge + d.orange + d.jaune));
  const stepY = Math.ceil(maxVal / 5 / 5) * 5 || 1;
  const yMax = Math.ceil(maxVal / stepY) * stepY;

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1; ctx.font = "11px Arial"; ctx.fillStyle = "#475569"; ctx.textAlign = "right";
  for (let y = 0; y <= yMax; y += stepY) {
    const py = padT + plotH - (y / yMax) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(String(y), padL - 6, py + 4);
  }
  const n = synthese.length || 1;
  const barW = Math.max(1, (plotW / n) - 1);
  synthese.forEach((d, i) => {
    const x = padL + i * (plotW / n);
    let yCur = padT + plotH;
    const drawSeg = (val, color) => {
      if (!val) return;
      const h = (val / yMax) * plotH;
      yCur -= h; ctx.fillStyle = color; ctx.fillRect(x, yCur, barW, h);
    };
    drawSeg(d.rouge, V_COL[4]); drawSeg(d.orange, V_COL[3]); drawSeg(d.jaune, V_COL[2]);
  });
  ctx.fillStyle = "#475569"; ctx.textAlign = "center";
  const stepX = Math.max(1, Math.ceil(n / 10));
  for (let i = 0; i < n; i += stepX) {
    const x = padL + i * (plotW / n) + barW / 2;
    ctx.fillText(synthese[i].date.slice(8, 10) + "/" + synthese[i].date.slice(5, 7), x, H - 24);
  }
  const leg = [["Rouge", V_COL[4]], ["Orange", V_COL[3]], ["Jaune", V_COL[2]]];
  let lx = padL; ctx.textAlign = "left";
  leg.forEach(([txt, col]) => {
    ctx.fillStyle = col; ctx.fillRect(lx, 8, 12, 10);
    ctx.strokeStyle = "#94a3b8"; ctx.strokeRect(lx, 8, 12, 10);
    ctx.fillStyle = "#1e293b"; ctx.fillText(txt, lx + 16, 17); lx += 75;
  });
}

function drawChartTop(classement) {
  const canvas = document.getElementById("chart-top");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  const top = classement.slice(0, 15);
  if (!top.length) { ctx.fillStyle = "#64748b"; ctx.font = "13px Arial"; ctx.fillText("Aucune donnée sur cette période.", 20, 40); return; }
  const padL = 155, padR = 35, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(1, ...top.map(r => r.total));
  const rowH = plotH / top.length;
  ctx.font = "11px Arial";
  top.forEach((r, i) => {
    const y = padT + i * rowH + 2;
    const bh = Math.max(8, rowH - 4);
    ctx.fillStyle = "#1e293b"; ctx.textAlign = "right";
    ctx.fillText(`${r.domain_id} ${r.domain_name}`.slice(0, 22), padL - 6, y + bh - 2);
    let xCur = padL;
    const drawSeg = (val, col) => {
      if (!val) return;
      const w = (val / maxVal) * plotW;
      ctx.fillStyle = col; ctx.fillRect(xCur, y, w, bh); xCur += w;
    };
    drawSeg(r.rouge, V_COL[4]); drawSeg(r.orange, V_COL[3]); drawSeg(r.jaune, V_COL[2]);
    ctx.fillStyle = "#1e293b"; ctx.textAlign = "left";
    ctx.fillText(String(r.total), xCur + 5, y + bh - 2);
  });
}

function downloadCanvas(canvasId, filename) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = document.getElementById(canvasId).toDataURL("image/png");
  link.click();
}

async function chargerStats() {
  const start = document.getElementById("s-start").value;
  const end = document.getElementById("s-end").value;
  const phen = document.getElementById("s-phen").value;
  const mode = document.getElementById("s-mode").value;
  const minc = document.getElementById("s-min").value;
  const touched = document.getElementById("s-touched").value;
  const excl = document.getElementById("s-excl-crues").checked ? "1" : "0";
  const zone = encodeURIComponent(document.getElementById("s-zone").value);

  const r = await fetch(`/api/stats?start=${start}&end=${end}&phen=${phen}&mode=${mode}&min_color=${minc}&only_touched=${touched}&exclure_crues=${excl}&zone=${zone}`);
  const data = await r.json();

  drawChartJours(data.synthese_jours);
  drawChartTop(data.classement);

  const renderZoneTbl = (elId, rows) => {
    document.getElementById(elId).innerHTML = rows.map(z => `
      <tr>
        <td><strong>${z.zone}</strong></td>
        <td class="num ${z.jours_rouge ? 'cell4' : ''}">${z.jours_rouge}</td>
        <td class="num ${z.jours_orange ? 'cell3' : ''}">${z.jours_orange}</td>
        <td class="num ${z.jours_jaune ? 'cell2' : ''}">${z.jours_jaune}</td>
        <td class="num"><strong>${z.jours_orange_rouge}</strong></td>
        <td class="num">${z.jdep_orange}</td>
        <td class="num">${z.jdep_rouge}</td>
      </tr>
    `).join("");
  };
  renderZoneTbl("s-dir", data.synthese_dir);
  renderZoneTbl("s-zds", data.synthese_zds);

  STATS_DATA_CACHE = data;
  renderStatsClassement();
  renderStatsMatrice();
  fetch(`/api/pluriannuel?zone=${zone}&phen=${phen}&exclure_crues=${excl}&mode=${mode}&start=${start}&end=${end}`)
    .then(res => res.json()).then(pd => {
      drawPiePhen(pd.phen_summary || []);
      const pt = document.getElementById("s-phen-tbl");
      if (pt) pt.innerHTML = (pd.phen_summary || []).map(p =>
        `<tr><td><strong>${p.nom}</strong></td><td class="num">${p.jours_or}</td><td class="num cell4">${p.rouge}</td><td class="num cell3">${p.orange}</td><td class="num cell2">${p.jaune}</td></tr>`
      ).join("");
    }).catch(() => {});
}

function exportCSV(type) {
  const start = document.getElementById("s-start").value;
  const end = document.getElementById("s-end").value;
  const phen = document.getElementById("s-phen").value;
  const mode = document.getElementById("s-mode").value;
  const minc = document.getElementById("s-min").value;
  const touched = document.getElementById("s-touched").value;
  const excl = document.getElementById("s-excl-crues").checked ? "1" : "0";
  const zone = encodeURIComponent(document.getElementById("s-zone").value);
  window.location.href = `/api/stats_csv?type=${type}&start=${start}&end=${end}&phen=${phen}&mode=${mode}&min_color=${minc}&only_touched=${touched}&exclure_crues=${excl}&zone=${zone}`;
}

/* =====================================================================
   ONGLET 4 : RECHERCHE BULLETINS
   ===================================================================== */
async function chargerRecherche() {
  const params = new URLSearchParams({
    q: document.getElementById("r-q").value,
    dep: document.getElementById("r-dep").value,
    phen: document.getElementById("r-phen").value,
    risk: document.getElementById("r-risk").value,
    bloc: document.getElementById("r-bloc").value,
    start: document.getElementById("r-start").value,
    end: document.getElementById("r-end").value,
  });
  const r = await fetch(`/api/search?${params.toString()}`);
  const data = await r.json();
  const out = document.getElementById("r-results");
  if (data.error) { out.innerHTML = `<div class="card" style="color:#cc0000">Erreur : ${data.error}</div>`; return; }
  if (!data.resultats.length) { out.innerHTML = `<div class="card">Aucun bulletin trouvé pour ces critères.</div>`; return; }
  out.innerHTML = data.resultats.map(b => `
    <div class="bulletin-box">
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px">
        <div><strong>${b.date_locale}</strong> — ${b.domain_id} ${b.domain_name} | <em>${b.bloc_id}</em> (${b.type_name || b.type_group})</div>
        <div>
          ${b.hazard_code ? `<span class="badge b1">${META.phenomenes[b.hazard_code] || b.hazard_code}</span>` : ''}
          ${b.risk_code ? `<span class="badge b${b.risk_code}">${COUL[b.risk_code] || ''}</span>` : ''}
        </div>
      </div>
      ${b.underline_text ? `<div style="margin-top:6px;text-decoration:underline;font-weight:700">${b.underline_text}</div>` : ''}
      <div class="bulletin-text">${b.contenu_texte}</div>
    </div>
  `).join("");
}

/* =====================================================================
   ONGLET 5 : EVOLUTION DES COULEURS
   ===================================================================== */
async function chargerEvolution() {
  const date = document.getElementById("y-date").value;
  const hour = document.getElementById("y-hour").value;
  const dep = document.getElementById("y-dep").value;
  const phen = document.getElementById("y-phen").value;
  const r = await fetch(`/api/evolution?date=${date}&hour=${hour}&dep=${dep}&phen=${phen}`);
  const data = await r.json();

  const st = data.stats_continuite;
  let html = `<div class="cont-alert ${st.instabilite ? 'cont-instab' : 'cont-stable'}">` +
    (st.instabilite
      ? `Discontinuité / aller-retour détecté : ${st.nb_changements} changement(s) de couleur (${st.hausses} hausse(s), ${st.baisses} baisse(s), ${st.inversions} inversion(s) de tendance).`
      : `Évolution continue (monotone) : ${st.nb_changements} changement(s) de couleur sur ${st.nb_diffusions} diffusions analysées.`) +
    `</div>`;

  html += `<div class="kpi-row">`;
  for (const niv of ["Jaune", "Orange", "Rouge"]) {
    const a = data.anticipation[niv];
    html += `<div class="kpi"><div class="k-label">1ère apparition ${niv} (anticipation)</div>`;
    if (a) {
      const sign = a.anticipation_h >= 0 ? `-${a.anticipation_h}h avant cible` : `+${Math.abs(a.anticipation_h)}h après cible`;
      html += `<div class="k-val">${a.update_local}</div><div style="font-size:11px;color:#475569">Échéance ${a.echeance} (${sign})</div>`;
    } else {
      html += `<div class="k-val" style="color:#94a3b8">Jamais atteint</div>`;
    }
    html += `</div>`;
  }
  html += `</div>`;

  html += `<div class="card"><h3>Séquence d'évolution des couleurs</h3><div>` +
    data.transitions.map(t => `<span class="badge b${t.color_id}" style="margin:3px;font-size:12px">${t.color_name} (${t.update_local} · ${t.echeance})</span>`).join(" → ") +
    `</div></div>`;

  html += `<div class="card"><h3>Historique complet des diffusions (${data.timeline.length} cartes analysées)</h3>
    <table><thead><tr><th>Diffusion (heure locale)</th><th>Échéance</th><th>Couleur diffusée pour la cible</th><th>Délai avant la cible</th></tr></thead><tbody>` +
    data.timeline.map(t => `
      <tr>
        <td>${t.update_local}</td>
        <td>${t.echeance}</td>
        <td><span class="badge b${t.color_id}">${t.color_name}</span></td>
        <td>${t.anticipation_h >= 0 ? t.anticipation_h + ' h avant' : Math.abs(t.anticipation_h) + ' h après'}</td>
      </tr>
    `).join("") +
    `</tbody></table></div>`;

  document.getElementById("y-output").innerHTML = html;
}

/* =====================================================================
   ONGLET 6 : INFRA-DEPARTEMENTAL
   ===================================================================== */
function drawChartInfra(synthese) {
  const canvas = document.getElementById("chart-infra");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  if (!synthese.length) { ctx.fillStyle = "#64748b"; ctx.font = "13px Arial"; ctx.fillText("Aucun cas infra-départemental sur cette période.", 20, 40); return; }
  const padL = 45, padR = 16, padT = 26, padB = 46;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(5, ...synthese.map(d => d.rouge + d.orange + d.jaune));
  const stepY = Math.ceil(maxVal / 5 / 5) * 5 || 1;
  const yMax = Math.ceil(maxVal / stepY) * stepY;

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1; ctx.font = "11px Arial"; ctx.fillStyle = "#475569"; ctx.textAlign = "right";
  for (let y = 0; y <= yMax; y += stepY) {
    const py = padT + plotH - (y / yMax) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(String(y), padL - 6, py + 4);
  }
  const n = synthese.length;
  const barW = Math.max(2, (plotW / n) - 1);
  synthese.forEach((d, i) => {
    const x = padL + i * (plotW / n);
    let yCur = padT + plotH;
    const drawSeg = (val, color) => {
      if (!val) return;
      const h = (val / yMax) * plotH;
      yCur -= h; ctx.fillStyle = color; ctx.fillRect(x, yCur, barW, h);
    };
    drawSeg(d.rouge, V_COL[4]); drawSeg(d.orange, V_COL[3]); drawSeg(d.jaune, V_COL[2]);
  });
  ctx.fillStyle = "#475569"; ctx.textAlign = "center";
  const stepX = Math.max(1, Math.ceil(n / 10));
  for (let i = 0; i < n; i += stepX) {
    const x = padL + i * (plotW / n) + barW / 2;
    ctx.fillText(synthese[i].date.slice(8,10) + "/" + synthese[i].date.slice(5,7), x, H - 24);
  }
  const leg = [["Infra Rouge", V_COL[4]], ["Infra Orange", V_COL[3]], ["Infra Jaune", V_COL[2]]];
  let lx = padL; ctx.textAlign = "left";
  leg.forEach(([txt, col]) => {
    ctx.fillStyle = col; ctx.fillRect(lx, 8, 12, 10);
    ctx.strokeStyle = "#94a3b8"; ctx.strokeRect(lx, 8, 12, 10);
    ctx.fillStyle = "#1e293b"; ctx.fillText(txt, lx + 16, 17); lx += 95;
  });
}


let INFRA_CAL_DATA = null;
let INFRA_CAL_SELECTED = null;
let INFRA_VIEWER_CARTES = [];

function initInfraCalendrierUI() {
  const yMin = parseInt(META.date_min.slice(0, 4), 10) || 2022;
  const yMax = parseInt(META.date_max.slice(0, 4), 10) || 2026;
  const ySel = document.getElementById("i-cal-year");
  ySel.innerHTML = "";
  for (let y = yMax; y >= yMin; y--) {
    const o = document.createElement("option");
    o.value = String(y); o.textContent = String(y);
    ySel.appendChild(o);
  }
  ySel.value = String(yMax);
  chargerCalendrierInfra();
}

function appliquerAnneeInfraAuxStats() {
  const y = document.getElementById("i-cal-year").value;
  document.getElementById("i-start").value = `${y}-01-01`;
  document.getElementById("i-end").value = `${y}-12-31`;
  chargerInfra();
}

async function chargerCalendrierInfra() {
  const year = document.getElementById("i-cal-year").value;
  const zone = encodeURIComponent(document.getElementById("i-zone").value);
  const phen = document.getElementById("i-phen").value;
  const typeI = document.getElementById("i-type").value;
  const minL = document.getElementById("i-min").value;

  const r = await fetch(`/api/infra_calendrier?year=${year}&zone=${zone}&phen=${phen}&type=${typeI}&min_level=${minL}`);
  INFRA_CAL_DATA = await r.json();
  renderCalendrierInfra();
}

function renderCalendrierInfra() {
  if (!INFRA_CAL_DATA) return;
  const data = INFRA_CAL_DATA;
  const year = String(data.year);
  const yNum = data.year;
  const onlyInfra = document.getElementById("i-cal-only").checked;

  document.getElementById("i-cal-info").innerHTML =
    `<strong>${data.nb_jours_infra} journée(s)</strong> avec infra-départemental détectée(s) en ${year} pour les filtres actuels. ` +
    `Cliquez sur une journée marquée <span class="infra-inline">i</span> pour afficher en grand la carte du phénomène extraite du PDF.`;

  let html = "";
  for (let m = 0; m < 12; m++) {
    html += `<div class="cal-month"><div class="cal-month-title">${MOIS_NOMS[m]} ${year}</div>`;
    html += `<table class="cal-table"><thead><tr><th>Lu</th><th>Ma</th><th>Me</th><th>Je</th><th>Ve</th><th>Sa</th><th>Di</th></tr></thead><tbody><tr>`;
    const firstDay = new Date(yNum, m, 1);
    const startDow = (firstDay.getDay() + 6) % 7;
    const nbDays = new Date(yNum, m + 1, 0).getDate();
    for (let i = 0; i < startDow; i++) html += `<td class="cal-empty"></td>`;
    let dow = startDow;
    for (let d = 1; d <= nbDays; d++) {
      if (dow === 7) { html += `</tr><tr>`; dow = 0; }
      const ds = `${year}-${String(m + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
      const cVigi = data.jours_vigi[ds];
      const cInf = data.jours_infra[ds] || 0;
      const nbInf = data.jours_infra_nb[ds] || 0;
      if (!cVigi) {
        html += `<td class="cal-nodata">${d}</td>`;
      } else {
        const selCls = (ds === INFRA_CAL_SELECTED) ? " cal-selected" : "";
        const clsColor = onlyInfra ? (cInf ? `cal-c${cInf}` : "cal-nodata") : `cal-c${cVigi}`;
        const tip = cInf
          ? `${ds} : Infra ${COUL[cInf]} (${nbInf} cas) — cliquer pour afficher les cartes en grand`
          : `${ds} : ${COUL[cVigi]} (pas d'infra-départemental)`;
        const onclick = cInf ? `onclick="chargerCartesInfraJour('${ds}', this)"` : "";
        const cursorStyle = cInf ? "" : "style='cursor:default; opacity:0.65'";
        html += `<td class="${clsColor}${selCls}" ${cursorStyle} title="${tip}" ${onclick}>${d}${cInf ? '<span class="infra-tag">i</span>' : ''}</td>`;
      }
      dow++;
    }
    while (dow < 7) { html += `<td class="cal-empty"></td>`; dow++; }
    html += `</tr></tbody></table></div>`;
  }
  document.getElementById("i-cal-grid").innerHTML = html;
}

async function chargerCartesInfraJour(dateStr, tdEl) {
  INFRA_CAL_SELECTED = dateStr;
  document.querySelectorAll("#i-cal-grid td.cal-selected").forEach(el => el.classList.remove("cal-selected"));
  if (tdEl) tdEl.classList.add("cal-selected");

  const zone = encodeURIComponent(document.getElementById("i-zone").value);
  const phen = document.getElementById("i-phen").value;
  const typeI = document.getElementById("i-type").value;
  const minL = document.getElementById("i-min").value;

  const r = await fetch(`/api/infra_jour_cartes?date=${dateStr}&zone=${zone}&phen=${phen}&type=${typeI}&min_level=${minL}`);
  const data = await r.json();
  INFRA_VIEWER_CARTES = data.cartes || [];

  const card = document.getElementById("i-viewer-card");
  card.style.display = "block";
  document.getElementById("i-viewer-title").textContent =
    `Cartes infra-départementales du ${dateStr} (${INFRA_VIEWER_CARTES.length} carte(s) phénomène détectée(s))`;

  if (!INFRA_VIEWER_CARTES.length) {
    document.getElementById("i-viewer-btns").innerHTML = "<span style='color:#64748b'>Aucune carte infra-départementale pour ces critères.</span>";
    document.getElementById("i-viewer-deps").innerHTML = "";
    return;
  }

  document.getElementById("i-viewer-btns").innerHTML =
    `<div style="font-size:12px; color:#475569; margin-bottom:4px"><strong>Sélectionnez une diffusion et un phénomène :</strong></div>` +
    INFRA_VIEWER_CARTES.map((c, idx) => `
      <button class="diff-btn" id="iv-btn-${idx}" onclick="afficherCarteInfraViewer(${idx}, 0)">
        <span>${c.update_local}</span>
        <span class="badge b${c.max_level}">${c.echeance === 'J1' ? 'J+1' : 'Jour J'} · ${c.phen_nom}</span>
        <span style="font-size:11px; color:#475569">(${c.departements.length} dép.)</span>
      </button>
    `).join("");

  afficherCarteInfraViewer(0, 0);
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function afficherCarteInfraViewer(carteIdx, depIdx) {
  const c = INFRA_VIEWER_CARTES[carteIdx];
  if (!c) return;
  document.querySelectorAll("#i-viewer-btns .diff-btn").forEach(b => b.classList.remove("active"));
  const btn = document.getElementById(`iv-btn-${carteIdx}`);
  if (btn) btn.classList.add("active");

  const depObj = c.departements[depIdx] || c.departements[0];
  document.getElementById("i-viewer-deps").innerHTML =
    `<strong style="font-size:12px; color:#1b365d">Départements en infra-départemental sur cette carte (cliquer pour zoomer à droite) :</strong><br>` +
    c.departements.map((d, j) => `
      <span class="dep-chip cell${d.infra_level}" style="${j===depIdx ? 'outline:2.5px solid #1b365d;' : ''}" onclick="afficherCarteInfraViewer(${carteIdx}, ${j})">
        ${d.domain_id} ${d.domain_name} (${d.couleurs})
      </span>
    `).join("");

  const baseQ = `pdf=${encodeURIComponent(c.fichier_pdf)}&echeance=${encodeURIComponent(c.echeance)}&phen=${encodeURIComponent(c.phen_id)}&dep=${encodeURIComponent(depObj.domain_id)}`;
  document.getElementById("i-viewer-full-lbl").textContent =
    `Carte ${c.phen_nom} en grand — Diffusion ${c.update_local} (${c.echeance === 'J1' ? 'Jour J+1' : 'Jour J'})`;
  document.getElementById("i-viewer-zoom-lbl").textContent =
    `Zoom centré sur ${depObj.domain_id} ${depObj.domain_name} (${depObj.couleurs})`;
  document.getElementById("i-viewer-img-full").src = `/api/infra_zoom?${baseQ}&view=full`;
  document.getElementById("i-viewer-img-zoom").src = `/api/infra_zoom?${baseQ}&view=zoom`;

  const pdfL = document.getElementById("i-viewer-pdf");
  if (c.pdf_url) {
    pdfL.href = c.pdf_url;
    pdfL.style.display = "inline-block";
  } else {
    pdfL.style.display = "none";
  }
}


async function chargerInfra() {
  chargerCalendrierInfra();
  const start = document.getElementById("i-start").value;
  const end = document.getElementById("i-end").value;
  const zone = encodeURIComponent(document.getElementById("i-zone").value);
  const phen = document.getElementById("i-phen").value;
  const typeI = document.getElementById("i-type").value;
  const minL = document.getElementById("i-min").value;

  const r = await fetch(`/api/infra?start=${start}&end=${end}&zone=${zone}&phen=${phen}&type=${typeI}&min_level=${minL}`);
  const data = await r.json();
  const msgDiv = document.getElementById("i-msg");
  const contDiv = document.getElementById("i-content");

  if (!data.ready) {
    contDiv.style.display = "none";
    msgDiv.innerHTML = `<div class="card" style="color:#cc0000"><strong>Données infra-départementales non encore calculées :</strong> ${data.message}</div>`;
    return;
  }
  msgDiv.innerHTML = "";
  contDiv.style.display = "block";
  INFRA_DETAILS_CACHE = data.details || [];

  const k = data.kpis;
  const bc = data.bilan_carte;
  document.getElementById("i-kpis").innerHTML = `
    <div class="kpi"><div class="k-label">Cas infra-dép. / Vigilances</div><div class="k-val">${k.total_cas} / ${k.total_vigi} (${k.pct_global} %)</div></div>
    <div class="kpi"><div class="k-label">Jours carte avec infra-dép.</div><div class="k-val">${bc.jours_infra} / ${bc.jours_vigi} (${bc.pct_jours} %)</div></div>
    <div class="kpi"><div class="k-label">Infra Rouge / Orange / Jaune</div><div class="k-val"><span style="color:#cc0000">${k.rouge}</span> · <span style="color:#b87800">${k.orange}</span> · <span style="color:#8a8000">${k.jaune}</span></div></div>
    <div class="kpi"><div class="k-label">Anticipés dès J+1</div><div class="k-val">${k.pct_anticipe_j1} %</div></div>
  `;

  document.getElementById("i-carte-tbl").innerHTML = `
    <tr><td><strong>Tous niveaux sélectionnés (global carte)</strong></td><td class="num">${bc.jours_vigi}</td><td class="num"><strong>${bc.jours_infra}</strong></td><td class="num"><strong>${bc.pct_jours} %</strong></td></tr>
    <tr><td><span class="badge b4">Rouge</span></td><td class="num">${bc.jours_vigi_rouge}</td><td class="num">${bc.jours_infra_rouge}</td><td class="num">${bc.pct_rouge} %</td></tr>
    <tr><td><span class="badge b3">Orange</span></td><td class="num">${bc.jours_vigi_orange}</td><td class="num">${bc.jours_infra_orange}</td><td class="num">${bc.pct_orange} %</td></tr>
    <tr><td><span class="badge b2">Jaune</span></td><td class="num">${bc.jours_vigi_jaune}</td><td class="num">${bc.jours_infra_jaune}</td><td class="num">${bc.pct_jaune} %</td></tr>
  `;

  const fmtPct = (n, d, p) => d ? `${n} <span style="opacity:0.85;font-weight:400">(${p}%)</span>` : `${n}`;
  document.getElementById("i-phen-tbl").innerHTML = data.synthese_phen.map(p => `
    <tr>
      <td><strong>${p.nom}</strong></td>
      <td>${p.type === 'fixe' ? 'Zones fixes' : 'Zones libres'}</td>
      <td class="num ${p.rouge ? 'cell4' : ''}">${fmtPct(p.rouge, p.vigi_rouge, p.pct_rouge)}</td>
      <td class="num ${p.orange ? 'cell3' : ''}">${fmtPct(p.orange, p.vigi_orange, p.pct_orange)}</td>
      <td class="num ${p.jaune ? 'cell2' : ''}">${fmtPct(p.jaune, p.vigi_jaune, p.pct_jaune)}</td>
      <td class="num"><strong>${p.total} / ${p.vigi_total} (${p.pct_total}%)</strong></td>
      <td class="num">${p.j1} (${p.total ? Math.round(100*p.j1/p.total) : 0}%)</td>
    </tr>
  `).join("");

  drawChartInfra(data.synthese_jours);

  INFRA_DEP_CACHE = data.classement_dep || [];
  renderInfraDepTable();

  document.getElementById("i-det-tbl").innerHTML = INFRA_DETAILS_CACHE.map((d, idx) => `
    <tr>
      <td>${d.date}</td>
      <td><strong>${d.domain_id}</strong> ${d.domain_name}</td>
      <td>${d.dir}</td>
      <td>${d.phen_nom}</td>
      <td>${d.type_infra}</td>
      <td><span class="badge b${d.infra_level}">Infra ${COUL[d.infra_level]}</span></td>
      <td>${d.couleurs}</td>
      <td>${d.anticipe_j1 ? 'Oui (J+1)' : 'Jour J'}</td>
      <td>${d.first_update_local}</td>
      <td><button class="btn btn-sm" onclick="openInfraZoomFromDetails(${idx})">🔍 Voir carte (${d.diffusions.length})</button></td>
    </tr>
  `).join("");
}

function exportInfraCSV(kind) {
  const start = document.getElementById("i-start").value;
  const end = document.getElementById("i-end").value;
  const zone = encodeURIComponent(document.getElementById("i-zone").value);
  const phen = document.getElementById("i-phen").value;
  const typeI = document.getElementById("i-type").value;
  const minL = document.getElementById("i-min").value;
  window.location.href = `/api/infra_csv?kind=${kind}&start=${start}&end=${end}&zone=${zone}&phen=${phen}&type=${typeI}&min_level=${minL}`;
}


function drawPiePhen(phenList) {
  const canvas = document.getElementById("chart-camembert");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  const items = (phenList || []).filter(p => (p.orange + p.rouge) > 0);
  const total = items.reduce((s, p) => s + p.orange + p.rouge, 0);
  if (!total) { ctx.fillStyle = "#64748b"; ctx.font = "13px Arial"; ctx.fillText("Aucune donnée Orange/Rouge sur la période.", 20, 40); return; }
  const palette = ["#1b365d", "#2e6b4e", "#d97706", "#0284c7", "#7c3aed", "#db2777", "#475569", "#0d9488"];
  const cx = 175, cy = H / 2, r = Math.min(cx - 24, cy - 24);
  let a0 = -Math.PI / 2;
  items.forEach((p, i) => {
    const val = p.orange + p.rouge;
    const a1 = a0 + (val / total) * Math.PI * 2;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, r, a0, a1); ctx.closePath();
    ctx.fillStyle = palette[i % palette.length]; ctx.fill();
    a0 = a1;
    const ly = 26 + i * 24;
    ctx.fillRect(350, ly, 14, 14);
    ctx.fillStyle = "#1e293b"; ctx.font = "12px Arial";
    ctx.fillText(`${p.nom} : ${val} (${Math.round(100 * val / total)}%)`, 372, ly + 12);
  });
}

function drawVarAnnuelle(rows) {
  const canvas = document.getElementById("chart-var-annuelle");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  if (!rows || !rows.length) return;
  const padL = 55, padR = 20, padT = 28, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(10, ...rows.map(r => r.rouge + r.orange + r.jaune));
  ctx.strokeStyle = "#e2e8f0"; ctx.font = "11px Arial"; ctx.fillStyle = "#475569"; ctx.textAlign = "right";
  for (let i = 0; i <= 5; i++) {
    const v = Math.round((maxVal * i) / 5);
    const py = padT + plotH - (i / 5) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(String(v), padL - 6, py + 4);
  }
  const n = rows.length;
  const barW = Math.max(10, (plotW / n) - 8);
  rows.forEach((r, i) => {
    const x = padL + i * (plotW / n) + 4;
    let yCur = padT + plotH;
    for (const [k, col] of [["rouge", V_COL[4]], ["orange", V_COL[3]], ["jaune", V_COL[2]]]) {
      const h = ((r[k] || 0) / maxVal) * plotH;
      yCur -= h; ctx.fillStyle = col; ctx.fillRect(x, yCur, barW, h);
    }
    ctx.fillStyle = "#1e293b"; ctx.textAlign = "center";
    ctx.fillText(r.year, x + barW / 2, H - 16);
  });
}

async function chargerPluriannuel() {
  const pZone = document.getElementById("p-zone");
  const pDep = document.getElementById("p-dep");
  const pPhen = document.getElementById("p-phen");
  if (!pZone.options.length) {
    fillZoneSelect(pZone);
    const depOpts = META.domaines.filter(d => d.type_domaine === "DEP" && d.domain_id !== "99").map(d => [d.domain_id, `${d.domain_id} - ${d.domain_name}`]);
    fillSelect(pDep, depOpts, true, "Tous (selon Territoire)");
    const phenOpts = Object.entries(META.phenomenes).map(([k, v]) => [k, `${k} - ${v}`]);
    fillSelect(pPhen, phenOpts, true, "Tous phénomènes");
  }
  const zone = encodeURIComponent(pZone.value);
  const dep = encodeURIComponent(pDep ? pDep.value : "ALL");
  const phen = pPhen.value;
  const excl = document.getElementById("p-excl-crues").checked ? "1" : "0";
  const pMode = document.getElementById("p-mode") ? document.getElementById("p-mode").value : "j";
  const r = await fetch(`/api/pluriannuel?zone=${zone}&dep=${dep}&phen=${phen}&exclure_crues=${excl}&mode=${pMode}`);
  const data = await r.json();
  drawVarAnnuelle(data.var_annuelle);
  const rec = data.records || {};
  document.getElementById("p-kpis").innerHTML = `
    <div class="kpi"><div class="k-label">Premier Rouge</div><div class="k-val">${rec.first_rouge ? rec.first_rouge[0] + " (" + rec.first_rouge[1] + ")" : "—"}</div></div>
    <div class="kpi"><div class="k-label">Dernier Rouge</div><div class="k-val">${rec.last_rouge ? rec.last_rouge[0] + " (" + rec.last_rouge[1] + ")" : "—"}</div></div>
    <div class="kpi"><div class="k-label">Journée record (O+R)</div><div class="k-val">${rec.record_jour ? rec.record_jour.date + " (" + rec.record_jour.nb_deps + " dép.)" : "—"}</div></div>
    <div class="kpi"><div class="k-label">Année record (O+R)</div><div class="k-val">${rec.record_annee ? rec.record_annee.year + " (" + rec.record_annee.orange_rouge + ")" : "—"}</div></div>
  `;
  document.getElementById("p-phen-tbl").innerHTML = (data.phen_summary || []).map(p =>
    `<tr><td><strong>${p.nom}</strong></td><td class="num">${p.jours_or}</td><td class="num cell4">${p.rouge}</td><td class="num cell3">${p.orange}</td><td class="num cell2">${p.jaune}</td></tr>`
  ).join("");
  PLURI_DEP_CACHE = data.top_rouge || [];
  renderPluriDepTable();
}

init();
</script>
</body>
</html>
"""



def api_pluriannuel(phen: str, zone: str, exclure_crues: bool, mode: str = "j", start_date: str = "", end_date: str = "", dep: str = "ALL"):
    col = "max_color_j" if mode == "j" else "max_color_j_j1"
    vconn = get_db()
    dom_rows = vconn.execute("SELECT domain_id, domain_name FROM domaines WHERE type_domaine = 'DEP' AND domain_id != '99'").fetchall()
    dom_names = {r["domain_id"]: r["domain_name"] for r in dom_rows}

    v6_where = ["domain_id != '99'", "domain_id != 'FRA'", f"{col} >= 2"]
    v6_params = []
    if start_date:
        v6_where.append("date_locale >= ?")
        v6_params.append(start_date)
    if end_date:
        v6_where.append("date_locale <= ?")
        v6_params.append(end_date)
    v6_rows = vconn.execute(
        f"SELECT date_locale, domain_id, phenomenon_id, {col} AS c FROM vigilance_journaliere_max WHERE {' AND '.join(v6_where)}",
        v6_params,
    ).fetchall()
    vconn.close()

    records = []  # (date, dep, phen_id, color)
    for r in v6_rows:
        pid = r["phenomenon_id"]
        if exclure_crues and pid == "4":
            continue
        if phen != "ALL" and pid != phen:
            continue
        if not match_zone(r["domain_id"], zone):
            continue
        records.append((r["date_locale"], r["domain_id"], pid, r["c"]))

    hist_or_seen = set()  # (date_jour, dep) déjà présents en Orange/Rouge sur 2001-2022
    hist_jaune_global = []  # (date_jour, dep) pour la série Jaune 2001-2022 (non ventilée par phénomène)
    hconn = get_db_hist()
    if hconn is not None:
        try:
            h_end = min(end_date, HIST_END) if end_date else HIST_END
            if not start_date or start_date <= HIST_END:
                q = "SELECT date_jour, dep, phen, max_color FROM journalier_phen WHERE date_jour <= ?"
                params = [h_end]
                if start_date:
                    q += " AND date_jour >= ?"
                    params.append(start_date)
                if exclure_crues:
                    q += " AND phen != 'Crues'"
                if phen != "ALL":
                    hp = PHEN_ID_TO_HIST.get(phen)
                    if hp:
                        q += " AND phen = ?"
                        params.append(hp)
                for r in hconn.execute(q, params).fetchall():
                    if dep and dep != "ALL":
                        if r["dep"] != dep:
                            continue
                    elif not match_zone(r["dep"], zone):
                        continue
                    pid = HIST_TO_PHEN_ID.get(r["phen"], r["phen"])
                    records.append((r["date_jour"], r["dep"], pid, r["max_color"]))
                    if r["max_color"] >= 3:
                        hist_or_seen.add((r["date_jour"], r["dep"]))

                # Réintégration du niveau Jaune 2001-2022 depuis journalier_global (tous phénomènes)
                if phen == "ALL":
                    qg = "SELECT date_jour, dep FROM journalier_global WHERE max_color = 2 AND date_jour <= ?"
                    pg = [h_end]
                    if start_date:
                        qg += " AND date_jour >= ?"
                        pg.append(start_date)
                    for r in hconn.execute(qg, pg).fetchall():
                        if dep and dep != "ALL":
                            if r["dep"] != dep:
                                continue
                        elif not match_zone(r["dep"], zone):
                            continue
                        if (r["date_jour"], r["dep"]) not in hist_or_seen:
                            hist_jaune_global.append((r["date_jour"], r["dep"]))
        finally:
            hconn.close()

    by_year = {}
    by_year_phen = {}
    by_phen_color = {pid: {2: 0, 3: 0, 4: 0, "jours": set()} for pid in PHENOMENES if pid != "4" or not exclure_crues}
    dep_counts = {d: {2: 0, 3: 0, 4: 0} for d in dom_names}
    day_or_counts = {}
    first_rouge = None
    last_rouge = None

    for dt, d, pid, c in records:
        yr = dt[:4]
        by_year.setdefault(yr, {2: 0, 3: 0, 4: 0})
        if c in (2, 3, 4):
            by_year[yr][c] += 1
        by_year_phen.setdefault(yr, {}).setdefault(pid, 0)
        if c >= 3:
            by_year_phen[yr][pid] += 1
        if pid in by_phen_color and c in (2, 3, 4):
            by_phen_color[pid][c] += 1
            if c >= 3:
                by_phen_color[pid]["jours"].add(dt)
        if d in dep_counts and c in (2, 3, 4):
            dep_counts[d][c] += 1
        if c >= 3:
            day_or_counts.setdefault(dt, set()).add(d)
        if c == 4:
            if first_rouge is None or dt < first_rouge[0]:
                first_rouge = (dt, d, PHENOMENES.get(pid, pid))
            if last_rouge is None or dt > last_rouge[0]:
                last_rouge = (dt, d, PHENOMENES.get(pid, pid))

    for dt, d in hist_jaune_global:
        yr = dt[:4]
        by_year.setdefault(yr, {2: 0, 3: 0, 4: 0})
        by_year[yr][2] += 1
        if d in dep_counts:
            dep_counts[d][2] += 1

    years_sorted = sorted(by_year.keys())
    var_annuelle = [{"year": y, "jaune": by_year[y][2], "orange": by_year[y][3], "rouge": by_year[y][4]} for y in years_sorted]
    phen_summary = [
        {"phen_id": pid, "nom": PHENOMENES.get(pid, pid), "jaune": v[2], "orange": v[3], "rouge": v[4], "jours_or": len(v["jours"])}
        for pid, v in by_phen_color.items()
    ]
    phen_summary.sort(key=lambda x: -(x["rouge"] + x["orange"]))

    top_rouge = sorted(
        [{"dep": d, "nom": dom_names.get(d, d), "dir": get_dir(d), "zds": get_zds(d), "rouge": v[4], "orange": v[3], "jaune": v[2]} for d, v in dep_counts.items()],
        key=lambda x: (-x["rouge"], -x["orange"], -x["jaune"], x["dep"]),
    )

    record_jour = None
    if day_or_counts:
        best_d, best_deps = max(day_or_counts.items(), key=lambda kv: len(kv[1]))
        record_jour = {"date": best_d, "nb_deps": len(best_deps), "deps": sorted(best_deps)[:12]}

    record_annee = None
    if var_annuelle:
        best_y = max(var_annuelle, key=lambda x: x["orange"] + x["rouge"])
        record_annee = {"year": best_y["year"], "orange_rouge": best_y["orange"] + best_y["rouge"], "rouge": best_y["rouge"]}

    return {
        "var_annuelle": var_annuelle,
        "by_year_phen": by_year_phen,
        "phen_summary": phen_summary,
        "top_rouge": top_rouge,
        "records": {
            "first_rouge": first_rouge,
            "last_rouge": last_rouge,
            "record_jour": record_jour,
            "record_annee": record_annee,
        },
    }


class VigilanceHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        get_p = lambda k, d="": qs.get(k, [d])[0]

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/pluriannuel":
            self.send_json(api_pluriannuel(
                get_p("phen", "ALL"),
                get_p("zone", "ALL"),
                get_p("exclure_crues", "1") == "1",
                get_p("mode", "j"),
                get_p("start", ""),
                get_p("end", ""),
                get_p("dep", "ALL"),
            ))
            return

        if path.startswith("/gif/"):
            parts = path[len("/gif/"):].split("/", 1)
            if len(parts) == 2:
                z_name = urllib.parse.unquote(parts[0])
                g_name = urllib.parse.unquote(parts[1])
                raw_gif = read_hist_gif_bytes(z_name, g_name)
                if raw_gif:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/gif")
                    self.send_header("Content-Length", str(len(raw_gif)))
                    self.end_headers()
                    self.wfile.write(raw_gif)
                    return

        if path == "/api/meta":
            self.send_json(api_meta())
            return

        if path == "/api/calendrier":
            self.send_json(api_calendrier(
                int(get_p("year", "2026")),
                get_p("mode", "j"),
                get_p("phens", "1,2,3,5,6,7,8,9"),
                get_p("zone", "ALL"),
                get_p("deps", ""),
            ))
            return

        if path == "/api/calendrier_jour":
            self.send_json(api_calendrier_jour(
                get_p("date", "2026-09-30"),
                get_p("phens", "1,2,3,5,6,7,8,9"),
                get_p("zone", "ALL"),
                get_p("deps", ""),
            ))
            return

        if path == "/api/carte_detail":
            self.send_json(api_carte_detail(
                get_p("snapshot_id", ""),
                get_p("phens", "1,2,3,5,6,7,8,9"),
                get_p("zone", "ALL"),
                get_p("deps", ""),
            ))
            return

        if path == "/api/jour":
            self.send_json(api_jour(
                get_p("date", "2024-01-02"),
                get_p("phen", "ALL"),
                get_p("mode", "j"),
                get_p("exclure_crues", "1") == "1",
                get_p("zone", "ALL"),
            ))
            return

        if path == "/api/jour_dep":
            self.send_json(api_jour_dep(
                get_p("date", "2024-01-02"),
                get_p("dep", "26"),
                get_p("mode", "j"),
                get_p("exclure_crues", "1") == "1",
            ))
            return

        if path == "/api/stats":
            self.send_json(api_stats(
                get_p("start", "2026-06-01"),
                get_p("end", "2026-08-31"),
                get_p("phen", "ALL"),
                get_p("mode", "j"),
                int(get_p("min_color", "2")),
                get_p("only_touched", "1") == "1",
                get_p("exclure_crues", "1") == "1",
                get_p("zone", "ALL"),
            ))
            return

        if path == "/api/stats_csv":
            kind = get_p("type", "classement")
            data = api_stats(
                get_p("start", "2026-06-01"),
                get_p("end", "2026-08-31"),
                get_p("phen", "ALL"),
                get_p("mode", "j"),
                int(get_p("min_color", "2")),
                get_p("only_touched", "1") == "1",
                get_p("exclure_crues", "1") == "1",
                get_p("zone", "ALL"),
            )
            buf = io.StringIO()
            w = csv.writer(buf, delimiter=";")
            if kind == "classement":
                w.writerow(["Rang", "Code", "Departement", "DIR", "ZDS", "Jours_Rouge", "Jours_Orange", "Jours_Jaune", "Orange_Rouge", "Total"])
                for idx, row in enumerate(data["classement"], 1):
                    w.writerow([idx, row["domain_id"], row["domain_name"], row["dir"], row["zds"], row["rouge"], row["orange"], row["jaune"], row["orange_rouge"], row["total"]])
                fname = f"classement_vigilance_{data['start']}_{data['end']}.csv"
            elif kind == "zones":
                w.writerow(["Type", "Zone", "Jours_Rouge", "Jours_Orange", "Jours_Jaune", "Jours_Orange_Rouge", "JoursDep_Orange", "JoursDep_Rouge"])
                for z in data["synthese_dir"]:
                    w.writerow(["DIR", z["zone"], z["jours_rouge"], z["jours_orange"], z["jours_jaune"], z["jours_orange_rouge"], z["jdep_orange"], z["jdep_rouge"]])
                for z in data["synthese_zds"]:
                    w.writerow(["ZDS", z["zone"], z["jours_rouge"], z["jours_orange"], z["jours_jaune"], z["jours_orange_rouge"], z["jdep_orange"], z["jdep_rouge"]])
                fname = f"synthese_DIR_ZDS_{data['start']}_{data['end']}.csv"
            else:
                w.writerow(["Code", "Departement", "DIR", "ZDS"] + data["dates"])
                for row in data["classement"]:
                    w.writerow([row["domain_id"], row["domain_name"], row["dir"], row["zds"]] + [COULEURS_NOMS.get(row["jours"].get(d, 1), "Vert") for d in data["dates"]])
                fname = f"matrice_vigilance_{data['start']}_{data['end']}.csv"

            body = buf.getvalue().encode("utf-8-sig")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/search":
            self.send_json(api_search(
                get_p("q", ""),
                get_p("dep", "ALL"),
                get_p("phen", "ALL"),
                get_p("risk", "ALL"),
                get_p("bloc", "ALL"),
                get_p("start", ""),
                get_p("end", ""),
            ))
            return

        if path == "/api/evolution" or path == "/api/yoyo":
            self.send_json(api_evolution(
                get_p("date", "2024-01-02"),
                get_p("hour", "12"),
                get_p("dep", "26"),
                get_p("phen", "6"),
            ))
            return

        if path == "/api/infra_calendrier":
            self.send_json(api_infra_calendrier(
                int(get_p("year", "2026")),
                get_p("phen", "ALL"),
                get_p("type", "ALL"),
                int(get_p("min_level", "2")),
                get_p("zone", "ALL"),
            ))
            return

        if path == "/api/infra_jour_cartes":
            self.send_json(api_infra_jour_cartes(
                get_p("date", "2026-09-30"),
                get_p("phen", "ALL"),
                get_p("type", "ALL"),
                int(get_p("min_level", "2")),
                get_p("zone", "ALL"),
            ))
            return

        if path == "/api/infra":
            self.send_json(api_infra(
                get_p("start", "2026-09-01"),
                get_p("end", "2026-12-31"),
                get_p("phen", "ALL"),
                get_p("type", "ALL"),
                int(get_p("min_level", "2")),
                get_p("zone", "ALL"),
            ))
            return

        if path == "/api/infra_zoom":
            png_bytes, err = render_infra_zoom_png(
                get_p("pdf", ""),
                get_p("echeance", "J"),
                get_p("phen", "2"),
                get_p("dep", "30"),
                get_p("view", "zoom"),
            )
            if err or not png_bytes:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write((err or "Image introuvable").encode("utf-8"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png_bytes)))
            self.end_headers()
            self.wfile.write(png_bytes)
            return

        if path == "/api/infra_csv":
            kind = get_p("kind", "classement")
            data = api_infra(
                get_p("start", "2026-09-01"),
                get_p("end", "2026-12-31"),
                get_p("phen", "ALL"),
                get_p("type", "ALL"),
                int(get_p("min_level", "2")),
                get_p("zone", "ALL"),
            )
            buf = io.StringIO()
            w = csv.writer(buf, delimiter=";")
            if kind == "synthese":
                bc = data.get("bilan_carte", {})
                w.writerow(["Section", "Libelle", "Type", "Infra_Rouge", "Pct_Rouge", "Infra_Orange", "Pct_Orange", "Infra_Jaune", "Pct_Jaune", "Infra_Total", "Vigi_Total", "Taux_Infra_Pct", "Anticipe_J1"])
                w.writerow(["CARTE (Jours)", "Global Carte", "", bc.get("jours_infra_rouge",0), bc.get("pct_rouge",0), bc.get("jours_infra_orange",0), bc.get("pct_orange",0), bc.get("jours_infra_jaune",0), bc.get("pct_jaune",0), bc.get("jours_infra",0), bc.get("jours_vigi",0), bc.get("pct_jours",0), ""])
                for p in data.get("synthese_phen", []):
                    w.writerow(["PHENOMENE", p["nom"], p["type"], p["rouge"], p["pct_rouge"], p["orange"], p["pct_orange"], p["jaune"], p["pct_jaune"], p["total"], p["vigi_total"], p["pct_total"], p["j1"]])
                fname = f"infra_synthese_pct_{data.get('start','')}_{data.get('end','')}.csv"
            elif kind == "classement":
                w.writerow(["Rang", "Code", "Departement", "DIR", "ZDS", "Infra_Rouge", "Pct_Rouge", "Infra_Orange", "Pct_Orange", "Infra_Jaune", "Pct_Jaune", "Total_Infra", "Total_Vigi", "Taux_Infra_Pct", "Anticipe_J1"])
                for idx, row in enumerate(data.get("classement_dep", []), 1):
                    w.writerow([idx, row["domain_id"], row["domain_name"], row["dir"], row["zds"], row["rouge"], row["pct_rouge"], row["orange"], row["pct_orange"], row["jaune"], row["pct_jaune"], row["total"], row["vigi_total"], row["pct_total"], row["j1"]])
                fname = f"infra_classement_pct_{data.get('start','')}_{data.get('end','')}.csv"
            else:
                w.writerow(["Date_Cible", "Code", "Departement", "DIR", "Phenomene", "Type", "Niveau_Infra", "Couleurs", "Anticipe_J1", "Premiere_Diffusion_Locale"])
                for d in data.get("details", []):
                    w.writerow([d["date"], d["domain_id"], d["domain_name"], d["dir"], d["phen_nom"], d["type_infra"], COULEURS_NOMS.get(d["infra_level"], ""), d["couleurs"], "Oui" if d["anticipe_j1"] else "Non", d["first_update_local"]])
                fname = f"infra_details_{data.get('start','')}_{data.get('end','')}.csv"
            body = buf.getvalue().encode("utf-8-sig")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/pdf/"):
            rel = urllib.parse.unquote(path[len("/pdf/"):]).lstrip("/")
            pdf_path = None
            if PDF_DIR.exists():
                cand = (PDF_DIR / rel).resolve()
                if cand.exists() and str(cand).startswith(str(PDF_DIR.resolve())):
                    pdf_path = cand
            if not pdf_path and HF_PDF_REPO:
                pdf_path = fetch_hf_cached(HF_PDF_REPO, rel, "pdf")
            if pdf_path and pdf_path.exists():
                body = pdf_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

        self.send_response(404)
        self.end_headers()


def main():
    # Téléchargement automatique des bases depuis Hugging Face Dataset si absentes
    try:
        download_db_if_missing("vigilance_v6.db", DB_PATH)
    except Exception as e:
        print(f"[ERREUR] Impossible de télécharger vigilance_v6.db : {e}")
    try:
        download_db_if_missing("vigilance_2001_2022.db", DB_HIST_PATH)
    except Exception as e:
        print(f"[AVERTISSEMENT] vigilance_2001_2022.db non téléchargée : {e}")

    load_remote_indexes()
    print("============================================================")
    print(f"  VIGILANCE APPLI DAMIEN (WEB) — Ecoute sur 0.0.0.0:{PORT}")
    print(f"  Dataset HF : {HF_DATASET_REPO}")
    print("============================================================")

    server = ThreadingHTTPServer(("0.0.0.0", PORT), VigilanceHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")


if __name__ == "__main__":
    main()
