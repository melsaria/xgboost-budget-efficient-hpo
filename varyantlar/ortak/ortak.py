"""varyantlar/ortak/ortak.py — K4 tur 1 varyantlarının (H01/H02/H03) ortak kodu.

Rakip kodu (rakip/) ve scripts/rakip_kos.py, scripts/veri.py DEĞİŞMEZ; burada yalnız içe aktarılır:
  * veri yükleme / test kilidi        -> scripts/veri.py::load (test=None; assert ile korunur)
  * repo modelleri (create/train)     -> scripts/rakip_kos.py::repo_yukle (vekil all_model_configs; rakip C ayarları
                                         tree_method=exact, base_score=0.5, n_jobs=4)
  * default config / girdi biçimi     -> rakip_kos.sweep_to_config, rakip_kos.numpy_x, KATEGORIK_BENCHMARK
Ek tanımlar (kartların Ek A'sı): g_j (Grinsztajn ham RS400 VAL boşluğu, sonuclar/hata-analizi-ek/bosluk.csv),
val_Gw = (1/8)·Σ_j val_score__j / g_j.

Seed 5–9 (taze split; kullanıcı onayı, H01 Ek D): veri.SEEDLER çalışma zamanında 0..9'a genişletilir; yalnız
data/splits/*_seed{5..9}.npz varsa. Test kilidi değişmez.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import warnings

import numpy as np

# config_random'daki model__use_label_encoder (xgboost 1.x anahtarı) 3.4.1'de "not used" uyarısı basar; aslına sadık
# kalmak için anahtar korunur, yalnız log gürültüsü bastırılır.
warnings.filterwarnings("ignore", message=r"[\s\S]*use_label_encoder[\s\S]*")

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import veri  # noqa: E402
import rakip_kos  # noqa: E402  (yalnız içe aktarma; main() çağrılmaz)

if all((WS / "data" / "splits" / f"{ad}_seed{k}.npz").exists() for ad in veri.SETLER for k in range(5, 10)):
    veri.SEEDLER = tuple(range(10))

SETLER = list(veri.SETLER)
H03_SETLER = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act", "house_sales"]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]

# Ek A sabitleri (kartta yazılı değerler; bosluk.csv ile eşitlik assert edilir)
G_KART = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
          "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}


def g_oku() -> dict:
    yol = WS / "sonuclar" / "hata-analizi-ek" / "bosluk.csv"
    with open(yol, newline="", encoding="utf-8") as f:
        g = {r["set"]: float(r["bosluk_val_rs400"]) for r in csv.DictReader(f)}
    for k, v in G_KART.items():
        assert abs(g[k] - v) < 1e-12, f"bosluk.csv {k} {g[k]} != kart {v}"
    return g


G = g_oku()


def gorev(ad: str) -> str:
    return veri.SETLER[ad][1]


def val_gw(skorlar: dict) -> tuple[str, float]:
    """(anahtar, değer). 8 set tamsa 'val_Gw', değilse 'val_Gw_altkume' (alt kümede ortalama)."""
    v = float(np.mean([skorlar[s] / G[s] for s in skorlar]))
    return ("val_Gw" if set(skorlar) == set(SETLER) else "val_Gw_altkume"), v


# tur2-v3 (KULLANICI KARARI 2026-10-06): H05 Bike_Sharing_Demand hariç 7 sette (Probst default bu donanımda >2 GB model).
BIKE = "Bike_Sharing_Demand"
SET7_BIKESIZ = [s for s in SETLER if s != BIKE]


def ozet7(skorlar: dict) -> dict:
    """7-set (Bike hariç) eşleştirilmiş özet anahtarları; yalnız skorlar SET7_BIKESIZ'i kapsıyorsa.
    val_Gw7 = (1/7)·Σ_{j≠Bike} val_score__j / g_j (val_Gw tanımının Bike terimi çıkarılmış hâli);
    val_score_ort_reg7 = ort(cpu_act, house_sales); clf ortalaması Bike'tan etkilenmez (val_score_ort_clf aynı)."""
    if not set(SET7_BIKESIZ) <= set(skorlar):
        return {}
    out = {"val_Gw7": float(np.mean([skorlar[s] / G[s] for s in SET7_BIKESIZ]))}
    reg = [skorlar[s] for s in SET7_BIKESIZ if gorev(s) == "reg"]
    out["val_score_ort_reg7"] = float(np.mean(reg))
    return out


def ozet_ort(skorlar: dict) -> dict:
    out = {}
    clf = [skorlar[s] for s in skorlar if gorev(s) == "clf"]
    reg = [skorlar[s] for s in skorlar if gorev(s) == "reg"]
    if clf:
        out["val_score_ort_clf"] = float(np.mean(clf))
    if reg:
        out["val_score_ort_reg"] = float(np.mean(reg))
    return out


def setler_ayikla(arg: str, varsayilan=None) -> list:
    if arg in ("all", "", None):
        return list(varsayilan or SETLER)
    s = [x.strip() for x in arg.split(",") if x.strip()]
    for x in s:
        if x not in veri.SETLER:
            raise SystemExit(f"HATA: bilinmeyen set {x}")
    return s


class Hazir:
    """Bir set×seed için repo girdisi (rakip_kos.main ile aynı hazırlık)."""

    def __init__(self, ad: str, seed: int):
        Xtr, ytr, Xva, yva, Xte, yte, kat, g = veri.load(ad, seed)
        assert Xte is None and yte is None, "TEST KİLİDİ: test yüklenmemeli"
        self.ad, self.seed, self.gorev = ad, seed, g
        self.regression = g == "reg"
        self.x_tr, self.x_va = rakip_kos.numpy_x(Xtr, kat), rakip_kos.numpy_x(Xva, kat)
        if self.regression:
            self.y_tr, self.y_va = ytr.to_numpy().reshape(-1), yva.to_numpy().reshape(-1)
        else:
            self.y_tr = ytr.to_numpy().astype(np.int64).reshape(-1)
            self.y_va = yva.to_numpy().astype(np.int64).reshape(-1)
        self.categorical = rakip_kos.KATEGORIK_BENCHMARK[ad]
        if self.categorical:
            self.cat_ind = np.array([c in kat for c in Xtr.columns], dtype=bool)
        else:
            assert not kat
            self.cat_ind = None
        self.val_idx = Xva.index.to_numpy()
        self.train_idx = Xtr.index.to_numpy()
        assert not (set(self.train_idx.tolist()) & set(self.val_idx.tolist())), "train ∩ val ≠ ∅"

    def skor(self, y, yh) -> float:
        from sklearn.metrics import r2_score
        if self.regression:
            return float(r2_score(np.asarray(y).reshape(-1), np.asarray(yh).reshape(-1)))
        return float(np.sum(np.asarray(yh) == np.asarray(y)) / len(y))

    def config_ekle(self, config: dict) -> dict:
        config = dict(config)
        config["regression"] = self.regression
        config["data__categorical"] = self.categorical
        config["data__keyword"] = self.ad
        return config


_REPO = {}


def repo(n_jobs: int = 4):
    """(train_model, cfg_c_default, cfg_r_default, model_keyword_dic, xgb_config modülü) — rakip C ayarlarıyla."""
    if "x" not in _REPO:
        import importlib.util
        train_model, cfg_c, cfg_r = rakip_kos.repo_yukle(n_jobs, "exact", 0.5)
        vekil = sys.modules["configs.all_model_configs"]
        spec = importlib.util.spec_from_file_location("rakip_xgb_config_v",
                                                      rakip_kos.REPO / "src" / "configs" / "model_configs" / "xgb_config.py")
        xc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(xc)
        _REPO["x"] = (train_model, cfg_c, cfg_r, vekil.model_keyword_dic, xc)
    return _REPO["x"]


def default_config(h: Hazir) -> dict:
    train_model, cfg_c, cfg_r, _, _ = repo()
    c = rakip_kos.sweep_to_config(cfg_r if h.regression else cfg_c)
    c = h.config_ekle(c)
    assert c["transformed_target"] is False and c["one_hot_encoder"] is True
    assert not any(k.startswith("model__") for k in c)
    return c


def progress_yaz(rd: Path, d: dict):
    tmp = rd / "progress.json.tmp"
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, rd / "progress.json")


def json_yaz(yol: Path, d: dict):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def cihaz(n_jobs: int = 4) -> str:
    return f"cpu ({platform.machine()}, {os.cpu_count()} çekirdek, n_jobs={n_jobs}; GPU yok)"


def run_dir_bilgi(rd: Path) -> dict:
    c = rd / "config.json"
    return json.loads(c.read_text(encoding="utf-8")) if c.exists() else {}


KARDES_HARITASI = Path(__file__).resolve().parent / "kardes_haritasi_tur2.json"
# tur 3 (2026-10-06): ikinci açık harita; kapsam kuyrukları ayrık (tur3, tur3-duman, tur3-onucus) → tur2-v3 davranışı aynı
KARDES_HARITALARI = [KARDES_HARITASI, Path(__file__).resolve().parent / "kardes_haritasi_tur3.json"]


def harita_bul(rd: Path, kuyruk, varyant: str, seed):
    """Açık kardeş/ebeveyn eşlemesi (tur2-v3: kardes_haritasi_tur2.json; tur 3: kardes_haritasi_tur3.json). Yalnız
    çağıranın kuyruğu bir haritanın 'kapsam_kuyruklar' listesindeyse ve (varyant, seed) o haritadaysa bir RUN_DIR döner;
    aksi halde None (eski davranış). Döndürmeden önce doğrular: config varyant/seed eşit, kuyruk ∈ 'kaynak_kuyruklar',
    .done rc=0 ve metrics_var."""
    for yol in KARDES_HARITALARI:
        if not yol.exists():
            continue
        h = json.loads(yol.read_text(encoding="utf-8"))
        if kuyruk in h.get("kapsam_kuyruklar", []):
            break
    else:
        return None
    rid = h.get("harita", {}).get(varyant, {}).get(str(seed))
    if rid is None:
        return None
    d = rd.parent / rid
    c = run_dir_bilgi(d)
    done = d / ".done"
    j = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {}
    if not (c.get("varyant") == varyant and str(c.get("seed")) == str(seed)
            and c.get("kuyruk") in h.get("kaynak_kuyruklar", []) and j.get("rc") == 0 and j.get("metrics_var")):
        raise SystemExit(f"HATA: kardeş haritası {varyant} s{seed} → {rid} geçersiz (config {c.get('varyant')}/"
                         f"s{c.get('seed')}/{c.get('kuyruk')}, rc={j.get('rc')}, metrics_var={j.get('metrics_var')})")
    return d


def kardes_bul(rd: Path, varyant: str, seed: int):
    """Aynı kuyruktaki (config.json 'kuyruk' eşit; foreground'da None) varyant/seed koşumlarının en yenisi.
    tur2-v3: önce açık harita (harita_bul; kapsam dışı kuyrukta / harita yoksa etkisiz → tur 1 ve tur2-v2 davranışı aynı)."""
    benim = run_dir_bilgi(rd)
    kuyruk = benim.get("kuyruk")
    d = harita_bul(rd, kuyruk, varyant, seed)
    if d is not None:
        return d
    adaylar = []
    for d in rd.parent.iterdir():  # RUN_DIR'ın üst klasörü = runs/
        if not d.is_dir() or d == rd or d.name == "kuyruklar":
            continue
        c = run_dir_bilgi(d)
        if c.get("varyant") == varyant and str(c.get("seed")) == str(seed) and c.get("kuyruk") == kuyruk:
            adaylar.append(d)
    return sorted(adaylar)[-1] if adaylar else None


def kardes_bekle(rd: Path, varyant: str, seed: int, zaman_asimi_sn: float, ilerleme: dict | None = None,
                 aralik: float = 10.0) -> Path:
    """Bağımlı kolun beklemesi (H02 tpe ilk-10 kontrolü, H03 rs-g havuzu). Kuyruk FIFO + bağımlılık önce sıralı →
    kilitlenme yok. Beklerken progress.json güncellenir (kosum.py --kural sabit_sn tetiklenmesin).
    Kardeş rc≠0 ile bittiyse ya da süre aşılırsa hata."""
    t0 = time.time()
    while True:
        d = kardes_bul(rd, varyant, seed)
        if d is not None and (d / ".done").exists():
            j = json.loads((d / ".done").read_text(encoding="utf-8"))
            if j.get("rc") != 0:
                raise SystemExit(f"HATA: bağımlı olunan koşum {d.name} rc={j.get('rc')} — bu koşum sürdürülemez")
            print(f"[bekle] {varyant} s{seed} hazır: {d.name} ({time.time()-t0:.0f}s beklendi)", flush=True)
            return d
        if time.time() - t0 > zaman_asimi_sn:
            raise SystemExit(f"HATA: {varyant} s{seed} {zaman_asimi_sn:.0f}s içinde bitmedi (bulunan: {d})")
        progress_yaz(rd, {**(ilerleme or {}), "bekleniyor": f"{varyant} s{seed}", "bekleme_sn": round(time.time() - t0)})
        time.sleep(aralik)
