"""varyantlar/h04-es-hpo/cs_ortak.py — tur 2 (H04/H05/H06) ortak kodu.

* CS seçim kuralı (SIRALAMA §0, H04 "ΔG hesabı"): küçük-val 4 sette (ortak.KUCUK4) ilk n adayın 5-kat CV argmax'ı
  (eşitlikte ilk), diğer 4 sette val argmax. n ızgarası {1, 2, 5, 10, 20, 50}.
* Deneme-içi ES + refit (H04 "Değişen tek şey" / "Uygulama notu"): one-hot tüm (prosedür-)train'de fit; ES fit
  train'in son %20'si (satır sırası korunur), n_estimators 1000, early_stopping_rounds 50, kütüphane varsayılanı eval
  metriği; reg + transformed_target ise QuantileTransformer yalnız y[:ncut]'ta fit; bi = best_iteration+1 ağaçla repo
  train_model ile tam (prosedür-)train'de refit.
* CV: KFold(5, shuffle=True, random_state=s) yalnız train (H03 ile aynı katlar). ES'siz kollarda H03 kodu birebir
  (repo train_model kat-train'de); ES kollarında iç-içe (kat-train'in son %20'si ile ES, kat-train'de refit).
* cv_skorlari.csv (her CV hesaplayan kol; kart kuralı): set, deneme, kaynak, k0..k4, ort, sn, agac_k0..k4.
* Tur 1 ebeveyn koşumları: varyantlar/ortak/tur1_kosum_haritasi.json (kuyruk adından bağımsız açık eşleme).
Test yüklenmez (ortak.Hazir assert); test_ anahtarı yazılmaz.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ortak"))
sys.path.insert(0, str(HERE.parent / "h02-hpo"))
import ortak  # noqa: E402
import hpo_kos  # noqa: E402  (config_kur, liste_oku, optuna_uzay, izdusum, UZAY_ANAHTAR — H02 ile aynı yol)

NS_CS = [1, 2, 5, 10, 20, 50]
ES_TAVAN, ES_SABIR, ES_IC_ORAN = 1000, 50, 0.8
KAT = 5
# H04/H06/H05 kartlarındaki seed-başı tahminler (s) — maliyet_tahmin_orani paydası
TAHMIN_SN = {"rs-g-cs": 203.0, "tpe-cs": 1307.0, "rs-g-es": 2164.0, "h04-tpe-es": 2160.0, "h05-probst": 120.0,
             "h06-tpe-cs-top5": 122.0}
CV_ALANLAR = ["set", "deneme", "kaynak"] + [f"k{i}" for i in range(KAT)] + ["ort", "sn"] + [f"agac_k{i}" for i in range(KAT)]


# ───────────────────────── tur 1 haritası ─────────────────────────
def tur1_run(varyant: str, seed: int) -> Path:
    h = json.loads((ortak.WS / "varyantlar" / "ortak" / "tur1_kosum_haritasi.json").read_text(encoding="utf-8"))
    d = ortak.WS / "runs" / h["harita"][varyant][str(seed)]
    assert (d / ".done").exists() and json.loads((d / ".done").read_text())["rc"] == 0, f"tur1 {d.name} damgasız/rc≠0"
    return d


def trials_oku(d: Path, setler, n: int) -> dict:
    """{set: [satır dict, ...] (deneme 0..n-1)} — trials.csv (H02 biçimi)."""
    out = {s: {} for s in setler}
    with open(d / "trials.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["set"] in out and int(r["deneme"]) < n:
                out[r["set"]][int(r["deneme"])] = r
    for s in setler:
        assert sorted(out[s]) == list(range(n)), f"{d.name}: {s} için {len(out[s])} < n={n}"
    return {s: [out[s][i] for i in range(n)] for s in setler}


def satir_param(r: dict) -> dict:
    """trials.csv satırı → Optuna parametre sözlüğü (tipler H02 uzayına göre)."""
    p = {}
    for k in hpo_kos.UZAY_ANAHTAR:
        if k == "transformed_target":
            assert r[k] in ("True", "False"); p[k] = r[k] == "True"
        elif k in ("max_depth", "min_child_weight"):
            p[k] = int(r[k])
        else:
            p[k] = float(r[k])
    return p


def satir_config(r: dict, L: list, i: int) -> dict:
    """Deneme i'nin konfigürasyonu (config_kur girdisi). i<10 → L_s[i] (her iki örnekleyicide aynı; trials satırıyla
    eşitlik assert); TPE denemesi → satırdan."""
    if r["kaynak"] in ("C", "liste"):
        c = L[i]
        if not c.get("_C_default"):
            assert satir_param(r) == {k: (bool(c[k]) if k == "transformed_target" else c[k]) for k in hpo_kos.UZAY_ANAHTAR}, \
                f"deneme {i}: trials.csv ≠ L_s"
        return c
    assert r["kaynak"] == "tpe"
    c = {**satir_param(r), "n_estimators": 1000}
    return c


# ───────────────────────── ES + refit ─────────────────────────
def es_egit(seed: int, h: ortak.Hazir, cfg: dict, x, y, val_idx_kontrol=None, satir_idx=None):
    """Deneme-içi ES (son %20) → bi ağaçla repo train_model refit. Dönüş: (model, bi, es_tur, es_sn, refit_sn, kesisim_n)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
    train_model, _, _, mkd, _ = ortak.repo()
    if cfg["data__categorical"] and cfg.get("one_hot_encoder") and h.cat_ind is not None:  # repo train.py 164-167
        ct = ColumnTransformer([("one_hot", OneHotEncoder(categories="auto", handle_unknown="ignore"),
                                 [i for i in range(x.shape[1]) if h.cat_ind[i]]),
                                ("numerical", "passthrough", [i for i in range(x.shape[1]) if not h.cat_ind[i]])])
        f = ct.fit_transform(x)
    else:
        f = x
    ncut = int(len(y) * ES_IC_ORAN)
    kesisim = 0
    if val_idx_kontrol is not None and satir_idx is not None:  # sızıntı koruması (H04 uygulama notu)
        kesisim = len(set(np.asarray(satir_idx)[ncut:].tolist()) & set(np.asarray(val_idx_kontrol).tolist()))
        assert kesisim == 0, f"ES eval kümesi ∩ val = {kesisim}"
    mc = {k[len("model__"):]: v for k, v in cfg.items() if k.startswith("model__")}
    mc["n_estimators"] = ES_TAVAN
    mc["early_stopping_rounds"] = ES_SABIR
    yt, ye = y[:ncut], y[ncut:]
    if cfg["regression"] and cfg["transformed_target"]:
        qt = QuantileTransformer(output_distribution="normal")  # repo train.py ile aynı dönüştürücü
        yt = qt.fit_transform(np.asarray(yt).reshape(-1, 1)).reshape(-1)
        ye = qt.transform(np.asarray(ye).reshape(-1, 1)).reshape(-1)
    t0 = time.time()
    m_es = mkd[cfg["model_name"]](**mc)
    m_es.fit(f[:ncut], yt, eval_set=[(f[ncut:], ye)], verbose=False)
    bi = int(m_es.best_iteration) + 1
    es_tur = int(m_es.get_booster().num_boosted_rounds())
    es_sn = time.time() - t0
    del m_es
    cfg2 = dict(cfg)
    cfg2["model__n_estimators"] = bi
    t1 = time.time()
    model = train_model(seed, x, y, h.cat_ind, cfg2, 0)
    refit_sn = time.time() - t1
    return model, bi, es_tur, es_sn, refit_sn, kesisim


def xgb_ic(model):
    m = model.named_steps["model"] if hasattr(model, "named_steps") else model
    return m.regressor_ if hasattr(m, "regressor_") else m


# ───────────────────────── CV ─────────────────────────
def katlar(h: ortak.Hazir, seed: int):
    from sklearn.model_selection import KFold
    kf = list(KFold(KAT, shuffle=True, random_state=seed).split(h.x_tr))
    for tr, te in kf:
        assert not (set(h.train_idx[tr].tolist()) & set(h.val_idx.tolist()))
    return kf


def cv_aday(h: ortak.Hazir, cfg: dict, kf, seed: int, es: bool):
    """Bir adayın 5-kat CV'si. ES'siz yol H03 cvsec_kos.py ile birebir (bit-bit eşitlik h03_cv_n10_esit ile sınanır)."""
    train_model, *_ = ortak.repo()
    t0 = time.time()
    sk, agac = [], []
    for tr, te in kf:
        if es:
            m, bi, *_ = es_egit(seed, h, cfg, h.x_tr[tr], h.y_tr[tr])
            agac.append(bi)
        else:
            m = train_model(seed, h.x_tr[tr], h.y_tr[tr], h.cat_ind, cfg, 0)
        sk.append(h.skor(h.y_tr[te], np.asarray(m.predict(h.x_tr[te])).reshape(-1)))
    c = float(np.mean(sk))
    if not np.isfinite(c):
        c = -1e9  # H03 ile aynı: seçilmez ama sonlu
    return sk, c, time.time() - t0, agac


def cv_satir(s, i, kaynak, sk, c, sn, agac):
    r = {"set": s, "deneme": i, "kaynak": kaynak, "ort": repr(c), "sn": round(sn, 4)}
    for k in range(KAT):
        r[f"k{k}"] = repr(sk[k]) if sk else ""
        r[f"agac_k{k}"] = agac[k] if agac else ""
    return r


def cv_yaz(yol: Path, satirlar: list):
    satirlar = sorted(satirlar, key=lambda r: (r["set"], int(r["deneme"])))
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CV_ALANLAR)
        w.writeheader(); w.writerows(satirlar)


def cv_oku(yol: Path) -> dict:
    """{(set, deneme): (ort float, satır)}"""
    out = {}
    with open(yol, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["set"], int(r["deneme"]))] = (float(r["ort"]), r)
    return out


# ───────────────────────── seçim + metrikler ─────────────────────────
def argmax_ilk(v):
    return int(np.argmax(np.asarray(v, dtype=np.float64)))


def cs_secim(vals: dict, cv: dict, ns, ozel: dict | None = None) -> dict:
    """{set: {N: deneme}}. cv[s] = liste (en az max(N) uzunlukta) küçük-4 için; ozel[(s, N)] verilirse o kullanılır."""
    sec = {}
    for s in vals:
        sec[s] = {}
        for N in ns:
            if ozel and (s, N) in ozel:
                sec[s][N] = int(ozel[(s, N)])
            elif s in ortak.KUCUK4:
                assert len(cv[s]) >= N, f"{s}: CV {len(cv[s])} < {N}"
                sec[s][N] = argmax_ilk(cv[s][:N])
            else:
                sec[s][N] = argmax_ilk(vals[s][:N])
    return sec


def cs_metrikler(vals: dict, sec: dict, ns) -> dict:
    setler = list(vals)
    tam8 = set(setler) == set(ortak.SETLER)
    son, gcs = {}, {}
    ihlal = 0
    for N in ns:
        sN = {s: vals[s][sec[s][N]] for s in setler}
        vN = {s: float(np.max(vals[s][:N])) for s in setler}
        ihlal += int(sum(sN[s] > vN[s] for s in setler))
        k, g = ortak.val_gw(sN)
        gcs[N] = g
        son[f"{k.replace('val_Gw', 'val_Gw_cs')}@n{N}"] = g
        son[f"{ortak.val_gw(vN)[0]}@n{N}"] = ortak.val_gw(vN)[1]  # val-argmax (tur 1 sürekliliği)
        for s in setler:
            son[f"val_score__{s}@n{N}"] = sN[s]
            son[f"secilen_deneme__{s}@n{N}"] = sec[s][N]
    son["val_AUBC_cs" if (tam8 and list(ns) == NS_CS) else "val_AUBC_cs_kismi"] = float(np.mean([gcs[N] for N in ns]))
    Nt = max(ns)
    son_sec = {s: vals[s][sec[s][Nt]] for s in setler}
    son.update({f"val_score__{s}": son_sec[s] for s in setler})
    son.update({f"secilen_deneme__{s}": sec[s][Nt] for s in setler})
    son.update(ortak.ozet_ort(son_sec))
    k, g = ortak.val_gw(son_sec)
    son[k] = g  # kolun son modelinin val_Gw'si (= val_Gw_cs@n<Nt>); baseline/h05 ile aynı anahtar
    son["cs_mekanik_ihlal_n"] = ihlal
    son["n_deneme"] = Nt
    return son


# ───────────────────────── tahmin yazımı (M7) ─────────────────────────
def tahmin_yaz(rd: Path, ad: str, h: ortak.Hazir, model, ek: dict | None = None, ad_ek: str = ""):
    """tahmin_val/<set><ad_ek>.npz: val_idx, y_val, y_pred (+ p1 clf olasılığı). Val skoru döner."""
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    yh = np.asarray(model.predict(h.x_va)).reshape(-1)
    d = {"val_idx": h.val_idx, "y_val": h.y_va, "y_pred": yh}
    if not h.regression:
        d["p1"] = model.predict_proba(h.x_va)[:, 1].astype(np.float32)
    d.update(ek or {})
    np.savez_compressed(rd / "tahmin_val" / f"{ad}{ad_ek}.npz", **d)
    return h.skor(h.y_va, yh)


def surum_bilgi() -> dict:
    import optuna
    import sklearn
    import xgboost
    return {"xgboost": xgboost.__version__, "optuna": optuna.__version__, "sklearn": sklearn.__version__}


def ortak_metrik(son: dict, kol: str, setler, hesap_sn: float, alt_grup: str):
    son.update({"egitim_sure_sn": round(hesap_sn, 2), "n_set": len(setler), "kol": kol, "cihaz": ortak.cihaz(),
                "tree_method": "exact", "base_score": 0.5, "alt_grup": alt_grup})
    if kol in TAHMIN_SN:
        son["maliyet_tahmin_orani"] = float(hesap_sn / TAHMIN_SN[kol])
    return son


def kardes(rd: Path, varyant: str, seed: int, bekle_sn: float, ilerleme: dict, dogrudan: str | None = None,
           zorunlu: bool = True):
    """Kardeş koşum (aynı kuyruk, varyant, seed; ortak.kardes_bul) bitene dek bekler; progress.json güncel tutulur.
    zorunlu=False: süre aşımında / kardeş rc≠0 ise None döner (çağıran kendisi hesaplar — H04 uygulama notu)."""
    if dogrudan:
        d = Path(dogrudan)
        assert (d / "metrics.json").exists(), f"kardeş {d} bitmemiş"
        return d
    if zorunlu:
        return ortak.kardes_bekle(rd, varyant, seed, bekle_sn, ilerleme)
    t0 = time.time()
    while True:
        d = ortak.kardes_bul(rd, varyant, seed)
        if d is not None and (d / ".done").exists():
            rc = json.loads((d / ".done").read_text(encoding="utf-8")).get("rc")
            if rc != 0:
                print(f"[bekle] {varyant} s{seed} {d.name} rc={rc} → kendim hesaplıyorum", flush=True)
                return None
            print(f"[bekle] {varyant} s{seed} hazır: {d.name} ({time.time()-t0:.0f}s beklendi)", flush=True)
            return d
        if time.time() - t0 > bekle_sn:
            print(f"[bekle] {varyant} s{seed} {bekle_sn:.0f}s içinde bitmedi (bulunan: {d}) → kendim hesaplıyorum", flush=True)
            return None
        ortak.progress_yaz(rd, {**ilerleme, "bekleniyor": f"{varyant} s{seed}", "bekleme_sn": round(time.time() - t0)})
        time.sleep(10)
