#!/usr/bin/env python
"""K5 test köprüsü (k5-plan §0, §2, §5) — donmuş val seçimlerinin TRAIN'de deterministik refit'i, aynı modelin val eşitliği,
test'te TEK değerlendirme. Seed başına bir çağrı; set başına veri.load(..., test=True) BİR KEZ (8 satır / seed).

Girdi (hepsi K5'ten ÖNCE donduruldu, salt-okunur):
  sonuclar/tahlil-final-ek/k5_refit_listesi.csv   plan §2'nin makine eşi (3 445 satır; kol, seed, set, n, deneme, prosedür, anahtar)
  varyantlar/k5/k5_kosum_haritasi.json            kaynak val koşumlarının açık run-id eşlemesi (k5_harita_uret.py; D1–D5)
  varyantlar/k5/h09_kurtarma.json                 H09 n = 20 HP'leri (h09_yeniden_oynat.py; eğitimsiz ask/tell)
Konfigürasyon kaynağı (plan §0.3): F1–F3 meta.json secilen[set][n].config (trials satırıyla eşitlik sınanır); diğer kollar kaynak
koşumun trials.csv satırı ('deneme'); C = L_s[0]; H01/H05/H11 kendi köprülerinin prosedürü; H09 n = 20 kurtarma dosyası.
Her satırın çözülen kanonik anahtarı refit listesindeki 'anahtar' ile birebir olmalı (config_anahtar_esit).

Refit (plan §0.4, karar noktası 10): yalnız train; val/test eğitime girmez. Prosedürler orijinal kodla (içe aktarılarak):
  plain     repo train_model(seed, x_tr, y_tr, cat_ind, hpo_kos.config_kur(h, c), 0)
  es        cs_ortak.es_egit (train'in son %20'sinde ES, sabır 50, tavan 1000 → bi ağaçla tam train refit); bi == kayıtlı 'agac'
  h01-es    h01-es-lr005/kos.py::es_fit (lr .05, iç-%20 ES, refit); bi == kayıtlı agac_sayisi
  probst-t7 h05-probst/kos.py::PROBST_T7 üzerine ortak.default_config
  ordinal/hist_ohe/hist_ordinal/yerel   h11-kodlama/kodlama_kos.py'deki kol tanımları birebir (θ = F1@100)
Tekilleştirme (plan §0.6): refit listesi 'anahtar' başına bir fit; grup içinde çözülen konfigürasyonların aynılığı sınanır.
Her tekil anahtar: fit → val tahmini → (satır başına) val eşitliği repr(val) == kayıtlı → test tahmini → del + gc.
val eşitliği tutmayan satır GEÇERSİZ: test skoru YAZILMAZ, koşum durmaz (plan §0.5). H06: 5 üyenin olasılık/tahmin ortalaması
(topk_kos.py ile aynı sıra ve formül); ansamblın val'i h06 metrics val_score__<set> ile repr eşit olmalı.

Modlar:
  (varsayılan) TEST  — yalnız kuyruk k5 / varyant k5-test altında (RUN_DIR/config.json denetlenir), bütün setler ve kollar.
                       Bu seed için test_erisim_gunlugu.tsv'de önceden satır varsa REDDEDER (--ikinci-acilis-beyanli hariç).
  --dry-val          — KİLİTSİZ duman/ön-uçuş: test=None; "test" yolu VALIDATION üzerinde koşar (x_te := x_va). veri'nin test
                       günlüğü yazıcısı bu modda istisna fırlatacak şekilde yamanır. Çıktı anahtarları 'kuru_' önekli.
  --kayit-sahte      — EĞİTİMSİZ, YALNIZ SCRATCH: val := kayıtlı val, test := kayıtlı val. k5_analiz.py'nin sahte uçtan uca
                       sınaması içindir; --out WS dışında olmalı.

Çıktılar (RUN_DIR): test_skorlari.csv (kuru: kuru_skorlari.csv; sahte: sahte_skorlari.csv), tahmin_test/<set>.npz (test_idx,
y_test, pred_<no>, clf p1_<no>, h06_ens_*), metrics.json (mekanik sayaçlar + test_* özet), meta.json, progress.json (yalnız sayaç).

  python varyantlar/k5/k5_test_kos.py --seed 0 --out {RUN_DIR}/metrics.json                    # kuyruk k5
  python varyantlar/k5/k5_test_kos.py --seed 0 --dry-val --setler compas-two-years --out <scratch>/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
import re
import resource
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(WS / "varyantlar" / "h04-es-hpo"))
sys.path.insert(0, str(WS / "varyantlar" / "h02-hpo"))
sys.path.insert(0, str(WS / "varyantlar" / "ortak"))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak, hpo_kos  # noqa: E402
import veri  # noqa: E402  (ortak üzerinden yüklendi: scripts/veri.py)

REFIT = WS / "sonuclar" / "tahlil-final-ek" / "k5_refit_listesi.csv"
HARITA = HERE / "k5_kosum_haritasi.json"
H09K = HERE / "h09_kurtarma.json"
GUNLUK = WS / "data" / "test_erisim_gunlugu.tsv"
SETLER = list(veri.SETLER)
UZAY = ["max_depth", "learning_rate", "gamma", "min_child_weight", "subsample", "colsample_bytree", "colsample_bylevel",
        "reg_alpha", "reg_lambda", "transformed_target", "n_estimators"]
# Grinsztajn RS400 TEST boşluğu (plan §3; bosluk.csv bosluk_test_rs400 ile assert)
GT = {"MagicTelescope": .00685, "electricity": .00755, "bank-marketing": .00525, "compas-two-years": .01766,
      "eye_movements": .01876, "cpu_act": .00361, "house_sales": .01400, "Bike_Sharing_Demand": .00735}
F1, F2, F3 = "h08-tpe-llm-n100 (F1)", "rs-g-es-n100 (F2, M3)", "rs-g-cs-n100 (F3)"
C_KOL = "baseline (C)"
H11_KOL = {"h11-ordinal": "ordinal", "h11-hist_ohe": "hist_ohe", "h11-yerel": "yerel", "h11-hist_ordinal": "hist_ordinal"}
YUKLEME_SN, BASLANGIC_SN, CARPAN = 3.0, 15.0, 1.15   # plan §6 maliyet modeli


def jl(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def modul(ad: str, yol: Path):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gt_dogrula():
    with open(WS / "sonuclar" / "hata-analizi-ek" / "bosluk.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert abs(float(r["bosluk_test_rs400"]) - GT[r["set"]]) < 1e-12, r["set"]


# ───────────────────────── kaynak koşumlar ─────────────────────────
class Kaynak:
    """k5_kosum_haritasi.json → (varyant, seed) RUN_DIR; her erişimde D1 yeniden doğrulanır; trials/metrics/meta önbellekli."""

    def __init__(self, seed: int):
        self.seed = seed
        self.h = jl(HARITA)["harita"]
        self._m, self._meta, self._tr = {}, {}, {}

    def dir(self, v: str) -> Path:
        rid = self.h[v][str(self.seed)]
        d = WS / "runs" / rid
        c, j = jl(d / "config.json"), jl(d / ".done")
        if not (c.get("varyant") == v and str(c.get("seed")) == str(self.seed) and j.get("rc") == 0 and j.get("metrics_var")):
            raise SystemExit(f"HATA: harita {v} s{self.seed} → {rid} geçersiz")
        return d

    def metrics(self, v):
        if v not in self._m:
            self._m[v] = jl(self.dir(v) / "metrics.json")
        return self._m[v]

    def meta(self, v):
        if v not in self._meta:
            self._meta[v] = jl(self.dir(v) / "meta.json")
        return self._meta[v]

    def trials(self, v):
        if v not in self._tr:
            T = {}
            with open(self.dir(v) / "trials.csv", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    T[(r["set"], int(r["deneme"]))] = r
            self._tr[v] = T
        return self._tr[v]


def satir_config(r: dict, L0: dict) -> dict:
    """trials satırı → config_kur girdisi (C → L_s[0]; diğerleri 10 HP + n_estimators 1000; cs_ortak.satir_param tipleri)."""
    if r["kaynak"] == "C":
        return dict(L0)
    return {**co.satir_param(r), "n_estimators": 1000}


def kanon(c: dict, proc: str) -> str:
    """tahlil_final.py::kanon ile aynı biçim (12 anlamlı hane). C (ES'siz) → 'C'; ES kollarında n_estimators = 1000 (tavan)."""
    if c.get("_C_default") and proc == "plain":
        return "C"
    v = dict(c)
    v["n_estimators"] = 1000
    return "|".join(f"{x}={float(v[x]):.12g}" if x != "transformed_target" else f"{x}={bool(v[x])}" for x in UZAY)


def tam_kimlik(c, proc, ek=""):
    if c is None:
        return (proc, ek)
    return (proc, bool(c.get("_C_default")) and proc == "plain", ek,
            tuple((k, bool(c[k]) if k == "transformed_target" else float(c[k])) for k in UZAY[:-1]))


def param_esit(r: dict, c: dict) -> bool:
    if c.get("_C_default"):
        return r["kaynak"] == "C"
    return co.satir_param(r) == {k: (bool(c[k]) if k == "transformed_target" else c[k]) for k in hpo_kos.UZAY_ANAHTAR}


def satirlari_coz(seed: int, setler=None, kollar=None):
    """Refit listesinin bu seed'e ait satırlarını çözer. Dönüş: (satırlar, h06 ansambl tanımları, denetim sayaçları)."""
    K = Kaynak(seed)
    L0 = hpo_kos.liste_oku(WS / "varyantlar" / "h02-hpo" / f"liste_s{seed}.json", 1)[0][0]
    assert L0.get("_C_default")
    h09k = jl(H09K)
    assert h09k["tamam"] == 1
    den = {"anahtar_esit": [0, 0], "kontrol_esit": [0, 0], "deneme_esit": [0, 0]}
    S = []
    with open(REFIT, newline="", encoding="utf-8") as f:
        liste = [r for r in csv.DictReader(f) if int(r["seed"]) == seed]
    for r in liste:
        j, kol, n = r["set"], r["kol"], int(r["n"])
        if setler and j not in setler:
            continue
        if kollar and kol not in kollar:
            continue
        i = int(float(r["deneme"])) if r["deneme"] not in ("", None) else None
        proc = r["prosedur"]
        kontrol = []          # (ad, kayıtlı repr, karşılaştırılan repr)
        agac_bek = None
        rol = "uye" if kol == "h06-tpe-cs-top5" else "secim"
        c = None
        if kol == C_KOL:
            c = dict(L0)
            kayit = repr(float(K.metrics("baseline")[f"val_score__{j}"]))
            kontrol.append(("rs-g trials deneme 0", K.trials("rs-g")[(j, 0)]["val"]))
            ana = f"{seed}|{j}|plain|{kanon(c, 'plain')}"
        elif kol in (F1, F2, F3):
            v = {F1: "h08-tpe-llm-n100", F2: "rs-g-es-n100", F3: "rs-g-cs-n100"}[kol]
            sm = K.meta(v)["secilen"][j][str(n)]
            c = sm["config"]
            tr = K.trials(v)[(j, i)]
            kayit = tr["val"]
            kontrol.append((f"{v} metrics val_score@n{n}", repr(float(K.metrics(v)[f"val_score__{j}@n{n}"]))))
            den["deneme_esit"][0] += int(sm["deneme"] == i == int(K.metrics(v)[f"secilen_deneme__{j}@n{n}"]) and param_esit(tr, c))
            den["deneme_esit"][1] += 1
            if proc == "es":
                agac_bek = int(tr["agac"])
            ana = f"{seed}|{j}|{proc}|{kanon(c, proc)}"
        elif kol == "LLM-d1 (F1 deneme 1)":
            tr = K.trials("h08-tpe-llm-n100")[(j, 1)]
            assert tr["kaynak"] == "llm"
            c = satir_config(tr, L0)
            kayit = tr["val"]
            kontrol.append(("tur3 h08-tpe-llm trials deneme 1", K.trials("h08-tpe-llm")[(j, 1)]["val"]))
            ana = f"{seed}|{j}|plain|{kanon(c, 'plain')}"
        elif kol in ("tpe-cs", "h02-tpe (val-argmax)", "rs-g (val-argmax)", "rs-g-valsec", "h03-cvsec", "rs-g-cs",
                     "rs-g-es", "h04-tpe-es", "rs-dar", "tpe-dar", "h06-tpe-cs-top5"):
            kaynak_v = {"tpe-cs": "h02-tpe", "h02-tpe (val-argmax)": "h02-tpe", "rs-g (val-argmax)": "rs-g",
                        "rs-g-valsec": "rs-g", "h03-cvsec": "rs-g", "rs-g-cs": "rs-g", "rs-g-es": "rs-g-es",
                        "h04-tpe-es": "h04-tpe-es", "rs-dar": "rs-dar", "tpe-dar": "tpe-dar", "h06-tpe-cs-top5": "h02-tpe"}[kol]
            metr_v = {"h02-tpe (val-argmax)": "h02-tpe", "rs-g (val-argmax)": "rs-g"}.get(kol, kol)
            tr = K.trials(kaynak_v)[(j, i)]
            c = satir_config(tr, L0)
            kayit = tr["val"]
            if kol != "h06-tpe-cs-top5":
                mm = K.metrics(metr_v)
                kontrol.append((f"{metr_v} metrics val_score@n{n}", repr(float(mm[f"val_score__{j}@n{n}"]))))
                if kol in ("h02-tpe (val-argmax)", "rs-g (val-argmax)"):
                    vv = [float(K.trials(kaynak_v)[(j, q)]["val"]) for q in range(n)]
                    den["deneme_esit"][0] += int(int(np.argmax(np.asarray(vv))) == i); den["deneme_esit"][1] += 1
                else:
                    den["deneme_esit"][0] += int(int(mm[f"secilen_deneme__{j}@n{n}"]) == i); den["deneme_esit"][1] += 1
            if proc == "es":
                agac_bek = int(tr["agac"])
            ana = f"{seed}|{j}|{proc}|{kanon(c, proc)}"
        elif kol == "h01-es-lr005":
            m = K.metrics("h01-es-lr005")
            kayit = repr(float(m[f"val_score__{j}"]))
            kontrol.append(("h01 meta setler_detay val", repr(float(K.meta("h01-es-lr005")["setler_detay"][j]["val"]))))
            agac_bek = int(m[f"agac_sayisi__{j}"])
            ana = f"{seed}|{j}|h01"
        elif kol == "h05-probst":
            m = K.metrics("h05-probst")
            kayit = repr(float(m[f"val_score__{j}"]))
            kontrol.append(("h05 meta setler_detay val", repr(float(K.meta("h05-probst")["setler_detay"][j]["val"]))))
            ana = f"{seed}|{j}|t7"
        elif kol == "h09-tpe-cvobj":
            m = K.metrics("h09-tpe-cvobj")
            kayit = repr(float(m[f"val_score__{j}@n{n}"]))
            den["deneme_esit"][0] += int(int(m[f"secilen_deneme__{j}@n{n}"]) == i); den["deneme_esit"][1] += 1
            if i < 10:
                tr = K.trials("h02-tpe")[(j, i)]
                c = satir_config(tr, L0)
                kontrol.append(("h02-tpe trials (i<10)", tr["val"]))
                ana = f"{seed}|{j}|plain|{kanon(c, 'plain')}"
            else:
                hk = h09k["secim"][str(seed)][j][f"n{n}"]
                assert int(hk["deneme"]) == i
                c = hk["config"]
                kontrol.append(("h09_kurtarma kayitli_val", repr(float(hk["kayitli_val"]))))
                ana = f"{seed}|{j}|h09|{i}"
        elif kol in H11_KOL:
            k11 = H11_KOL[kol]
            th = K.meta("h11-kodlama")["theta"][j]
            c = th["config"]
            f1s = K.meta("h08-tpe-llm-n100")["secilen"][j]["100"]
            den["deneme_esit"][0] += int(th["deneme"] == i == f1s["deneme"] ==
                                         int(K.metrics("h08-tpe-llm-n100")[f"secilen_deneme__{j}@n100"])
                                         and all((bool(c[k]) if k == "transformed_target" else c[k]) ==
                                                 (bool(f1s["config"][k]) if k == "transformed_target" else f1s["config"][k])
                                                 for k in hpo_kos.UZAY_ANAHTAR))
            den["deneme_esit"][1] += 1
            kayit = repr(float(K.metrics("h11-kodlama")[f"val__{j}__{k11}"]))
            ana = f"{seed}|{j}|h11|{k11}"
        else:
            raise SystemExit(f"HATA: bilinmeyen kol {kol}")
        den["anahtar_esit"][0] += int(ana == r["anahtar"]); den["anahtar_esit"][1] += 1
        for ad, x in kontrol:
            den["kontrol_esit"][0] += int(x == kayit); den["kontrol_esit"][1] += 1
        S.append({"kol": kol, "katman": int(r["katman"]), "ek_d": r["ek_d"], "rol": rol, "seed": seed, "set": j, "n": n,
                  "deneme": "" if i is None else i, "prosedur": proc, "anahtar": r["anahtar"], "anahtar_cozulen": ana,
                  "config_kaynak": r["config_kaynak"], "val_kayitli": kayit, "agac_kayitli": agac_bek, "c": c,
                  "fit_sn_tahmin": float(r["fit_sn_tahmin"]),
                  "kontrol": "; ".join(f"{a}={'=' if x == kayit else '≠'}" for a, x in kontrol)})
    # H06 ansamblları (üye sırası = h06 meta uye_denemeler; topk_kos.py ile aynı)
    ens = []
    if (not kollar or "h06-tpe-cs-top5" in kollar):
        mt = None
        for j in SETLER:
            if setler and j not in setler:
                continue
            uyeler = [s_ for s_ in S if s_["kol"] == "h06-tpe-cs-top5" and s_["set"] == j]
            if not uyeler:
                continue
            mt = mt or K.meta("h06-tpe-cs-top5")
            sira = [int(x) for x in mt["uye_denemeler"][j]]
            den["deneme_esit"][0] += int([u["deneme"] for u in uyeler] == sira); den["deneme_esit"][1] += 1
            hm = K.metrics("h06-tpe-cs-top5")
            den["kontrol_esit"][0] += int(repr(float(hm[f"uye1_val__{j}"])) == uyeler[0]["val_kayitli"]); den["kontrol_esit"][1] += 1
            ens.append({"set": j, "uyeler": [u["anahtar"] for u in uyeler], "val_kayitli": repr(float(hm[f"val_score__{j}"])),
                        "n": 50, "sira": sira})
    return S, ens, den


# ───────────────────────── veri ─────────────────────────
class K5Hazir(ortak.Hazir):
    """ortak.Hazir ile aynı hazırlık + test (ya da kuru modda val'in kopyası). veri.load BİR KEZ çağrılır."""

    def __init__(self, ad: str, seed: int, test: bool):
        Xtr, ytr, Xva, yva, Xte, yte, kat, g = veri.load(ad, seed, test=True if test else None)
        if not test:
            assert Xte is None and yte is None, "KURU MOD: test yüklenmemeli"
        self.ad, self.seed, self.gorev = ad, seed, g
        self.regression = g == "reg"
        import rakip_kos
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
        if test:
            self.x_te = rakip_kos.numpy_x(Xte, kat)
            self.y_te = yte.to_numpy().reshape(-1) if self.regression else yte.to_numpy().astype(np.int64).reshape(-1)
            self.test_idx = Xte.index.to_numpy()
            te = set(self.test_idx.tolist())
            assert not (te & set(self.train_idx.tolist())) and not (te & set(self.val_idx.tolist())), "test ∩ train/val ≠ ∅"
        else:
            self.x_te, self.y_te, self.test_idx = self.x_va, self.y_va, self.val_idx
        del Xtr, ytr, Xva, yva, Xte, yte

    def ortak_ile_esit(self) -> bool:
        h = ortak.Hazir(self.ad, self.seed)   # test=None (günlük yazılmaz)
        ok = (np.array_equal(h.x_tr, self.x_tr) and np.array_equal(h.y_tr, self.y_tr) and np.array_equal(h.x_va, self.x_va)
              and np.array_equal(h.y_va, self.y_va) and np.array_equal(h.val_idx, self.val_idx)
              and np.array_equal(h.train_idx, self.train_idx)
              and ((h.cat_ind is None and self.cat_ind is None) or np.array_equal(h.cat_ind, self.cat_ind)))
        del h
        return bool(ok)


# ───────────────────────── fit ─────────────────────────
def fit(rep: dict, h: K5Hazir, seed: int, mods: dict):
    """Dönüş: (model, bi | None)."""
    train_model, *_ = ortak.repo()
    proc, c = rep["prosedur"], rep["c"]
    if proc == "plain":
        return train_model(seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, c), 0), None
    if proc == "es":
        m, bi, *_ = co.es_egit(seed, h, hpo_kos.config_kur(h, c), h.x_tr, h.y_tr, h.val_idx, h.train_idx)
        return m, bi
    if proc == "h01-es":
        m, bi, _, _ = mods["h01"].es_fit(h)
        return m, bi
    if proc == "probst-t7":
        cfg = ortak.default_config(h)
        cfg.update({f"model__{k}": v for k, v in mods["h05"].PROBST_T7.items()})
        return train_model(seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0), None
    if proc in ("ordinal", "hist_ohe", "hist_ordinal", "yerel"):   # h11-kodlama/kodlama_kos.py ile birebir
        kat = h.cat_ind
        base_cfg = hpo_kos.config_kur(h, c)
        cfgs = {"ordinal": {**base_cfg, "one_hot_encoder": False},
                "hist_ohe": {**base_cfg, "model__tree_method": "hist"},
                "hist_ordinal": {**base_cfg, "model__tree_method": "hist", "one_hot_encoder": False},
                "yerel": {**base_cfg, "model__tree_method": "hist", "one_hot_encoder": False, "model__enable_categorical": True,
                          "model__feature_types": ["c" if b else "q" for b in kat]}}
        return train_model(seed, h.x_tr, h.y_tr, kat, cfgs[proc], 0), None
    raise SystemExit(f"HATA: bilinmeyen prosedür {proc}")


def tahmin(model, x, regression: bool):
    yh = np.asarray(model.predict(x)).reshape(-1)
    p1 = None if regression else model.predict_proba(x)[:, 1].astype(np.float64)
    return yh, p1


def gunluk_oku():
    if not GUNLUK.exists():
        return []
    out = []
    for ln in GUNLUK.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            p = ln.split("\t")
            out.append({"zaman": p[0], "set": p[1], "seed": int(p[2]), "cagiran": p[3] if len(p) > 3 else ""})
    return out


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


# ───────────────────────── ana ─────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-val", action="store_true", help="kilitsiz: test=None; test yolu val üzerinde")
    p.add_argument("--kayit-sahte", action="store_true", help="YALNIZ SCRATCH: eğitimsiz; test := kayıtlı val")
    p.add_argument("--setler", default="all")
    p.add_argument("--kollar", default="all", help="virgüllü refit-listesi kol adları ya da 'all'")
    p.add_argument("--ikinci-acilis-beyanli", action="store_true",
                   help="bu seed için günlükte önceden satır varsa bile koş (makalede ikinci açılış beyanı zorunlu)")
    a = p.parse_args()
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    mod = "sahte" if a.kayit_sahte else ("kuru" if a.dry_val else "test")
    on = {"test": "test_", "kuru": "kuru_", "sahte": "test_"}[mod]
    setler = SETLER if a.setler == "all" else [s.strip() for s in a.setler.split(",") if s.strip()]
    kollar = None if a.kollar == "all" else [k.strip() for k in a.kollar.split(",") if k.strip()]
    for s in setler:
        assert s in SETLER, s
    gt_dogrula()

    # ── kilit korumaları ──
    if mod == "test":
        cfgp = rd / "config.json"
        cj = jl(cfgp) if cfgp.exists() else {}
        if not (cj.get("kuyruk") == "k5" and cj.get("varyant") == "k5-test" and str(cj.get("seed")) == str(a.seed)):
            raise SystemExit("HATA: TEST modu yalnız kuyruk 'k5' / varyant 'k5-test' altında (kosum.py RUN_DIR) çalışır. "
                             "Duman için --dry-val kullan.")
        if a.setler != "all" or a.kollar != "all":
            raise SystemExit("HATA: TEST modunda alt küme yasak (seed başına tek oturum, bütün setler ve kollar)")
        onceki = [g for g in gunluk_oku() if g["seed"] == a.seed]
        if onceki and not a.ikinci_acilis_beyanli:
            raise SystemExit(f"HATA: seed {a.seed} testi daha önce açılmış ({len(onceki)} günlük satırı) — İKİNCİ AÇILIŞ. "
                             "Yalnız yazar/kullanıcı kararıyla --ikinci-acilis-beyanli; makalede beyan zorunlu.")
    else:
        def _yasak(*_a, **_k):
            raise RuntimeError("K5 kuru/sahte modda test erişimi YASAK")
        veri._test_erisimi_kaydet = _yasak
        if mod == "sahte" and str(out).startswith(str(WS)):
            raise SystemExit("HATA: --kayit-sahte çıktısı WS dışında (scratch) olmalı")
    gunluk_once = len(gunluk_oku())

    S, ENS, den = satirlari_coz(a.seed, None if a.setler == "all" else setler, kollar)
    assert S, "satır yok"
    # ── tekilleştirme: refit listesi anahtarı başına bir fit; grup içi tam aynılık ──
    grup = OrderedDict()
    for r in S:
        grup.setdefault(r["anahtar"], []).append(r)
    tam_esit = all(len({tam_kimlik(x["c"], x["prosedur"], x["anahtar"] if x["c"] is None else "") for x in g}) == 1
                   for g in grup.values())
    numara = {k: i for i, k in enumerate(grup)}
    for r in S:
        r["anahtar_no"] = numara[r["anahtar"]]
    toplam = len(grup)
    tahmin_sn = CARPAN * sum(g[0]["fit_sn_tahmin"] for g in grup.values()) + YUKLEME_SN * len(
        {r["set"] for r in S}) + BASLANGIC_SN
    mods = {"h01": modul("k5_h01_kos", WS / "varyantlar" / "h01-es-lr005" / "kos.py"),
            "h05": modul("k5_h05_kos", WS / "varyantlar" / "h05-probst" / "kos.py")}
    print(f"[k5] mod={mod} seed={a.seed} satır={len(S)} tekil={toplam} h06_ens={len(ENS)} tahmin={tahmin_sn:.0f}s "
          f"anahtar_esit={den['anahtar_esit']} kontrol={den['kontrol_esit']} deneme={den['deneme_esit']} tam_esit={tam_esit}",
          flush=True)
    ortak.progress_yaz(rd, {"adim": 0, "toplam": toplam, "asama": "basladi"})

    sonuc = {}            # anahtar → dict(val, test, agac, fit_sn, val_pred/p1, test_pred/p1)
    test_erisim, hazir_esit, adim = 0, True, 0
    (rd / ("tahmin_test" if mod == "test" else "tahmin_" + mod)).mkdir(exist_ok=True)
    tdir = rd / ("tahmin_test" if mod == "test" else "tahmin_" + mod)
    for j in SETLER:
        anahtarlar = [k for k in grup if grup[k][0]["set"] == j]
        if not anahtarlar:
            continue
        if mod == "sahte":
            for k in anahtarlar:
                v = float(grup[k][0]["val_kayitli"])
                sonuc[k] = {"val": v, "test": v, "agac": grup[k][0]["agac_kayitli"], "fit_sn": 0.0}
            continue
        h = K5Hazir(j, a.seed, test=(mod == "test"))
        test_erisim += int(mod == "test")
        hazir_esit &= h.ortak_ile_esit()
        arr = {"test_idx": h.test_idx, "y_test": h.y_te}
        for k in anahtarlar:
            rep = grup[k][0]
            t0 = time.time()
            m, bi = fit(rep, h, a.seed, mods)
            fs = time.time() - t0
            yv, pv = tahmin(m, h.x_va, h.regression)
            yt, pt = tahmin(m, h.x_te, h.regression)
            del m
            gc.collect()
            sonuc[k] = {"val": h.skor(h.y_va, yv), "test": h.skor(h.y_te, yt), "agac": bi, "fit_sn": fs,
                        "yv": yv, "pv": pv, "yt": yt, "pt": pt}
            no = numara[k]
            arr[f"pred_{no}"] = yt.astype(np.float32) if h.regression else yt.astype(np.int8)
            if pt is not None:
                arr[f"p1_{no}"] = pt.astype(np.float32)
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": j, "rss_mb": int(rss_mb())})
        # H06 ansamblı (topk_kos.py: clf p1 ortalaması ≥ .5; reg tahmin ortalaması; float64, üye sırası)
        for e in [e for e in ENS if e["set"] == j]:
            U = [sonuc[k] for k in e["uyeler"]]
            if h.regression:
                ev, et = np.stack([u["yv"].astype(np.float64) for u in U]).mean(0), np.stack([u["yt"].astype(np.float64) for u in U]).mean(0)
                e["val"], e["test"] = h.skor(h.y_va, ev), h.skor(h.y_te, et)
                arr["h06_ens_pred"] = et.astype(np.float32)
            else:
                pv_, pt_ = np.stack([u["pv"] for u in U]).mean(0), np.stack([u["pt"] for u in U]).mean(0)
                e["val"] = h.skor(h.y_va, (pv_ >= 0.5).astype(np.int64))
                e["test"] = h.skor(h.y_te, (pt_ >= 0.5).astype(np.int64))
                arr["h06_ens_p1"] = pt_.astype(np.float32)
                arr["h06_ens_pred"] = (pt_ >= 0.5).astype(np.int8)
        np.savez_compressed(tdir / f"{j}.npz", **arr)
        for k in anahtarlar:
            for x in ("yv", "pv", "yt", "pt"):
                sonuc[k].pop(x, None)
        del h, arr
        gc.collect()
        print(f"[k5] {j:22s} tekil={len(anahtarlar)} t={time.time()-t_bas:.0f}s rss={rss_mb():.0f}MB", flush=True)
    if mod == "sahte":
        for e in ENS:
            e["val"] = e["test"] = float(e["val_kayitli"])

    # ── satır sonuçları ──
    rows, gecersiz, agac_ok, sonlu_degil = [], 0, True, 0
    for r in S:
        s_ = sonuc[r["anahtar"]]
        esit = repr(float(s_["val"])) == r["val_kayitli"]
        if r["agac_kayitli"] is not None and mod != "sahte":
            agac_ok &= s_["agac"] == r["agac_kayitli"]
        gecersiz += int(not esit)
        tv = s_["test"] if esit else None
        if tv is not None and not np.isfinite(tv):
            sonlu_degil += 1
        rows.append({"mod": mod, "kol": r["kol"], "katman": r["katman"], "ek_d": r["ek_d"], "rol": r["rol"], "seed": r["seed"],
                     "set": r["set"], "n": r["n"], "deneme": r["deneme"], "prosedur": r["prosedur"], "anahtar": r["anahtar"],
                     "anahtar_no": r["anahtar_no"], "config_kaynak": r["config_kaynak"], "val_kayitli": r["val_kayitli"],
                     "val": repr(float(s_["val"])), "val_yeniden_esit": int(esit), "durum": "GEÇERLİ" if esit else "GEÇERSİZ",
                     "test": "" if tv is None else repr(float(tv)), "agac_kayitli": "" if r["agac_kayitli"] is None else r["agac_kayitli"],
                     "agac": "" if s_.get("agac") is None else s_["agac"], "fit_sn": round(s_["fit_sn"], 4),
                     "kayit_kontrol": r["kontrol"]})
    for e in ENS:
        esit = repr(float(e["val"])) == e["val_kayitli"] and all(
            x["val_yeniden_esit"] for x in rows if x["kol"] == "h06-tpe-cs-top5" and x["rol"] == "uye" and x["set"] == e["set"])
        gecersiz += int(not esit)
        rows.append({"mod": mod, "kol": "h06-tpe-cs-top5", "katman": 3, "ek_d": "H06", "rol": "ens", "seed": a.seed,
                     "set": e["set"], "n": 50, "deneme": "ens:" + "/".join(map(str, e["sira"])), "prosedur": "plain×5 ortalama",
                     "anahtar": "|".join(e["uyeler"])[:60] + "…", "anahtar_no": "", "config_kaynak": "h06 meta uye_denemeler",
                     "val_kayitli": e["val_kayitli"], "val": repr(float(e["val"])), "val_yeniden_esit": int(esit),
                     "durum": "GEÇERLİ" if esit else "GEÇERSİZ", "test": repr(float(e["test"])) if esit else "",
                     "agac_kayitli": "", "agac": "", "fit_sn": 0.0, "kayit_kontrol": "h06 metrics val_score + uye1_val"})
    adc = {"test": "test_skorlari.csv", "kuru": "kuru_skorlari.csv", "sahte": "sahte_skorlari.csv"}[mod]
    with open(rd / adc, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ── metrics.json ──
    gun = gunluk_oku()
    if mod == "test":
        cag_ok = all(Path(g["cagiran"]).name == "k5_test_kos.py" for g in gun)
        cift = len({(g["set"], g["seed"]) for g in gun}) == len(gun)
        seedler = {g["seed"] for g in gun}
        gunluk_tutarli = int(cag_ok and cift and len(gun) == 8 * len(seedler) and len(gun) - gunluk_once == 8)
    else:
        gunluk_tutarli = int(len(gun) == gunluk_once == 0)   # kuru/sahte: günlük HİÇ yok olmalı
    n_val = len(rows)
    n_esit = sum(x["val_yeniden_esit"] for x in rows)
    son = OrderedDict()
    son["val_yeniden_esit_oran"] = n_esit / n_val
    son["val_yeniden_esit"] = int(n_esit == n_val)
    son["gecersiz_satir_n"] = gecersiz
    son[f"{'test' if mod != 'kuru' else 'kuru'}_erisim_n"] = test_erisim if mod == "test" else 0
    son["test_erisim_gunluk_tutarli"] = gunluk_tutarli
    son["rss_maks_mb"] = rss_mb()
    son["satir_n"] = len(S)
    son["ens_satir_n"] = len(ENS)
    son["tekil_refit_n"] = toplam
    plan_tekil = len({r["anahtar"] for r in csv.DictReader(open(REFIT, encoding="utf-8")) if int(r["seed"]) == a.seed
                      and (a.setler == "all" or r["set"] in setler) and (not kollar or r["kol"] in kollar)})
    son["tekil_refit_esit"] = int(toplam == plan_tekil and tam_esit)
    son["config_anahtar_esit"] = int(den["anahtar_esit"][0] == den["anahtar_esit"][1])
    son["kayit_tutarli"] = int(den["kontrol_esit"][0] == den["kontrol_esit"][1] and den["deneme_esit"][0] == den["deneme_esit"][1])
    son["agac_esit"] = int(agac_ok)
    son["hazir_esit"] = int(hazir_esit)
    son["test_sonlu_degil_n"] = sonlu_degil
    son["h09_kurtarma_satir_n"] = sum(1 for r in S if r["kol"] == "h09-tpe-cvobj" and r["anahtar"].split("|")[2] == "h09")
    hesap = time.time() - t_bas
    son["maliyet_tahmin_orani"] = float(hesap / tahmin_sn)
    son["egitim_sure_sn"] = round(hesap, 2)
    son["fit_sn_toplam"] = round(float(sum(v["fit_sn"] for v in sonuc.values())), 2)
    # test özetleri (yalnız kolların hepsi mevcutsa; GEÇERSİZ satır özetlere girmez)
    def tv(kol, j, n):
        for x in rows:
            if x["kol"] == kol and x["set"] == j and x["n"] == n and x["rol"] == "secim" and x["test"] != "":
                return float(x["test"])
        return None
    ozet_kol = {"F1@100": (F1, 100), "F1@50": (F1, 50), "F2@100": (F2, 100), "F3@100": (F3, 100), "C": (C_KOL, 1)}
    for ad, (kol, n) in ozet_kol.items():
        for j in SETLER:
            x = tv(kol, j, n)
            if x is not None:
                son[f"{on}score__{j}" + ("" if ad == "F1@100" else f"__{ad}")] = x
    for ad in ("F1@100", "F1@50", "F2@100", "F3@100"):
        kol, n = ozet_kol[ad]
        d = [(tv(kol, j, n), tv(C_KOL, j, 1)) for j in SETLER]
        if all(x is not None and y is not None for x, y in d):
            son[f"{on}G__{ad}"] = float(np.mean([(x - y) / GT[j] for (x, y), j in zip(d, SETLER)]))
    if f"{on}G__F1@100" in son and f"{on}G__F2@100" in son:
        son[f"{on}G__F1@100-F2@100"] = son[f"{on}G__F1@100"] - son[f"{on}G__F2@100"]
    cl = [son.get(f"{on}score__{j}") for j in SETLER if veri.SETLER[j][1] == "clf"]
    rg = [son.get(f"{on}score__{j}") for j in SETLER if veri.SETLER[j][1] == "reg"]
    if cl and all(x is not None for x in cl):
        son[f"{on}score_ort_clf"] = float(np.mean(cl))
    if rg and all(x is not None for x in rg):
        son[f"{on}score_ort_reg"] = float(np.mean(rg))
    son["param_sayisi"] = toplam
    son["cihaz"] = ortak.cihaz()
    son["alt_grup"] = (f"K5 {mod}: seed {a.seed}; {len(S)} refit satırı + {len(ENS)} H06 ansamblı; {toplam} tekil refit; "
                       f"setler={','.join(sorted({r['set'] for r in S}))}")
    meta = {"mod": mod, "seed": a.seed, "setler": setler, "kollar": kollar or "all", "refit_listesi_sha256":
            hashlib.sha256(REFIT.read_bytes()).hexdigest(), "harita_sha256": hashlib.sha256(HARITA.read_bytes()).hexdigest(),
            "h09_kurtarma_sha256": hashlib.sha256(H09K.read_bytes()).hexdigest(),
            "kopru_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "denetim": den,
            "gunluk_satir_once": gunluk_once, "gunluk_satir_sonra": len(gun), "tahmin_sn": tahmin_sn,
            "surum": co.surum_bilgi()}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, dict(son))
    print("[k5] bitti " + json.dumps({k: v for k, v in son.items() if "__" not in k and k != "alt_grup"}, ensure_ascii=False),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
