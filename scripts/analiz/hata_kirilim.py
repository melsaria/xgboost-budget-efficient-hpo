"""K3.5 hata kırılımı (S4) — VAL tahminlerinden; K5 sonrası aynı kırılım kazanan kol ve TEST tahminleri için (önce/sonra).

K3.5 (orijinal kullanım; çıktı K3.5 dosyasıyla aynı metrik değerleri — ek metrik satırları hariç):
    python scripts/analiz/hata_kirilim.py --kuyruk k3-baseline-c --karsi-kuyruk k3-baseline-c

K5 sonrası kazanan (yalnız KAYITLI tahminler; yeni fit yok, test kilidi açılmaz):
  val : --kol h08-tpe-llm-n100 --karsi baseline --karsi-kuyruk k3-baseline-c --bayes-out <yol>
        (runs/*_<kol>_s*/tahmin/ ya da tahmin_val/<set>.npz; n_max = 100 seçiminin val tahmini)
  test: --bolum test --kol "h08-tpe-llm-n100 (F1)" --n 100 --karsi "baseline (C)" --karsi-n 1 --bayes-out yok
        (runs/*_k5-test_s*/test_skorlari.csv → anahtar_no → tahmin_test/<set>.npz [pred_<no>, p1_<no>, y_test])
  Test bölümünde veri.load ÇAĞRILMAZ (compas Bayes bloğu X ister → test'te atlanır).

Değişiklik günlüğü (2026-10-07, analiz mod 1 tekrarı): --seedler (vars. 0–4; B10: taze s5–9 karışmasın), --kuyruk /
--karsi-kuyruk (aynı seed'de birden çok koşum → kuyruk süzgeci; yalnız rc = 0 ve tahmin dizini olanlar), tahmin_val dizini,
--bolum test, --bayes-out ('yok' = atla), ek metrikler: ECE15_k5tanim (k5_analiz.py kalibrasyon tanımı, çapraz denetim için),
n_satir. K3.5 metriklerinin hesap kodu değişmedi.
Test kilidi: veri.load(..., test=None); compas Bayes alt sınırı yalnız train+val ile.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import veri  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kol", default="baseline")
ap.add_argument("--karsi", default="baseline-hist", help="aynı split'te tahmin-uyuşmazlığı için ikinci kol")
ap.add_argument("--out", default=str(WS / "sonuclar" / "hata-analizi-kirilim.csv"))
ap.add_argument("--seedler", default="0,1,2,3,4")
ap.add_argument("--kuyruk", default=None, help="val: kolun koşumlarını config.kuyruk ile süz")
ap.add_argument("--karsi-kuyruk", default=None)
ap.add_argument("--bolum", choices=["val", "test"], default="val")
ap.add_argument("--n", type=int, default=100, help="test: kolun n'i (test_skorlari.csv)")
ap.add_argument("--karsi-n", type=int, default=1)
ap.add_argument("--bayes-out", default=str(WS / "sonuclar" / "hata-analizi-ek" / "compas_bayes.csv"), help="'yok' → atla")
a = ap.parse_args()
SEEDLER = [int(x) for x in a.seedler.split(",")]


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def kol_runs(kol, kuyruk):
    out = {}
    for r in sorted(WS.glob(f"runs/*_{kol}_s*")):
        seed = int(r.name.split("_s")[-1])
        if seed not in SEEDLER or not (r / "config.json").exists():
            continue
        if kuyruk is not None and jl(r / "config.json").get("kuyruk") != kuyruk:
            continue
        if (r / ".done").exists() and jl(r / ".done").get("rc") not in (0, None):
            continue
        td = r / "tahmin" if (r / "tahmin").is_dir() else r / "tahmin_val"
        if not td.is_dir():
            continue
        out[seed] = td            # aynı seed'de birden çok uygun koşum → son (sıralı) kazanır (K3.5 davranışı)
    return out


# ------------------------------------------------ tahmin kaynakları: (set, seed) → dict(y, yh, p1, idx)
def val_kaynak(kol, kuyruk):
    R = kol_runs(kol, kuyruk)

    def al(s, seed):
        if seed not in R:
            return None
        z = np.load(R[seed] / f"{s}.npz")
        return {"y": z["y_val"], "yh": z["y_pred"], "p1": z["p1"] if "p1" in z.files else None, "idx": z["val_idx"],
                "kaynak": str(R[seed].parent.name)}
    return al, R


def test_kaynak(kol, n):
    runs = {}
    for d in sorted((WS / "runs").iterdir()):
        if not ((d / "config.json").exists() and (d / ".done").exists()):
            continue
        c, j = jl(d / "config.json"), jl(d / ".done")
        if c.get("kuyruk") == "k5" and c.get("varyant") == "k5-test" and j.get("rc") == 0 and int(c["seed"]) in SEEDLER:
            runs[int(c["seed"])] = d
    no = {}
    for seed, d in runs.items():
        for r in csv.DictReader(open(d / "test_skorlari.csv", encoding="utf-8")):
            if r["kol"] == kol and int(r["n"]) == n and r["rol"] == "secim":
                no[(r["set"], int(r["seed"]))] = (r["anahtar_no"], float(r["test"]))

    def al(s, seed):
        if (s, seed) not in no:
            return None
        k, t_kayit = no[(s, seed)]
        z = np.load(runs[seed] / "tahmin_test" / f"{s}.npz")
        return {"y": z["y_test"], "yh": z[f"pred_{k}"], "p1": z[f"p1_{k}"] if f"p1_{k}" in z.files else None,
                "idx": z["test_idx"], "kaynak": runs[seed].name, "skor_kayitli": t_kayit}
    return al, {k: v / "tahmin_test" for k, v in runs.items()}


if a.bolum == "val":
    KOL, KR = val_kaynak(a.kol, a.kuyruk)
    KARSI, _ = val_kaynak(a.karsi, a.karsi_kuyruk)
    ETIKET = a.kol
else:
    KOL, KR = test_kaynak(a.kol, a.n)
    KARSI, _ = test_kaynak(a.karsi, a.karsi_n)
    ETIKET = f"{a.kol}@{a.n}"
satir = []


def ekle(s, seed, metrik, deger):
    satir.append({"kol": ETIKET, "set": s, "seed": seed, "metrik": metrik, "deger": float(deger)})


def ece(p, y, nb=15):
    conf = np.where(p >= .5, p, 1 - p); pred = (p >= .5).astype(int)
    bins = np.minimum((conf - .5) / .5 * nb, nb - 1e-9).astype(int)
    e = 0.0
    for b in range(nb):
        m = bins == b
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def ece15_k5(y, p):
    """k5_analiz.py (donmuş) kalibrasyon bloğundaki ece15 ile birebir (yalnız çapraz denetim)."""
    p = np.clip(p, 0, 1)
    conf = np.where(p >= .5, p, 1 - p)
    pred = (p >= .5).astype(int)
    bins = np.linspace(.5, 1, 16)
    e = 0.0
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        kk = (conf > lo_) & (conf <= hi_) if lo_ > .5 else (conf >= lo_) & (conf <= hi_)
        if kk.any():
            e += kk.mean() * abs((pred[kk] == y[kk]).mean() - conf[kk].mean())
    return float(e)


for s, (_, gorev) in veri.SETLER.items():
    for seed in SEEDLER:
        z = KOL(s, seed)
        if z is None:
            continue
        y, yh = z["y"], z["yh"]
        ekle(s, seed, "n_satir", len(y))
        zk = KARSI(s, seed)
        if zk is not None:
            assert (zk["idx"] == z["idx"]).all()
            ekle(s, seed, "kol_uyusmazligi_" + ("tahmin_farkli_oran" if gorev == "clf" else "pred_fark_rmse/y_std"),
                 (zk["yh"] != yh).mean() if gorev == "clf" else np.sqrt(np.mean((zk["yh"] - yh) ** 2)) / y.std())
        if gorev == "clf":
            p = z["p1"].astype(float)
            ekle(s, seed, "acc", (yh == y).mean())
            ekle(s, seed, "hata_sinif0(FPR)", (yh[y == 0] != 0).mean())
            ekle(s, seed, "hata_sinif1(FNR)", (yh[y == 1] != 1).mean())
            ekle(s, seed, "tahmin_sinif1_orani", yh.mean())
            ekle(s, seed, "ECE15", ece(p, y))
            ekle(s, seed, "ECE15_k5tanim", ece15_k5(y.astype(int), p))
            ekle(s, seed, "Brier", np.mean((p - y) ** 2))
            ekle(s, seed, "logloss", -np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1))))
            conf = np.maximum(p, 1 - p)
            ekle(s, seed, "ort_guven", conf.mean())
            ekle(s, seed, "asiri_guven(ort_guven-acc)", conf.mean() - (yh == y).mean())
            hi = conf >= .9
            ekle(s, seed, "guven>=0.9_pay", hi.mean())
            ekle(s, seed, "guven>=0.9_acc", (yh[hi] == y[hi]).mean() if hi.any() else np.nan)
            lo = conf < .6
            ekle(s, seed, "guven<0.6_pay", lo.mean())
            ekle(s, seed, "guven<0.6_acc", (yh[lo] == y[lo]).mean() if lo.any() else np.nan)
            ekle(s, seed, "hata_kutlesi_guven>=0.9_payi", ((yh != y) & hi).sum() / max((yh != y).sum(), 1))
            if "skor_kayitli" in z:
                assert abs((yh == y).mean() - z["skor_kayitli"]) < 1e-12, (s, seed, "acc ≠ kayıtlı test")
        else:
            r = yh - y
            sse = np.sum(r ** 2)
            ekle(s, seed, "R2", 1 - sse / np.sum((y - y.mean()) ** 2))
            ekle(s, seed, "RMSE", np.sqrt(np.mean(r ** 2)))
            ekle(s, seed, "MAE", np.mean(np.abs(r)))
            ekle(s, seed, "kalinti_carpiklik", stats.skew(r))
            ekle(s, seed, "kalinti_basiklik(fazla)", stats.kurtosis(r))
            top = np.argsort(-np.abs(r))[: max(1, len(r) // 100)]
            ekle(s, seed, "SSE_payi_en_kotu_%1", np.sum(r[top] ** 2) / sse)
            top5 = np.argsort(-np.abs(r))[: max(1, len(r) // 20)]
            ekle(s, seed, "SSE_payi_en_kotu_%5", np.sum(r[top5] ** 2) / sse)
            q = pd.qcut(pd.Series(y).rank(method="first"), 5, labels=False).to_numpy()
            for b in range(5):
                ekle(s, seed, f"SSE_payi_hedef_q{b+1}", np.sum(r[q == b] ** 2) / sse)
            ekle(s, seed, "negatif_tahmin_orani", (yh < 0).mean())
            if s == "cpu_act":
                m0 = y <= 5
                ekle(s, seed, "cpu_y<=5_pay", m0.mean())
                ekle(s, seed, "cpu_y<=5_SSE_payi", np.sum(r[m0] ** 2) / sse)
            if s == "Bike_Sharing_Demand":
                # log ölçeğinde (RMSLE) — hedef ölçeğinin etkisi: hata kütlesi yüksek sayımlarda mı?
                ekle(s, seed, "RMSLE", np.sqrt(np.mean((np.log1p(np.clip(yh, 0, None)) - np.log1p(y)) ** 2)))
            if "skor_kayitli" in z:
                assert abs((1 - sse / np.sum((y - y.mean()) ** 2)) - z["skor_kayitli"]) < 1e-9, (s, seed, "R2 ≠ kayıtlı test")

# ---------------- compas: yinelenen X / çelişen etiket → Bayes hata alt sınırı (train+val; test YOK) ----------------
cb = []
if a.bolum == "val" and a.bayes_out != "yok":
    for seed in SEEDLER:
        z = KOL("compas-two-years", seed)
        if z is None:
            continue
        Xtr, ytr, Xva, yva, Xte, yte, kat, gorev = veri.load("compas-two-years", seed)
        assert Xte is None
        X = pd.concat([Xtr, Xva]).astype(float); y = pd.concat([ytr, yva]).to_numpy()
        key = pd.util.hash_pandas_object(X, index=False).to_numpy()
        g = pd.DataFrame({"k": key, "y": y}).groupby("k").y.agg(["size", "sum"])
        hata_alt = np.minimum(g["sum"], g["size"] - g["sum"]).sum() / len(y)  # aynı X'te çoğunluk etiketi en iyisi
        dup = g[g["size"] > 1]
        # val satırı bazında: X'i train'de var mı; train-çoğunluk "bakma tablosu" doğruluğu vs model
        ktr = pd.util.hash_pandas_object(Xtr.astype(float), index=False).to_numpy()
        kva = pd.util.hash_pandas_object(Xva.astype(float), index=False).to_numpy()
        gt = pd.DataFrame({"k": ktr, "y": ytr.to_numpy()}).groupby("k").y.agg(["size", "mean"])
        yv, yh = z["y"], z["yh"]
        var = np.isin(kva, gt.index)
        tablo = (gt.loc[kva[var], "mean"].to_numpy() >= 0.5).astype(int)
        # val içi Bayes alt sınırı (val etiketleriyle, iyimser tavan: aynı X içinde çoğunluk)
        gv = pd.DataFrame({"k": kva, "y": yv}).groupby("k").y.agg(["size", "sum"])
        cb.append({"seed": seed, "n_trval": len(y), "tekil_X": len(g), "yinelenen_X_grup": len(dup),
                   "yinelenen_satir_payi": dup["size"].sum() / len(y),
                   "celisen_grup": int(((dup["sum"] > 0) & (dup["sum"] < dup["size"])).sum()),
                   "bayes_hata_alt_sinir_trval": hata_alt, "tavan_acc_trval": 1 - hata_alt,
                   # yinelenen X gruplarında gözlenen indirgenemez hata oranı (plug-in; küçük grupta aşağı yanlı)
                   "hata_orani_yinelenen_X_ici": np.minimum(dup["sum"], dup["size"] - dup["sum"]).sum() / dup["size"].sum(),
                   "hata_orani_grup>=5_ici": (lambda b: np.minimum(b["sum"], b["size"] - b["sum"]).sum() / b["size"].sum())(g[g["size"] >= 5]),
                   "grup>=5_satir_payi": g[g["size"] >= 5]["size"].sum() / len(y),
                   "val_X_trainde_var_payi": var.mean(),
                   "model_acc_val_X_trainde_var": (yh[var] == yv[var]).mean(),
                   "tablo_cogunluk_acc_val_X_trainde_var": (tablo == yv[var]).mean(),
                   "model_acc_val_X_yeni": (yh[~var] == yv[~var]).mean(),
                   "bayes_hata_alt_sinir_val_ici": np.minimum(gv["sum"], gv["size"] - gv["sum"]).sum() / len(yv),
                   "model_acc_val": (yh == yv).mean()})
        for k_, v_ in cb[-1].items():
            if k_ != "seed":
                ekle("compas-two-years", seed, "bayes_" + k_, v_)
    pd.DataFrame(cb).to_csv(a.bayes_out, index=False, float_format="%.5f")

df = pd.DataFrame(satir)
df.insert(1, "bolum", a.bolum)
if a.bolum == "val" and a.kol == "baseline" and a.out.endswith("hata-analizi-kirilim.csv"):
    df = df.drop(columns="bolum")      # K3.5 dosya biçimi korunur
df.to_csv(a.out, index=False, float_format="%.6f")
oz = df.groupby(["set", "metrik"]).deger.agg(["mean", "std"]).reset_index()
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 800)
print(f"kol={ETIKET} bolum={a.bolum} seedler={SEEDLER} kaynak=" + ", ".join(f"s{k}:{v.parent.name if hasattr(v, 'parent') else v}"
                                                                         for k, v in sorted(KR.items())))
print(oz.to_string(float_format=lambda x: f"{x:.4f}"))
