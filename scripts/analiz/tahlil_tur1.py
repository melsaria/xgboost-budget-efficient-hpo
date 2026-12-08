"""K4c tur-1 tahlili (analiz, mod 2). Yalnız VALIDATION, yeni eğitim yok.

Girdi: runs/*/config.json (kuyruk/varyant/seed ile süzülür), metrics.json, trials.csv, tahmin_val/*.npy,
       sonuclar/hata-analizi-ek/uyum_teshis.csv (H01 keşif değerleri).
Çıktı: sonuclar/tahlil-tur1-ek/*.csv + stdout özet (JSON).

Kartlar: hipotezler/H01.md, H02.md, H03.md (ön-kayıtlı öldürme kuralları, Ek A tanımı).
Çalıştır: python scripts/analiz/tahlil_tur1.py
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
OUT = WS / "sonuclar" / "tahlil-tur1-ek"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
        "cpu_act", "house_sales", "Bike_Sharing_Demand"]
CLF, REG = SETS[:5], SETS[5:]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
H03SETS = KUCUK4 + ["house_sales"]
# H01 Ek A sabit payda g_j (Grinsztajn ham RS400 val boşluğu)
G = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
     "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}
NS = [1, 2, 5, 10, 20, 50, 100]
KOLLAR = ["baseline", "h01-es-lr005", "rs-g", "h02-tpe", "rs-g-valsec", "h03-cvsec"]
RNG_BOOT = np.random.default_rng(12345)
B = 2000
rapor = {}


def yaz(ad, satirlar):
    if not satirlar:
        return
    with open(OUT / ad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)


# ---------------------------------------------------------------- koşumları yükle
R = {}  # (kuyruk_grubu, varyant, seed) -> (run_dir, metrics)
for d in sorted((WS / "runs").iterdir()):
    if not (d / "config.json").exists() or not (d / "metrics.json").exists():
        continue
    c = json.load(open(d / "config.json"))
    k = c.get("kuyruk")
    grp = "tur1" if k in ("tur1", "tur1-v2") else k
    if grp not in ("tur1", "k3-baseline-c"):
        continue
    key = (grp, c["varyant"], int(c["seed"]))
    assert key not in R, f"çift koşum {key}: {R[key][0].name} / {d.name}"
    R[key] = (d, json.load(open(d / "metrics.json")))


def m(v, s, grp="tur1"):
    return R[(grp, v, s)][1]


def rd(v, s, grp="tur1"):
    return R[(grp, v, s)][0]


kapsam = {v: sorted(s for (g, vv, s) in R if g == "tur1" and vv == v) for v in KOLLAR}
rapor["kapsam"] = kapsam
S5, S10 = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]


def gw(mm):
    return float(np.mean([mm[f"val_score__{j}"] / G[j] for j in SETS]))


# ---------------------------------------------------------------- S-denetimleri
# (c) tur1 baseline s0-4 == k3-baseline-c (bit-bit)
bit = []
for s in S5:
    for j in SETS:
        a, b = m("baseline", s)[f"val_score__{j}"], m("baseline", s, "k3-baseline-c")[f"val_score__{j}"]
        bit.append({"seed": s, "set": j, "tur1": repr(a), "k3": repr(b), "esit": int(repr(a) == repr(b))})
yaz("S_baseline_bitbit.csv", bit)
rapor["S_baseline_bitbit"] = f"{sum(r['esit'] for r in bit)}/{len(bit)}"
# val_Gw yeniden hesap (metrik hesabı denetimi)
gw_fark = max(abs(gw(m(v, s)) - m(v, s)["val_Gw"]) for (g, v, s) in R if g == "tur1" and "val_Gw" in R[(g, v, s)][1])
rapor["S_valGw_yeniden_hesap_maxfark"] = gw_fark
# (d) H01 vs keşif (uyum_teshis.csv lr0.05_tamtrain_ES_agacsayisi)
kes = {}
with open(WS / "sonuclar/hata-analizi-ek/uyum_teshis.csv") as f:
    for r in csv.DictReader(f):
        if r["deney"] == "lr0.05_tamtrain_ES_agacsayisi":
            kes[(r["set"], int(r["seed"]))] = (float(r["val"]), int(float(r["agac"])))
kf = []
for s in S5:
    for j in SETS:
        v, a = kes[(j, s)]
        kf.append({"seed": s, "set": j, "kesif_val": v, "h01_val": m("h01-es-lr005", s)[f"val_score__{j}"],
                   "abs_fark": abs(v - m("h01-es-lr005", s)[f"val_score__{j}"]),
                   "kesif_agac": a, "h01_agac": m("h01-es-lr005", s)[f"agac_sayisi__{j}"]})
yaz("S_h01_kesif_esleme.csv", kf)
rapor["S_h01_kesif"] = {"max_abs_fark": max(r["abs_fark"] for r in kf),
                        "agac_farkli_n": sum(r["kesif_agac"] != r["h01_agac"] for r in kf),
                        "not": "uyum_teshis.csv 6 ondalık yazıyor -> |fark|<=5e-7 yuvarlama"}


# ---------------------------------------------------------------- yardımcı istatistik
def eslesik(var, ref, seeds, sets=SETS, anahtar=lambda j: f"val_score__{j}", ref_kol_m=None):
    """D[j][s] = var - ref ham farkı."""
    D = {}
    for j in sets:
        D[j] = np.array([m(var, s)[anahtar(j)] - (ref_kol_m(s, j) if ref_kol_m else m(ref, s)[anahtar(j)])
                         for s in seeds])
    return D


def g_ozet(D, sets=SETS):
    Gj = {j: float(D[j].mean() / G[j]) for j in sets}
    z = np.concatenate([D[j] / G[j] for j in sets])
    w = stats.wilcoxon(z) if np.any(z != 0) else None
    boot = []
    n = len(next(iter(D.values())))
    for _ in range(B):
        boot.append(np.mean([D[j][RNG_BOOT.integers(0, n, n)].mean() / G[j] for j in sets]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"G_ort": float(np.mean(list(Gj.values()))), "G_med": float(np.median(list(Gj.values()))),
            "G_clf": float(np.mean([Gj[j] for j in sets if j in CLF])) if any(j in CLF for j in sets) else None,
            "G_reg": float(np.mean([Gj[j] for j in sets if j in REG])) if any(j in REG for j in sets) else None,
            "GA95": [float(lo), float(hi)], "wilcoxon_n": int(len(z)),
            "wilcoxon_p": float(w.pvalue) if w else 1.0, "pozitif_cift": int((z > 0).sum()),
            "negatif_cift": int((z < 0).sum()), "Gj": Gj}


def seed_test(x):
    x = np.asarray(x)
    return {"ort": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x),
            "t_p": float(stats.ttest_1samp(x, 0).pvalue), "wil_p": float(stats.wilcoxon(x).pvalue),
            "pozitif": int((x > 0).sum())}


# ---------------------------------------------------------------- H01
def h01_blok(seeds):
    D = eslesik("h01-es-lr005", "baseline", seeds)
    o = g_ozet(D)
    dclf = [m("h01-es-lr005", s)["val_score_ort_clf"] - m("baseline", s)["val_score_ort_clf"] for s in seeds]
    dreg = [m("h01-es-lr005", s)["val_score_ort_reg"] - m("baseline", s)["val_score_ort_reg"] for s in seeds]
    dgw = [m("h01-es-lr005", s)["val_Gw"] - m("baseline", s)["val_Gw"] for s in seeds]
    o.update({"d_clf": seed_test(dclf), "d_reg": seed_test(dreg), "d_Gw": seed_test(dgw),
              "set_maks_Delta": {j: float(D[j].mean()) for j in SETS},
              "set_seed_maks_Delta": float(max(D[j].max() for j in SETS)),
              "compas_val_ort": float(np.mean([m("h01-es-lr005", s)["val_score__compas-two-years"] for s in seeds])),
              "pozitif_seed_set": {j: int((D[j] > 0).sum()) for j in SETS}})
    return o, D


h01, D01 = h01_blok(S5)
h01t, D01t = h01_blok(S10)
h01all, _ = h01_blok(S5 + S10)
rapor["H01_s0_4"], rapor["H01_s5_9"], rapor["H01_s0_9"] = h01, h01t, h01all
sat = []
for j in SETS:
    ag = [m("h01-es-lr005", s)[f"agac_sayisi__{j}"] for s in S5 + S10]
    tr_b = np.mean([m("baseline", s)[f"train_score__{j}"] - m("baseline", s)[f"val_score__{j}"] for s in S5])
    tr_h = np.mean([m("h01-es-lr005", s)[f"train_score__{j}"] - m("h01-es-lr005", s)[f"val_score__{j}"] for s in S5])
    fr = np.mean([m("h01-es-lr005", s)[f"fit_sn__{j}"] / m("h01-es-lr005", s)[f"fit_sn_C__{j}"] for s in S5 + S10])
    sat.append({"set": j, "g_j": G[j],
                "Delta_s0_4": h01["set_maks_Delta"][j], "G_j_s0_4": h01["Gj"][j], "poz_s0_4": h01["pozitif_seed_set"][j],
                "Delta_s5_9": h01t["set_maks_Delta"][j], "G_j_s5_9": h01t["Gj"][j], "poz_s5_9": h01t["pozitif_seed_set"][j],
                "kart_beklenen_G_j": {"MagicTelescope": .13, "electricity": .74, "bank-marketing": .74,
                                      "compas-two-years": .52, "eye_movements": .32, "cpu_act": .35,
                                      "house_sales": .74, "Bike_Sharing_Demand": .46}[j],
                "agac_ort": float(np.mean(ag)), "agac_min": int(min(ag)), "agac_maks": int(max(ag)),
                "train_val_acik_C": float(tr_b), "train_val_acik_H01": float(tr_h), "fit_orani_vs_C": float(fr)})
yaz("H01_set_basina.csv", sat)
yaz("H01_seed_basina.csv", [{"seed": s, "blok": "s0-4 (kural)" if s < 5 else "s5-9 (taze, Ek D)",
                             "d_clf": m("h01-es-lr005", s)["val_score_ort_clf"] - m("baseline", s)["val_score_ort_clf"],
                             "d_reg": m("h01-es-lr005", s)["val_score_ort_reg"] - m("baseline", s)["val_score_ort_reg"],
                             "d_Gw": m("h01-es-lr005", s)["val_Gw"] - m("baseline", s)["val_Gw"],
                             "sure_orani_vs_C": m("h01-es-lr005", s)["sure_orani_vs_C"],
                             "egitim_sn_H01": m("h01-es-lr005", s)["egitim_sure_sn"],
                             "egitim_sn_C": m("baseline", s)["egitim_sure_sn"]} for s in S5 + S10])
# keşif yanlılığı: s0-4 ile s5-9 farkı (Welch, seed başına dGw)
a = [m("h01-es-lr005", s)["val_Gw"] - m("baseline", s)["val_Gw"] for s in S5]
b = [m("h01-es-lr005", s)["val_Gw"] - m("baseline", s)["val_Gw"] for s in S10]
rapor["H01_kesif_yanliligi"] = {"dGw_s0_4": float(np.mean(a)), "dGw_s5_9": float(np.mean(b)),
                                "welch_p": float(stats.ttest_ind(a, b, equal_var=False).pvalue)}


# ---------------------------------------------------------------- H02: trials.csv eğrileri
def trials(v, s):
    T = {j: [] for j in SETS}
    with open(rd(v, s) / "trials.csv") as f:
        for r in csv.DictReader(f):
            T[r["set"]].append((int(r["deneme"]), float(r["val"]), float(r["fit_sn"]), float(r["learning_rate"]),
                                int(r["max_depth"]), int(float(r["min_child_weight"]))))
    for j in SETS:
        T[j].sort()
        assert [t[0] for t in T[j]] == list(range(100)), (v, s, j)
    return T


TR = {(v, s): trials(v, s) for v in ("rs-g", "h02-tpe") for s in S5}


def best_curve(T, j):
    return np.maximum.accumulate(np.array([t[1] for t in T[j]]))


# S: metrics @n == trials eğrisi; ilk 10 deneme özdeş
s_kontrol = {"metrik_vs_trials_maxfark": 0.0, "ilk10_val_maxfark": 0.0}
for (v, s), T in TR.items():
    for j in SETS:
        c = best_curve(T, j)
        for n in NS:
            s_kontrol["metrik_vs_trials_maxfark"] = max(s_kontrol["metrik_vs_trials_maxfark"],
                                                        abs(c[n - 1] - m(v, s)[f"val_score__{j}@n{n}"]))
for s in S5:
    for j in SETS:
        a_ = [t[1] for t in TR[("rs-g", s)][j][:10]]
        b_ = [t[1] for t in TR[("h02-tpe", s)][j][:10]]
        s_kontrol["ilk10_val_maxfark"] = max(s_kontrol["ilk10_val_maxfark"], max(abs(x - y) for x, y in zip(a_, b_)))
    # rs-g @n1 = baseline (deneme 0 = C)
s_kontrol["rsg_n1_eq_baseline_maxfark"] = max(abs(m("rs-g", s)[f"val_score__{j}@n1"] - m("baseline", s)[f"val_score__{j}"])
                                             for s in S5 for j in SETS)
s_kontrol["AUBC_yeniden_maxfark"] = max(abs(np.mean([m(v, s)[f"val_Gw@n{n}"] for n in NS]) - m(v, s)["val_AUBC"])
                                        for v in ("rs-g", "h02-tpe") for s in S5)
rapor["S_H02"] = s_kontrol


def Gcurve(v, s, n_list=range(1, 101)):
    """G(n) baseline'a göre, set başına ve ortalama."""
    out = {}
    for j in SETS:
        c = best_curve(TR[(v, s)], j)
        base = m("baseline", s)[f"val_score__{j}"]
        out[j] = np.array([(c[n - 1] - base) / G[j] for n in n_list])
    out["ort"] = np.mean([out[j] for j in SETS], axis=0)
    return out


GC = {(v, s): Gcurve(v, s) for v in ("rs-g", "h02-tpe") for s in S5}
# deneme ekseni tablosu
eg = []
for n in NS:
    for v in ("rs-g", "h02-tpe"):
        x = [GC[(v, s)]["ort"][n - 1] for s in S5]
        eg.append({"kol": v, "n": n, "G_ort": float(np.mean(x)), "G_std": float(np.std(x, ddof=1)),
                   **{f"G_{j}": float(np.mean([GC[(v, s)][j][n - 1] for s in S5])) for j in SETS}})
    d = [GC[("h02-tpe", s)]["ort"][n - 1] - GC[("rs-g", s)]["ort"][n - 1] for s in S5]
    eg.append({"kol": "tpe-rsg", "n": n, "G_ort": float(np.mean(d)), "G_std": float(np.std(d, ddof=1)),
               **{f"G_{j}": float(np.mean([GC[("h02-tpe", s)][j][n - 1] - GC[("rs-g", s)][j][n - 1] for s in S5]))
                  for j in SETS}})
yaz("H02_deneme_ekseni.csv", eg)

# AUBC (metrics) + set başına AUBC farkı / g_j  -> 40 çift Wilcoxon (kural c)
dA = [m("h02-tpe", s)["val_AUBC"] - m("rs-g", s)["val_AUBC"] for s in S5]
d100 = [m("h02-tpe", s)["val_Gw"] - m("rs-g", s)["val_Gw"] for s in S5]
DA = {j: np.array([np.mean([m("h02-tpe", s)[f"val_score__{j}@n{n}"] - m("rs-g", s)[f"val_score__{j}@n{n}"] for n in NS])
                   for s in S5]) for j in SETS}
oA = g_ozet(DA)
D100 = eslesik("h02-tpe", "rs-g", S5)
o100 = g_ozet(D100)
rapor["H02_tpe_vs_rsg"] = {"dAUBC": seed_test(dA), "AUBC_set_Wilcoxon40": {k: oA[k] for k in ("G_ort", "GA95", "wilcoxon_p", "pozitif_cift", "negatif_cift")},
                           "AUBC_Gj": oA["Gj"], "dGw100": seed_test(d100), "Gw100_GA95": o100["GA95"],
                           "Gw100_wil40_p": o100["wilcoxon_p"], "Gj100": o100["Gj"],
                           "d_clf": seed_test([m("h02-tpe", s)["val_score_ort_clf"] - m("rs-g", s)["val_score_ort_clf"] for s in S5]),
                           "d_reg": seed_test([m("h02-tpe", s)["val_score_ort_reg"] - m("rs-g", s)["val_score_ort_reg"] for s in S5])}
for v in ("rs-g", "h02-tpe"):
    Dv = eslesik(v, "baseline", S5)
    ov = g_ozet(Dv)
    rapor[f"H02_{v}_vs_baseline"] = {"G100": ov, "Gn": {n: float(np.mean([m(v, s)[f"val_Gw@n{n}"] - m("baseline", s)["val_Gw"] for s in S5])) for n in NS},
                                     "d_clf": seed_test([m(v, s)["val_score_ort_clf"] - m("baseline", s)["val_score_ort_clf"] for s in S5]),
                                     "d_reg": seed_test([m(v, s)["val_score_ort_reg"] - m("baseline", s)["val_score_ort_reg"] for s in S5]),
                                     "AUBC_G": float(np.mean([m(v, s)["val_AUBC"] - m("baseline", s)["val_Gw"] for s in S5])),
                                     "set_seed_maks_G": float(max((Dv[j] / G[j]).max() for j in SETS)),
                                     "compas_val_maks": float(max(m(v, s)["val_score__compas-two-years"] for s in S5))}
# örneklem verimliliği: TPE'nin rs-g@100 G_ort'una ulaştığı n (seed başına)
ver = []
for s in S5:
    hedef = GC[("rs-g", s)]["ort"][99]
    c = GC[("h02-tpe", s)]["ort"]
    n_ul = int(np.argmax(c >= hedef) + 1) if np.any(c >= hedef) else None
    ver.append({"seed": s, "rsg_G100": float(hedef), "tpe_G100": float(c[99]), "tpe_n_rsg100e_ulasma": n_ul})
yaz("H02_orneklem_verimliligi.csv", ver)
rapor["H02_orneklem_verimliligi"] = ver

# HP davranışı
hp = []
for v in ("rs-g", "h02-tpe"):
    for s in S5:
        T = TR[(v, s)]
        lr = np.array([t[3] for j in SETS for t in T[j][10:]])
        dp = np.array([t[4] for j in SETS for t in T[j][10:]])
        fs = np.array([t[2] for j in SETS for t in T[j][10:]])
        sec_d = [T[j][m(v, s)[f"secilen_deneme__{j}"]][4] for j in SETS]
        hp.append({"kol": v, "seed": s, "lr<1e-3_payi_den10_99": float((lr < 1e-3).mean()),
                   "depth_medyan_den10_99": float(np.median(dp)), "fit_sn_ort_den10_99": float(fs.mean()),
                   "fit_sn_ort_den0_9": float(np.mean([t[2] for j in SETS for t in T[j][:10]])),
                   "secilen_depth_ort": float(np.mean(sec_d)),
                   "secilen_train_val_acik_ort": float(np.mean([m(v, s)[f"train_score__{j}"] - m(v, s)[f"val_score__{j}"] for j in SETS])),
                   "egitim_sure_sn": m(v, s)["egitim_sure_sn"]})
yaz("H02_hp_davranis.csv", hp)

# ---------------------------------------------------------------- H02: duvar-saati (fit_sn birikimi) ekseni
# Her set×seed: rs-g'nin n denemede harcadığı birikimli fit_sn = T_rs(n). TPE'nin birikimli fit_sn ≤ T_rs(n)
# iken ulaştığı en iyi val. Ham ve çekişme-düzeltmeli (özdeş deneme 0-9 süre oranı c ile TPE süresi / c).
duvar = []
Gt = {("ham", n): [] for n in NS}
Gt.update({("duz", n): [] for n in NS})
ntpe = {("ham", n): [] for n in NS}
ntpe.update({("duz", n): [] for n in NS})
cfak = []
for s in S5:
    for mod in ("ham", "duz"):
        per_n = {n: [] for n in NS}
        for j in SETS:
            r_ = TR[("rs-g", s)][j]
            t_ = TR[("h02-tpe", s)][j]
            c = sum(x[2] for x in t_[:10]) / sum(x[2] for x in r_[:10])
            if mod == "ham":
                cfak.append({"seed": s, "set": j, "c_ilk10_tpe_bolu_rsg": c})
            ct = np.cumsum([x[2] for x in t_]) / (c if mod == "duz" else 1.0)
            cr = np.cumsum([x[2] for x in r_])
            bt, br = best_curve(TR[("h02-tpe", s)], j), best_curve(TR[("rs-g", s)], j)
            for n in NS:
                T_ = cr[n - 1]
                k = int(np.searchsorted(ct, T_ + 1e-9, side="right"))  # TPE'de bu sürede biten deneme sayısı
                base = m("baseline", s)[f"val_score__{j}"]
                vt = bt[k - 1] if k > 0 else base
                per_n[n].append(((vt - br[n - 1]) / G[j], k))
                duvar.append({"mod": mod, "seed": s, "set": j, "n_rsg": n, "T_rsg_sn": float(T_), "tpe_deneme_bu_surede": k,
                              "dG_j_tpe_eksi_rsg": float((vt - br[n - 1]) / G[j])})
        for n in NS:
            Gt[(mod, n)].append(float(np.mean([x[0] for x in per_n[n]])))
            ntpe[(mod, n)].append(float(np.mean([x[1] for x in per_n[n]])))
yaz("H02_duvar_saati_ham.csv", duvar)
yaz("H02_cekisme_faktoru.csv", cfak)
dz = []
for mod in ("ham", "duz"):
    for n in NS:
        x = np.array(Gt[(mod, n)])
        dz.append({"mod": mod, "n_rsg(=süre noktası)": n, "dG_ort_tpe_eksi_rsg_ayni_sure": float(x.mean()),
                   "std": float(x.std(ddof=1)), "pozitif_seed": int((x > 0).sum()),
                   "tpe_deneme_ort": float(np.mean(ntpe[(mod, n)])),
                   "t_p": float(stats.ttest_1samp(x, 0).pvalue) if np.any(x != 0) else 1.0})
yaz("H02_duvar_saati_ozet.csv", dz)
rapor["H02_duvar"] = dz
rapor["H02_cekisme_c"] = {"ort": float(np.mean([r["c_ilk10_tpe_bolu_rsg"] for r in cfak])),
                          "min": float(min(r["c_ilk10_tpe_bolu_rsg"] for r in cfak)),
                          "maks": float(max(r["c_ilk10_tpe_bolu_rsg"] for r in cfak))}
# duvar-AUBC: n∈NS süre noktalarında ortalama
for mod in ("ham", "duz"):
    a_ = np.array([np.mean([Gt[(mod, n)][i] for n in NS]) for i in range(5)])
    rapor[f"H02_duvar_AUBC_{mod}"] = seed_test(a_) if np.any(a_ != 0) else {"ort": 0}


# ---------------------------------------------------------------- H02: val-yarılama ile seçim-iyimserliği arındırılmış TPE avantajı (n=50, 5 set)
def b_skor(reg, y, P):
    if reg:
        return 1.0 - np.sum((P - y[None, :]) ** 2, axis=1) / np.sum((y - y.mean()) ** 2)
    return np.mean(P == y[None, :], axis=1)


yar = []
for s in S5:
    for j in H03SETS:
        reg = j in REG
        P = {v: np.load(rd(v, s) / "tahmin_val" / f"{j}.npy").astype(np.float64) for v in ("rs-g", "h02-tpe")}
        y = np.load(rd("rs-g", s) / "tahmin_val" / f"{j}_y.npz")["y_val"].astype(np.float64)
        for v in P:  # tahmin ↔ trials.csv
            assert np.allclose(b_skor(reg, y, P[v]), [t[1] for t in TR[(v, s)][j][:50]], atol=1e-9)
        rng = np.random.default_rng(3000 + s)
        dB, opt = [], {"rs-g": [], "h02-tpe": []}
        for _ in range(200):
            pr = rng.permutation(len(y))
            A, Bb = pr[: len(y) // 2], pr[len(y) // 2:]
            sb = {}
            for v in P:
                sa = b_skor(reg, y[A], P[v][:, A])
                i = int(np.argmax(sa))
                sb[v] = b_skor(reg, y[Bb], P[v][[i]][:, Bb])[0]
                opt[v].append(sa[i] - sb[v])
            dB.append(sb["h02-tpe"] - sb["rs-g"])
        full = (max(t[1] for t in TR[("h02-tpe", s)][j][:50]) - max(t[1] for t in TR[("rs-g", s)][j][:50]))
        yar.append({"seed": s, "set": j, "tam_val_fark@50": full, "B_yari_fark@50": float(np.mean(dB)),
                    "iyimserlik_A_eksi_B_rsg": float(np.mean(opt["rs-g"])),
                    "iyimserlik_A_eksi_B_tpe": float(np.mean(opt["h02-tpe"]))})
yaz("H02_val_yarilama_n50.csv", yar)
rapor["H02_yarilama"] = {
    j: {k: float(np.mean([r[k] for r in yar if r["set"] == j])) for k in
        ("tam_val_fark@50", "B_yari_fark@50", "iyimserlik_A_eksi_B_rsg", "iyimserlik_A_eksi_B_tpe")} for j in H03SETS}
rapor["H02_yarilama_kucuk4_ort"] = {k: float(np.mean([r[k] for r in yar if r["set"] in KUCUK4])) for k in
                                    ("tam_val_fark@50", "B_yari_fark@50", "iyimserlik_A_eksi_B_rsg", "iyimserlik_A_eksi_B_tpe")}
_x = [np.mean([r["B_yari_fark@50"] / G[r["set"]] for r in yar if r["seed"] == s and r["set"] in KUCUK4]) for s in S5]
rapor["H02_yarilama_kucuk4_G_seed"] = seed_test(_x)

# ---------------------------------------------------------------- H03
h3 = []
for s in S5:
    mm, mv = m("h03-cvsec", s), m("rs-g-valsec", s)
    h3.append({"seed": s, "proxy_dB_kucuk4": mm["proxy_dB_kucuk4"], "ayni_secim_orani@n50": mm["ayni_secim_orani"],
               "ayni@n10": mm["ayni_secim_orani@n10"], "ayni@n20": mm["ayni_secim_orani@n20"],
               "mekanik_ihlal_n": mm["mekanik_ihlal_n"], "rsg_yeniden_fit_esit": mm["rsg_yeniden_fit_esit"],
               **{f"proxy_dB__{j}": mm[f"proxy_dB__{j}"] for j in H03SETS},
               **{f"iyimserlik_val__{j}": mm[f"iyimserlik_val__{j}"] for j in H03SETS},
               **{f"spearman__{j}": mm[f"spearman_cv_val__{j}"] for j in H03SETS},
               "d_val_ort_clf3_vs_valsec": mm["val_score_ort_clf"] - mv["val_score_ort_clf"],
               "d_val_ort_h03_vs_valsec": mm["val_score_ort_h03"] - mv["val_score_ort_h03"],
               "egitim_sure_sn": mm["egitim_sure_sn"]})
yaz("H03_seed_basina.csv", h3)
z20 = np.array([r[f"proxy_dB__{j}"] for r in h3 for j in KUCUK4])
boot = [np.mean([np.mean(np.array([r[f"proxy_dB__{j}"] for r in h3])[RNG_BOOT.integers(0, 5, 5)]) for j in KUCUK4]) for _ in range(B)]
rapor["H03"] = {"proxy_kucuk4": seed_test([r["proxy_dB_kucuk4"] for r in h3]),
                "proxy_wil20_p": float(stats.wilcoxon(z20).pvalue), "proxy_20_pozitif": int((z20 > 0).sum()),
                "proxy_GA95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                "proxy_set_ort": {j: float(np.mean([r[f"proxy_dB__{j}"] for r in h3])) for j in H03SETS},
                "proxy_set_pozitif": {j: int(sum(r[f"proxy_dB__{j}"] > 0 for r in h3)) for j in H03SETS},
                "ayni_secim_ort": float(np.mean([r["ayni_secim_orani@n50"] for r in h3])),
                "ayni_n10_ort": float(np.mean([r["ayni@n10"] for r in h3])),
                "ayni_n20_ort": float(np.mean([r["ayni@n20"] for r in h3])),
                "mekanik_ihlal_top": int(sum(r["mekanik_ihlal_n"] for r in h3)),
                "iyimserlik_set_ort": {j: float(np.mean([r[f"iyimserlik_val__{j}"] for r in h3])) for j in H03SETS},
                "spearman_set_ort": {j: float(np.mean([r[f"spearman__{j}"] for r in h3])) for j in H03SETS},
                "d_clf3": seed_test([r["d_val_ort_clf3_vs_valsec"] for r in h3])}

# Bağımsız vekil yeniden hesabı (aynı tanım, farklı RNG: 4000+s, 500 yarılama) — vekilin RNG'ye duyarlılığı
yh = []
for s in S5:
    for j in H03SETS:
        reg = j in REG
        P = np.load(rd("rs-g", s) / "tahmin_val" / f"{j}.npy").astype(np.float64)
        y = np.load(rd("rs-g", s) / "tahmin_val" / f"{j}_y.npz")["y_val"].astype(np.float64)
        c_sel = m("h03-cvsec", s)[f"secilen_deneme__{j}@n50"]
        v_sel = m("rs-g-valsec", s)[f"secilen_deneme__{j}@n50"]
        rng = np.random.default_rng(4000 + s)
        d_, d_full = [], []
        for _ in range(500):
            pr = rng.permutation(len(y))
            A, Bb = pr[: len(y) // 2], pr[len(y) // 2:]
            a_sel = int(np.argmax(b_skor(reg, y[A], P[:, A])))
            sB = b_skor(reg, y[Bb], P[[c_sel, a_sel, v_sel]][:, Bb])
            d_.append(sB[0] - sB[1])
            d_full.append(sB[0] - sB[2])  # tam-val seçilen (B'yi de görmüş, iyimser referans)
        yh.append({"seed": s, "set": j, "proxy_yeniden": float(np.mean(d_)), "proxy_kayitli": m("h03-cvsec", s)[f"proxy_dB__{j}"],
                   "cv_eksi_tamval_secilen_B": float(np.mean(d_full)), "ayni_secim": int(c_sel == v_sel)})
yaz("H03_vekil_yeniden.csv", yh)
rapor["H03_vekil_yeniden_kucuk4"] = float(np.mean([r["proxy_yeniden"] for r in yh if r["set"] in KUCUK4]))
rapor["H03_vekil_yeniden_maksfark"] = float(max(abs(r["proxy_yeniden"] - r["proxy_kayitli"]) for r in yh))

# ---------------------------------------------------------------- set başına G_j özet tablosu (tüm kollar, s0-4)
gt = []
for j in SETS:
    row = {"set": j, "g_j": G[j]}
    for v in ("h01-es-lr005", "rs-g", "h02-tpe"):
        Dv = np.array([m(v, s)[f"val_score__{j}"] - m("baseline", s)[f"val_score__{j}"] for s in S5])
        row[f"G_{v}"] = float(Dv.mean() / G[j])
        row[f"G_{v}_seed_min"] = float(Dv.min() / G[j])
        row[f"G_{v}_seed_maks"] = float(Dv.max() / G[j])
    row["G_h01_s5_9"] = h01t["Gj"][j]
    gt.append(row)
yaz("G_set_basina_s0_4.csv", gt)

# süre özeti (kol başına, s0-4)
rapor["sure"] = {v: float(np.sum([m(v, s)["egitim_sure_sn"] for s in kapsam[v]])) for v in KOLLAR}
print(json.dumps(rapor, indent=1, ensure_ascii=False, default=float))
json.dump(rapor, open(OUT / "rapor.json", "w"), indent=1, ensure_ascii=False, default=float)


# ---------------------------------------------------------------- şekil: deneme ve duvar-saati ekseninde G (seed ort.)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    n = np.arange(1, 101)
    for v, renk in (("rs-g", "tab:blue"), ("h02-tpe", "tab:red")):
        A = np.array([GC[(v, s)]["ort"] for s in S5])
        ax[0].plot(n, A.mean(0), color=renk, label=v)
        ax[0].fill_between(n, A.min(0), A.max(0), color=renk, alpha=.15)
        # duvar-saati: set başına birikimli fit_sn -> ortak ızgara (rs-g toplam süresinin kesri)
        Gt_ = []
        for s in S5:
            row = []
            for j in SETS:
                cr = np.cumsum([x[2] for x in TR[("rs-g", s)][j]])
                ct = np.cumsum([x[2] for x in TR[(v, s)][j]])
                bc = best_curve(TR[(v, s)], j)
                base = m("baseline", s)[f"val_score__{j}"]
                grid = np.linspace(0, cr[-1] * 1.6, 200)
                k = np.searchsorted(ct, grid, side="right")
                row.append(np.where(k > 0, (bc[np.maximum(k - 1, 0)] - base) / G[j], 0.0))
            Gt_.append(np.mean(row, 0))
        Gt_ = np.array(Gt_)
        x = np.linspace(0, 1.6, 200)
        ax[1].plot(x, Gt_.mean(0), color=renk, label=v)
        ax[1].fill_between(x, Gt_.min(0), Gt_.max(0), color=renk, alpha=.15)
    ax[0].plot(n, [np.mean([m("h01-es-lr005", s)["val_Gw"] - m("baseline", s)["val_Gw"] for s in S5])] * 100, "g--", label="h01 (aramasız)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("deneme sayısı n"); ax[0].set_ylabel("G_ort^G (val, baseline=0)")
    ax[0].axhline(1, color="k", lw=.5); ax[0].legend(fontsize=8); ax[0].set_title("deneme ekseni (5 seed, min–maks)")
    ax[1].axhline(1, color="k", lw=.5); ax[1].axvline(1, color="tab:blue", lw=.5, ls=":")
    ax[1].set_xlabel("birikimli fit süresi / rs-g'nin 100 deneme süresi (set×seed başına)"); ax[1].set_title("duvar-saati ekseni")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "H02_butce_egrisi_deneme_duvar.png", dpi=130)
    print("şekil yazıldı")
except ImportError:
    print("matplotlib yok; şekil atlandı")
