"""K4c tur-2 tahlili (analiz, mod 2). Yalnız VALIDATION, yeni eğitim yok, test okunmaz.

Kartlar: hipotezler/H04.md (2x2 ES x örnekleyici), H05.md (Probst T7; 7 set, Bike hariç - kullanıcı kararı),
H06.md (top-5 ortalaması). Ölçüm tanımı: H01 Ek A + H04 "ΔG hesabı" (G^G sabit payda g_j; 40-çift Wilcoxon z=Δ/g_j;
set-katmanlı seed-bootstrap %95, 2000, RNG 12345).

Koşum seçimi (leaderboard.py'nin "en yeni koşum" kuralı KULLANILMAZ): runs/*/config.json (kuyruk, varyant, seed) +
.done (rc==0, metrics_var). Tur-2 kolları yalnız kuyruk ∈ {tur2-v2, tur2-v3}; her (kol, seed) için tam 1 koşum
(assert). tur2 (ilk) kuyruğunun rc=0 s0 koşumları yalnız S-denetiminde (bit-bit = tur2-v2) kullanılır, sayılmaz.
rc=96 koşumları (20261006-093227_h04-tpe-es_s0, 20261006-095027_h05-probst_s0, 20261006-124545_h05-probst_s1)
sonuç kümesine girmez. TEK İSTİSNA (teşhis, karar girdisi değil): 093227_h04-tpe-es_s0'ın tam-train aşaması bitmiş
trials.csv'si yalnız çekişme (paralel 2 vs 1) zaman ölçümü ve determinizm denetimi için okunur.

Çalıştır: python scripts/analiz/tahlil_tur2.py   (~10 s; çıktı sonuclar/tahlil-tur2-ek/)
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
OUT = WS / "sonuclar" / "tahlil-tur2-ek"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
        "cpu_act", "house_sales", "Bike_Sharing_Demand"]
CLF, REG = SETS[:5], SETS[5:]
SET7 = [s for s in SETS if s != "Bike_Sharing_Demand"]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
G = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
     "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}
NS = [1, 2, 5, 10, 20, 50]
S5 = [0, 1, 2, 3, 4]
KOLLAR = ["baseline", "rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "h05-probst", "h06-tpe-cs-top5"]
B = 2000
rapor = {}


def yaz(ad, satirlar):
    if not satirlar:
        return
    keys = []
    for r in satirlar:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / ad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(satirlar)


def jl(p):
    return json.load(open(p))


# ------------------------------------------------------------------ koşum envanteri
INV = []
for d in sorted((WS / "runs").iterdir()):
    if not (d / "config.json").exists():
        continue
    c = jl(d / "config.json")
    dn = jl(d / ".done") if (d / ".done").exists() else {}
    INV.append({"run": d.name, "dir": d, "kuyruk": c.get("kuyruk"), "varyant": c["varyant"], "seed": int(c["seed"]),
                "rc": dn.get("rc"), "metrics_var": bool(dn.get("metrics_var")) and (d / "metrics.json").exists(),
                "sure_sn": dn.get("sure_sn")})


def sec(kuyruklar, varyant, seed):
    c = [r for r in INV if r["kuyruk"] in kuyruklar and r["varyant"] == varyant and r["seed"] == seed
         and r["rc"] == 0 and r["metrics_var"]]
    assert len(c) == 1, f"{varyant} s{seed} {kuyruklar}: {[r['run'] for r in c]}"
    return c[0]


R = {}
for v in KOLLAR:
    for s in S5:
        R[(v, s)] = sec(("tur2-v2", "tur2-v3"), v, s)
M = {k: jl(r["dir"] / "metrics.json") for k, r in R.items()}
T1 = {}
for v, ks in [("baseline", ("tur1", "tur1-v2")), ("h01-es-lr005", ("tur1", "tur1-v2")), ("rs-g", ("tur1", "tur1-v2")),
              ("h02-tpe", ("tur1", "tur1-v2")), ("h03-cvsec", ("tur1", "tur1-v2"))]:
    for s in S5:
        T1[(v, s)] = sec(ks, v, s)
K3 = {s: sec(("k3-baseline-c",), "baseline", s) for s in S5}

secim = [{"kol": v, "seed": s, "run": R[(v, s)]["run"], "kuyruk": R[(v, s)]["kuyruk"], "sure_sn": R[(v, s)]["sure_sn"]}
         for v in KOLLAR for s in S5]
gecersiz = [r["run"] for r in INV if r["kuyruk"] in ("tur2", "tur2-v2", "tur2-v3") and r["rc"] not in (0, None)]
yaz("kosum_secimi.csv", secim)
rapor["gecersiz_rc_sifir_degil"] = gecersiz

# kardeş haritası ile tutarlılık
har = jl(WS / "varyantlar/ortak/kardes_haritasi_tur2.json")["harita"]
har_uyum = []
for v, d in har.items():
    for s, run in d.items():
        if (v, int(s)) in R:
            har_uyum.append({"kol": v, "seed": s, "harita": run, "secilen": R[(v, int(s))]["run"],
                             "esit": int(run == R[(v, int(s))]["run"])})
yaz("S_kardes_haritasi_uyum.csv", har_uyum)
rapor["S_harita_uyum"] = f"{sum(r['esit'] for r in har_uyum)}/{len(har_uyum)}"


def vs(v, s, j, key=None):
    m = M[(v, s)]
    return m[key or f"val_score__{j}"]


# ------------------------------------------------------------------ S-denetimleri
S = {}
# S1: tur2 (ilk) s0 rc=0 koşumları == tur2-v2 s0 (bit-bit, tüm sayısal val_* anahtarları)
s1 = []
for r in INV:
    if r["kuyruk"] == "tur2" and r["rc"] == 0 and r["metrics_var"]:
        a = jl(r["dir"] / "metrics.json")
        b = M[(r["varyant"], r["seed"])]
        ks = [k for k in a if k.startswith("val_") and isinstance(a[k], (int, float))]
        n_es = sum(repr(a[k]) == repr(b.get(k)) for k in ks)
        s1.append({"tur2_run": r["run"], "tur2v2_run": R[(r["varyant"], r["seed"])]["run"], "anahtar_n": len(ks),
                   "bitbit_esit_n": n_es})
yaz("S1_tur2_vs_tur2v2_s0.csv", s1)
S["S1_tur2_ilk_vs_v2"] = [f"{x['tur2_run']}: {x['bitbit_esit_n']}/{x['anahtar_n']}" for x in s1]
# S2: baseline s0-4 == K3 (40/40)
s2 = sum(repr(vs("baseline", s, j)) == repr(jl(K3[s]["dir"] / "metrics.json")[f"val_score__{j}"]) for s in S5 for j in SETS)
S["S2_baseline_vs_K3"] = f"{s2}/40"


def gw(m, sets=SETS, suf=""):
    return float(np.mean([m[f"val_score__{j}{suf}"] / G[j] for j in sets]))


# S3: val_Gw yeniden hesap; HPO kollarında val_Gw_cs@n50 == val_Gw
fark = []
for (v, s), m in M.items():
    if "val_Gw" in m:
        fark.append(abs(gw(m) - m["val_Gw"]))
    if "val_Gw7" in m:
        fark.append(abs(gw(m, SET7) - m["val_Gw7"]))
    if "val_Gw_cs@n50" in m:
        fark.append(abs(m["val_Gw_cs@n50"] - gw(m)))
        for n in NS:
            if f"val_score__MagicTelescope@n{n}" in m:
                fark.append(abs(m[f"val_Gw_cs@n{n}"] - gw(m, SETS, f"@n{n}")))
        if "val_AUBC_cs" in m:
            fark.append(abs(m["val_AUBC_cs"] - np.mean([m[f"val_Gw_cs@n{n}"] for n in NS])))
S["S3_Gw_yeniden_hesap_maxfark"] = float(max(fark))
# S4: n<=10 yapısal eşitlik: tpe-cs == rs-g-cs, h04-tpe-es == rs-g-es; n=1 (RS/TPE, ES yok) == baseline
s4 = {"tpe_vs_rs_n<=10": 0, "tpees_vs_rses_n<=10": 0, "n1_vs_C": 0, "toplam_hucre": 0}
for s in S5:
    for j in SETS:
        for n in (1, 2, 5, 10):
            s4["toplam_hucre"] += 1
            s4["tpe_vs_rs_n<=10"] += int(repr(vs("tpe-cs", s, j, f"val_score__{j}@n{n}")) == repr(vs("rs-g-cs", s, j, f"val_score__{j}@n{n}")))
            s4["tpees_vs_rses_n<=10"] += int(repr(vs("h04-tpe-es", s, j, f"val_score__{j}@n{n}")) == repr(vs("rs-g-es", s, j, f"val_score__{j}@n{n}")))
        s4["n1_vs_C"] += int(repr(vs("tpe-cs", s, j, f"val_score__{j}@n1")) == repr(vs("baseline", s, j)))
S["S4_yapisal_esitlik"] = s4
# S5: mekanik anahtarlar
mek = []
beklenen = {"ilk10_ayni": 1, "tpe_onek_esit": 1, "h03_cv_n10_esit": 1, "h03_secim_n10_esit": 1, "es_val_kesisim_n": 0,
            "cs_mekanik_ihlal_n": 0, "secilen_yeniden_fit_esit": 1, "probst_param_esit": 1, "agac_sayisi_probst": 3342,
            "top1_yeniden_fit_esit": 1, "topk_k": 5, "k3_max_abs_fark": 0, "n_deneme": 50}
for (v, s), m in M.items():
    for k, b in beklenen.items():
        if k in m:
            mek.append({"kol": v, "seed": s, "anahtar": k, "deger": m[k], "beklenen": b, "ok": int(m[k] == b)})
yaz("S5_mekanik_anahtarlar.csv", mek)
S["S5_mekanik"] = f"{sum(r['ok'] for r in mek)}/{len(mek)} ok"


# S6: CS seçiminin bağımsız yeniden hesabı (tpe-cs: h02-tpe trials + cv_skorlari; h04-tpe-es/rs-g-es: kendi trials + cv)
def trials_oku(p, n=50):
    T = {j: [] for j in SETS}
    for r in csv.DictReader(open(p)):
        if int(r["deneme"]) < n:
            T[r["set"]].append(r)
    for j in T:
        T[j].sort(key=lambda r: int(r["deneme"]))
    return T


def cv_oku(p):
    C = {}
    for r in csv.DictReader(open(p)):
        C[(r["set"], int(r["deneme"]))] = float(r["ort"])
    return C


def cs_sec(vals, cvs, j, n):
    """ilk n aday; küçük-4'te CV argmax, diğerlerinde val argmax (eşitlikte ilk)."""
    x = cvs[:n] if j in KUCUK4 else vals[:n]
    return int(np.argmax(x))


HAVUZ = {}  # (kol, s) -> {j: (vals[50], cvs[50] or None, fit_sn[50])}
for s in S5:
    T = trials_oku(T1[("h02-tpe", s)]["dir"] / "trials.csv")
    C = cv_oku(R[("tpe-cs", s)]["dir"] / "cv_skorlari.csv")
    HAVUZ[("tpe-cs", s)] = {j: ([float(r["val"]) for r in T[j]],
                                [C.get((j, i), np.nan) for i in range(50)] if j in KUCUK4 else None,
                                [float(r["fit_sn"]) for r in T[j]],
                                [float(r["learning_rate"]) for r in T[j]],
                                [int(r["max_depth"]) for r in T[j]]) for j in SETS}
    for kol in ("h04-tpe-es", "rs-g-es"):
        T = trials_oku(R[(kol, s)]["dir"] / "trials.csv")
        C = cv_oku(R[(kol, s)]["dir"] / "cv_skorlari.csv")
        HAVUZ[(kol, s)] = {j: ([float(r["val"]) for r in T[j]],
                               [C.get((j, i), np.nan) for i in range(50)] if j in KUCUK4 else None,
                               [float(r["fit_sn"]) for r in T[j]],
                               [float(r["learning_rate"]) for r in T[j]],
                               [int(r["max_depth"]) for r in T[j]],
                               [int(r["agac"]) for r in T[j]]) for j in SETS}
s6 = {"hucre": 0, "esit": 0}
for (kol, s), H in HAVUZ.items():
    for j in SETS:
        vals, cvs = H[j][0], H[j][1]
        for n in NS:
            i = cs_sec(vals, cvs, j, n)
            s6["hucre"] += 1
            s6["esit"] += int(i == M[(kol, s)][f"secilen_deneme__{j}@n{n}"]
                              and repr(vals[i]) == repr(M[(kol, s)][f"val_score__{j}@n{n}"]))
S["S6_CS_yeniden_secim"] = f"{s6['esit']}/{s6['hucre']}"
# S7: h06 üye-1 = tpe-cs seçilmişi (val, 8 set x 5 seed)
s7 = sum(repr(M[("h06-tpe-cs-top5", s)][f"uye1_val__{j}"]) == repr(vs("tpe-cs", s, j)) for s in S5 for j in SETS)
S["S7_h06_uye1_eq_tpecs"] = f"{s7}/40"
# S8: H05 7-set: val_Gw7 yazılı == türetilen (s1-4); s0 8-set koşumda val_Gw == yeniden hesap
s8 = []
for s in S5:
    m = M[("h05-probst", s)]
    s8.append({"seed": s, "run": R[("h05-probst", s)]["run"], "n_set": m.get("n_set"), "Gw7_turetilen": gw(m, SET7),
               "Gw7_yazili": m.get("val_Gw7"), "bitbit": int("val_Gw7" not in m or repr(gw(m, SET7)) == repr(m["val_Gw7"])),
               "Bike_var": int("val_score__Bike_Sharing_Demand" in m)})
yaz("S8_h05_gw7.csv", s8)
S["S8_h05_gw7"] = f"{sum(r['bitbit'] for r in s8)}/5; s0 Bike_var={s8[0]['Bike_var']}"
# S9: determinizm + çekişme: geçersiz paralel-2 h04-tpe-es s0 trials (teşhis) vs geçerli s0
d_bad = WS / "runs/20261006-093227_h04-tpe-es_s0/trials.csv"
d_ok = R[("h04-tpe-es", 0)]["dir"] / "trials.csv"
ra, rb = list(csv.DictReader(open(d_ok))), list(csv.DictReader(open(d_bad)))
S["S9_h04_s0_par2_vs_par1_val_bitbit"] = f"{sum(a['val'] == b['val'] for a, b in zip(ra, rb))}/{len(ra)}"
fa, fb = sum(float(r["fit_sn"]) for r in ra), sum(float(r["fit_sn"]) for r in rb)
rapor["S"] = S

# ------------------------------------------------------------------ istatistik yardımcıları
RNG = np.random.default_rng(12345)


def D_of(var, ref, sets=SETS, key=lambda j: f"val_score__{j}", refkey=None, mref=None):
    D = {}
    for j in sets:
        a = np.array([M[(var, s)][key(j)] for s in S5])
        b = np.array([(mref or M)[(ref, s)][(refkey or key)(j)] for s in S5])
        D[j] = a - b
    return D


def g_ozet(D, sets=SETS):
    Gj = {j: float(D[j].mean() / G[j]) for j in sets}
    z = np.concatenate([D[j] / G[j] for j in sets])
    nz = int(np.sum(z != 0))
    w = stats.wilcoxon(z) if nz > 0 else None
    seedG = [float(np.mean([D[j][i] / G[j] for j in sets])) for i in range(len(S5))]
    boot = [np.mean([D[j][RNG.integers(0, 5, 5)].mean() / G[j] for j in sets]) for _ in range(B)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    clf = [j for j in sets if j in CLF]
    reg = [j for j in sets if j in REG]
    return {"G_ort": float(np.mean(list(Gj.values()))), "G_std_seed": float(np.std(seedG, ddof=1)),
            "G_seed": seedG, "G_med": float(np.median(list(Gj.values()))),
            "GA95": [float(lo), float(hi)], "wilcoxon_n": int(len(z)), "wilcoxon_sifirdisi": nz,
            "wilcoxon_p": float(w.pvalue) if w else 1.0, "pozitif": int((z > 0).sum()), "negatif": int((z < 0).sum()),
            "d_clf": float(np.mean([D[j].mean() for j in clf])) if clf else None,
            "d_reg": float(np.mean([D[j].mean() for j in reg])) if reg else None,
            "d_clf_seed_std": float(np.std([np.mean([D[j][i] for j in clf]) for i in range(5)], ddof=1)) if clf else None,
            "Gj": Gj, "Dj": {j: float(D[j].mean()) for j in sets},
            "Dj_min": {j: float(D[j].min()) for j in sets}, "Dj_max": {j: float(D[j].max()) for j in sets},
            "Dj_pozitif": {j: int((D[j] > 0).sum()) for j in sets}}


def seed_ozet(x):
    x = np.asarray(x, float)
    return {"ort": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x), "pozitif": int((x > 0).sum()),
            "t_p": float(stats.ttest_1samp(x, 0).pvalue) if x.std() > 0 else 1.0}


def kol_Gw(v, s, n=50):
    return M[(v, s)][f"val_Gw_cs@n{n}"] if f"val_Gw_cs@n{n}" in M[(v, s)] else M[(v, s)]["val_Gw"]


# ------------------------------------------------------------------ kol tablosu (8 set; H05 7 set ayrı)
kol_tab = []
for v in KOLLAR:
    if v == "h05-probst":
        continue
    Dc = D_of(v, "baseline") if v != "baseline" else None
    o = g_ozet(Dc) if Dc else None
    clf = [np.mean([vs(v, s, j) for j in CLF]) for s in S5]
    reg = [np.mean([vs(v, s, j) for j in REG]) for s in S5]
    kol_tab.append({"kol": v, "n": 5, "val_score_ort_clf_ort": np.mean(clf), "clf_std": np.std(clf, ddof=1),
                    "val_score_ort_reg_ort": np.mean(reg), "reg_std": np.std(reg, ddof=1),
                    "val_Gw_cs@n50_ort": np.mean([kol_Gw(v, s) for s in S5]),
                    "G_vs_C": o["G_ort"] if o else 0.0, "G_vs_C_std": o["G_std_seed"] if o else 0.0,
                    "G_vs_C_GA_lo": o["GA95"][0] if o else 0.0, "G_vs_C_GA_hi": o["GA95"][1] if o else 0.0,
                    "AUBC_cs_G_vs_C": (np.mean([M[(v, s)]["val_AUBC_cs"] - M[("baseline", s)]["val_Gw"] for s in S5])
                                       if "val_AUBC_cs" in M[(v, 0)] else None),
                    "egitim_sure_sn_ort": np.mean([M[(v, s)].get("egitim_sure_sn", np.nan) for s in S5]),
                    "egitim_sure_sn_std": np.std([M[(v, s)].get("egitim_sure_sn", np.nan) for s in S5], ddof=1)})
yaz("kol_ozet.csv", kol_tab)
rapor["kol_ozet"] = kol_tab

# G(n) eğrisi, 4 HPO kolu
egri = []
for v in ("rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es"):
    for n in NS:
        x = [M[(v, s)][f"val_Gw_cs@n{n}"] - M[("baseline", s)]["val_Gw"] for s in S5]
        xa = [M[(v, s)][f"val_Gw@n{n}"] - M[("baseline", s)]["val_Gw"] for s in S5]
        egri.append({"kol": v, "n": n, "G_cs_ort": np.mean(x), "G_cs_std": np.std(x, ddof=1),
                     "G_valargmax_ort": np.mean(xa)})
yaz("H04_G_egrisi.csv", egri)

# ------------------------------------------------------------------ H04
H4 = {}
kar = {"dG_TPE (h04-tpe-es - tpe-cs)": ("h04-tpe-es", "tpe-cs"),
       "dG_RS (rs-g-es - rs-g-cs)": ("rs-g-es", "rs-g-cs"),
       "ornekleyici_ES (h04-tpe-es - rs-g-es)": ("h04-tpe-es", "rs-g-es"),
       "ornekleyici_ESsiz (tpe-cs - rs-g-cs)": ("tpe-cs", "rs-g-cs")}
Dk = {}
for ad, (a, b) in kar.items():
    Dk[ad] = D_of(a, b)
    H4[ad] = g_ozet(Dk[ad])
# ana etki ve etkileşim (hücre düzeyinde)
Dm = {j: (Dk["dG_TPE (h04-tpe-es - tpe-cs)"][j] + Dk["dG_RS (rs-g-es - rs-g-cs)"][j]) / 2 for j in SETS}
Di = {j: Dk["dG_TPE (h04-tpe-es - tpe-cs)"][j] - Dk["dG_RS (rs-g-es - rs-g-cs)"][j] for j in SETS}
H4["ES_ana_etki"] = g_ozet(Dm)
H4["etkilesim (dG_TPE - dG_RS)"] = g_ozet(Di)
# AUBC_cs farkları
for ad, (a, b) in kar.items():
    H4[ad]["dAUBC_cs"] = seed_ozet([M[(a, s)]["val_AUBC_cs"] - M[(b, s)]["val_AUBC_cs"] for s in S5])
    H4[ad]["dGw_valargmax@50"] = seed_ozet([M[(a, s)]["val_Gw@n50"] - M[(b, s)]["val_Gw@n50"] for s in S5])
    H4[ad]["dG@n"] = {n: float(np.mean([M[(a, s)][f"val_Gw_cs@n{n}"] - M[(b, s)][f"val_Gw_cs@n{n}"] for s in S5])) for n in NS}
# M3 kuralı: val G_cs@50 yüksek RS kolu
H4["M3_rs_kolu"] = {"rs-g-cs": float(np.mean([kol_Gw("rs-g-cs", s) for s in S5])),
                    "rs-g-es": float(np.mean([kol_Gw("rs-g-es", s) for s in S5]))}
# G^RS (payda rs-g-cs@50, ortalamaların oranı)
D_rs = D_of("rs-g-cs", "baseline")
grs = []
for v in ("tpe-cs", "rs-g-es", "h04-tpe-es", "h06-tpe-cs-top5"):
    Dv = D_of(v, "baseline")
    r = {j: float(Dv[j].mean() / D_rs[j].mean()) if D_rs[j].mean() != 0 else np.nan for j in SETS}
    grs.append({"kol": v, **{f"GRS_{j}": r[j] for j in SETS}, "GRS_ort": float(np.nanmean(list(r.values()))),
                "GRS_med": float(np.nanmedian(list(r.values())))})
yaz("G_RS_set_basina.csv", grs)
rapor["G_RS"] = grs
# set başına tablo
sb = []
for j in SETS:
    row = {"set": j, "g_j": G[j]}
    for v in ("rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "h06-tpe-cs-top5"):
        row[f"Gj_{v}"] = float(np.mean([vs(v, s, j) - vs("baseline", s, j) for s in S5]) / G[j])
    row["dTPE_ham"] = H4["dG_TPE (h04-tpe-es - tpe-cs)"]["Dj"][j]
    row["dTPE_pozitif_seed"] = H4["dG_TPE (h04-tpe-es - tpe-cs)"]["Dj_pozitif"][j]
    row["dRS_ham"] = H4["dG_RS (rs-g-es - rs-g-cs)"]["Dj"][j]
    row["dRS_pozitif_seed"] = H4["dG_RS (rs-g-es - rs-g-cs)"]["Dj_pozitif"][j]
    row["Gj_dTPE"] = H4["dG_TPE (h04-tpe-es - tpe-cs)"]["Gj"][j]
    row["Gj_dRS"] = H4["dG_RS (rs-g-es - rs-g-cs)"]["Gj"][j]
    for v in ("tpe-cs", "h04-tpe-es", "rs-g-es"):
        row[f"secilen_agac_{v}"] = (np.mean([M[(v, s)].get(f"agac_secilen__{j}", np.nan) for s in S5]))
        row[f"trainval_acik_{v}"] = float(np.mean([M[(v, s)][f"train_score__{j}"] - vs(v, s, j) for s in S5]))
    sb.append(row)
yaz("H04_set_basina.csv", sb)

# HP davranışı: tavana giden pay, lr<1e-3 payı (deneme 10-49), seçilen lr
hp = []
for kol in ("tpe-cs", "h04-tpe-es", "rs-g-es"):
    for j in SETS:
        lr = np.concatenate([np.array(HAVUZ[(kol, s)][j][3][10:]) for s in S5])
        dep = np.concatenate([np.array(HAVUZ[(kol, s)][j][4][10:]) for s in S5])
        row = {"kol": kol, "set": j, "lr<1e-3_pay_10_49": float(np.mean(lr < 1e-3)), "lr<1e-2_pay_10_49": float(np.mean(lr < 1e-2)),
               "lr_medyan_10_49": float(np.median(lr)), "depth_medyan_10_49": float(np.median(dep)),
               "secilen_lr_medyan": float(np.median([HAVUZ[(kol, s)][j][3][M[(kol, s)][f"secilen_deneme__{j}@n50"]] for s in S5]))}
        if kol != "tpe-cs":
            ag = np.concatenate([np.array(HAVUZ[(kol, s)][j][5]) for s in S5])
            row["es_tavan_payi"] = float(np.mean(ag >= 1000))
            row["agac_medyan"] = float(np.median(ag))
        hp.append(row)
yaz("H04_hp_davranis.csv", hp)
H4["hp_ozet"] = {kol: {"lr<1e-3_pay_10_49": float(np.mean([r["lr<1e-3_pay_10_49"] for r in hp if r["kol"] == kol])),
                       "es_tavan_payi": float(np.mean([M[(kol, s)].get("es_tavan_payi", np.nan) for s in S5])) if kol != "tpe-cs" else None}
                 for kol in ("tpe-cs", "h04-tpe-es", "rs-g-es")}

# ---- maliyet: R (ön-kayıtlı, ham) + çekişme düzeltmesi
mal = []
for s in S5:
    m4, mr = M[("h04-tpe-es", s)], M[("rs-g-es", s)]
    # tpe-cs refit (paralel 1, tur 2) vs aynı konfigürasyonların h02-tpe tur-1 fit_sn (paralel 2) -> c_s
    H = HAVUZ[("tpe-cs", s)]
    fit_t1 = sum(H[j][2][M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"]] for j in SETS)
    c_refit = fit_t1 / M[("tpe-cs", s)]["refit_sn"]
    mal.append({"seed": s, "h04_sure@n50_par1": m4["sure@n50"], "h02tpe_sure@n50_tur1_par2": M[("tpe-cs", s)]["sure_havuz@n50"],
                "R_ham_onkayitli": m4["sure_orani_tpees_vs_tpe"], "c_refit_tpe(fit_tur1/refit_tur2)": c_refit,
                "R_duzeltilmis_c_refit": m4["sure_orani_tpees_vs_tpe"] * c_refit,
                "R_rs_ham": mr["sure_orani_rsges_vs_rsg"],
                "cv_sn_aday_set_h04": m4["cv_sn_aday_set"], "cv_sn_aday_set_tpecs": M[("tpe-cs", s)]["cv_sn_aday_set"],
                "cv_orani_h04/tpecs(par1,ayni_kosul)": m4["cv_sn_aday_set"] / M[("tpe-cs", s)]["cv_sn_aday_set"],
                "egitim_sure_h04": m4["egitim_sure_sn"], "egitim_sure_rsges": mr["egitim_sure_sn"],
                "egitim_sure_tpecs": M[("tpe-cs", s)]["egitim_sure_sn"], "egitim_sure_rsgcs": M[("rs-g-cs", s)]["egitim_sure_sn"]})
yaz("H04_maliyet.csv", mal)
# çekişme faktörü: aynı iş, paralel 2 (tur2 ilk) vs paralel 1 (tur2-v2), s0
cek = []
for v, k in [("rs-g-es", "sure@n50"), ("rs-g-es", "cv_sn_aday_set"), ("tpe-cs", "cv_sn_aday_set"), ("tpe-cs", "refit_sn"),
             ("rs-g-cs", "cv_sn_aday_set"), ("rs-g-cs", "refit_sn"), ("rs-g-es", "refit_sn")]:
    r2 = [r for r in INV if r["kuyruk"] == "tur2" and r["varyant"] == v and r["rc"] == 0][0]
    a = jl(r2["dir"] / "metrics.json")[k]
    cek.append({"is": f"{v}:{k}", "paralel2_tur2": a, "paralel1_tur2v2": M[(v, 0)][k], "c": a / M[(v, 0)][k]})
cek.append({"is": "h04-tpe-es:sum fit_sn (rc=96 teşhis kopyası vs geçerli)", "paralel2_tur2": fb, "paralel1_tur2v2": fa, "c": fb / fa})
yaz("cekisme_faktoru.csv", cek)
H4["maliyet"] = {"R_ham": seed_ozet([r["R_ham_onkayitli"] for r in mal]),
                 "R_duz_c_refit": seed_ozet([r["R_duzeltilmis_c_refit"] for r in mal]),
                 "c_refit": [r["c_refit_tpe(fit_tur1/refit_tur2)"] for r in mal],
                 "R_s0_ayni_kosul_par2": fb / M[("tpe-cs", 0)]["sure_havuz@n50"],
                 "R_rs_ham": seed_ozet([r["R_rs_ham"] for r in mal]),
                 "rs_s0_ayni_kosul_par2": jl([r for r in INV if r["kuyruk"] == "tur2" and r["varyant"] == "rs-g-es" and r["rc"] == 0][0]["dir"] / "metrics.json")["sure_orani_rsges_vs_rsg"],
                 "cv_orani_par1": seed_ozet([r["cv_orani_h04/tpecs(par1,ayni_kosul)"] for r in mal]),
                 "c_tablo": cek}


# ---- süre-eşitlenmiş karşılaştırma (tam-train deneme süresi; CV hariç; set x seed bütçesi)
def best_in_budget(H, j, T):
    cum = np.cumsum(H[j][2])
    n = int(max(1, np.searchsorted(cum, T, side="right")))
    n = min(n, 50)
    i = cs_sec(H[j][0], H[j][1], j, n)
    return H[j][0][i], n


se = []
for duz_ad, cdiv in (("ham", 1.0), ("c_refit", None)):
    for nref in (5, 10, 20, 50):
        z, ns_v, dGs = [], [], []
        for si, s in enumerate(S5):
            c = cdiv if cdiv else mal[si]["c_refit_tpe(fit_tur1/refit_tur2)"]
            Hp, Hv = HAVUZ[("tpe-cs", s)], HAVUZ[("h04-tpe-es", s)]
            dd = []
            for j in SETS:
                T = np.sum(Hp[j][2][:nref]) / c
                vp = Hp[j][0][cs_sec(Hp[j][0], Hp[j][1], j, nref)]
                vv, nv = best_in_budget(Hv, j, T)
                dd.append((vv - vp) / G[j])
                ns_v.append(nv)
            z += dd
            dGs.append(np.mean(dd))
        w = stats.wilcoxon(z) if np.any(np.array(z) != 0) else None
        se.append({"zaman_duzeltme": duz_ad, "butce=tpe-cs_n": nref, "h04_ulasilan_n_ort": float(np.mean(ns_v)),
                   "dG_ort": float(np.mean(dGs)), "dG_std_seed": float(np.std(dGs, ddof=1)),
                   "pozitif_seed": int(np.sum(np.array(dGs) > 0)), "wilcoxon40_p": float(w.pvalue) if w else 1.0})
yaz("H04_sure_esitlenmis.csv", se)
H4["sure_esitlenmis"] = se

# ---- görülmemiş eşikleri (H04)
gor4 = []
for v in ("rs-g-es", "h04-tpe-es", "rs-g-cs", "tpe-cs"):
    o = g_ozet(D_of(v, "baseline"))
    for j in SETS:
        if j != "electricity" and o["Gj"][j] > 1.5:
            gor4.append({"esik": "G_j^G>1.5 (elec hariç)", "kol": v, "set": j, "deger": o["Gj"][j]})
    if o["Dj"]["electricity"] > .025:
        gor4.append({"esik": "ham Δ_elec vs C > .025", "kol": v, "set": "electricity", "deger": o["Dj"]["electricity"]})
    if o["d_clf"] > .036 or o["d_reg"] > .016:
        gor4.append({"esik": "Δclf>.036/Δreg>.016", "kol": v, "set": "-", "deger": f"{o['d_clf']:.4f}/{o['d_reg']:.4f}"})
    cm = max(vs(v, s, "compas-two-years") for s in S5)
    if cm > .72:
        gor4.append({"esik": "compas>.72", "kol": v, "set": "compas", "deger": cm})
for ad in ("dG_TPE (h04-tpe-es - tpe-cs)", "dG_RS (rs-g-es - rs-g-cs)"):
    for j in SETS:
        if H4[ad]["Dj"][j] > .020:
            gor4.append({"esik": "ham Δ (ES kolu - ebeveyn) > .020", "kol": ad, "set": j, "deger": H4[ad]["Dj"][j]})
H4["gorulmemis_asilan"] = gor4
H4["elec_ozet"] = {v: {"Gj_G": float(np.mean([vs(v, s, "electricity") - vs("baseline", s, "electricity") for s in S5]) / G["electricity"]),
                       "ham_D_vs_C": float(np.mean([vs(v, s, "electricity") - vs("baseline", s, "electricity") for s in S5]))}
                   for v in ("rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "h06-tpe-cs-top5")}
H4["compas_max"] = {v: max(vs(v, s, "compas-two-years") for s in S5) for v in ("rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "h06-tpe-cs-top5", "h05-probst")}
rapor["H04"] = H4

# ------------------------------------------------------------------ H05 (7 set, 35 çift)
H5 = {}
D5 = D_of("h05-probst", "baseline", SET7)
H5["vs_C"] = g_ozet(D5, SET7)
H5["seed_G"] = [float(np.mean([D5[j][i] / G[j] for j in SET7])) for i in range(5)]
H5["Gw7_kontrol"] = [M[("h05-probst", s)].get("val_Gw7", gw(M[("h05-probst", s)], SET7)) - gw(M[("baseline", s)], SET7) for s in S5]
# meta-sızıntı alt grupları
H5["altgrup_OpenML100"] = g_ozet({j: D5[j] for j in ("MagicTelescope", "electricity", "bank-marketing")},
                                 ["MagicTelescope", "electricity", "bank-marketing"])
digr = ["compas-two-years", "eye_movements", "cpu_act", "house_sales"]
H5["altgrup_diger4"] = g_ozet({j: D5[j] for j in digr}, digr)
H5["elec_haric"] = g_ozet({j: D5[j] for j in SET7 if j != "electricity"}, [j for j in SET7 if j != "electricity"])
H5["clf5"] = g_ozet({j: D5[j] for j in CLF}, CLF)
H5["reg2"] = g_ozet({j: D5[j] for j in ("cpu_act", "house_sales")}, ["cpu_act", "house_sales"])
# H01 ile (7 set, betimsel)
M1 = {("h01-es-lr005", s): jl(T1[("h01-es-lr005", s)]["dir"] / "metrics.json") for s in S5}
D51 = {j: np.array([M[("h05-probst", s)][f"val_score__{j}"] - M1[("h01-es-lr005", s)][f"val_score__{j}"] for s in S5]) for j in SET7}
H5["vs_H01"] = g_ozet(D51, SET7)
D1c = {j: np.array([M1[("h01-es-lr005", s)][f"val_score__{j}"] - vs("baseline", s, j) for s in S5]) for j in SET7}
H5["H01_vs_C_7set"] = g_ozet(D1c, SET7)
# görülmemiş
g5 = []
if H5["vs_C"]["G_ort"] > 1.0:
    g5.append("G_ort>1.0")
for j in SET7:
    if H5["vs_C"]["Dj"][j] > .025:
        g5.append(f"{j} ham Δ {H5['vs_C']['Dj'][j]:.4f}>.025")
if H5["vs_C"]["d_clf"] > .020:
    g5.append("Δclf>.020")
if H5["vs_C"]["d_reg"] > .016:
    g5.append("Δreg>.016")
if H4["compas_max"]["h05-probst"] > .72:
    g5.append("compas>.72")
H5["gorulmemis_asilan"] = g5
# maliyet, aşırı uyum
H5["fit_sn_set_ort"] = {j: float(np.mean([M[("h05-probst", s)][f"fit_sn__{j}"] for s in S5])) for j in SET7}
H5["fit_orani_vs_C"] = {j: float(np.mean([M[("h05-probst", s)][f"fit_sn__{j}"] for s in S5]) /
                              np.mean([M[("baseline", s)][f"fit_sn__{j}"] for s in S5])) for j in SET7}
H5["egitim_sure_sn"] = seed_ozet([M[("h05-probst", s)]["egitim_sure_sn"] for s in S5])
s5r = []
for j in SET7:
    s5r.append({"set": j, "g_j": G[j], "D_ham_ort": H5["vs_C"]["Dj"][j], "D_min": H5["vs_C"]["Dj_min"][j],
                "D_max": H5["vs_C"]["Dj_max"][j], "pozitif_seed": H5["vs_C"]["Dj_pozitif"][j], "G_j": H5["vs_C"]["Gj"][j],
                "G_RS_j": float(D5[j].mean() / D_rs[j].mean()),
                "D_vs_H01": float(D51[j].mean()),
                "trainval_acik_h05": float(np.mean([M[("h05-probst", s)][f"train_score__{j}"] - vs("h05-probst", s, j) for s in S5])),
                "trainval_acik_C": float(np.mean([M[("baseline", s)][f"train_score__{j}"] - vs("baseline", s, j) for s in S5])),
                "fit_sn_h05": H5["fit_sn_set_ort"][j], "fit_orani_vs_C": H5["fit_orani_vs_C"][j]})
s5r.append({"set": "Bike_Sharing_Demand", "g_j": G["Bike_Sharing_Demand"], "D_ham_ort": "uygulanamadı (>2 GB; kullanıcı kararı)"})
yaz("H05_set_basina.csv", s5r)
yaz("H05_seed_basina.csv", [{"seed": s, "run": R[("h05-probst", s)]["run"], "G7_s": H5["seed_G"][i],
                              "d_clf": float(np.mean([D5[j][i] for j in CLF])),
                              "d_reg7": float(np.mean([D5[j][i] for j in ("cpu_act", "house_sales")]))}
                             for i, s in enumerate(S5)])
rapor["H05"] = H5

# ------------------------------------------------------------------ H06
H6 = {}
D6 = D_of("h06-tpe-cs-top5", "tpe-cs")
H6["vs_tpecs"] = g_ozet(D6)
H6["bitbit_ayni_hucre"] = int(sum(repr(vs("h06-tpe-cs-top5", s, j)) == repr(vs("tpe-cs", s, j)) for s in S5 for j in SETS))
H6["kucuk3_eye_compas_bank"] = g_ozet({j: D6[j] for j in ("eye_movements", "compas-two-years", "bank-marketing")},
                                      ["eye_movements", "compas-two-years", "bank-marketing"])
dig5 = [j for j in SETS if j not in ("eye_movements", "compas-two-years", "bank-marketing")]
H6["diger5"] = g_ozet({j: D6[j] for j in dig5}, dig5)
H6["uyusmazlik"] = {j: float(np.mean([M[("h06-tpe-cs-top5", s)][f"uye_uyusmazlik__{j}"] for s in S5])) for j in SETS}
H6["egitim_sure_sn"] = seed_ozet([M[("h06-tpe-cs-top5", s)]["egitim_sure_sn"] for s in S5])
g6 = []
if H6["vs_tpecs"]["G_ort"] > .50:
    g6.append("ΔG>.50")
for j in SETS:
    if H6["vs_tpecs"]["Dj"][j] > .020:
        g6.append(f"{j} Δ>.020")
if H4["compas_max"]["h06-tpe-cs-top5"] > .72:
    g6.append("compas>.72")
H6["gorulmemis_asilan"] = g6
yaz("H06_set_basina.csv", [{"set": j, "D_ham_ort": H6["vs_tpecs"]["Dj"][j], "D_min": H6["vs_tpecs"]["Dj_min"][j],
                            "D_max": H6["vs_tpecs"]["Dj_max"][j], "pozitif_seed": H6["vs_tpecs"]["Dj_pozitif"][j],
                            "Gj_dG": H6["vs_tpecs"]["Gj"][j], "uye_uyusmazlik": H6["uyusmazlik"][j]} for j in SETS])
rapor["H06"] = H6


# ------------------------------------------------------------------ kalibrasyon (clf; M7 ikincil, ECE15 + Brier)
def ece15(y, p):
    p = np.clip(p, 0, 1)
    conf = np.where(p >= .5, p, 1 - p)
    pred = (p >= .5).astype(int)
    bins = np.linspace(.5, 1, 16)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        k = (conf > a) & (conf <= b) if a > .5 else (conf >= a) & (conf <= b)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return float(e)


kal = []
for v in ("baseline", "h05-probst", "tpe-cs", "h06-tpe-cs-top5", "h04-tpe-es"):
    for j in CLF:
        ec, br = [], []
        for s in S5:
            f = R[(v, s)]["dir"] / "tahmin_val" / f"{j}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if "p1" not in z.files:
                continue
            y, p = z["y_val"].astype(int), z["p1"].astype(float)
            ec.append(ece15(y, p))
            br.append(float(np.mean((p - y) ** 2)))
        if ec:
            kal.append({"kol": v, "set": j, "n_seed": len(ec), "ECE15_ort": np.mean(ec), "Brier_ort": np.mean(br)})
yaz("kalibrasyon_clf.csv", kal)
rapor["kalibrasyon"] = kal

# ------------------------------------------------------------------ durma kuralı ΔG (val_Gw_cs@n50, aynı seçim kuralı)
rapor["durma"] = {"G_tpe-cs_vs_C": float(np.mean([kol_Gw("tpe-cs", s) - M[("baseline", s)]["val_Gw"] for s in S5])),
                  "G_h04_vs_C": float(np.mean([kol_Gw("h04-tpe-es", s) - M[("baseline", s)]["val_Gw"] for s in S5])),
                  "G_h06_vs_C": float(np.mean([kol_Gw("h06-tpe-cs-top5", s) - M[("baseline", s)]["val_Gw"] for s in S5])),
                  "G_tur1_h02tpe@50_valargmax": float(np.mean([jl(T1[("h02-tpe", s)]["dir"] / "metrics.json")["val_Gw@n50"]
                                                               - M[("baseline", s)]["val_Gw"] for s in S5]))}

# ------------------------------------------------------------------ maliyet (paralel 1, ölçülen) — bütçe
butce = []
for v in KOLLAR:
    e = [M[(v, s)].get("egitim_sure_sn", np.nan) for s in S5]
    dsure = [R[(v, s)]["sure_sn"] for s in S5]
    butce.append({"kol": v, "egitim_sure_sn_ort": np.nanmean(e), "done_sure_sn_ort": np.mean(dsure),
                  "done_sure_sn_toplam_5seed": np.sum(dsure), "kuyruklar": ",".join(sorted({R[(v, s)]['kuyruk'] for s in S5}))})
# deneme başı tam-train (paralel 1): h04 trials fit_sn, rs-g-es trials fit_sn; TPE ES'siz (tur1 par2 / c_refit)
per = {"h04-tpe-es_s/set-deneme_par1": float(np.mean([M[("h04-tpe-es", s)]["sure@n50"] / 400 for s in S5])),
       "rs-g-es_s/set-deneme_par1": float(np.mean([M[("rs-g-es", s)]["sure@n50"] / 400 for s in S5])),
       "tpe(ESsiz)_s/set-deneme_tur1par2": float(np.mean([M[("tpe-cs", s)]["sure_havuz@n50"] / 400 for s in S5])),
       "tpe(ESsiz)_s/set-deneme_par1_tahmini(/c_refit)": float(np.mean([M[("tpe-cs", s)]["sure_havuz@n50"] / 400 / mal[i]["c_refit_tpe(fit_tur1/refit_tur2)"] for i, s in enumerate(S5)])),
       "rs-g(ESsiz)_s/set-deneme_tur1par2": float(np.mean([M[("rs-g-cs", s)]["sure_havuz@n50"] / 400 for s in S5])),
       "cv_sn_aday_set_tpecs_par1": float(np.mean([M[("tpe-cs", s)]["cv_sn_aday_set"] for s in S5])),
       "cv_sn_aday_set_rsgcs_par1": float(np.mean([M[("rs-g-cs", s)]["cv_sn_aday_set"] for s in S5])),
       "cv_sn_aday_set_h04_par1": float(np.mean([M[("h04-tpe-es", s)]["cv_sn_aday_set"] for s in S5])),
       "cv_sn_aday_set_rsges_par1": float(np.mean([M[("rs-g-es", s)]["cv_sn_aday_set"] for s in S5]))}
yaz("butce_birim_maliyet.csv", butce + [{"kol": k, "egitim_sure_sn_ort": v} for k, v in per.items()])
rapor["butce"] = {"kol": butce, "birim": per}

# ------------------------------------------------------------------ leaderboard.py ile tutarlılık (scratch'e yazdırılır)
LB = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if LB:
    lbpy = WS.parents[1] / "araclar/leaderboard.py"
    subprocess.run([sys.executable, str(lbpy), "--kok", str(WS), "--metrik", "val_score_ort_clf", "--yon", "max",
                    "--csv", str(LB / "lb.csv"), "--md", str(LB / "lb.md")], check=True, capture_output=True)
    lb = {}
    for r in csv.DictReader(open(LB / "lb.csv")):
        if "val_score_ort_clf" in r and r["val_score_ort_clf"] not in ("", None):
            lb.setdefault(r["varyant"], {})[r["seed"]] = (r["run_id"], float(r["val_score_ort_clf"]))
    tut = []
    for v in KOLLAR:
        lbs = lb.get(v, {})
        for s in S5:
            run, val = lbs.get(str(s), (None, None))
            tut.append({"kol": v, "seed": s, "lb_run(en_yeni)": run, "bizim_run": R[(v, s)]["run"],
                        "ayni_run": int(run == R[(v, s)]["run"]),
                        "lb_val": val, "bizim_val": M[(v, s)]["val_score_ort_clf"],
                        "deger_esit": int(val is not None and repr(val) == repr(M[(v, s)]["val_score_ort_clf"]))})
        extra = sorted(set(lbs) - {str(s) for s in S5})
        if extra:
            tut.append({"kol": v, "seed": "+" + ",".join(extra), "lb_run(en_yeni)": "leaderboard ek seed'leri (taze s5-9)",
                        "ayni_run": 0})
    yaz("leaderboard_tutarlilik.csv", tut)
    lbm = {}
    for line in open(LB / "lb.md"):
        p = [x.strip() for x in line.split("|")]
        if len(p) > 8 and p[2] in KOLLAR:
            lbm[p[2]] = {"n": p[3], "ort": p[4], "fark_vs_baseline": p[6], "p": p[7]}
    rapor["leaderboard_tutarlilik"] = {"run_ayni": f"{sum(r.get('ayni_run', 0) for r in tut if isinstance(r['seed'], int))}/35",
                                       "deger_esit": f"{sum(r.get('deger_esit', 0) for r in tut if isinstance(r['seed'], int))}/35",
                                       "lb_md_satirlari": lbm}


def temiz(o):
    if isinstance(o, dict):
        return {str(k): temiz(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [temiz(x) for x in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(temiz(rapor), open(OUT / "rapor.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(temiz({k: rapor[k] for k in ("S", "durma")}), indent=1, ensure_ascii=False))


# ------------------------------------------------------------------ EK: H04 mekanizma teşhisi (eğitimsiz)
# (a) Aynı RS konfigürasyonu (L_s deneme 1-49) ES'siz (tur-1 rs-g trials) vs ES+refit (rs-g-es trials): eşleştirilmiş val farkı.
#     agac==1000 (ES tavana gitti) ise refit = ES'siz model olmalı (bit-bit) -> ES uygulamasının S-denetimi.
mek_rows, s10 = [], {"tavan_hucre": 0, "tavan_bitbit": 0}
for s in S5:
    Tr = trials_oku(T1[("rs-g", s)]["dir"] / "trials.csv")
    for j in SETS:
        H = HAVUZ[("rs-g-es", s)][j]
        for i in range(1, 50):
            v0, v1, ag, lr = float(Tr[j][i]["val"]), H[0][i], H[5][i], H[3][i]
            assert abs(float(Tr[j][i]["learning_rate"]) - lr) < 1e-12
            if ag >= 1000:
                s10["tavan_hucre"] += 1
                s10["tavan_bitbit"] += int(repr(v0) == repr(v1))
            mek_rows.append({"seed": s, "set": j, "deneme": i, "lr": lr, "agac_es": ag, "val_essiz": v0, "val_es": v1,
                             "d": v1 - v0})
rapor["S"]["S10_ES_tavan_refit_bitbit"] = f"{s10['tavan_bitbit']}/{s10['tavan_hucre']}"
ozet_mek = []
for j in SETS:
    x = [r for r in mek_rows if r["set"] == j and r["agac_es"] < 1000]
    xh = [r for r in x if r["lr"] >= 0.03]
    ozet_mek.append({"set": j, "kesilen_n": len(x), "kesilen_pay": len(x) / (49 * 5),
                     "d_ort_kesilen": float(np.mean([r["d"] for r in x])) if x else None,
                     "d_negatif_pay_kesilen": float(np.mean([r["d"] < 0 for r in x])) if x else None,
                     "d_ort_kesilen_lr>=.03": float(np.mean([r["d"] for r in xh])) if xh else None,
                     "d_ort_kesilen_lr>=.03_/g_j": float(np.mean([r["d"] for r in xh]) / G[j]) if xh else None,
                     "n_lr>=.03": len(xh),
                     "en_iyi5_essiz_ort_val": float(np.mean([np.mean(sorted([r["val_essiz"] for r in mek_rows if r["set"] == j and r["seed"] == s])[-5:]) for s in S5])),
                     "en_iyi5_es_ort_val": float(np.mean([np.mean(sorted([r["val_es"] for r in mek_rows if r["set"] == j and r["seed"] == s])[-5:]) for s in S5]))})
yaz("H04_mekanizma_ayni_konfig_RS.csv", ozet_mek)
rapor["H04"]["mekanizma_ayni_konfig_RS"] = ozet_mek
# (b) Seçilen konfigürasyonun etkin kapasitesi lr x ağaç: tpe-cs (ağaç 1000 sabit; deneme 0 = C: 0.3x100) vs h04-tpe-es (ES ağacı)
kap = []
for j in SETS:
    a = [HAVUZ[("tpe-cs", s)][j][3][M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"]] *
         (100 if M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"] == 0 else 1000) for s in S5]
    b = [HAVUZ[("h04-tpe-es", s)][j][3][M[("h04-tpe-es", s)][f"secilen_deneme__{j}@n50"]] *
         HAVUZ[("h04-tpe-es", s)][j][5][M[("h04-tpe-es", s)][f"secilen_deneme__{j}@n50"]] for s in S5]
    kap.append({"set": j, "lrXagac_med_tpe-cs": float(np.median(a)), "lrXagac_med_h04": float(np.median(b)),
                "h04_kucuk_seed_n": int(sum(y < x for x, y in zip(a, b)))})
yaz("H04_secilen_kapasite.csv", kap)
rapor["H04"]["secilen_kapasite"] = kap
json.dump(temiz(rapor), open(OUT / "rapor.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(temiz({"S10": rapor["S"]["S10_ES_tavan_refit_bitbit"], "mek": ozet_mek, "kap": kap}), indent=0, ensure_ascii=False))

# ------------------------------------------------------------------ EK: H05 duyarlılık (karar değil; betimsel)
loso = []
for j in SET7:
    ss = [x for x in SET7 if x != j]
    o = g_ozet({x: D5[x] for x in ss}, ss)
    loso.append({"cikarilan_set": j, "G_ort": o["G_ort"], "GA_lo": o["GA95"][0], "GA_hi": o["GA95"][1],
                 "wilcoxon30_p": o["wilcoxon_p"], "TUT_kurali_saglanir": int(o["G_ort"] >= .25 and o["wilcoxon_p"] < .05)})
g7 = H5["vs_C"]["G_ort"]
loso.append({"cikarilan_set": "VARSAYIMSAL Bike dahil (kart öngörüsü Δ −.002…+.006 → G_j −.26…+.79)",
             "G_ort": f"{(7 * g7 - .002 / G['Bike_Sharing_Demand']) / 8:.3f}…{(7 * g7 + .006 / G['Bike_Sharing_Demand']) / 8:.3f}"})
yaz("H05_birini_cikar.csv", loso)
rapor["H05"]["birini_cikar"] = loso
json.dump(temiz(rapor), open(OUT / "rapor.json", "w"), indent=1, ensure_ascii=False)
for r in loso:
    print(r)
