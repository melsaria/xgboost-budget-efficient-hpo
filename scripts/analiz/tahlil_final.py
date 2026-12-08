"""Final turu tahlili (analiz, mod 2 final + K5 hazırlığı). Yalnız VALIDATION; yeni eğitim / yeniden fit YOK;
test okunmaz (veri.load çağrılmaz; data/test_erisim_gunlugu.tsv yalnız varlık için stat edilir).

Kollar (kuyruk `final`, 26/26 rc=0):
  F1 h08-tpe-llm-n100 (boru hattı) · F2 rs-g-es-n100 (M3 referansı) · F3 rs-g-cs-n100 · F4 h11-kodlama · F5 h05-abl-t3.
Ebeveynler: varyantlar/ortak/kardes_haritasi_final.json (tur3 h08-tpe-llm; tur2 rs-g-es, rs-g-cs, baseline, h05-probst);
tpe-cs kardes_haritasi_tur3.json; tur-1 h02-tpe / rs-g / h01 / rs-g-valsec / h03-cvsec tur1_kosum_haritasi.json.

Ölçüm tanımı (SIRALAMA §0): G^G = (1/8) Σ_j ort_s (v − C)/g_j (g_j = Grinsztajn RS400 val boşluğu, sabit).
İkincil G^RS: (a) payda F2 rs-g-es @100 (kendi M3 referansımız, final), (b) payda rs-g-cs @50 (ön-kayıtlı G^RS).
İstatistik: z = Δ/g_j üzerinde 40 çiftlik iki yönlü Wilcoxon + set-katmanlı seed-bootstrap %95 (2000, her karşıtlıkta taze
default_rng(12345)). Seçim kuralı CS (küçük-4 CV argmax, büyük-4 val argmax; eşitlikte ilk).

Çalıştır: python scripts/analiz/tahlil_final.py
Çıktı: sonuclar/final-egri.csv (ANA FİGÜR verisi) + sonuclar/tahlil-final-ek/*.csv + rapor.json.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
OUT = WS / "sonuclar" / "tahlil-final-ek"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
        "cpu_act", "house_sales", "Bike_Sharing_Demand"]
CLF, REG = SETS[:5], SETS[5:]
SET7 = [j for j in SETS if j != "Bike_Sharing_Demand"]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
BUYUK4 = [j for j in SETS if j not in KUCUK4]
H03SET = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act", "house_sales"]
H11SET = ["compas-two-years", "eye_movements", "Bike_Sharing_Demand"]
# val payda (RS400 val boşluğu) ve TEST payda (RS400 test boşluğu; yalnız K5 planı için) — sonuclar/hata-analizi-ek/bosluk.csv
G = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
     "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}
GT = {"MagicTelescope": .00685, "electricity": .00755, "bank-marketing": .00525, "compas-two-years": .01766,
      "eye_movements": .01876, "cpu_act": .00361, "house_sales": .01400, "Bike_Sharing_Demand": .00735}
NS100 = [1, 2, 5, 10, 20, 50, 100]
NS50 = [1, 2, 5, 10, 20, 50]
S5 = [0, 1, 2, 3, 4]
B = 2000
C_TPE, C_RS = 1.42, 1.45   # tur-1 paralel-2 → paralel-1 düzeltmesi (SIRALAMA §6: 2.74/1.93, 1.97/1.36); yalnız betimsel
FK = {"F1": "h08-tpe-llm-n100", "F2": "rs-g-es-n100", "F3": "rs-g-cs-n100", "F4": "h11-kodlama", "F5": "h05-abl-t3"}
UZAY = ["max_depth", "learning_rate", "gamma", "min_child_weight", "subsample", "colsample_bytree", "colsample_bylevel",
        "reg_alpha", "reg_lambda", "transformed_target", "n_estimators"]
rapor = {}


def yaz(ad, satirlar, dizin=OUT):
    if not satirlar:
        return
    keys = []
    for r in satirlar:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(dizin / ad, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(satirlar)


def jl(p):
    return json.load(open(p))


def r4(x, k=4):
    return None if x is None else float(round(float(x), k))


# ================================================================== koşum envanteri ve seçimi
INV = []
for d in sorted((WS / "runs").iterdir()):
    if not (d / "config.json").exists():
        continue
    c = jl(d / "config.json")
    dn = jl(d / ".done") if (d / ".done").exists() else {}
    INV.append({"run": d.name, "dir": d, "kuyruk": c.get("kuyruk"), "varyant": c["varyant"], "seed": int(c["seed"]),
                "rc": dn.get("rc"), "metrics_var": bool(dn.get("metrics_var")) and (d / "metrics.json").exists(),
                "sure_sn": dn.get("sure_sn"), "bitis": dn.get("bitis"), "baslangic": c.get("baslangic")})
BYNAME = {r["run"]: r for r in INV}


def sec(kuyruklar, varyant, seed):
    c = [r for r in INV if r["kuyruk"] in kuyruklar and r["varyant"] == varyant and r["seed"] == seed
         and r["rc"] == 0 and r["metrics_var"]]
    assert len(c) == 1, f"{varyant} s{seed} {kuyruklar}: {[r['run'] for r in c]}"
    return c[0]


R = {}
for k, v in FK.items():
    for s in S5:
        R[(k, s)] = sec(("final",), v, s)
fin_all = [r for r in INV if r["kuyruk"] == "final"]
rapor["final_kosum_n"] = len(fin_all)
rapor["final_rc_sifir_degil"] = [r["run"] for r in fin_all if r["rc"] != 0]
HF = jl(WS / "varyantlar/ortak/kardes_haritasi_final.json")["harita"]
H3 = jl(WS / "varyantlar/ortak/kardes_haritasi_tur3.json")["harita"]
T1H = jl(WS / "varyantlar/ortak/tur1_kosum_haritasi.json")["harita"]
for v in ("h08-tpe-llm", "rs-g-es", "rs-g-cs", "baseline", "h05-probst"):
    for s in S5:
        R[(v, s)] = BYNAME[HF[v][str(s)]]
for s in S5:
    R[("tpe-cs", s)] = BYNAME[H3["tpe-cs"][str(s)]]
    for v in ("h02-tpe", "rs-g", "h01-es-lr005", "rs-g-valsec", "h03-cvsec"):
        R[(v, s)] = BYNAME[T1H[v][str(s)]]
for s in S5:   # tur3 / tur2 kolları (K5 listesi için): rs-dar, tpe-dar, h09, h04, h06
    for v in ("rs-dar", "tpe-dar", "h09-tpe-cvobj"):
        R[(v, s)] = sec(("tur3",), v, s)
    for v in ("h04-tpe-es", "h06-tpe-cs-top5"):
        R[(v, s)] = sec(("tur2-v2", "tur2-v3"), v, s)
M = {k: jl(r["dir"] / "metrics.json") for k, r in R.items()}
MT = {k: jl(r["dir"] / "meta.json") for k, r in R.items() if (r["dir"] / "meta.json").exists()}
yaz("kosum_secimi.csv", [{"kol": k[0], "seed": k[1], "run": r["run"], "kuyruk": r["kuyruk"], "rc": r["rc"],
                          "sure_sn": r["sure_sn"]} for k, r in sorted(R.items(), key=lambda x: (str(x[0][0]), x[0][1]))])


def vC(s, j):
    return M[("baseline", s)][f"val_score__{j}"]


# ================================================================== istatistik yardımcıları
def g_ozet(D, sets=None, payda=G):
    """D: set → np.array(5) ham Δ. G biriminde özet + 40 çift Wilcoxon + set-katmanlı bootstrap."""
    sets = sets or list(D)
    rng = np.random.default_rng(12345)
    Gj = {j: float(D[j].mean() / payda[j]) for j in sets}
    z = np.concatenate([D[j] / payda[j] for j in sets])
    nz = int(np.sum(z != 0))
    w = stats.wilcoxon(z) if nz > 0 else None
    seedG = [float(np.mean([D[j][i] / payda[j] for j in sets])) for i in range(len(next(iter(D.values()))))]
    nn = len(seedG)
    boot = [np.mean([D[j][rng.integers(0, nn, nn)].mean() / payda[j] for j in sets]) for _ in range(B)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    clf = [j for j in sets if j in CLF]
    reg = [j for j in sets if j in REG]
    return {"G_ort": float(np.mean(list(Gj.values()))), "G_std_seed": float(np.std(seedG, ddof=1)), "G_seed": seedG,
            "GA95": [float(lo), float(hi)], "wilcoxon_n": int(len(z)), "sifirdisi": nz,
            "wilcoxon_p": float(w.pvalue) if w else 1.0, "pozitif": int((z > 0).sum()), "negatif": int((z < 0).sum()),
            "d_clf": float(np.mean([D[j].mean() for j in clf])) if clf else None,
            "d_reg": float(np.mean([D[j].mean() for j in reg])) if reg else None,
            "Gj": Gj, "Dj": {j: float(D[j].mean()) for j in sets},
            "Dj_pozitif": {j: int((D[j] > 0).sum()) for j in sets}}


def ks_satir(ad, o, **ek):
    return {"karsitlik": ad, **ek, "G_ort": r4(o["G_ort"]), "G_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]),
            "GA_hi": r4(o["GA95"][1]), "wilcoxon_p": float(f"{o['wilcoxon_p']:.3g}"), "n_cift": o["wilcoxon_n"],
            "sifirdisi": o["sifirdisi"], "pozitif": o["pozitif"], "negatif": o["negatif"],
            "seed_G": " ".join(f"{x:+.3f}" for x in o["G_seed"]), "d_clf": r4(o["d_clf"], 5), "d_reg": r4(o["d_reg"], 5)}


# ================================================================== trials / CV havuzları
def trials_oku(p):
    T = {j: [] for j in SETS}
    for r in csv.DictReader(open(p)):
        if r["set"] in T:
            T[r["set"]].append(r)
    for j in T:
        T[j].sort(key=lambda r: int(r["deneme"]))
    return T


def cv_oku(p):
    C = {}
    for r in csv.DictReader(open(p)):
        C[(r["set"], int(r["deneme"]))] = r
    return C


def argmax_ilk(x):
    return int(np.argmax(np.asarray(x, dtype=np.float64)))


HV = {}
for s in S5:
    for k in ("F1", "F2", "F3"):
        HV[(k, s)] = (trials_oku(R[(k, s)]["dir"] / "trials.csv"), cv_oku(R[(k, s)]["dir"] / "cv_skorlari.csv"))
    for v in ("h08-tpe-llm", "rs-g-es", "h02-tpe", "rs-g", "rs-dar", "tpe-dar", "h04-tpe-es"):
        HV[(v, s)] = (trials_oku(R[(v, s)]["dir"] / "trials.csv"), None)

# Tam eğri (n = 1..100): CS ve val-argmax seçimi, trials + cv_skorlari'dan yeniden hesap
EG = {}   # (kol, secim, s) -> {"sel": {j: [100]}, "val": {j: [100]}, "maliyet": [100] (s, paralel-1 eşdeğeri)}
for s in S5:
    for k in ("F1", "F2", "F3"):
        T, CV = HV[(k, s)]
        duz = C_RS if k == "F3" else 1.0
        for secim in ("cs", "va"):
            sel, val = {}, {}
            for j in SETS:
                vals = [float(r["val"]) for r in T[j]]
                assert len(vals) == 100 and [int(r["deneme"]) for r in T[j]] == list(range(100)), (k, s, j)
                if secim == "cs" and j in KUCUK4 and k == "F3":
                    # F3: CV 0–9 (tur2 kopya) + 50–99 (final); 10–49 aday-başı CV kayıtlı değil, n ∈ {20, 50} seçimleri
                    # H03'ten (tur-1 h03-cvsec; n100_kos.py ile aynı kural): n > 50 → argmax(CV 50..n−1) > cv@50 ise yeni, değilse i50
                    hm = M[("h03-cvsec", s)]
                    i50, b50 = int(hm[f"secilen_deneme__{j}@n50"]), float(hm[f"cv_skor__{j}@n50"])
                    cvx = {i: float(CV[(j, i)]["ort"]) for i in list(range(10)) + list(range(50, 100))}
                    sj = []
                    for n in range(1, 101):
                        if n <= 10:
                            sj.append(argmax_ilk([cvx[i] for i in range(n)]))
                        elif n == 20:
                            sj.append(int(hm[f"secilen_deneme__{j}@n20"]))
                        elif n == 50:
                            sj.append(i50)
                        elif n > 50:
                            yeni = [cvx[i] for i in range(50, n)]
                            jj = argmax_ilk(yeni)
                            sj.append(50 + jj if yeni[jj] > b50 else i50)
                        else:
                            sj.append(-1)
                    sel[j] = sj
                    val[j] = [vals[i] if i >= 0 else np.nan for i in sj]
                    continue
                if secim == "cs" and j in KUCUK4:
                    x = [float(CV[(j, i)]["ort"]) for i in range(100)]
                else:
                    x = vals
                sel[j] = [argmax_ilk(x[:n]) for n in range(1, 101)]
                val[j] = [vals[i] for i in sel[j]]
            mal = np.zeros(100)
            for j in SETS:
                mal += np.cumsum([float(r["fit_sn"]) / duz for r in T[j]])
                if secim == "cs" and j in KUCUK4:
                    # F3 10–49 aday CV süresi kayıtlı değil → tur-2 paralel-1 ölçülmüş birim 3.59 s/aday-set (SIRALAMA §6)
                    mal += np.cumsum([float(CV[(j, i)]["sn"]) if (j, i) in CV else 3.59 for i in range(100)])
            EG[(k, secim, s)] = {"sel": sel, "val": val, "maliyet": mal}
    for k, duz in (("h02-tpe", C_TPE), ("rs-g", C_RS)):
        T = HV[(k, s)][0]
        sel, val = {}, {}
        mal = np.zeros(100)
        for j in SETS:
            vals = [float(r["val"]) for r in T[j]]
            assert len(vals) == 100
            sel[j] = [argmax_ilk(vals[:n]) for n in range(1, 101)]
            val[j] = [vals[i] for i in sel[j]]
            mal += np.cumsum([float(r["fit_sn"]) / duz for r in T[j]])
        EG[(k, "va", s)] = {"sel": sel, "val": val, "maliyet": mal}


def Gs(kol, secim, s, n, sets=SETS):
    e = EG[(kol, secim, s)]
    return float(np.mean([(e["val"][j][n - 1] - vC(s, j)) / G[j] for j in sets]))


def Dmat(kol, secim, n, ref=None, refsec="cs", nref=None, sets=SETS):
    """set → ham Δ (5 seed). ref None → C."""
    D = {}
    for j in sets:
        a = np.array([EG[(kol, secim, s)]["val"][j][n - 1] for s in S5])
        if ref is None:
            b = np.array([vC(s, j) for s in S5])
        else:
            b = np.array([EG[(ref, refsec, s)]["val"][j][(nref or n) - 1] for s in S5])
        D[j] = a - b
    return D


# ================================================================== S-denetimleri
S = {}
Srows = []


def sd(ad, olculen, beklenen, ok, not_=""):
    Srows.append({"denetim": ad, "olculen": olculen, "beklenen": beklenen, "durum": "geçti" if ok else "KALDI", "not": not_})
    S[ad] = {"olculen": olculen, "ok": bool(ok)}


# S1 Gw yeniden hesap
fark = []
for k in ("F1", "F2", "F3"):
    for s in S5:
        m = M[(k, s)]
        for n in NS100:
            fark.append(abs(m[f"val_Gw_cs@n{n}"] - np.mean([m[f"val_score__{j}@n{n}"] / G[j] for j in SETS])))
        fark.append(abs(m["val_AUBC_cs"] - np.mean([m[f"val_Gw_cs@n{n}"] for n in NS50])))
        fark.append(abs(m["val_AUBC_cs100"] - np.mean([m[f"val_Gw_cs@n{n}"] for n in NS100])))
sd("S1 val_Gw_cs@n / AUBC yeniden hesabı (F1–F3)", f"maks |fark| = {max(fark):.2e}", "≈ 0 (kayan nokta)", max(fark) < 1e-9)

# S2 CS ve val-argmax seçiminin bağımsız yeniden hesabı (ızgara)
h = e_ = 0
hv = ev = 0
for k in ("F1", "F2", "F3"):
    for s in S5:
        m = M[(k, s)]
        for j in SETS:
            for n in NS100:
                h += 1
                i = EG[(k, "cs", s)]["sel"][j][n - 1]
                e_ += int(i == m[f"secilen_deneme__{j}@n{n}"] and repr(EG[(k, "cs", s)]["val"][j][n - 1]) == repr(m[f"val_score__{j}@n{n}"]))
        for n in NS100:
            hv += 1
            gv = np.mean([EG[(k, "va", s)]["val"][j][n - 1] / G[j] for j in SETS])
            ev += int(abs(gv - m[f"val_Gw@n{n}"]) < 1e-9)
sd("S2 CS seçimi bağımsız yeniden hesap (deneme no + val; 3 kol × 5 seed × 8 set × 7 n)", f"{e_}/{h}", "tamamı", e_ == h)
sd("S2b val-argmax sütunu (val_Gw@n) yeniden hesap", f"{ev}/{hv}", "tamamı", ev == hv)

# S3 n ≤ 50 = ebeveyn (bağımsız; n50_esit anahtarından ayrı)
par = {"F1": "h08-tpe-llm", "F2": "rs-g-es", "F3": "rs-g-cs"}
h = e_ = 0
for k, p in par.items():
    for s in S5:
        for j in SETS:
            for n in NS50:
                h += 1
                e_ += int(repr(M[(k, s)][f"val_score__{j}@n{n}"]) == repr(M[(p, s)][f"val_score__{j}@n{n}"]) and
                          M[(k, s)][f"secilen_deneme__{j}@n{n}"] == M[(p, s)][f"secilen_deneme__{j}@n{n}"])
sd("S3 n ≤ 50 seçim + val = ebeveyn metrics (F1↔tur3 h08, F2↔tur2 rs-g-es, F3↔tur2 rs-g-cs)", f"{e_}/{h}", "tamamı", e_ == h)

# S4 trials önek eşitliği (HP + val) ebeveyn trials ile
h = e_ = 0
for s in S5:
    for k, p, nmax in (("F1", "h08-tpe-llm", 50), ("F2", "rs-g-es", 50), ("F3", "rs-g", 100)):
        T, Tp = HV[(k, s)][0], HV[(p, s)][0]
        for j in SETS:
            for i in range(nmax):
                h += 1
                a, b = T[j][i], Tp[j][i]
                e_ += int(a["val"] == b["val"] and all(str(a[x]) == str(b[x]) for x in UZAY))
sd("S4 trials önek (HP + val repr): F1 0–49 = tur3 h08, F2 0–49 = tur2 rs-g-es, F3 0–99 = tur-1 rs-g", f"{e_}/{h}", "tamamı", e_ == h)

# S5 F2 deneme 50–99 HP = L_s[50..99] (= tur-1 rs-g deneme 50–99 HP; aynı liste)
h = e_ = 0
for s in S5:
    T, Tr = HV[("F2", s)][0], HV[("rs-g", s)][0]
    for j in SETS:
        for i in range(50, 100):
            h += 1
            e_ += int(all(abs(float(T[j][i][x]) - float(Tr[j][i][x])) < 1e-12 for x in UZAY if x not in ("transformed_target", "n_estimators"))
                      and str(T[j][i]["transformed_target"]) == str(Tr[j][i]["transformed_target"]))
sd("S5 F2 deneme 50–99 HP = L_s[50..99] (tur-1 rs-g ile)", f"{e_}/{h}", "tamamı", e_ == h)

# S6 n = 1: F1, F3 = C (baseline val bit-bit); F2 n = 1 = C + ES (C değil)
e1 = sum(repr(M[(k, s)][f"val_score__{j}@n1"]) == repr(vC(s, j)) for k in ("F1", "F3") for s in S5 for j in SETS)
e2 = sum(repr(M[("F2", s)][f"val_score__{j}@n1"]) == repr(vC(s, j)) for s in S5 for j in SETS)
sd("S6 n = 1 = C (F1, F3) · F2 n = 1 = C+ES", f"{e1}/80 · F2 C'ye eşit {e2}/40", "80/80 · F2 C'den farklı (yapı)", e1 == 80)

# S7 F1 deneme 1–5 = dondurulmuş LLM önerileri
ON = jl(WS / "varyantlar/h08-llm/oneriler.json")
HPALL = ["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "colsample_bylevel", "gamma",
         "reg_alpha", "reg_lambda"]
h = e_ = 0
for s in S5:
    T = HV[("F1", s)][0]
    for j in SETS:
        for i in range(1, 6):
            h += 1
            o = ON[j]["oneriler"][i - 1]
            e_ += int(T[j][i]["kaynak"] == "llm" and all(abs(float(T[j][i][x]) - float(o[x])) < 1e-12 for x in HPALL))
sha_now = hashlib.sha256(open(WS / "varyantlar/h08-llm/oneriler.json", "rb").read()).hexdigest()
sd("S7 F1 deneme 1–5 = oneriler.json (9 HP, kaynak=llm)", f"{e_}/{h}; sha256 {sha_now[:12]}…", "tamamı; 4d2e44e7b1fb…",
   e_ == h and sha_now.startswith("4d2e44e7b1fb"))

# S8 mekanik anahtarlar (metrics)
BEK = {"F1": {"h08_onek_esit": 1, "n100_onek_esit": 1, "n50_esit": 1, "onek_refit_esit": 1, "secilen_yeniden_fit_esit": 1,
              "c_baseline_esit": 1, "cs_mekanik_ihlal_n": 0, "n_deneme": 100, "llm_l69_ayni": 1, "llm_oneri_aralik_ici": 1,
              "llm_oneri_sayisi": 5, "llm_arac_cagrisi_n": 0, "llm_gecersiz_n": 0},
       "F2": {"n100_onek_esit": 1, "n50_esit": 1, "onek_refit_esit": 1, "secilen_yeniden_fit_esit": 1, "cs_mekanik_ihlal_n": 0,
              "n_deneme": 100, "es_val_kesisim_n": 0},
       "F3": {"n100_onek_esit": 1, "n50_esit": 1, "onek_refit_esit": 1, "secilen_yeniden_fit_esit": 1, "c_baseline_esit": 1,
              "cs_mekanik_ihlal_n": 0, "n_deneme": 100, "h03_n50_tutarli": 1},
       "F4": {"h11_ebeveyn_yeniden_esit": 1, "h11_secim_ayni": 1, "h11_kat_sutun_ok": 1, "h11_ordinal_kod_ok": 1,
              "h11_yerel_kat_n_ok": 1, "h11_tree_method_ok": 1, "h11_te_kullanildi": 0, "h11_test_yuklendi": 0},
       "F5": {"probst_t3_param_esit": 1, "agac_sayisi_t3": 4168, "h05t3_bike_haric": 1}}
mek = []
for k, bek in BEK.items():
    for s in S5:
        for a, b in bek.items():
            d = M[(k, s)].get(a, "YOK")
            mek.append({"kol": FK[k], "seed": s, "anahtar": a, "deger": d, "beklenen": b, "ok": int(d == b)})
yaz("S_mekanik_anahtarlar.csv", mek)
sd("S8 mekanik anahtarlar (F1–F5 × 5 seed)", f"{sum(r['ok'] for r in mek)}/{len(mek)}", "tamamı",
   all(r["ok"] for r in mek))

# S9 cs_mekanik bağımsız: val(CS) ≤ val(val-argmax) her hücrede
h = e_ = 0
for k in ("F1", "F2", "F3"):
    for s in S5:
        for j in SETS:
            for n in range(1, 101):
                if np.isnan(EG[(k, "cs", s)]["val"][j][n - 1]):
                    continue
                h += 1
                e_ += int(EG[(k, "cs", s)]["val"][j][n - 1] <= EG[(k, "va", s)]["val"][j][n - 1])
sd("S9 val(CS) ≤ val(val-argmax), n = 1..100", f"{e_}/{h}", "tamamı", e_ == h)

# S10 F3 val-argmax = tur-1 rs-g val-argmax (aynı havuz) ve F1 0–49 val-argmax = tur3 h08 val_Gw@n
e_ = sum(abs(M[("F3", s)][f"val_Gw@n{n}"] - M[("rs-g", s)][f"val_Gw@n{n}"]) < 1e-9 for s in S5 for n in NS100)
sd("S10 F3 val-argmax sütunu = tur-1 rs-g val_Gw@n", f"{e_}/35", "35/35", e_ == 35)

# S11 meta.json ebeveyn / baseline referansları
h = e_ = 0
for k, p in par.items():
    for s in S5:
        mt = MT[(k, s)]
        h += 2
        e_ += int(mt.get("ebeveyn_run") == R[(p, s)]["run"]) + int(mt.get("baseline_run") == R[("baseline", s)]["run"])
sd("S11 meta.json ebeveyn_run / baseline_run = final kardeş haritası", f"{e_}/{h}", "tamamı", e_ == h)

# S12 meta secilen[j][N] config = trials satırı (K5 refit girdisinin doğruluğu)
h = e_ = 0
for k in ("F1", "F2", "F3"):
    for s in S5:
        T = HV[(k, s)][0]
        for j in SETS:
            for n in NS100:
                c = MT[(k, s)]["secilen"][j][str(n)]
                i = c["deneme"]
                h += 1
                ok = i == M[(k, s)][f"secilen_deneme__{j}@n{n}"]
                cfg = c["config"]
                if i == 0 and cfg.get("_C_default"):
                    ok = ok and T[j][0]["kaynak"] == "C"
                else:
                    for x in UZAY:
                        if x in cfg and x not in ("transformed_target",):
                            ok = ok and abs(float(cfg[x]) - float(T[j][i][x])) < 1e-9
                e_ += int(ok)
sd("S12 meta.json secilen[set][n].config = trials satırı (K5 refit girdisi)", f"{e_}/{h}", "tamamı", e_ == h)

# S13 test kilidi: metrics'te test anahtarı yok; test erişim günlüğü yok
test_anahtar = [(R[k]["run"], a) for k in R for a in M[k] if a.lower().startswith("test") or "_test_" in a.lower()
                and a != "h11_test_yuklendi"]
gunluk_var = (WS / "data" / "test_erisim_gunlugu.tsv").exists()
sd("S13 test kilidi (metrics'te test_* anahtarı; data/test_erisim_gunlugu.tsv)",
   f"anahtar {len(test_anahtar)}; günlük {'VAR' if gunluk_var else 'yok'}", "0; yok", not test_anahtar and not gunluk_var)

# S14 plasebo / değişiklik devrede: n 50 → 100 seçim değişen hücre
deg = {}
for k in ("F1", "F2", "F3"):
    c = sum(M[(k, s)][f"secilen_deneme__{j}@n100"] != M[(k, s)][f"secilen_deneme__{j}@n50"] for s in S5 for j in SETS)
    deg[k] = c
sd("S14 n 50 → 100 seçimi değişen hücre (plasebo taraması)", " · ".join(f"{FK[k]} {v}/40" for k, v in deg.items()),
   "hiçbir kol 0/40 değil", all(v > 0 for v in deg.values()))
rapor["n50_100_degisen_hucre"] = deg

# S15 ön-kayıt sırası (mtime)
mt11 = os.stat(WS / "hipotezler/H11.md").st_mtime
mtb = os.stat(WS / "kuyruk/final.beklenti.json").st_mtime
mtj = os.stat(WS / "kuyruk/final.jsonl").st_mtime
import datetime as _dt
f = lambda t: _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
ilk_run = sorted(r["run"] for r in fin_all)[0]
sd("S15 ön-kayıt mtime (UTC): H11.md < final.beklenti.json < final.jsonl < ilk final koşumu",
   f"H11 {f(mt11)} · beklenti {f(mtb)} · jsonl {f(mtj)} · ilk koşum {ilk_run[:15]}", "sıralı",
   mt11 < mtb < mtj)
yaz("S_denetimler.csv", Srows)
rapor["S"] = S

# ================================================================== eğri satırları (ANA FİGÜR)
NFULL = list(range(1, 101))
den_es100 = {j: float(np.mean([EG[("F2", "cs", s)]["val"][j][99] - vC(s, j) for s in S5])) for j in SETS}
den_cs50 = {j: float(np.mean([M[("rs-g-cs", s)][f"val_score__{j}@n50"] - vC(s, j) for s in S5])) for j in SETS}
rapor["GRS_payda_es100"] = den_es100
rapor["GRS_payda_cs50"] = den_cs50


def grs(Dj_ort, den):
    r = {j: Dj_ort[j] / den[j] for j in Dj_ort if abs(den[j]) > 1e-12}
    return float(np.mean(list(r.values()))), float(np.median(list(r.values()))), r


AD = {"F1": "h08-tpe-llm-n100 (F1, boru hattı)", "F2": "rs-g-es-n100 (F2, M3 referansı)", "F3": "rs-g-cs-n100 (F3)",
      "h02-tpe": "h02-tpe (tur-1, ES'siz TPE, LLM'siz)", "rs-g": "rs-g (tur-1, Grinsztajn RS)"}
egri = []
seed_egri = []


def egri_satir(kol, secim, n, kaynak, sure_kaynak, izgara):
    G5 = [Gs(kol, secim, s, n) for s in S5]
    D = Dmat(kol, secim, n)
    o = g_ozet(D)
    Dj = {j: float(D[j].mean()) for j in SETS}
    ges = grs(Dj, den_es100)
    gcs = grs(Dj, den_cs50)
    mal = [EG[(kol, secim, s)]["maliyet"][n - 1] for s in S5]
    exel = float(np.mean([Dj[j] / G[j] for j in SETS if j != "electricity"]))
    return {"kol": kol, "kol_ad": AD.get(kol, kol), "secim": {"cs": "CS", "va": "val-argmax"}[secim], "n": n,
            "izgara": int(izgara), "n_seed": 5, "G_ort": r4(o["G_ort"]), "G_std_seed": r4(o["G_std_seed"]),
            "GA_lo": r4(o["GA95"][0]), "GA_hi": r4(o["GA95"][1]), "G_elec_haric": r4(exel), "G_elec": r4(o["Gj"]["electricity"]),
            "GRS_es100_ort": r4(ges[0]), "GRS_es100_med": r4(ges[1]), "GRS_cs50_ort": r4(gcs[0]), "GRS_cs50_med": r4(gcs[1]),
            "d_clf_vsC": r4(o["d_clf"], 5), "d_reg_vsC": r4(o["d_reg"], 5),
            "val_clf_ort": r4(np.mean([np.mean([EG[(kol, secim, s)]["val"][j][n - 1] for j in CLF]) for s in S5]), 5),
            "val_reg_ort": r4(np.mean([np.mean([EG[(kol, secim, s)]["val"][j][n - 1] for j in REG]) for s in S5]), 5),
            "sure_kum_sn_ort": r4(np.mean(mal), 1), "sure_kum_sn_std": r4(np.std(mal, ddof=1), 1),
            "sure_kaynak": sure_kaynak, "kaynak": kaynak}, G5


for kol, secims, kayn, sk in (("F1", ("cs", "va"), "final F1 trials+cv (0–49 tur3 önek)", "paralel 1 ölçülmüş"),
                              ("F2", ("cs", "va"), "final F2 trials+cv (0–49 tur2 önek)", "paralel 1 ölçülmüş"),
                              ("F3", ("cs", "va"), "final F3 (trials tur-1 rs-g; CV tur2+final)", "fit tur-1 paralel 2 /1.45 + CV paralel 1 (betimsel)"),
                              ("h02-tpe", ("va",), "tur-1 h02-tpe trials", "tur-1 paralel 2 /1.42 (betimsel)"),
                              ("rs-g", ("va",), "tur-1 rs-g trials", "tur-1 paralel 2 /1.45 (betimsel)")):
    for secim in secims:
        for n in NFULL:
            if any(np.isnan(EG[(kol, secim, s)]["val"][j][n - 1]) for s in S5 for j in SETS):
                continue
            row, G5 = egri_satir(kol, secim, n, kayn, sk, n in NS100)
            egri.append(row)
            for s, gv in zip(S5, G5):
                seed_egri.append({"kol": kol, "secim": row["secim"], "n": n, "seed": s, "G": r4(gv, 5),
                                  "sure_kum_sn": r4(EG[(kol, secim, s)]["maliyet"][n - 1], 2)})
# tpe-cs (ebeveyn, n ≤ 50, CS; metrics ızgarası)
for n in NS50:
    D = {j: np.array([M[("tpe-cs", s)][f"val_score__{j}@n{n}"] - vC(s, j) for s in S5]) for j in SETS}
    o = g_ozet(D)
    Dj = {j: float(D[j].mean()) for j in SETS}
    egri.append({"kol": "tpe-cs", "kol_ad": "tpe-cs (tur-2, LLM'siz TPE ebeveyni)", "secim": "CS", "n": n, "izgara": 1, "n_seed": 5,
                 "G_ort": r4(o["G_ort"]), "G_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]), "GA_hi": r4(o["GA95"][1]),
                 "G_elec_haric": r4(np.mean([Dj[j] / G[j] for j in SETS if j != "electricity"])), "G_elec": r4(o["Gj"]["electricity"]),
                 "GRS_es100_ort": r4(grs(Dj, den_es100)[0]), "GRS_es100_med": r4(grs(Dj, den_es100)[1]),
                 "GRS_cs50_ort": r4(grs(Dj, den_cs50)[0]), "GRS_cs50_med": r4(grs(Dj, den_cs50)[1]),
                 "d_clf_vsC": r4(o["d_clf"], 5), "d_reg_vsC": r4(o["d_reg"], 5), "sure_kaynak": "—", "kaynak": "tur2 tpe-cs metrics"})
# aramasız (n = 1) eksen noktaları
ar = []
DH01 = {j: np.array([M[("h01-es-lr005", s)][f"val_score__{j}"] - vC(s, j) for s in S5]) for j in SETS}
ar.append(("H01 lr .05 + iç-ES (aramasız)", g_ozet(DH01), 8))
DT7 = {j: np.array([M[("h05-probst", s)][f"val_score__{j}"] - vC(s, j) for s in S5]) for j in SET7}
DT3 = {j: np.array([M[("F5", s)][f"val_score__{j}"] - vC(s, j) for s in S5]) for j in SET7}
ar.append(("H05 Probst T7 (accuracy) default", g_ozet(DT7), 7))
ar.append(("H05 abl. (1) Probst T3 (AUC) default", g_ozet(DT3), 7))
DL1 = {j: np.array([float(HV[("F1", s)][0][j][1]["val"]) - vC(s, j) for s in S5]) for j in SETS}
ar.append(("LLM-d1 (F1 deneme 1, kör LLM önerisi 1)", g_ozet(DL1), 8))
DES1 = {j: np.array([EG[("F2", "cs", s)]["val"][j][0] - vC(s, j) for s in S5]) for j in SETS}
ar.append(("C + ES (F2 n = 1)", g_ozet(DES1), 8))
for ad, o, ns_ in ar:
    egri.append({"kol": ad, "kol_ad": ad, "secim": "aramasız", "n": 1, "izgara": 1, "n_seed": 5, "G_ort": r4(o["G_ort"]),
                 "G_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]), "GA_hi": r4(o["GA95"][1]),
                 "G_elec_haric": r4(np.mean([o["Gj"][j] for j in o["Gj"] if j != "electricity"])), "G_elec": r4(o["Gj"].get("electricity")),
                 "d_clf_vsC": r4(o["d_clf"], 5), "d_reg_vsC": r4(o["d_reg"], 5), "sure_kaynak": "—",
                 "kaynak": f"{ns_} set; Wilcoxon p={o['wilcoxon_p']:.2g}"})
yaz("final-egri.csv", egri, WS / "sonuclar")
yaz("egri_seed.csv", seed_egri)
rapor["aramasiz_eksen"] = {ad: {"G": o["G_ort"], "GA": o["GA95"], "p": o["wilcoxon_p"], "set": ns_,
                                "G_elec_haric": float(np.mean([o["Gj"][j] for j in o["Gj"] if j != "electricity"]))} for ad, o, ns_ in ar}

# ================================================================== karşıtlıklar (ızgara), AUBC, süre-eşit
KS = []
ANA = {}
for n in NS100:
    for ad, (a, sa, b, sb) in {"F1 − C": ("F1", "cs", None, None), "F2 − C": ("F2", "cs", None, None),
                               "F3 − C": ("F3", "cs", None, None), "F1 − F2 (boru hattı − M3)": ("F1", "cs", "F2", "cs"),
                               "F1 − F3": ("F1", "cs", "F3", "cs"), "F2 − F3 (ES etkisi, RS)": ("F2", "cs", "F3", "cs"),
                               "F1va − h02-tpe va (val-argmax; LLM warm-start, aynı kural)": ("F1", "va", "h02-tpe", "va"),
                               "h02-tpe va − rs-g va (tur-1 H02)": ("h02-tpe", "va", "rs-g", "va")}.items():
        o = g_ozet(Dmat(a, sa, n, b, sb))
        ANA[(ad, n)] = o
        KS.append(ks_satir(ad, o, n=n))
        if ad in ("F1 − F2 (boru hattı − M3)", "F1 − C") and n in (50, 100):
            oe = g_ozet(Dmat(a, sa, n, b, sb, sets=[j for j in SETS if j != "electricity"]),
                        sets=[j for j in SETS if j != "electricity"])
            ANA[(ad + " [electricity hariç]", n)] = oe
            KS.append(ks_satir(ad + " [electricity hariç, 35 çift]", oe, n=n))
for k in ("F1", "F2", "F3"):
    o = g_ozet(Dmat(k, "cs", 100, k, "cs", 50))
    ANA[(f"{k} @100 − @50", 100)] = o
    KS.append(ks_satir(f"{FK[k]} @100 − @50 (uzatmanın kazancı)", o, n=100))
o = g_ozet({j: np.array([EG[("F1", "cs", s)]["val"][j][99] - M[("tpe-cs", s)][f"val_score__{j}@n50"] for s in S5]) for j in SETS})
KS.append(ks_satir("F1 @100 − tpe-cs @50 (betimsel; farklı n)", o, n=100))
ANA[("F1@100 − tpe-cs@50", 100)] = o


# AUBC (G birimi): ızgara ortalaması; set düzeyi fark / g_j üzerinde 40 çift
def aubc_D(kol, secim, grid, ref=None, refsec="cs"):
    D = {}
    for j in SETS:
        a = np.array([np.mean([EG[(kol, secim, s)]["val"][j][n - 1] for n in grid]) for s in S5])
        if ref is None:
            b = np.array([vC(s, j) for s in S5])
        else:
            b = np.array([np.mean([EG[(ref, refsec, s)]["val"][j][n - 1] for n in grid]) for s in S5])
        D[j] = a - b
    return D


AU = []
for gad, grid in (("AUBC50 {1,2,5,10,20,50}", NS50), ("AUBC100 {1,…,100 ızgara}", NS100)):
    for ad, (a, sa, b, sb) in {"F1": ("F1", "cs", None, None), "F2": ("F2", "cs", None, None), "F3": ("F3", "cs", None, None),
                               "F1 − F2": ("F1", "cs", "F2", "cs"), "F1 − F3": ("F1", "cs", "F3", "cs"),
                               "F2 − F3": ("F2", "cs", "F3", "cs")}.items():
        o = g_ozet(aubc_D(a, sa, grid, b, sb))
        AU.append(ks_satir(f"{gad}: {ad}", o))
        ANA[(f"{gad}: {ad}", 0)] = o
yaz("aubc.csv", AU)


# süre-eşit karşılaştırma (paralel-1 ölçülmüş birikimli deneme işi, CV dahil)
def sure_esit(a, b, nref_list, sets=SETS):
    rows = []
    for nref in nref_list:
        D = {j: np.zeros(5) for j in SETS}
        nps = []
        for i, s in enumerate(S5):
            T = EG[(b, "cs", s)]["maliyet"][nref - 1]
            ma = EG[(a, "cs", s)]["maliyet"]
            nprime = int(max(1, np.searchsorted(ma, T, side="right")))
            while any(np.isnan(EG[(a, "cs", s)]["val"][j][nprime - 1]) for j in SETS):
                nprime -= 1
            nps.append(nprime)
            for j in SETS:
                D[j][i] = EG[(a, "cs", s)]["val"][j][nprime - 1] - EG[(b, "cs", s)]["val"][j][nref - 1]
        o = g_ozet(D)
        rows.append({**ks_satir(f"{a} @ {b}'nin n = {nref} süresinde − {b} @ {nref}", o),
                     "butce_sn_ort": r4(np.mean([EG[(b, "cs", s)]["maliyet"][nref - 1] for s in S5]), 1),
                     "a_n_seed": " ".join(map(str, nps))})
        ANA[(f"süre-eşit {a}|{b}@{nref}", nref)] = o
    return rows


SE = sure_esit("F1", "F2", [10, 20, 50, 100]) + sure_esit("F2", "F1", [10, 20, 50, 100]) + \
     sure_esit("F1", "F3", [50, 100]) + sure_esit("F3", "F1", [50, 100])
yaz("sure_esit.csv", SE)
yaz("karsitliklar.csv", KS)

# örnek verimliliği: F1'in F2@100 (ve F3@100) G'sine ulaştığı n (seed başına; 8-set G)
ver = []
for ref in ("F2", "F3"):
    for s in S5:
        hedef = Gs(ref, "cs", s, 100)
        gF1 = [Gs("F1", "cs", s, n) for n in NFULL]
        nstar = next((n for n, g in zip(NFULL, gF1) if g >= hedef), None)
        ver.append({"hedef": f"{ref}@100", "seed": s, "hedef_G": r4(hedef), "F1_n_star": nstar,
                    "F1_sure_sn@n_star": r4(EG[("F1", "cs", s)]["maliyet"][nstar - 1], 1) if nstar else None,
                    "ref_sure_sn@100": r4(EG[(ref, "cs", s)]["maliyet"][99], 1)})
yaz("ornek_verimliligi.csv", ver)

# ================================================================== set başına (n = 50, 100)
SB = []
for n in (50, 100):
    for k in ("F1", "F2", "F3"):
        D = Dmat(k, "cs", n)
        for j in SETS:
            d = D[j]
            sel_n = [EG[(k, "cs", s)]["sel"][j][n - 1] for s in S5]
            SB.append({"kol": FK[k], "n": n, "set": j, "g_j": G[j], "d_ham_ort": r4(d.mean(), 5), "d_min": r4(d.min(), 5),
                       "d_max": r4(d.max(), 5), "G_j": r4(d.mean() / G[j], 3), "pozitif_seed": int((d > 0).sum()),
                       "GRS_es100_j": r4(d.mean() / den_es100[j], 3), "GRS_cs50_j": r4(d.mean() / den_cs50[j], 3),
                       "secilen_deneme": " ".join(map(str, sel_n)),
                       "val_max_seed": r4(max(EG[(k, 'cs', s)]['val'][j][n - 1] for s in S5), 4)})
    for (a, b) in (("F1", "F2"), ("F1", "F3")):
        D = Dmat(a, "cs", n, b, "cs")
        for j in SETS:
            SB.append({"kol": f"{FK[a]} − {FK[b]}", "n": n, "set": j, "g_j": G[j], "d_ham_ort": r4(D[j].mean(), 5),
                       "d_min": r4(D[j].min(), 5), "d_max": r4(D[j].max(), 5), "G_j": r4(D[j].mean() / G[j], 3),
                       "pozitif_seed": int((D[j] > 0).sum())})
yaz("set_basina.csv", SB)

# ================================================================== görülmemiş eşikleri
GE = []


def ge(kart, ad, deger, esik, yon=">"):
    asildi = (deger > esik) if yon == ">" else (deger < esik)
    GE.append({"kart": kart, "esik": ad, "deger": r4(deger, 5), "sinir": esik, "asildi": int(asildi)})


for k in ("F1", "F2", "F3"):
    for n in (50, 100):
        o = g_ozet(Dmat(k, "cs", n))
        ge("H02/H04", f"{FK[k]}@{n} Δclf vs C > .036", o["d_clf"], .036)
        ge("H02/H04", f"{FK[k]}@{n} Δreg vs C > .016", o["d_reg"], .016)
        ge("H02/H04", f"{FK[k]}@{n} maks G_j (electricity hariç) > 1.5",
           max(v for j, v in o["Gj"].items() if j != "electricity"), 1.5)
        ge("H04", f"{FK[k]}@{n} electricity ham Δ vs C > .025", o["Dj"]["electricity"], .025)
        ge("Z5", f"{FK[k]}@{n} compas val (seed maks) > .72",
           max(EG[(k, 'cs', s)]['val']['compas-two-years'][n - 1] for s in S5), .72)
for b in ("F2", "F3"):
    ge("H02", f"ΔG F1 − {FK[b]} @100 > +0.5", ANA[(f"F1 − {b}" + (" (boru hattı − M3)" if b == "F2" else ""), 100)]["G_ort"], .5)
for k in ("F2", "F3"):
    g100 = g_ozet(Dmat(k, "cs", 100))["G_ort"]
    ge("H02 (tuned RS yeniden üretim)", f"{FK[k]} G@100 < 0.5", g100, .5, "<")
    ge("H02 (tuned RS yeniden üretim)", f"{FK[k]} G@100 > 1.2", g100, 1.2)
ge("beklenti (final)", "F1 G@100 > 1.6 (seed maks)", max(Gs("F1", "cs", s, 100) for s in S5), 1.6)
yaz("gorulmemis_esikler.csv", GE)
rapor["gorulmemis_asilan"] = [g for g in GE if g["asildi"]]

# ================================================================== kalibrasyon (M7; clf, val, n_max seçimi)


def ece15(y, p):
    p = np.clip(p, 0, 1)
    conf = np.where(p >= .5, p, 1 - p)
    pred = (p >= .5).astype(int)
    bins = np.linspace(.5, 1, 16)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        kk = (conf > a) & (conf <= b) if a > .5 else (conf >= a) & (conf <= b)
        if kk.any():
            e += kk.mean() * abs((pred[kk] == y[kk]).mean() - conf[kk].mean())
    return float(e)


KAL = []
for ad, key, fn in (("C", "baseline", "{j}.npz"), ("F1@100", "F1", "{j}.npz"), ("F1@50", "F1", "{j}@n50.npz"),
                    ("F2@100", "F2", "{j}.npz"), ("F3@100", "F3", "{j}.npz"), ("H05 T7", "h05-probst", "{j}.npz"),
                    ("H05 T3", "F5", "{j}.npz")):
    for j in CLF:
        ec, br = [], []
        for s in S5:
            p = R[(key, s)]["dir"] / "tahmin_val" / fn.format(j=j)
            if not p.exists():
                continue
            z = np.load(p)
            if "p1" not in z.files:
                continue
            y = z["y_val"].astype(int)
            pp = z["p1"].astype(float)
            ec.append(ece15(y, pp))
            br.append(float(np.mean((pp - y) ** 2)))
        if ec:
            KAL.append({"kol": ad, "set": j, "n_seed": len(ec), "ECE15_ort": r4(np.mean(ec)), "Brier_ort": r4(np.mean(br))})
yaz("kalibrasyon_clf.csv", KAL)

# ================================================================== H11 (TOST)
TOST = []
H11 = {}


def tost(d, marj, t):
    d = np.asarray(d, float)
    m_, sdv = float(d.mean()), float(d.std(ddof=1))
    se = sdv / np.sqrt(len(d))
    lo, hi = m_ - t * se, m_ + t * se
    if sdv == 0:
        lo = hi = m_
    if -marj < lo and hi < marj:
        et = "EŞDEĞER"
    elif lo > marj or hi < -marj:
        et = "EŞDEĞER DEĞİL"
    else:
        et = "BELİRSİZ"
    tst = stats.ttest_1samp(d, 0) if sdv > 0 else None
    return {"d_ort": m_, "s": sdv, "n": len(d), "GA90_lo": lo, "GA90_hi": hi, "etiket": et,
            "GA95_0_disinda": int(tst is not None and tst.pvalue < .05), "t_p": float(tst.pvalue) if tst else 1.0}


T95 = {14: 1.7613, 4: 2.1318}
MARJ_G = {"compas-two-years": .0050, "eye_movements": .0059, "Bike_Sharing_Demand": .0011}
for kol, anahtar, ref in (("h11-ordinal (BİRİNCİL)", "h11_d_ordinal__", "ebeveyn"),
                          ("h11-yerel (İKİNCİL; ref h11-hist-ohe)", "h11_d_yerel__", "hist_ohe"),
                          ("h11-hist-ordinal (betimsel; ref h11-hist-ohe)", "h11_d_hist_ordinal__", "hist_ohe"),
                          ("h11-hist-ohe − ebeveyn (exact→hist köprüsü, betimsel)", "h11_d_histohe__", "ebeveyn"),
                          ("h11-c-ordinal − C (Z8 tekrarı, betimsel)", "h11_d_c_ordinal__", "C")):
    allD = []
    Dset = {}
    for j in H11SET:
        dj = np.array([M[("F4", s)][f"{anahtar}{j}"] for s in S5])
        Dset[j] = dj
        allD.extend(dj)
        o = tost(dj, .005, T95[4])
        og = tost(dj, MARJ_G[j], T95[4])
        TOST.append({"kol": kol, "kapsam": j, "n": 5, "d_ort": r4(o["d_ort"], 5), "s": r4(o["s"], 5),
                     "GA90_lo": r4(o["GA90_lo"], 5), "GA90_hi": r4(o["GA90_hi"], 5), "etiket_±.005": o["etiket"],
                     "marj_Gj(±.15g)": MARJ_G[j], "etiket_Gj": og["etiket"], "GA95_0_disinda": o["GA95_0_disinda"],
                     "d_seed": " ".join(f"{x:+.4f}" for x in dj), "Gj_birim": r4(o["d_ort"] / G[j], 3)})
    o = tost(allD, .005, T95[14])
    rng = np.random.default_rng(12345)
    boot = [np.mean([Dset[j][rng.integers(0, 5, 5)].mean() for j in H11SET]) for _ in range(B)]
    blo, bhi = np.percentile(boot, [5, 95])
    TOST.append({"kol": kol, "kapsam": "HAVUZ 15 çift", "n": 15, "d_ort": r4(o["d_ort"], 5), "s": r4(o["s"], 5),
                 "GA90_lo": r4(o["GA90_lo"], 5), "GA90_hi": r4(o["GA90_hi"], 5), "etiket_±.005": o["etiket"],
                 "GA95_0_disinda": o["GA95_0_disinda"], "boot90_lo": r4(blo, 5), "boot90_hi": r4(bhi, 5)})
    H11[kol] = {**o, "boot90": [float(blo), float(bhi)], "set": {j: float(Dset[j].mean()) for j in H11SET}}
yaz("H11_tost.csv", TOST)
# H11 ek: tahmin değişim / yerel-histord aynılık / bit-bit / ebeveyn = F1@100 / C-ordinal referansı / ECE
H11E = []
bitbit_ord = 0
for s in S5:
    m = M[("F4", s)]
    for j in H11SET:
        par_eq = repr(m[f"val__{j}__ebeveyn"]) == repr(M[("F1", s)][f"val_score__{j}@n100"])
        bitbit_ord += int(m[f"h11_d_ordinal__{j}"] == 0)
        H11E.append({"seed": s, "set": j, "ebeveyn_val": m[f"val__{j}__ebeveyn"], "ebeveyn=F1@100": int(par_eq),
                     "d_ordinal": m[f"h11_d_ordinal__{j}"], "d_yerel": m[f"h11_d_yerel__{j}"],
                     "tahmin_degisen_ordinal": m[f"h11_tahmin_degisen_oran__{j}__ordinal"],
                     "tahmin_degisen_yerel": m[f"h11_tahmin_degisen_oran__{j}__yerel"],
                     "yerel_vs_histord_ayni": m[f"h11_yerel_vs_histord_ayni_oran__{j}"],
                     "val_gorulmemis_kat_n": m[f"h11_val_gorulmemis_kat_n__{j}"],
                     "ece_ebeveyn": m.get(f"h11_ece15__{j}__ebeveyn"), "ece_ordinal": m.get(f"h11_ece15__{j}__ordinal"),
                     "max_cat_to_onehot": m.get("h11_max_cat_to_onehot")})
yaz("H11_hucre.csv", H11E)
rapor["H11"] = {k: {kk: (vv if not isinstance(vv, (np.floating,)) else float(vv)) for kk, vv in v.items()} for k, v in H11.items()}
rapor["H11_bitbit_ordinal_hucre"] = bitbit_ord
rapor["H11_ebeveyn_eq_F1"] = sum(r["ebeveyn=F1@100"] for r in H11E)

# ================================================================== H05 ablasyon (1): Tablo 3 (AUC) vs Tablo 7 vs C (7 set)
o3 = g_ozet(DT3)
o7 = g_ozet(DT7)
D37 = {j: np.array([M[("F5", s)][f"val_score__{j}"] - M[("h05-probst", s)][f"val_score__{j}"] for s in S5]) for j in SET7}
o37 = g_ozet(D37)
DH1 = {j: np.array([M[("F5", s)][f"val_score__{j}"] - M[("h01-es-lr005", s)][f"val_score__{j}"] for s in S5]) for j in SET7}
o3h = g_ozet(DH1)
H5 = []
for ad, o in (("T3 − C (7 set)", o3), ("T7 − C (7 set; H05 TUT kaydı)", o7), ("T3 − T7 (ablasyon: metrik duyarlılığı)", o37),
              ("T3 − H01 (aramasız iki nokta, betimsel)", o3h)):
    H5.append(ks_satir(ad, o))
    for j in SET7:
        H5.append({"karsitlik": ad, "set": j, "d_ham_ort": r4(o["Dj"][j], 5), "G_j": r4(o["Gj"][j], 3),
                   "pozitif_seed": o["Dj_pozitif"][j]})
for s in S5:
    m = M[("F5", s)]
    H5.append({"karsitlik": "kontrol", "set": f"s{s}", "d_ham_ort": None, "G7_t3_vsC_metrics": m.get("G7_t3_vsC"),
               "G7_t3_vs_t7_metrics": m.get("G7_t3_vs_t7"), "fit_sn_toplam": m.get("fit_sn_toplam"),
               "rss_maks_mb": m.get("rss_maks_mb"), "egitim_sure_sn": m.get("egitim_sure_sn")})
yaz("H05_ablasyon.csv", H5)
# metrics'teki G7_t3_vsC ile bağımsız hesap
g7chk = max(abs(M[("F5", s)]["G7_t3_vsC"] - np.mean([(M[("F5", s)][f"val_score__{j}"] - vC(s, j)) / G[j] for j in SET7])) for s in S5)
rapor["H05abl"] = {"T3_vs_C": o3, "T7_vs_C": o7, "T3_vs_T7": o37, "T3_vs_H01": o3h, "G7_metrics_fark": float(g7chk),
                   "train_score_T3": {j: float(np.mean([M[("F5", s)][f"train_score__{j}"] for s in S5])) for j in SET7},
                   "fit_sn_set_ort": {j: float(np.mean([M[("F5", s)][f"fit_sn__{j}"] for s in S5])) for j in SET7}}
for j in SET7:
    ge("H05 abl.", f"T3 set ham Δ vs C > .025 ({j})", o3["Dj"][j], .025)
ge("H05 abl.", "T3 G_ort^G > 1.0", o3["G_ort"], 1.0)
ge("H05 abl.", "T3 Δclf > .020", o3["d_clf"], .020)
ge("H05 abl.", "T3 Δreg (cpu, house) > .016", o3["d_reg"], .016)
ge("H05 abl.", "T3 compas val (seed maks) > .72", max(M[("F5", s)]["val_score__compas-two-years"] for s in S5), .72)
yaz("gorulmemis_esikler.csv", GE)
rapor["gorulmemis_asilan"] = [g for g in GE if g["asildi"]]

# ================================================================== maliyet (final, paralel 1)
MAL = []
TAH = {"F1": 2053, "F2": 1840, "F3": 748, "F4": 60, "F5": 100}
for k in FK:
    ss = [R[(k, s)]["sure_sn"] for s in S5]
    MAL.append({"kol": FK[k], "seed_sure_sn": " ".join(f"{x:.0f}" for x in ss), "ort_sn": r4(np.mean(ss), 1),
                "std_sn": r4(np.std(ss, ddof=1), 1), "toplam_sa": r4(np.sum(ss) / 3600, 3), "kart_tahmini_sn": TAH[k],
                "oran": r4(np.mean(ss) / TAH[k], 3),
                "rss_maks_mb": r4(max(M[(k, s)].get("rss_maks_mb", M[(k, s)].get("h11_rss_maks_mb", 0)) for s in S5), 1)})
for k in ("F1", "F2", "F3"):
    MAL.append({"kol": f"{FK[k]} deneme 50–99 tam-train s/set-deneme",
                "ort_sn": r4(np.mean([M[(k, s)].get("fit_sn_ort_yeni", np.nan) for s in S5]), 3),
                "std_sn": None, "toplam_sa": None,
                "kart_tahmini_sn": {"F1": 1.97, "F2": 1.83, "F3": None}[k]})
    MAL.append({"kol": f"{FK[k]} cv_sn_aday_set", "ort_sn": r4(np.mean([M[(k, s)]["cv_sn_aday_set"] for s in S5]), 3),
                "kart_tahmini_sn": {"F1": 6.1, "F2": 5.41, "F3": 3.59}[k]})
yaz("maliyet_final.csv", MAL)
rapor["final_toplam_sa"] = float(sum(R[(k, s)]["sure_sn"] for k in FK for s in S5) / 3600)

# ================================================================== K5 refit listesi (test AÇILMADAN; yalnız val kayıtlarından)
# Her satır: K5'te tam train'de yeniden fit edilip test'te BİR KEZ skorlanacak bir (kol, seed, set, n) konfigürasyonu.
# Tekilleştirme anahtarı: (seed, set, prosedür, kanonik config). Süre: kayıtlı fit süresi (paralel-1 eşdeğeri).
REF = []


def kanon(row):
    if row.get("kaynak") == "C" and str(row.get("n_estimators")) == "100":
        return "C"
    return "|".join(f"{x}={float(row[x]):.12g}" if x not in ("transformed_target",) else f"{x}={row[x]}" for x in UZAY)


def ekle(arm, ekd, s, j, n, row, proc, sn, kaynak, not_=""):
    REF.append({"kol": arm, "ek_d": ekd, "seed": s, "set": j, "n": n, "deneme": int(row["deneme"]) if row and "deneme" in row else None,
                "prosedur": proc, "anahtar": f"{s}|{j}|{proc}|{kanon(row) if row else not_}", "fit_sn_tahmin": r4(sn, 3),
                "config_kaynak": kaynak, "not": not_})


for s in S5:
    Th = HV[("h02-tpe", s)][0]
    Tr = HV[("rs-g", s)][0]
    for j in SETS:
        cfit = float(Tr[j][0]["fit_sn"]) / C_RS
        # (1) C baseline (H01 Ek D baseline-test; test çıpası seed 0..k−1)
        ekle("baseline (C)", "H01/H05/D2", s, j, 1, Tr[j][0], "plain", cfit, R[("rs-g", s)]["run"] + " deneme 0")
        # (2) H01 aramasız
        det = MT[("h01-es-lr005", s)]["setler_detay"][j]
        REF.append({"kol": "h01-es-lr005", "ek_d": "H01", "seed": s, "set": j, "n": 1, "deneme": None, "prosedur": "h01-es",
                    "anahtar": f"{s}|{j}|h01", "fit_sn_tahmin": r4((det["es_sn"] + det["refit_sn"]) / C_RS, 3),
                    "config_kaynak": R[("h01-es-lr005", s)]["run"] + " (lr .05, iç-%20 ES, refit)", "not": ""})
        # (3) H05 T7 (7 set)
        if j != "Bike_Sharing_Demand":
            REF.append({"kol": "h05-probst", "ek_d": "H05", "seed": s, "set": j, "n": 1, "deneme": None, "prosedur": "probst-t7",
                        "anahtar": f"{s}|{j}|t7", "fit_sn_tahmin": r4(M[("h05-probst", s)][f"fit_sn__{j}"], 3),
                        "config_kaynak": "Probst 2019 Tablo 7 (H05)", "not": "Bike hariç (bellek)"})
        # (4) H02: h02-tpe ve rs-g val-argmax n ∈ NS100
        for n in NS100:
            i = EG[("h02-tpe", "va", s)]["sel"][j][n - 1]
            ekle("h02-tpe (val-argmax)", "H02", s, j, n, Th[j][i], "plain", float(Th[j][i]["fit_sn"]) / C_TPE, R[("h02-tpe", s)]["run"])
            i = EG[("rs-g", "va", s)]["sel"][j][n - 1]
            ekle("rs-g (val-argmax)", "H02", s, j, n, Tr[j][i], "plain", float(Tr[j][i]["fit_sn"]) / C_RS, R[("rs-g", s)]["run"])
        # (5) H03: rs-g-valsec / h03-cvsec n ∈ {10, 20, 50}, 5 set
        if j in H03SET:
            for v in ("rs-g-valsec", "h03-cvsec"):
                for n in (10, 20, 50):
                    i = M[(v, s)][f"secilen_deneme__{j}@n{n}"]
                    ekle(v, "H03", s, j, n, Tr[j][i], "plain", float(Tr[j][i]["fit_sn"]) / C_RS, R[("rs-g", s)]["run"])
        # (6) H04 2×2: rs-g-cs, tpe-cs, rs-g-es, h04-tpe-es n ∈ NS50
        for n in NS50:
            i = M[("rs-g-cs", s)][f"secilen_deneme__{j}@n{n}"]
            ekle("rs-g-cs", "H04", s, j, n, Tr[j][i], "plain", float(Tr[j][i]["fit_sn"]) / C_RS, R[("rs-g", s)]["run"])
            i = M[("tpe-cs", s)][f"secilen_deneme__{j}@n{n}"]
            ekle("tpe-cs", "H04/H06/H07/H08/H09 ebeveyni", s, j, n, Th[j][i], "plain", float(Th[j][i]["fit_sn"]) / C_TPE,
                 R[("h02-tpe", s)]["run"])
            Te = HV[("rs-g-es", s)][0]
            i = M[("rs-g-es", s)][f"secilen_deneme__{j}@n{n}"]
            ekle("rs-g-es", "H04", s, j, n, Te[j][i], "es", float(Te[j][i]["fit_sn"]), R[("rs-g-es", s)]["run"])
            T4 = HV[("h04-tpe-es", s)][0]
            i = M[("h04-tpe-es", s)][f"secilen_deneme__{j}@n{n}"]
            ekle("h04-tpe-es", "H04", s, j, n, T4[j][i], "es", float(T4[j][i]["fit_sn"]), R[("h04-tpe-es", s)]["run"])
        # (7) H06 top-5 (n = 50; 5 üye; ortalama)
        for i in MT[("h06-tpe-cs-top5", s)]["uye_denemeler"][j]:
            ekle("h06-tpe-cs-top5", "H06", s, j, 50, Th[j][i], "plain", float(Th[j][i]["fit_sn"]) / C_TPE, R[("h02-tpe", s)]["run"],
                 "top-5 üyesi")
        # (8) H07 rs-dar, tpe-dar n ∈ NS50
        for v in ("rs-dar", "tpe-dar"):
            Tv = HV[(v, s)][0]
            for n in NS50:
                i = M[(v, s)][f"secilen_deneme__{j}@n{n}"]
                ekle(v, "H07", s, j, n, Tv[j][i], "plain", float(Tv[j][i]["fit_sn"]), R[(v, s)]["run"])
        # (9) F1 (H08 + boru hattı) n ∈ NS100 + LLM-d1
        T1 = HV[("F1", s)][0]
        for n in NS100:
            i = EG[("F1", "cs", s)]["sel"][j][n - 1]
            ekle("h08-tpe-llm-n100 (F1)", "D2 ana + H08", s, j, n, T1[j][i], "plain", float(T1[j][i]["fit_sn"]), R[("F1", s)]["run"])
        ekle("LLM-d1 (F1 deneme 1)", "H08", s, j, 1, T1[j][1], "plain", float(T1[j][1]["fit_sn"]), R[("F1", s)]["run"])
        # (10) F2 (M3) ve F3 n ∈ NS100 (n ≤ 50 = H04 kolları; tekilleştirmede birleşir)
        T2 = HV[("F2", s)][0]
        T3_ = HV[("F3", s)][0]
        for n in NS100:
            i = EG[("F2", "cs", s)]["sel"][j][n - 1]
            ekle("rs-g-es-n100 (F2, M3)", "D2 M3", s, j, n, T2[j][i], "es", float(T2[j][i]["fit_sn"]), R[("F2", s)]["run"])
            i = EG[("F3", "cs", s)]["sel"][j][n - 1]
            ekle("rs-g-cs-n100 (F3)", "D2 ikincil", s, j, n, T3_[j][i], "plain", float(T3_[j][i]["fit_sn"]) / C_RS, R[("F3", s)]["run"])
        # (11) H09 küçük-4 n ∈ {20, 50}
        if j in KUCUK4:
            for n in (20, 50):
                i = M[("h09-tpe-cvobj", s)][f"secilen_deneme__{j}@n{n}"]
                if i < 10:
                    ekle("h09-tpe-cvobj", "H09", s, j, n, Th[j][i], "plain", float(Th[j][i]["fit_sn"]) / C_TPE, R[("h02-tpe", s)]["run"])
                else:
                    cfg_ok = MT[("h09-tpe-cvobj", s)]["secilen"][j]["deneme"] == i and isinstance(MT[("h09-tpe-cvobj", s)]["secilen"][j]["config"], dict)
                    REF.append({"kol": "h09-tpe-cvobj", "ek_d": "H09", "seed": s, "set": j, "n": n, "deneme": i, "prosedur": "plain",
                                "anahtar": f"{s}|{j}|h09|{i}", "fit_sn_tahmin": 1.97,
                                "config_kaynak": (R[("h09-tpe-cvobj", s)]["run"] + " meta.secilen") if cfg_ok else "KAYITSIZ (Y9) → eğitimsiz ask/tell yeniden oynatma gerekir",
                                "not": "" if cfg_ok else "config kayıtlı değil"})
        # (12) H11 Ek D (compas, eye, Bike): ebeveyn = F1@100 (tekilleşir) + 4 temsil kolu
        if j in H11SET:
            for kol11 in ("ordinal", "hist_ohe", "yerel", "hist_ordinal"):
                REF.append({"kol": f"h11-{kol11}", "ek_d": "H11", "seed": s, "set": j, "n": 100, "deneme": EG[("F1", "cs", s)]["sel"][j][99],
                            "prosedur": kol11, "anahtar": f"{s}|{j}|h11|{kol11}",
                            "fit_sn_tahmin": r4(M[("F4", s)][f"fit_sn__{j}__{kol11}"], 3),
                            "config_kaynak": R[("F4", s)]["run"] + " (θ = F1@100)", "not": ""})
# öncelik katmanı (K5 planı §2): K1 = D2 ana karşılaştırma + M3 + test çıpası; K2 = TUT/benimseme kartlarının Ek D'leri;
# K3 = ÖLDÜR kartlarının Ek D'leri (yalnız "başarısız denemeler" tablosu)
KATMAN = {"baseline (C)": 1, "h08-tpe-llm-n100 (F1)": 1, "rs-g-es-n100 (F2, M3)": 1,
          "h01-es-lr005": 2, "h05-probst": 2, "h02-tpe (val-argmax)": 2, "rs-g (val-argmax)": 2, "rs-g-valsec": 2,
          "h03-cvsec": 2, "LLM-d1 (F1 deneme 1)": 2, "rs-g-cs-n100 (F3)": 2, "tpe-cs": 2, "h09-tpe-cvobj": 2,
          "h11-ordinal": 2, "h11-hist_ohe": 2, "h11-yerel": 2, "h11-hist_ordinal": 2,
          "rs-g-cs": 3, "rs-g-es": 3, "h04-tpe-es": 3, "h06-tpe-cs-top5": 3, "rs-dar": 3, "tpe-dar": 3}
DUZ = {"h02-tpe": C_TPE, "rs-g": C_RS, "h01": C_RS}
for r in REF:
    r["katman"] = KATMAN[r["kol"]]
    kaynak = str(r["config_kaynak"])
    duz = C_TPE if "h02-tpe" in kaynak else (C_RS if ("_rs-g_" in kaynak or "rs-g-cs-n100" in r["kol"] or "h01" in r["kol"]
                                                       or r["kol"] in ("baseline (C)",)) else 1.0)
    r["fit_sn_ust (paralel-2 düzeltmesiz)"] = r4(r["fit_sn_tahmin"] * duz, 3)
REF.sort(key=lambda r: (r["katman"], r["seed"]))
yaz("k5_refit_listesi.csv", REF)
KAT = []
gor_k = set()
for kt in (1, 2, 3):
    rr = [r for r in REF if r["katman"] == kt]
    yeni = [r for r in rr if r["anahtar"] not in gor_k]
    for r in rr:
        gor_k.add(r["anahtar"])
    tek_k = {}
    for r in yeni:
        tek_k.setdefault(r["anahtar"], r)
    KAT.append({"katman": kt, "kollar": " · ".join(sorted({r["kol"] for r in rr})), "satir": len(rr),
                "tekil_marjinal_refit": len(tek_k), "fit_sn_marjinal": r4(sum(r["fit_sn_tahmin"] for r in tek_k.values()), 1),
                "fit_sn_marjinal_ust": r4(sum(r["fit_sn_ust (paralel-2 düzeltmesiz)"] for r in tek_k.values()), 1)})
yaz("k5_katman_maliyet.csv", KAT)
rapor["K5_katman"] = KAT
tek = {}
for r in REF:
    tek.setdefault(r["anahtar"], r)
toplam_tek = sum(r["fit_sn_tahmin"] for r in tek.values())
toplam_ham = sum(r["fit_sn_tahmin"] for r in REF)
kol_ozet = {}
for r in REF:
    k = r["kol"]
    kol_ozet.setdefault(k, {"satir": 0, "fit_sn": 0.0, "ek_d": r["ek_d"]})
    kol_ozet[k]["satir"] += 1
    kol_ozet[k]["fit_sn"] += r["fit_sn_tahmin"]
# tekil anahtarın ilk sahibine göre marjinal maliyet
marj = {}
gor = set()
for r in REF:
    if r["anahtar"] in gor:
        continue
    gor.add(r["anahtar"])
    marj.setdefault(r["kol"], [0, 0.0])
    marj[r["kol"]][0] += 1
    marj[r["kol"]][1] += r["fit_sn_tahmin"]
KO = [{"kol": k, "ek_d": v["ek_d"], "refit_satir": v["satir"], "fit_sn_ham": r4(v["fit_sn"], 1),
       "tekil_marjinal_n": marj.get(k, [0, 0])[0], "tekil_marjinal_sn": r4(marj.get(k, [0, 0.0])[1], 1)} for k, v in kol_ozet.items()]
yaz("k5_kol_ozet.csv", KO)
kayitsiz = [r for r in REF if "KAYITSIZ" in str(r["config_kaynak"])]
rapor["K5"] = {"refit_satir": len(REF), "tekil_refit": len(tek), "fit_sn_ham": toplam_ham, "fit_sn_tekil": toplam_tek,
               "h09_kayitsiz_config": len(kayitsiz), "maks_tekil_fit_sn": max(r["fit_sn_tahmin"] for r in tek.values())}

# ================================================================== test çıpası toleransları (K5 §3.6 ikincil kontrol; değer okunmaz)
NTEST = {"MagicTelescope": 2810, "electricity": 19932, "bank-marketing": 2222, "compas-two-years": 1043, "eye_movements": 1599,
         "cpu_act": 1721, "house_sales": 8130, "Bike_Sharing_Demand": 5166}
CIPA = {}
for r in csv.DictReader(open(WS / "notlar/ham/xgb_default_8set.csv")):
    j = r["data__keyword"]
    if j in CLF:
        ts = json.loads(r["test_scores"]) if r["test_scores"] else None
        k = len(ts) if ts else 1
        mu = float(np.mean(ts)) if ts else None
        CIPA[j] = {"k": k, "fold_test": ts, "ort": mu}
    else:
        CIPA[j] = {"k": {"cpu_act": 3, "house_sales": 1, "Bike_Sharing_Demand": 2}[j], "fold_test": None,
                   "ort": float(r["mean_r2_test"]), "std": float(r["std_r2_test"]) if r["std_r2_test"] else None}
oz = jl(WS / "notlar/ham/xgb_cipa_ozet.json")
for j in SETS:
    if CIPA[j]["ort"] is None:
        CIPA[j]["ort"] = oz[j]["default_test"]
CT = []
for j in SETS:
    k = CIPA[j]["k"]
    p = CIPA[j]["ort"]
    if j in CLF:
        sig_b = np.sqrt(p * (1 - p) / NTEST[j])
        sig_f = float(np.std(CIPA[j]["fold_test"], ddof=1)) if CIPA[j]["fold_test"] and k > 1 else 0.0
    else:
        sig_b = (1 - p) * np.sqrt(2 / NTEST[j]) * (1.6 if j == "Bike_Sharing_Demand" else 1.0)
        sig_f = CIPA[j].get("std") or 0.0
    sig = max(sig_b, sig_f)
    tol = 2 * sig * np.sqrt(1 / k + 1 / 5)
    CT.append({"set": j, "k": k, "cipa_test_ort (seed 0..k−1)": r4(p, 4),
               "cipa_fold_test": " ".join(f"{x:.4f}" for x in CIPA[j]["fold_test"]) if CIPA[j]["fold_test"] else "",
               "sigma": r4(sig, 4), "tolerans_5seed_vs_kfold": r4(tol, 4), "tolerans_fold_esle (2σ_binom/2σ_R2)": r4(2 * sig_b, 4),
               "g_test (RS400 test boşluğu)": GT[j]})
yaz("k5_test_cipa_tolerans.csv", CT)

# ================================================================== özet rapor
def oz(o):
    return {"G": o["G_ort"], "std": o["G_std_seed"], "GA95": o["GA95"], "p": o["wilcoxon_p"], "pozitif": o["pozitif"],
            "negatif": o["negatif"], "d_clf": o["d_clf"], "d_reg": o["d_reg"], "Gj": o["Gj"]}


rapor["ANA"] = {f"{k[0]} @n{k[1]}": oz(v) for k, v in ANA.items()}
rapor["ver"] = ver
json.dump(rapor, open(OUT / "rapor.json", "w"), ensure_ascii=False, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
print("S:", {k: v["ok"] for k, v in S.items()})
print("K5:", rapor["K5"])
