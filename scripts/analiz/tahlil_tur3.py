"""K4c tur-3 tahlili (analiz, mod 2). Yalnız VALIDATION; yeni eğitim / yeniden fit YOK; test okunmaz.

Kartlar: hipotezler/H07.md (2x2 {RS,TPE} x {Grinsztajn, LODO-dar}), H08.md (kör LLM warm-start), H09.md (küçük-4 TPE amacı CV).
Ölçüm tanımı: H04 "ΔG hesabı" (G^G sabit payda g_j; 40-çift iki yönlü Wilcoxon z = Δ/g_j; set-katmanlı seed-bootstrap
%95, 2000 tekrar). Bootstrap RNG: her karşıtlık için TAZE default_rng(12345) (sıra bağımsız; tur-2 betiği tek global RNG
kullanıyordu — beyan).

Koşum seçimi (leaderboard.py'nin "en yeni koşum" kuralı KULLANILMAZ):
  * tur-3 kolları: runs/*/config.json kuyruk == "tur3", rc == 0, metrics_var; (varyant, seed) başına tam 1 (assert).
    tur3-duman / tur3-onucus koşumları (duman-*, onucus3-*) sonuç kümesine girmez.
  * ebeveynler (rs-g-cs, tpe-cs, baseline): varyantlar/ortak/kardes_haritasi_tur3.json run-id'leri; ayrıca
    {tur2-v2, tur2-v3} içinde (varyant, seed) başına tek rc=0 koşum olduğu ve haritayla aynı olduğu assert edilir.
  * M3 kolu rs-g-es: {tur2-v2, tur2-v3} tek rc=0 koşum.
  * tur-1 h02-tpe / rs-g: varyantlar/ortak/tur1_kosum_haritasi.json.

Çalıştır: python scripts/analiz/tahlil_tur3.py [SCRATCH_DIZINI]
  (SCRATCH verilirse leaderboard.py oraya koşturulur ve tutarlılık tablosu yazılır). Çıktı: sonuclar/tahlil-tur3-ek/.
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
OUT = WS / "sonuclar" / "tahlil-tur3-ek"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
        "cpu_act", "house_sales", "Bike_Sharing_Demand"]
CLF, REG = SETS[:5], SETS[5:]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
BUYUK4 = [j for j in SETS if j not in KUCUK4]
EZBER = ["MagicTelescope", "electricity", "bank-marketing"]
G = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
     "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}
NS = [1, 2, 5, 10, 20, 50]
S5 = [0, 1, 2, 3, 4]
T3 = ["rs-dar", "tpe-dar", "h08-tpe-llm", "h09-tpe-cvobj"]
PAR = ["baseline", "rs-g-cs", "tpe-cs"]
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


# ================================================================== koşum envanteri ve seçimi
INV = []
for d in sorted((WS / "runs").iterdir()):
    if not (d / "config.json").exists():
        continue
    c = jl(d / "config.json")
    dn = jl(d / ".done") if (d / ".done").exists() else {}
    INV.append({"run": d.name, "dir": d, "kuyruk": c.get("kuyruk"), "varyant": c["varyant"], "seed": int(c["seed"]),
                "rc": dn.get("rc"), "metrics_var": bool(dn.get("metrics_var")) and (d / "metrics.json").exists(),
                "sure_sn": dn.get("sure_sn"), "bitis": dn.get("bitis")})
BYNAME = {r["run"]: r for r in INV}


def sec(kuyruklar, varyant, seed):
    c = [r for r in INV if r["kuyruk"] in kuyruklar and r["varyant"] == varyant and r["seed"] == seed
         and r["rc"] == 0 and r["metrics_var"]]
    assert len(c) == 1, f"{varyant} s{seed} {kuyruklar}: {[r['run'] for r in c]}"
    return c[0]


R = {}
for v in T3:
    for s in S5:
        R[(v, s)] = sec(("tur3",), v, s)
HAR = jl(WS / "varyantlar/ortak/kardes_haritasi_tur3.json")
har_uyum = []
for v in PAR:
    for s in S5:
        run = HAR["harita"][v][str(s)]
        r = BYNAME[run]
        bag = sec(("tur2-v2", "tur2-v3"), v, s)
        ok = int(r["rc"] == 0 and r["metrics_var"] and r["varyant"] == v and r["seed"] == s and bag["run"] == run)
        har_uyum.append({"kol": v, "seed": s, "harita_run": run, "kuyruk": r["kuyruk"], "bagimsiz_secim": bag["run"],
                         "esit_ve_gecerli": ok})
        R[(v, s)] = r
for s in S5:
    R[("rs-g-es", s)] = sec(("tur2-v2", "tur2-v3"), "rs-g-es", s)
T1H = jl(WS / "varyantlar/ortak/tur1_kosum_haritasi.json")["harita"]
T1 = {(v, s): BYNAME[T1H[v][str(s)]] for v in ("h02-tpe", "rs-g") for s in S5}
yaz("S_kardes_haritasi_uyum.csv", har_uyum)
M = {k: jl(r["dir"] / "metrics.json") for k, r in R.items()}
secim = [{"kol": v, "seed": s, "run": R[(v, s)]["run"], "kuyruk": R[(v, s)]["kuyruk"], "sure_sn": R[(v, s)]["sure_sn"]}
         for v in T3 + PAR + ["rs-g-es"] for s in S5]
yaz("kosum_secimi.csv", secim)
rapor["harita_uyum"] = f"{sum(r['esit_ve_gecerli'] for r in har_uyum)}/{len(har_uyum)}"
rapor["tur3_rc_sifir_degil"] = [r["run"] for r in INV if str(r["kuyruk"]).startswith("tur3") and r["rc"] != 0]
rapor["tur3_kosum_n"] = sum(1 for r in INV if r["kuyruk"] == "tur3")

# meta.json içindeki ebeveyn/kardeş referansları ile bizim eşleştirme aynı mı
meta_uyum = []
for v in T3:
    for s in S5:
        mt = jl(R[(v, s)]["dir"] / "meta.json")
        bek = {"baseline_run": R[("baseline", s)]["run"], "rs_g_cs_run": R[("rs-g-cs", s)]["run"],
               "tpe_cs_run": R[("tpe-cs", s)]["run"], "h02_tpe_run": T1[("h02-tpe", s)]["run"],
               "kardes_run": R[("rs-dar", s)]["run"]}
        for k, b in bek.items():
            if k in mt:
                meta_uyum.append({"kol": v, "seed": s, "anahtar": k, "meta": mt[k], "bizim": b, "esit": int(mt[k] == b)})
yaz("S_meta_referans_uyum.csv", meta_uyum)
rapor["meta_referans_uyum"] = f"{sum(r['esit'] for r in meta_uyum)}/{len(meta_uyum)}"


# ================================================================== yardımcılar
def vsc(v, s, j, n=None):
    return M[(v, s)][f"val_score__{j}" + (f"@n{n}" if n else "")]


def gw(m, suf=""):
    return float(np.mean([m[f"val_score__{j}{suf}"] / G[j] for j in SETS]))


def trials_oku(p, n=50):
    T = {j: [] for j in SETS}
    for r in csv.DictReader(open(p)):
        if int(r["deneme"]) < n and r["set"] in T:
            T[r["set"]].append(r)
    for j in T:
        T[j].sort(key=lambda r: int(r["deneme"]))
    return T


def cv_oku(p):
    C = {}
    for r in csv.DictReader(open(p)):
        C[(r["set"], int(r["deneme"]))] = r
    return C


def D_of(var, ref, sets=SETS, n=50, aubc=False):
    D = {}
    for j in sets:
        if aubc:
            a = np.array([np.mean([vsc(var, s, j, k) for k in NS]) for s in S5])
            b = np.array([np.mean([vsc(ref, s, j, k) for k in NS]) for s in S5])
        else:
            a = np.array([vsc(var, s, j, n) if n else vsc(var, s, j) for s in S5])
            b = np.array([(vsc(ref, s, j, n) if ref != "baseline" else vsc(ref, s, j)) if n else vsc(ref, s, j) for s in S5])
        D[j] = a - b
    return D


def g_ozet(D, sets=None):
    sets = sets or list(D)
    rng = np.random.default_rng(12345)
    Gj = {j: float(D[j].mean() / G[j]) for j in sets}
    z = np.concatenate([D[j] / G[j] for j in sets])
    nz = int(np.sum(z != 0))
    w = stats.wilcoxon(z) if nz > 0 else None
    seedG = [float(np.mean([D[j][i] / G[j] for j in sets])) for i in range(5)]
    boot = [np.mean([D[j][rng.integers(0, 5, 5)].mean() / G[j] for j in sets]) for _ in range(B)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    clf = [j for j in sets if j in CLF]
    reg = [j for j in sets if j in REG]
    return {"G_ort": float(np.mean(list(Gj.values()))), "G_std_seed": float(np.std(seedG, ddof=1)), "G_seed": seedG,
            "GA95": [float(lo), float(hi)], "wilcoxon_n": int(len(z)), "wilcoxon_sifirdisi": nz,
            "wilcoxon_p": float(w.pvalue) if w else 1.0, "pozitif": int((z > 0).sum()), "negatif": int((z < 0).sum()),
            "d_clf": float(np.mean([D[j].mean() for j in clf])) if clf else None,
            "d_reg": float(np.mean([D[j].mean() for j in reg])) if reg else None,
            "Gj": Gj, "Dj": {j: float(D[j].mean()) for j in sets}, "Dj_min": {j: float(D[j].min()) for j in sets},
            "Dj_max": {j: float(D[j].max()) for j in sets}, "Dj_pozitif": {j: int((D[j] > 0).sum()) for j in sets},
            "Dj_sifir": {j: int((D[j] == 0).sum()) for j in sets}}


def seed_ozet(x):
    x = np.asarray(x, float)
    return {"ort": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x), "pozitif": int((x > 0).sum()),
            "t_p": float(stats.ttest_1samp(x, 0).pvalue) if x.std() > 0 else 1.0}


def kontrast_satir(ad, o):
    return {"karsitlik": ad, "G_ort": o["G_ort"], "G_std_seed": o["G_std_seed"], "GA_lo": o["GA95"][0],
            "GA_hi": o["GA95"][1], "wilcoxon_p": o["wilcoxon_p"], "wilcoxon_n": o["wilcoxon_n"],
            "sifirdisi": o["wilcoxon_sifirdisi"], "pozitif": o["pozitif"], "negatif": o["negatif"],
            "seed_degerleri": " ".join(f"{x:+.3f}" for x in o["G_seed"]), "d_clf": o["d_clf"], "d_reg": o["d_reg"]}


# ================================================================== S-denetimleri (eğitimsiz)
S = {}
# S1: Gw yeniden hesap
fark = []
for (v, s), m in M.items():
    if "val_Gw" in m:
        fark.append(abs(gw(m) - m["val_Gw"]))
    for n in NS:
        if f"val_Gw_cs@n{n}" in m:
            fark.append(abs(m[f"val_Gw_cs@n{n}"] - gw(m, f"@n{n}")))
    if "val_AUBC_cs" in m:
        fark.append(abs(m["val_AUBC_cs"] - np.mean([m[f"val_Gw_cs@n{n}"] for n in NS])))
S["S1_Gw_yeniden_hesap_maxfark"] = float(max(fark))
# S2: n=1 = C (baseline) her tur-3 kolunda
S["S2_n1_eq_C"] = {v: f"{sum(repr(vsc(v, s, j, 1)) == repr(vsc('baseline', s, j)) for s in S5 for j in SETS)}/40" for v in T3}
# S3: yapısal eşitlikler
s3 = {"rsdar_vs_tpedar_n<=10": 0, "h09_vs_tpecs_n<=10": 0, "h09_buyuk4_tum_n": 0}
for s in S5:
    for j in SETS:
        for n in (1, 2, 5, 10):
            s3["rsdar_vs_tpedar_n<=10"] += int(repr(vsc("rs-dar", s, j, n)) == repr(vsc("tpe-dar", s, j, n)))
            s3["h09_vs_tpecs_n<=10"] += int(repr(vsc("h09-tpe-cvobj", s, j, n)) == repr(vsc("tpe-cs", s, j, n)))
        if j in BUYUK4:
            for n in NS:
                s3["h09_buyuk4_tum_n"] += int(repr(vsc("h09-tpe-cvobj", s, j, n)) == repr(vsc("tpe-cs", s, j, n)))
S["S3_yapisal"] = {k: f"{x}/{160 if 'n<=10' in k else 120}" for k, x in s3.items()}
# S4: mekanik anahtarlar
BEK = {"rs-dar": {"c_cv_esit": 1, "uzay_disi_n": 0, "lodo_kendi_set_n": 0, "iyi_bolge_esit": 1, "cs_mekanik_ihlal_n": 0,
                  "secilen_yeniden_fit_esit": 1, "c_baseline_esit": 1, "n_deneme": 50},
       "tpe-dar": {"ilk11_ayni": 1, "cv_0_10_kopya": 1, "uzay_disi_n": 0, "lodo_kendi_set_n": 0, "iyi_bolge_esit": 1,
                   "cs_mekanik_ihlal_n": 0, "secilen_yeniden_fit_esit": 1, "c_baseline_esit": 1, "n_deneme": 50},
       "h08-tpe-llm": {"llm_l69_ayni": 1, "llm_oneri_aralik_ici": 1, "llm_oneri_sayisi": 5, "llm_arac_cagrisi_n": 0,
                       "llm_gecersiz_n": 0, "cs_mekanik_ihlal_n": 0, "secilen_yeniden_fit_esit": 1, "c_baseline_esit": 1,
                       "llm_lr_kucuk_pay": 0.0, "n_deneme": 50},
       "h09-tpe-cvobj": {"cvobj_ilk10_cv_esit": 1, "cvobj_kat_val_kesisim_n": 0, "cvobj_n10_esit": 1,
                         "cvobj_kopya_fit_esit": 1, "cvobj_buyuk4_esit": 1, "n_deneme": 50}}
mek = []
for v in T3:
    for s in S5:
        for k, b in BEK[v].items():
            d = M[(v, s)].get(k, "YOK")
            mek.append({"kol": v, "seed": s, "anahtar": k, "deger": d, "beklenen": b, "ok": int(d == b)})
yaz("S4_mekanik_anahtarlar.csv", mek)
S["S4_mekanik"] = f"{sum(r['ok'] for r in mek)}/{len(mek)}"

# trials / cv havuzları
HV = {}
for s in S5:
    Th = trials_oku(T1[("h02-tpe", s)]["dir"] / "trials.csv")
    Ch = cv_oku(R[("tpe-cs", s)]["dir"] / "cv_skorlari.csv")
    HV[("tpe-cs", s)] = (Th, Ch)
    Crs = cv_oku(R[("rs-g-cs", s)]["dir"] / "cv_skorlari.csv")
    HV[("rs-g-cs", s)] = (trials_oku(T1[("rs-g", s)]["dir"] / "trials.csv"), Crs)
    for v in ("rs-dar", "tpe-dar", "h08-tpe-llm"):
        HV[(v, s)] = (trials_oku(R[(v, s)]["dir"] / "trials.csv"), cv_oku(R[(v, s)]["dir"] / "cv_skorlari.csv"))
    HV[("h09-tpe-cvobj", s)] = (None, cv_oku(R[("h09-tpe-cvobj", s)]["dir"] / "cv_skorlari.csv"))


def cs_sec(vals, cvs, j, n):
    x = cvs[:n] if j in KUCUK4 else vals[:n]
    return int(np.argmax(x))


# S5: CS seçiminin bağımsız yeniden hesabı
s5 = {"hucre": 0, "esit": 0}
for v in ("rs-dar", "tpe-dar", "h08-tpe-llm"):
    for s in S5:
        T, C = HV[(v, s)]
        for j in SETS:
            vals = [float(r["val"]) for r in T[j]]
            cvs = [float(C[(j, i)]["ort"]) for i in range(50)] if j in KUCUK4 else None
            for n in NS:
                i = cs_sec(vals, cvs, j, n)
                s5["hucre"] += 1
                s5["esit"] += int(i == M[(v, s)][f"secilen_deneme__{j}@n{n}"] and repr(vals[i]) == repr(vsc(v, s, j, n)))
s5h = {"hucre": 0, "esit": 0}
for s in S5:
    C = HV[("h09-tpe-cvobj", s)][1]
    for j in KUCUK4:
        cvs = [float(C[(j, i)]["ort"]) for i in range(50)]
        for n in NS:
            s5h["hucre"] += 1
            s5h["esit"] += int(cs_sec(None, cvs, j, n) == M[("h09-tpe-cvobj", s)][f"secilen_deneme__{j}@n{n}"])
S["S5_CS_yeniden_secim_dar_llm"] = f"{s5['esit']}/{s5['hucre']}"
S["S5_CS_yeniden_secim_h09_kucuk4"] = f"{s5h['esit']}/{s5h['hucre']}"

# S6: dar uzay denetimi (deneme 1-49 S_-j içinde, sabitler eşit; rs-dar = liste)
UZ = jl(WS / "varyantlar/h07-dar/uzay_lodo.json")["setler"]
HP4 = ["learning_rate", "max_depth", "min_child_weight", "reg_alpha"]
SAB = ["subsample", "colsample_bytree", "colsample_bylevel", "reg_lambda", "gamma"]
s6 = {"deneme": 0, "uzay_ici": 0, "sabit_esit": 0, "rsdar_liste_esit": 0, "rsdar_liste_n": 0, "tpedar_ilk11_val_esit": 0,
      "tpedar_ilk11_n": 0}
for s in S5:
    L = jl(WS / f"varyantlar/h07-dar/liste_dar_s{s}.json")["liste"]
    for v in ("rs-dar", "tpe-dar"):
        T = HV[(v, s)][0]
        for j in SETS:
            u = UZ[j]
            for r in T[j][1:]:
                s6["deneme"] += 1
                ok = all(u["aralik"][h]["alt"] - 1e-12 <= float(r[h]) <= u["aralik"][h]["ust"] + 1e-12 for h in HP4)
                s6["uzay_ici"] += int(ok)
                s6["sabit_esit"] += int(all(abs(float(r[h]) - float(u["sabit"][h])) < 1e-12 for h in SAB))
            if v == "rs-dar":
                for i, r in enumerate(T[j][1:], 1):
                    s6["rsdar_liste_n"] += 1
                    s6["rsdar_liste_esit"] += int(all(abs(float(r[h]) - float(L[j][i][h])) < 1e-12 for h in HP4))
    for j in SETS:
        for i in range(11):
            s6["tpedar_ilk11_n"] += 1
            s6["tpedar_ilk11_val_esit"] += int(HV[("rs-dar", s)][0][j][i]["val"] == HV[("tpe-dar", s)][0][j][i]["val"])
S["S6_dar_uzay"] = s6

# S7: H08 önerileri trials'ta birebir; 0, 6-9 val = h02-tpe; oneriler.json sha256
ON = jl(WS / "varyantlar/h08-llm/oneriler.json")
sha_file = open(WS / "varyantlar/h08-llm/oneriler.sha256").read()
sha_now = hashlib.sha256(open(WS / "varyantlar/h08-llm/oneriler.json", "rb").read()).hexdigest()
HPALL = ["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "colsample_bylevel", "gamma",
         "reg_alpha", "reg_lambda"]
s7 = {"oneri_hucre": 0, "oneri_esit": 0, "l069_hucre": 0, "l069_val_esit": 0}
for s in S5:
    T = HV[("h08-tpe-llm", s)][0]
    Th = HV[("tpe-cs", s)][0]
    for j in SETS:
        for i in range(1, 6):
            s7["oneri_hucre"] += 1
            o = ON[j]["oneriler"][i - 1]
            s7["oneri_esit"] += int(all(abs(float(T[j][i][h]) - float(o[h])) < 1e-12 for h in HPALL)
                                    and T[j][i]["kaynak"] == "llm")
        for i in (0, 6, 7, 8, 9):
            s7["l069_hucre"] += 1
            s7["l069_val_esit"] += int(T[j][i]["val"] == Th[j][i]["val"])
S["S7_h08"] = {**s7, "oneriler_sha256_dosyada": sha_now in sha_file, "sha256": sha_now[:12]}
# S8: C'nin CV'si (rs-dar deneme 0) ve h09 deneme 0-9 CV'si = rs-g-cs cv_skorlari
s8 = {"rsdar_c_cv": 0, "rsdar_c_n": 0, "h09_ilk10": 0, "h09_ilk10_n": 0}
for s in S5:
    Crs = HV[("rs-g-cs", s)][1]
    for j in KUCUK4:
        s8["rsdar_c_n"] += 1
        s8["rsdar_c_cv"] += int(HV[("rs-dar", s)][1][(j, 0)]["ort"] == Crs[(j, 0)]["ort"])
        for i in range(10):
            s8["h09_ilk10_n"] += 1
            s8["h09_ilk10"] += int(HV[("h09-tpe-cvobj", s)][1][(j, i)]["ort"] == Crs[(j, i)]["ort"])
S["S8_cv_kopya"] = s8
rapor["S"] = S

# ================================================================== bit-bit aynı hücreler (plasebo taraması)
bitbit = []
for v, ref in (("tpe-dar", "tpe-cs"), ("rs-dar", "rs-g-cs"), ("h08-tpe-llm", "tpe-cs"), ("h09-tpe-cvobj", "tpe-cs")):
    for grp, sets in (("8set", SETS), ("kucuk4", KUCUK4), ("buyuk4", BUYUK4)):
        n_es = sum(repr(vsc(v, s, j, 50)) == repr(vsc(ref, s, j, 50)) for s in S5 for j in sets)
        bitbit.append({"kol": v, "ebeveyn": ref, "grup": grp, "n50_ayni_hucre": n_es, "toplam": 5 * len(sets),
                       "secilen_deneme_ayni": sum(M[(v, s)][f"secilen_deneme__{j}@n50"] == M[(ref, s)][f"secilen_deneme__{j}@n50"]
                                                  for s in S5 for j in sets)})
yaz("bitbit_ayni_hucre.csv", bitbit)
rapor["bitbit"] = bitbit

# ================================================================== kol özeti ve G(n) eğrileri (C'ye göre)
KOLL = ["rs-g-cs", "rs-g-es", "tpe-cs", "rs-dar", "tpe-dar", "h08-tpe-llm", "h09-tpe-cvobj"]
kol_tab, egri = [], []
for v in KOLL:
    o = g_ozet(D_of(v, "baseline", n=50))
    clf = [np.mean([vsc(v, s, j) for j in CLF]) for s in S5]
    reg = [np.mean([vsc(v, s, j) for j in REG]) for s in S5]
    aubc = [M[(v, s)]["val_AUBC_cs"] - M[("baseline", s)]["val_Gw"] for s in S5]
    kol_tab.append({"kol": v, "n": 5, "clf_ort": np.mean(clf), "clf_std": np.std(clf, ddof=1), "reg_ort": np.mean(reg),
                    "reg_std": np.std(reg, ddof=1), "G_cs@50": o["G_ort"], "G_std": o["G_std_seed"], "GA_lo": o["GA95"][0],
                    "GA_hi": o["GA95"][1], "AUBC_cs_G": np.mean(aubc), "AUBC_std": np.std(aubc, ddof=1),
                    "kosum_sure_sn_ort": np.mean([R[(v, s)]["sure_sn"] for s in S5]),
                    "egitim_sure_sn_ort": np.mean([M[(v, s)].get("egitim_sure_sn", np.nan) for s in S5])})
    for n in NS:
        x = [M[(v, s)][f"val_Gw_cs@n{n}"] - M[("baseline", s)]["val_Gw"] for s in S5]
        egri.append({"kol": v, "n": n, "G_cs_ort": np.mean(x), "G_cs_std": np.std(x, ddof=1)})
yaz("kol_ozet.csv", kol_tab)
yaz("G_egrisi.csv", egri)
rapor["kol_ozet"] = kol_tab
EG = {(r["kol"], r["n"]): r["G_cs_ort"] for r in egri}

# ================================================================== H07
H7 = {}
DK = {"dG_TPE (tpe-dar - tpe-cs) [KARAR]": ("tpe-dar", "tpe-cs"), "dG_RS (rs-dar - rs-g-cs)": ("rs-dar", "rs-g-cs"),
      "ornekleyici_dar (tpe-dar - rs-dar)": ("tpe-dar", "rs-dar"),
      "ornekleyici_Grinsztajn (tpe-cs - rs-g-cs)": ("tpe-cs", "rs-g-cs"),
      "rs-dar - rs-g-es (M3 bilgi)": ("rs-dar", "rs-g-es")}
Dk = {ad: D_of(a, b) for ad, (a, b) in DK.items()}
for ad in DK:
    H7[ad] = g_ozet(Dk[ad])
Dt, Dr = Dk["dG_TPE (tpe-dar - tpe-cs) [KARAR]"], Dk["dG_RS (rs-dar - rs-g-cs)"]
H7["uzay_ana_etki ((dG_TPE+dG_RS)/2)"] = g_ozet({j: (Dt[j] + Dr[j]) / 2 for j in SETS})
H7["etkilesim (dG_TPE - dG_RS)"] = g_ozet({j: Dt[j] - Dr[j] for j in SETS})
SET7E = [j for j in SETS if j != "electricity"]
H7["dG_TPE_electricity_haric_7set"] = g_ozet({j: Dt[j] for j in SET7E})
H7["dG_RS_electricity_haric_7set"] = g_ozet({j: Dr[j] for j in SET7E})
H7["dAUBC_cs (tpe-dar - tpe-cs)"] = g_ozet(D_of("tpe-dar", "tpe-cs", aubc=True))
H7["dAUBC_cs (rs-dar - rs-g-cs)"] = g_ozet(D_of("rs-dar", "rs-g-cs", aubc=True))
for ad, (a, b) in [("tpe-dar - tpe-cs", ("tpe-dar", "tpe-cs")), ("rs-dar - rs-g-cs", ("rs-dar", "rs-g-cs"))]:
    H7[f"dG@n {ad}"] = {n: float(np.mean([M[(a, s)][f"val_Gw_cs@n{n}"] - M[(b, s)][f"val_Gw_cs@n{n}"] for s in S5])) for n in NS}
    H7[f"dGw_valargmax@50 {ad}"] = seed_ozet([M[(a, s)]["val_Gw@n50"] - M[(b, s)]["val_Gw@n50"] for s in S5])
H7["ornekleyici_dar_7set_elec_haric"] = g_ozet({j: Dk["ornekleyici_dar (tpe-dar - rs-dar)"][j] for j in SET7E})
H7["ornekleyici_Grinsztajn_7set_elec_haric"] = g_ozet({j: Dk["ornekleyici_Grinsztajn (tpe-cs - rs-g-cs)"][j] for j in SET7E})
H7["G_cs@10_dar"] = seed_ozet([M[("tpe-dar", s)]["val_Gw_cs@n10"] - M[("baseline", s)]["val_Gw"] for s in S5])
kart_tab = [kontrast_satir(ad, o) for ad, o in H7.items() if isinstance(o, dict) and "G_ort" in o]
yaz("H07_karsitliklar.csv", kart_tab)

# set başına
sb7 = []
for j in SETS:
    row = {"set": j, "g_j": G[j]}
    for v in ("rs-g-cs", "tpe-cs", "rs-dar", "tpe-dar", "rs-g-es"):
        row[f"Gj_{v}"] = float(np.mean([vsc(v, s, j) - vsc("baseline", s, j) for s in S5]) / G[j])
        row[f"hamdC_{v}"] = float(np.mean([vsc(v, s, j) - vsc("baseline", s, j) for s in S5]))
    for ad, k in (("dTPE", "dG_TPE (tpe-dar - tpe-cs) [KARAR]"), ("dRS", "dG_RS (rs-dar - rs-g-cs)")):
        row[f"{ad}_ham"] = H7[k]["Dj"][j]
        row[f"{ad}_ham_min"] = H7[k]["Dj_min"][j]
        row[f"{ad}_ham_max"] = H7[k]["Dj_max"][j]
        row[f"{ad}_Gj"] = H7[k]["Gj"][j]
        row[f"{ad}_pozitif_seed"] = H7[k]["Dj_pozitif"][j]
    row["etkilesim_Gj"] = row["dTPE_Gj"] - row["dRS_Gj"]
    for v in ("rs-dar", "tpe-dar"):
        row[f"secilen_C_seed_n_{v}"] = sum(M[(v, s)][f"secilen_deneme__{j}@n50"] == 0 for s in S5)
        row[f"trainval_acik_{v}"] = float(np.mean([M[(v, s)][f"train_score__{j}"] - vsc(v, s, j) for s in S5]))
    row["trainval_acik_tpe-cs"] = float(np.mean([M[("tpe-cs", s)][f"train_score__{j}"] - vsc("tpe-cs", s, j) for s in S5])) \
        if f"train_score__{j}" in M[("tpe-cs", 0)] else None
    # dar uzayda C dışı en iyi deneme (1-49) vs C, rs-dar ve tpe-dar havuzu
    for v in ("rs-dar", "tpe-dar"):
        row[f"en_iyi_C_disi_eksi_C_{v}"] = float(np.mean([max(float(r["val"]) for r in HV[(v, s)][0][j][1:]) -
                                                          float(HV[(v, s)][0][j][0]["val"]) for s in S5]))
    row["lr_ust_dar"] = UZ[j]["aralik"]["learning_rate"]["ust"]
    row["lr_alt_dar"] = UZ[j]["aralik"]["learning_rate"]["alt"]
    row["depth_alt_dar"] = UZ[j]["aralik"]["max_depth"]["alt"]
    row["subsample_sabit"] = UZ[j]["sabit"]["subsample"]
    # tpe-cs'nin seçtiği konfig dar kutunun içinde mi (4 HP) + seçilen subsample
    ic, ssub, slr = 0, [], []
    for s in S5:
        T = HV[("tpe-cs", s)][0]
        i = M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"]
        r = T[j][i]
        ic += int(all(UZ[j]["aralik"][h]["alt"] <= float(r[h]) <= UZ[j]["aralik"][h]["ust"] for h in HP4))
        ssub.append(float(r["subsample"]))
        slr.append(float(r["learning_rate"]))
    row["tpecs_secilen_dar_kutu_ici_n"] = ic
    row["tpecs_secilen_lr_medyan"] = float(np.median(slr))
    row["tpecs_secilen_subsample_medyan"] = float(np.median(ssub))
    sb7.append(row)
yaz("H07_set_basina.csv", sb7)
# lr<1e-3 payı (deneme 1-49), derinlik
hp7 = []
for v in ("rs-g-cs", "tpe-cs", "rs-dar", "tpe-dar"):
    for j in SETS:
        lr = np.concatenate([[float(r["learning_rate"]) for r in HV[(v, s)][0][j][1:50]] for s in S5])
        dp = np.concatenate([[int(r["max_depth"]) for r in HV[(v, s)][0][j][1:50]] for s in S5])
        hp7.append({"kol": v, "set": j, "lr<1e-3_pay_1_49": float(np.mean(lr < 1e-3)), "lr_medyan_1_49": float(np.median(lr)),
                    "depth_medyan_1_49": float(np.median(dp))})
yaz("H07_hp_davranis.csv", hp7)
H7["lr<1e-3_pay_ort"] = {v: float(np.mean([r["lr<1e-3_pay_1_49"] for r in hp7 if r["kol"] == v]))
                         for v in ("rs-g-cs", "tpe-cs", "rs-dar", "tpe-dar")}
# G^RS (payda rs-g-cs@50 ortalama Δ)
grs = []
Drs = D_of("rs-g-cs", "baseline")
for v in ("tpe-cs", "rs-dar", "tpe-dar", "h08-tpe-llm", "h09-tpe-cvobj", "rs-g-es"):
    Dv = D_of(v, "baseline")
    r = {j: float(Dv[j].mean() / Drs[j].mean()) for j in SETS}
    grs.append({"kol": v, **{f"GRS_{j}": r[j] for j in SETS}, "GRS_ort": float(np.mean(list(r.values()))),
                "GRS_med": float(np.median(list(r.values())))})
yaz("G_RS_set_basina.csv", grs)
# maliyet
mal = []
for s in S5:
    mal.append({"seed": s, "rsdar_kosum_sn": R[("rs-dar", s)]["sure_sn"], "tpedar_kosum_sn": R[("tpe-dar", s)]["sure_sn"],
                "h08_kosum_sn": R[("h08-tpe-llm", s)]["sure_sn"], "h09_kosum_sn": R[("h09-tpe-cvobj", s)]["sure_sn"],
                "rsdar_fit_sn_set_deneme": M[("rs-dar", s)]["fit_sn_ort"], "tpedar_fit_sn_set_deneme": M[("tpe-dar", s)]["fit_sn_ort"],
                "h08_fit_sn_set_deneme": M[("h08-tpe-llm", s)]["fit_sn_ort"],
                "sure_orani_tpedar_vs_rsdar": M[("tpe-dar", s)]["sure_orani_tpedar_vs_rsdar"],
                "h08_sure@n50_vs_rsdar_ayni_kuyruk": M[("h08-tpe-llm", s)]["sure@n50"] / M[("rs-dar", s)]["sure@n50"],
                "cv_sn_rsdar": M[("rs-dar", s)]["cv_sn_aday_set"], "cv_sn_tpedar": M[("tpe-dar", s)]["cv_sn_aday_set"],
                "cv_sn_h08": M[("h08-tpe-llm", s)]["cv_sn_aday_set"], "cv_sn_h09": M[("h09-tpe-cvobj", s)]["cv_sn_aday_set"],
                "cv_sn_tpecs_tur2": M[("tpe-cs", s)]["cv_sn_aday_set"], "cv_sn_rsgcs_tur2": M[("rs-g-cs", s)]["cv_sn_aday_set"],
                "maliyet_orani_rsdar": M[("rs-dar", s)]["maliyet_tahmin_orani"],
                "maliyet_orani_tpedar": M[("tpe-dar", s)]["maliyet_tahmin_orani"],
                "maliyet_orani_h08": M[("h08-tpe-llm", s)]["maliyet_tahmin_orani"],
                "maliyet_orani_h09": M[("h09-tpe-cvobj", s)]["maliyet_tahmin_orani"]})
yaz("maliyet_tur3.csv", mal)
rapor["maliyet"] = {k: seed_ozet([r[k] for r in mal]) for k in mal[0] if k != "seed"}
rapor["H07"] = H7

# ================================================================== H08
H8 = {}
H8["dAUBC_cs [KARAR]"] = g_ozet(D_of("h08-tpe-llm", "tpe-cs", aubc=True))
H8["dAUBC_cs_seed"] = seed_ozet([M[("h08-tpe-llm", s)]["val_AUBC_cs"] - M[("tpe-cs", s)]["val_AUBC_cs"] for s in S5])
H8["dG@50"] = g_ozet(D_of("h08-tpe-llm", "tpe-cs", n=50))
for n in NS:
    H8[f"dG@{n}"] = g_ozet(D_of("h08-tpe-llm", "tpe-cs", n=n)) if n > 1 else None
H8["G_cs@n_h08"] = {n: EG[("h08-tpe-llm", n)] for n in NS}
H8["G_cs@n_tpecs"] = {n: EG[("tpe-cs", n)] for n in NS}
H8["ezber_alt_grup_dAUBC {Magic,elec,bank}"] = g_ozet({j: D_of("h08-tpe-llm", "tpe-cs", aubc=True)[j] for j in EZBER})
H8["ezber_disi_dAUBC (5 set)"] = g_ozet({j: D_of("h08-tpe-llm", "tpe-cs", aubc=True)[j] for j in SETS if j not in EZBER})
H8["dGw_valargmax@50"] = seed_ozet([M[("h08-tpe-llm", s)]["val_Gw@n50"] - M[("tpe-cs", s)]["val_Gw@n50"] for s in S5])
H8["G_llm_d1_vsC"] = seed_ozet([M[("h08-tpe-llm", s)]["G_llm_d1_vsC"] for s in S5])
H8["G_llm_best5_vsC"] = seed_ozet([M[("h08-tpe-llm", s)]["G_llm_best5_vsC"] for s in S5])
# Not: L_s[1..5]'in C'siz tek-başına G'si regresyonda lr~1e-5 yüzünden R^2 << 0 verir (anlamsız büyük negatif); ebeveynin
# karşılaştırılabilir değeri C dahil val-argmax (n = 6) olarak verilir.
H8["G_Ls_0_5_valargmax_vsC (ebeveyn, C dahil)"] = seed_ozet(
    [float(np.mean([(max(float(r["val"]) for r in HV[("tpe-cs", s)][0][j][0:6]) - vsc("baseline", s, j)) / G[j] for j in SETS]))
     for s in S5])
H8["G_llm_0_5_valargmax_vsC (C dahil)"] = seed_ozet(
    [float(np.mean([(max(float(r["val"]) for r in HV[("h08-tpe-llm", s)][0][j][0:6]) - vsc("baseline", s, j)) / G[j] for j in SETS]))
     for s in S5])
SET7E8 = [j for j in SETS if j != "electricity"]
H8["G_llm_d1_vsC_electricity_haric"] = seed_ozet(
    [float(np.mean([(M[("h08-tpe-llm", s)][f"llm_d1_val__{j}"] - vsc("baseline", s, j)) / G[j] for j in SET7E8])) for s in S5])
kart_tab8 = [kontrast_satir(ad, o) for ad, o in H8.items() if isinstance(o, dict) and "G_ort" in o]
yaz("H08_karsitliklar.csv", kart_tab8)
# set başına
IYI = {}
for r in csv.DictReader(open(WS / "sonuclar/hata-analizi-ek/hp_iyi_bolge.csv")):
    IYI[(r["set"], r["hp"])] = (float(r["ust%5_c10"]), float(r["ust%5_c90"]))
sb8 = []
Da = D_of("h08-tpe-llm", "tpe-cs", aubc=True)
for j in SETS:
    d1 = [(M[("h08-tpe-llm", s)][f"llm_d1_val__{j}"] - vsc("baseline", s, j)) / G[j] for s in S5]
    b5 = [(M[("h08-tpe-llm", s)][f"llm_best5_val__{j}"] - vsc("baseline", s, j)) / G[j] for s in S5]
    rs5 = [(max(float(r["val"]) for r in HV[("tpe-cs", s)][0][j][0:6]) - vsc("baseline", s, j)) / G[j] for s in S5]
    oner = ON[j]["oneriler"]
    ayni_oneri = 0
    oneri_iyi = {h: float(np.mean([IYI[(j, h)][0] <= float(o[h]) <= IYI[(j, h)][1] for o in oner]))
                 for h in ("learning_rate", "max_depth", "min_child_weight")}
    # TPE önerileri (10-49) ebeveynle aynı mı
    tpe_ayni = 0
    for s in S5:
        Tl, Th = HV[("h08-tpe-llm", s)][0], HV[("tpe-cs", s)][0]
        tpe_ayni += sum(all(Tl[j][i][h] == Th[j][i][h] for h in HPALL) for i in range(10, 50))
    sb8.append({"set": j, "g_j": G[j], "dAUBC_Gj": float(Da[j].mean() / G[j]),
                "dAUBC_pozitif_seed": int((Da[j] > 0).sum()),
                "dG@2_Gj": float(np.mean([vsc("h08-tpe-llm", s, j, 2) - vsc("tpe-cs", s, j, 2) for s in S5]) / G[j]),
                "dG@5_Gj": float(np.mean([vsc("h08-tpe-llm", s, j, 5) - vsc("tpe-cs", s, j, 5) for s in S5]) / G[j]),
                "dG@10_Gj": float(np.mean([vsc("h08-tpe-llm", s, j, 10) - vsc("tpe-cs", s, j, 10) for s in S5]) / G[j]),
                "dG@20_Gj": float(np.mean([vsc("h08-tpe-llm", s, j, 20) - vsc("tpe-cs", s, j, 20) for s in S5]) / G[j]),
                "dG@50_Gj": H8["dG@50"]["Gj"][j], "dG@50_ham": H8["dG@50"]["Dj"][j],
                "dG@50_ham_min": H8["dG@50"]["Dj_min"][j], "dG@50_ham_max": H8["dG@50"]["Dj_max"][j],
                "dG@50_pozitif_seed": H8["dG@50"]["Dj_pozitif"][j],
                "G_llm_d1": float(np.mean(d1)), "G_llm_best5": float(np.mean(b5)), "G_Ls_0_5_valargmax(ebeveyn, C dahil)": float(np.mean(rs5)),
                "G@2_h08": float(np.mean([vsc("h08-tpe-llm", s, j, 2) - vsc("baseline", s, j) for s in S5]) / G[j]),
                "elec_n2_ham_vsC": float(np.mean([vsc("h08-tpe-llm", s, j, 2) - vsc("baseline", s, j) for s in S5])),
                "oneri_lr": " ".join(f"{o['learning_rate']:g}" for o in oner),
                "oneri_depth": " ".join(str(o["max_depth"]) for o in oner),
                "oneri_mcw": " ".join(str(o["min_child_weight"]) for o in oner),
                "oneri_lrXagac_max": max(o["learning_rate"] for o in oner) * 1000,
                "oneri_iyi_bolge_payi_lr": oneri_iyi["learning_rate"], "oneri_iyi_bolge_payi_depth": oneri_iyi["max_depth"],
                "oneri_iyi_bolge_payi_mcw": oneri_iyi["min_child_weight"],
                "tpe10_49_ebeveynle_ayni_n(/200)": tpe_ayni,
                "secilen@50_ebeveynle_ayni_seed": sum(M[("h08-tpe-llm", s)][f"secilen_deneme__{j}@n50"] ==
                                                      M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"] for s in S5),
                "secilen@50_llm(1-5)_seed": sum(1 <= M[("h08-tpe-llm", s)][f"secilen_deneme__{j}@n50"] <= 5 for s in S5),
                "secilen@50_val_ayni_seed": sum(repr(vsc("h08-tpe-llm", s, j, 50)) == repr(vsc("tpe-cs", s, j, 50)) for s in S5)})
yaz("H08_set_basina.csv", sb8)
# TPE yörüngesi (10-49) ebeveynle aynı kalan (set, seed) hücreleri
yor = []
for j in SETS:
    for s in S5:
        Tl, Th = HV[("h08-tpe-llm", s)][0], HV[("tpe-cs", s)][0]
        ay = [all(Tl[j][i][h] == Th[j][i][h] for h in HPALL) for i in range(10, 50)]
        ilk = next((i + 10 for i, a in enumerate(ay) if a), None)
        yor.append({"set": j, "seed": s, "ayni_n(/40)": int(sum(ay)), "ilk_ayni_deneme": ilk,
                    "son_40_ayni": int(all(ay)), "secilen@50_ayni": int(M[("h08-tpe-llm", s)][f"secilen_deneme__{j}@n50"] ==
                                                                      M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"])})
yaz("H08_tpe_yorunge_ebeveynle_ayni.csv", yor)
H8["tpe_yorunge_ayni_hucre_(>=20/40)"] = [(r["set"], r["seed"], r["ayni_n(/40)"]) for r in yor if r["ayni_n(/40)"] >= 20]
# öneri çeşitliliği: setler arası birebir aynı (lr, depth) çiftleri
oner_benzer = []
for a in SETS:
    for b in SETS:
        if a < b:
            pa = [(o["learning_rate"], o["max_depth"]) for o in ON[a]["oneriler"]]
            pb = [(o["learning_rate"], o["max_depth"]) for o in ON[b]["oneriler"]]
            oner_benzer.append({"set_a": a, "set_b": b, "ayni_lr_depth_cifti_n(/5)": sum(x in pb for x in pa),
                                "ayni_sira_n(/5)": sum(x == y for x, y in zip(pa, pb))})
yaz("H08_oneri_setler_arasi_benzerlik.csv", oner_benzer)
H8["oneri_lr_kumesi"] = sorted({o["learning_rate"] for j in SETS for o in ON[j]["oneriler"]})
H8["oneri_depth_kumesi"] = sorted({o["max_depth"] for j in SETS for o in ON[j]["oneriler"]})
rapor["H08"] = H8

# ================================================================== H09
H9 = {}
H9["dG [KARAR]"] = g_ozet(D_of("h09-tpe-cvobj", "tpe-cs", n=50))
H9["dG_kucuk4 (20 cift, betimsel)"] = g_ozet(D_of("h09-tpe-cvobj", "tpe-cs", sets=KUCUK4, n=50))
H9["dG@20"] = g_ozet(D_of("h09-tpe-cvobj", "tpe-cs", n=20))
H9["dAUBC_cs"] = g_ozet(D_of("h09-tpe-cvobj", "tpe-cs", aubc=True))
yaz("H09_karsitliklar.csv", [kontrast_satir(ad, o) for ad, o in H9.items()])
sb9 = []
for j in KUCUK4:
    cv9 = [M[("h09-tpe-cvobj", s)][f"cv_secilen__{j}@n50"] for s in S5]
    cvp = [float(HV[("tpe-cs", s)][1][(j, M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"])]["ort"]) for s in S5]
    v9 = [vsc("h09-tpe-cvobj", s, j, 50) for s in S5]
    vp = [vsc("tpe-cs", s, j, 50) for s in S5]
    sb9.append({"set": j, "g_j": G[j], "dG_Gj": H9["dG [KARAR]"]["Gj"][j], "d_ham": H9["dG [KARAR]"]["Dj"][j],
                "d_ham_min": H9["dG [KARAR]"]["Dj_min"][j], "d_ham_max": H9["dG [KARAR]"]["Dj_max"][j],
                "pozitif_seed": H9["dG [KARAR]"]["Dj_pozitif"][j],
                "cv_secilen_h09": float(np.mean(cv9)), "cv_secilen_tpecs": float(np.mean(cvp)),
                "d_cv_secilen (h09-tpecs)": float(np.mean(np.array(cv9) - np.array(cvp))),
                "d_cv_pozitif_seed": int(np.sum(np.array(cv9) > np.array(cvp))),
                "val_eksi_cv_h09": float(np.mean(np.array(v9) - np.array(cv9))),
                "val_eksi_cv_tpecs": float(np.mean(np.array(vp) - np.array(cvp))),
                "secilen_deneme_ayni_seed": sum(M[("h09-tpe-cvobj", s)][f"secilen_deneme__{j}@n50"] ==
                                                M[("tpe-cs", s)][f"secilen_deneme__{j}@n50"] for s in S5),
                "secilen_ilk10_seed": sum(M[("h09-tpe-cvobj", s)][f"secilen_deneme__{j}@n50"] < 10 for s in S5),
                "compas_val_max": max(v9) if j == "compas-two-years" else None})
yaz("H09_set_basina.csv", sb9)
rapor["H09"] = H9

# ================================================================== kalibrasyon (M7 ikincil; clf, seçilen n=50 konfig., val)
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
for v in ("tpe-cs", "rs-g-cs", "rs-dar", "tpe-dar", "h08-tpe-llm", "h09-tpe-cvobj"):
    for j in CLF:
        ec, br = [], []
        for s in S5:
            f = R[(v, s)]["dir"] / "tahmin_val" / f"{j}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if "p1" not in z.files:
                continue
            y, pp = z["y_val"].astype(int), z["p1"].astype(float)
            ec.append(ece15(y, pp))
            br.append(float(np.mean((pp - y) ** 2)))
        kal.append({"kol": v, "set": j, "n_seed": len(ec), "ECE15_ort": float(np.mean(ec)) if ec else None,
                    "Brier_ort": float(np.mean(br)) if br else None})
yaz("kalibrasyon_clf.csv", kal)
rapor["kalibrasyon"] = kal

# ================================================================== görülmemiş eşikleri
GE = []


def ge(kart, ad, deger, esik, yon=">"):
    asildi = deger > esik if yon == ">" else deger < esik
    GE.append({"kart": kart, "esik": ad, "deger": deger, "sinir": esik, "asildi": int(asildi)})


ge("H07", "dG_TPE > .50", H7["dG_TPE (tpe-dar - tpe-cs) [KARAR]"]["G_ort"], .50)
ge("H07", "dG_RS > .80", H7["dG_RS (rs-dar - rs-g-cs)"]["G_ort"], .80)
for ad, k in (("tpe-dar", "dG_TPE (tpe-dar - tpe-cs) [KARAR]"), ("rs-dar", "dG_RS (rs-dar - rs-g-cs)")):
    ge("H07", f"maks set ham Δ ({ad} − ebeveyn) > .020", max(H7[k]["Dj"].values()), .020)
for v in ("rs-dar", "tpe-dar", "h08-tpe-llm", "h09-tpe-cvobj"):
    o = g_ozet(D_of(v, "baseline"))
    kart = {"rs-dar": "H07", "tpe-dar": "H07", "h08-tpe-llm": "H08", "h09-tpe-cvobj": "H09"}[v]
    ge(kart, f"{v}: maks G_j^G (electricity hariç) > 1.5", max(o["Gj"][j] for j in SETS if j != "electricity"), 1.5)
    ge(kart, f"{v}: electricity ham Δ vs C > .025", o["Dj"]["electricity"], .025)
    ge(kart, f"{v}: Δclf vs C > .036", o["d_clf"], .036)
    ge(kart, f"{v}: Δreg vs C > .016", o["d_reg"], .016)
    ge(kart, f"{v}: compas val maks > .72", max(vsc(v, s, "compas-two-years") for s in S5), .72)
ge("H08", "G_cs@5 > 1.05", EG[("h08-tpe-llm", 5)], 1.05)
ge("H08", "G_cs@10 > 1.30", EG[("h08-tpe-llm", 10)], 1.30)
ge("H08", "dAUBC_cs > .50", H8["dAUBC_cs [KARAR]"]["G_ort"], .50)
ge("H08", "maks G_j@2 (electricity hariç) > 1.5", max(r["G@2_h08"] for r in sb8 if r["set"] != "electricity"), 1.5)
ge("H08", "electricity n=2 ham Δ vs C > .020", [r for r in sb8 if r["set"] == "electricity"][0]["elec_n2_ham_vsC"], .020)
ge("H09", "dG > .30", H9["dG [KARAR]"]["G_ort"], .30)
ge("H09", "küçük-4 maks set ham Δ > .020", max(H9["dG [KARAR]"]["Dj"][j] for j in KUCUK4), .020)
yaz("gorulmemis_esikler.csv", GE)
rapor["gorulmemis"] = GE

# ================================================================== kararlar (ön-kayıtlı kurallar, mekanik)
mek_bozuk = {v: [r for r in mek if r["kol"] == v and not r["ok"]] for v in T3}
asim = {k: [r for r in GE if r["kart"] == k and r["asildi"]] for k in ("H07", "H08", "H09")}
o7 = H7["dG_TPE (tpe-dar - tpe-cs) [KARAR]"]
o8a, o8g = H8["dAUBC_cs [KARAR]"], H8["dG@50"]
o9 = H9["dG [KARAR]"]
K = {}
K["H07"] = ("INCELE" if (asim["H07"] or mek_bozuk["rs-dar"] or mek_bozuk["tpe-dar"]) else
            "TUT" if (o7["G_ort"] >= .05 and o7["wilcoxon_p"] < .05) else "OLDUR")
K["H07_alt_etiket_<-0.10"] = bool(o7["G_ort"] < -.10)
K["H08"] = ("INCELE" if (asim["H08"] or mek_bozuk["h08-tpe-llm"]) else
            "TUT" if (o8a["G_ort"] >= .05 and o8a["wilcoxon_p"] < .05 and o8g["G_ort"] >= -.05) else "OLDUR")
K["H09"] = ("INCELE" if (asim["H09"] or mek_bozuk["h09-tpe-cvobj"]) else
            "TUT" if (o9["G_ort"] >= -.05 and o9["GA95"][0] >= -.15) else "OLDUR")
K["H09_alt_etiket_<-0.20"] = bool(o9["G_ort"] < -.20)
# durma: ΔG_tur3 = max(0, max_{TUT} G_cs@50(k) − G_cs@50(tpe-cs))
dg = {"H07": o7["G_ort"], "H08": o8g["G_ort"], "H09": o9["G_ort"]}
tut = [k for k in ("H07", "H08", "H09") if K[k] == "TUT"]
K["dG_tur3"] = max([0.0] + [dg[k] for k in tut])
K["TUT_kartlar"] = tut
K["sayac"] = "2/2 (DÖNGÜ KAPANIR)" if K["dG_tur3"] < .05 else "0/2"
K["boru_hatti"] = ("tpe-dar" if K["H07"] == "TUT" else "h08-tpe-llm" if K["H08"] == "TUT" else
                   "tpe-cvobj" if K["H09"] == "TUT" else "tpe-cs")
K["kontrol_TUT_bagimsiz_en_iyi"] = max(dg.items(), key=lambda x: x[1])
rapor["karar"] = K


def temiz(o):
    if isinstance(o, dict):
        return {str(k): temiz(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [temiz(x) for x in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ================================================================== leaderboard.py tutarlılığı (scratch)
LB = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if LB:
    LB.mkdir(parents=True, exist_ok=True)
    lbpy = WS.parents[1] / "araclar/leaderboard.py"
    subprocess.run([sys.executable, str(lbpy), "--kok", str(WS), "--metrik", "val_score_ort_clf", "--yon", "max",
                    "--csv", str(LB / "lb.csv"), "--md", str(LB / "lb.md")], check=True, capture_output=True)
    lb = {}
    for r in csv.DictReader(open(LB / "lb.csv")):
        if r.get("val_score_ort_clf") not in ("", None):
            lb.setdefault(r["varyant"], {})[r["seed"]] = (r["run_id"], float(r["val_score_ort_clf"]))
    tutl = []
    for v in T3 + PAR + ["rs-g-es"]:
        lbs = lb.get(v, {})
        for s in S5:
            run, val = lbs.get(str(s), (None, None))
            tutl.append({"kol": v, "seed": s, "lb_run(en_yeni)": run, "bizim_run": R[(v, s)]["run"],
                         "ayni_run": int(run == R[(v, s)]["run"]), "lb_val": val, "bizim_val": M[(v, s)]["val_score_ort_clf"],
                         "deger_esit": int(val is not None and repr(val) == repr(M[(v, s)]["val_score_ort_clf"]))})
        extra = sorted(set(lbs) - {str(s) for s in S5})
        if extra:
            tutl.append({"kol": v, "seed": "+" + ",".join(extra), "lb_run(en_yeni)": "leaderboard ek seed'leri", "ayni_run": 0})
    yaz("leaderboard_tutarlilik.csv", tutl)
    lbm = {}
    for line in open(LB / "lb.md"):
        p = [x.strip() for x in line.split("|")]
        if len(p) > 8 and p[2] in T3 + PAR + ["rs-g-es"]:
            lbm[p[2]] = {"n": p[3], "ort": p[4], "fark_vs_baseline": p[6], "p": p[7]}
    nint = [r for r in tutl if isinstance(r["seed"], int)]
    rapor["leaderboard_tutarlilik"] = {"run_ayni": f"{sum(r['ayni_run'] for r in nint)}/{len(nint)}",
                                       "deger_esit": f"{sum(r['deger_esit'] for r in nint)}/{len(nint)}",
                                       "farkli": [(r["kol"], r["seed"], r["lb_run(en_yeni)"]) for r in nint if not r["ayni_run"]],
                                       "lb_md_satirlari": lbm}

json.dump(temiz(rapor), open(OUT / "rapor.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(temiz({"harita": rapor["harita_uyum"], "meta": rapor["meta_referans_uyum"], "S": S,
                        "karar": K, "lb": rapor.get("leaderboard_tutarlilik", {}).get("run_ayni")}), indent=1,
                 ensure_ascii=False))
