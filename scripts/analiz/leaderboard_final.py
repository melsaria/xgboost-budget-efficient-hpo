"""K6 öncesi leaderboard'lar (analiz; karar.md §9 eksikleri) — TEST ve VAL-FINAL, seed 0–4 EŞLEŞTİRİLMİŞ.

Yeni koşum / test erişimi YOK. veri.load çağrılmaz.
  TEST : runs/*_k5-test_s*/test_skorlari.csv (K5 kilitli oturumun kayıtlı çıktısı) → donmuş k5_analiz.Tablo / g_ozet ile.
  VAL  : aynı satırların 'val' sütunu (refit val = kayıtlı val, 3485/3485; aynı seçim kuralı, aynı seed 0–4) + K5'e girmemiş
         val kolları metrics.json'dan: A kolu (baseline-hist, k3), H05 abl. T3 (final), H01 taze s5–9 (tur1-v2; ayrı satır,
         kendi baseline s5–9'una eşleştirilmiş).
B10 düzeltmesi: eski sonuclar/leaderboard.md'de baseline n = 10 (s0–9) ve "Δ vs baseline" eşleştirilmemişti. Burada her Δ
yalnız aynı seed'in C'sine göre (s0–4); taze s5–9 yalnız H01 taze satırında ve yalnız kendi C s5–9'u ile.

Tanımlar (k5-plan §3 ile aynı): G = (1/|S|) Σ_j ort_s Δ_js / payda_j; test paydası gT_j (RS400 test boşluğu), val paydası g_j
(RS400 val boşluğu) — sonuclar/hata-analizi-ek/bosluk.csv. Wilcoxon: z = Δ/payda üzerinde 5·|S| çift, iki yönlü. GA95: set-katmanlı
seed-bootstrap (2000, default_rng(12345)). Alt kümeli kollarda (H03 5 set, H05 7, H09 4, H11 3) G kendi alt kümesinde
ortalanır; karşılaştırma için aynı alt kümede F1@100'ün G'si yan sütunda.

    python scripts/analiz/leaderboard_final.py
Çıktı: sonuclar/leaderboard-test.{md,csv}, sonuclar/leaderboard-val-final.{md,csv}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_analiz as K  # noqa: E402  (donmuş; yalnız içe aktarılır)

SON = WS / "sonuclar"
C, F1, F2, F3 = K.C, K.F1, K.F2, K.F3
# kol → (kısa ad, rol/kart, K4 val kararı, ana n)
KOLLAR = {
    C: ("C (default, rakip)", "rakip", "BASELINE", 1),
    F1: ("F1 boru hattı (TPE + kör LLM + CS)", "ana (P1)", "ANA EĞRİ", 100),
    F2: ("F2 rs-g-es (ES'li tuned RS)", "M3 referansı", "REFERANS", 100),
    F3: ("F3 rs-g-cs (RS + CS)", "referans", "REFERANS", 100),
    "rs-g (val-argmax)": ("rs-g (Grinsztajn RS, val-argmax)", "C2 çıpa / H02 ebeveyni", "REFERANS", 100),
    "h02-tpe (val-argmax)": ("h02-tpe (TPE, val-argmax)", "H02", "TUT", 100),
    "tpe-cs": ("tpe-cs (TPE + CS)", "tur2/3 ebeveyni", "EBEVEYN", 50),
    "rs-g-cs": ("rs-g-cs (RS + CS)", "tur2 2×2", "EBEVEYN", 50),
    "rs-g-es": ("rs-g-es (RS + deneme-içi ES)", "H04 RS kolu", "2×2 kolu", 50),
    "h04-tpe-es": ("h04-tpe-es (TPE + deneme-içi ES)", "H04", "ÖLDÜR", 50),
    "h06-tpe-cs-top5": ("h06 top-5 ansamblı", "H06", "ÖLDÜR (etkisiz)", 50),
    "tpe-dar": ("tpe-dar (öğrenilmiş dar uzay, TPE)", "H07", "ÖLDÜR", 50),
    "rs-dar": ("rs-dar (öğrenilmiş dar uzay, RS)", "H07 RS kolu", "2×2 kolu", 50),
    "h01-es-lr005": ("H01 lr .05 + iç-ES (aramasız)", "H01", "TUT", 1),
    "h05-probst": ("H05 Probst T7 default (aramasız)", "H05", "TUT (ödünleşim)", 1),
    "LLM-d1 (F1 deneme 1)": ("LLM-d1 (tek kör LLM konfig.)", "H08 betimsel", "—", 1),
    "h03-cvsec": ("h03-cvsec (RS + CV seçimi)", "H03", "TUT (benimseme)", 50),
    "rs-g-valsec": ("rs-g-valsec (RS, val seçimi)", "H03 ebeveyni", "EBEVEYN", 50),
    "h09-tpe-cvobj": ("h09 (TPE amacı CV)", "H09", "TUT (eşdeğerlik)", 50),
    "h11-ordinal": ("h11 ordinal kodlama (θ = F1@100)", "H11 birincil", "BELİRSİZ", 100),
    "h11-yerel": ("h11 yerel kategorik (hist)", "H11 ikincil", "EŞDEĞER", 100),
    "h11-hist_ohe": ("h11 hist + one-hot", "H11 betimsel", "—", 100),
    "h11-hist_ordinal": ("h11 hist + ordinal", "H11 betimsel", "—", 100),
}
TEST_NOT = {  # karar.md §4 / k5-ek (test sonrası; kart kararları değişmez)
    F1: "P1 G 1.183, 40/40 +", F2: "S2: F1 − F2 +.449 (Holm 1.5e-4)", F3: "S4: F1 − F3 +.396",
    "rs-g (val-argmax)": "C2 bandı [.5, 1.1] içinde", "h02-tpe (val-argmax)": "tutarlı",
    "h04-tpe-es": "tutarlı (ÖLDÜR teyit)", "h06-tpe-cs-top5": "TUTARSIZ: testte +.138 vs tpe-cs", "tpe-dar": "tutarlı",
    "h01-es-lr005": "tutarlı", "h05-probst": "TUTARSIZ: testte tutmadı", "h03-cvsec": "H03 birincil BELİRSİZ (p .51)",
    "h09-tpe-cvobj": "tutarlı", "h11-ordinal": "test TOST EŞDEĞER (etiket BELİRSİZ kalır)", "h11-yerel": "test EŞDEĞER",
}


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def payda():
    GT, G = {}, {}
    for r in csv.DictReader(open(SON / "hata-analizi-ek" / "bosluk.csv", encoding="utf-8")):
        GT[r["set"]], G[r["set"]] = float(r["bosluk_test_rs400"]), float(r["bosluk_val_rs400"])
    return GT, G


def ozet(D, pay, sets, ham_kol, ham_c):
    """D: set → Δ (5). ham_*: set → skor (5). G özet + ham skor ortalamaları (seed başına clf/reg ortalaması)."""
    o = K.g_ozet({j: D[j] for j in sets}, pay, sets)
    clf, reg = [j for j in sets if j in K.CLF], [j for j in sets if j in K.REG]

    def seed_ort(h, ss):
        return np.array([np.mean([h[j][i] for j in ss]) for i in range(5)]) if ss else None
    out = {"G": o["G_ort"], "G_std_seed": o["G_std_seed"], "GA_lo": o["GA95"][0], "GA_hi": o["GA95"][1], "p": o["wilcoxon_p"],
           "n_cift": o["wilcoxon_n"], "pozitif": o["pozitif"], "negatif": o["negatif"], "d_clf": o["d_clf"], "d_reg": o["d_reg"],
           "G_seed": " ".join(f"{x:+.3f}" for x in o["G_seed"]), "Gj": o["Gj"]}
    for ad, ss in (("clf", clf), ("reg", reg)):
        a, c = seed_ort(ham_kol, ss), seed_ort(ham_c, ss)
        out[f"skor_{ad}_ort"] = None if a is None else float(a.mean())
        out[f"skor_{ad}_std"] = None if a is None else float(a.std(ddof=1))
        out[f"C_skor_{ad}_ort"] = None if c is None else float(c.mean())
    return out


def f(x, k=3, isaret=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{k}f}" if isaret else f"{x:.{k}f}"


def pf(p):
    return "—" if p is None else (f"{p:.2g}" if p < .001 else f"{p:.3f}")


def main():
    GT, G = payda()
    runs = K.kosumlari_bul(WS, False)
    runs.pop("_basarisiz", None)
    T = K.Tablo(K.skorlari_oku(runs, False))
    anahtarlar = sorted({(k, n) for (k, r, n) in T.T if r != "uye"}, key=lambda x: (x[0], x[1]))
    assert all(k in KOLLAR for k, _ in anahtarlar), [k for k, _ in anahtarlar if k not in KOLLAR]

    # ── denetim: val sütunu = metrics.json kayıtlı val (C: k3 baseline; F1: final @n100) ──
    den = []
    inv = {}
    for d in sorted((WS / "runs").iterdir()):
        if (d / "config.json").exists() and (d / ".done").exists() and (d / "metrics.json").exists():
            c = jl(d / "config.json")
            if jl(d / ".done").get("rc") == 0:
                inv.setdefault((c.get("kuyruk"), c["varyant"], int(c["seed"])), []).append(d)

    def met(kuyruk, varyant, s):
        L = inv[(kuyruk, varyant, s)]
        assert len(L) == 1, (kuyruk, varyant, s, L)
        return jl(L[0] / "metrics.json")
    for j in K.SETS:
        vc = np.array([met("k3-baseline-c", "baseline", s)[f"val_score__{j}"] for s in K.S5])
        vf = np.array([met("final", "h08-tpe-llm-n100", s)[f"val_score__{j}@n100"] for s in K.S5])
        den.append(float(np.max(np.abs(vc - T.v(C, 1)[j]))))
        den.append(float(np.max(np.abs(vf - T.v(F1, 100)[j]))))
    assert max(den) == 0.0, max(den)

    TEST, VAL = [], []
    f1_alt = {}
    for kol, n in anahtarlar:
        if kol == C:
            continue
        sets = [j for j in K.SETS if j in T.T[(kol, "ens" if kol == K.H06 else "secim", n)]]
        key = tuple(sets)
        if key not in f1_alt:
            Dt = {j: T.t(F1, 100)[j] - T.t(C, 1)[j] for j in sets}
            Dv = {j: T.v(F1, 100)[j] - T.v(C, 1)[j] for j in sets}
            f1_alt[key] = (K.g_ozet(Dt, GT, sets)["G_ort"], K.g_ozet(Dv, G, sets)["G_ort"])
        ad, rol, karar, ana_n = KOLLAR[kol]
        Dt = {j: T.t(kol, n)[j] - T.t(C, 1)[j] for j in sets}
        Dv = {j: T.v(kol, n)[j] - T.v(C, 1)[j] for j in sets}
        ot = ozet(Dt, GT, sets, {j: T.t(kol, n)[j] for j in sets}, {j: T.t(C, 1)[j] for j in sets})
        ov = ozet(Dv, G, sets, {j: T.v(kol, n)[j] for j in sets}, {j: T.v(C, 1)[j] for j in sets})
        ortak = {"kol": kol, "ad": ad, "rol": rol, "K4_val_karari": karar, "n": n, "ana_n": int(n == ana_n),
                 "set_sayisi": len(sets), "setler": "8 set" if len(sets) == 8 else ",".join(s[:6] for s in sets)}
        TEST.append({**ortak,
                     "G_test": ot["G"], "G_test_std_seed": ot["G_std_seed"], "GA95_lo": ot["GA_lo"], "GA95_hi": ot["GA_hi"],
                     "wilcoxon_p_vs_C": ot["p"], "n_cift": ot["n_cift"], "pozitif/negatif": f"{ot['pozitif']}/{ot['negatif']}",
                     "d_clf_test": ot["d_clf"], "d_reg_test": ot["d_reg"],
                     "acc_test_ort": ot["skor_clf_ort"], "acc_test_std_seed": ot["skor_clf_std"],
                     "R2_test_ort": ot["skor_reg_ort"], "R2_test_std_seed": ot["skor_reg_std"],
                     "G_test_seed": ot["G_seed"], "G_val": ov["G"], "G_val_std_seed": ov["G_std_seed"],
                     "G_val_GA95": f"[{ov['GA_lo']:.3f}, {ov['GA_hi']:.3f}]", "wilcoxon_p_val": ov["p"],
                     "G_val_eksi_G_test": ov["G"] - ot["G"],
                     "F1@100_ayni_altkume_G_test": f1_alt[key][0], "F1@100_ayni_altkume_G_val": f1_alt[key][1],
                     "test_notu": TEST_NOT.get(kol, "") if n == ana_n else ""})
        VAL.append({**ortak, "seedler": "0–4", "kaynak": "k5 test_skorlari.csv 'val' (refit = kayıtlı, repr)",
                    "G_val": ov["G"], "G_val_std_seed": ov["G_std_seed"], "GA95_lo": ov["GA_lo"], "GA95_hi": ov["GA_hi"],
                    "wilcoxon_p_vs_C": ov["p"], "n_cift": ov["n_cift"], "pozitif/negatif": f"{ov['pozitif']}/{ov['negatif']}",
                    "d_clf_val": ov["d_clf"], "d_reg_val": ov["d_reg"],
                    "acc_val_ort": ov["skor_clf_ort"], "acc_val_std_seed": ov["skor_clf_std"],
                    "R2_val_ort": ov["skor_reg_ort"], "R2_val_std_seed": ov["skor_reg_std"], "G_val_seed": ov["G_seed"],
                    "F1@100_ayni_altkume_G_val": f1_alt[key][1]})
    # C satırları
    zc = {j: np.zeros(5) for j in K.SETS}
    oc_t = ozet(zc, GT, K.SETS, {j: T.t(C, 1)[j] for j in K.SETS}, {j: T.t(C, 1)[j] for j in K.SETS})
    oc_v = ozet(zc, G, K.SETS, {j: T.v(C, 1)[j] for j in K.SETS}, {j: T.v(C, 1)[j] for j in K.SETS})
    ortak = {"kol": C, "ad": KOLLAR[C][0], "rol": "rakip", "K4_val_karari": "BASELINE", "n": 1, "ana_n": 1, "set_sayisi": 8,
             "setler": "8 set"}
    TEST.append({**ortak, "G_test": 0.0, "acc_test_ort": oc_t["skor_clf_ort"], "acc_test_std_seed": oc_t["skor_clf_std"],
                 "R2_test_ort": oc_t["skor_reg_ort"], "R2_test_std_seed": oc_t["skor_reg_std"], "G_val": 0.0,
                 "test_notu": "C1: Grinsztajn default test çıpası 0/8 dışarıda"})
    VAL.append({**ortak, "seedler": "0–4", "kaynak": "k5 val = k3-baseline-c metrics (eşit)", "G_val": 0.0,
                "acc_val_ort": oc_v["skor_clf_ort"], "acc_val_std_seed": oc_v["skor_clf_std"],
                "R2_val_ort": oc_v["skor_reg_ort"], "R2_val_std_seed": oc_v["skor_reg_std"]})

    # ── VAL: K5'e girmemiş kollar (metrics.json) ──
    def ek_val(kuyruk, varyant, seedler, ref_kuyruk_varyant, ad, rol, karar, notu, sets=None):
        sets = sets or [j for j in K.SETS if f"val_score__{j}" in met(kuyruk, varyant, seedler[0])]
        v = {j: np.array([met(kuyruk, varyant, s)[f"val_score__{j}"] for s in seedler]) for j in sets}
        if ref_kuyruk_varyant is None:
            c = {j: T.v(C, 1)[j] for j in sets}
        else:
            c = {j: np.array([met(*ref_kuyruk_varyant, s)[f"val_score__{j}"] for s in seedler]) for j in sets}
        o = ozet({j: v[j] - c[j] for j in sets}, G, sets, v, c)
        key = tuple(sets)
        if key not in f1_alt and seedler == K.S5:
            f1_alt[key] = (None, K.g_ozet({j: T.v(F1, 100)[j] - T.v(C, 1)[j] for j in sets}, G, sets)["G_ort"])
        VAL.append({"kol": varyant, "ad": ad, "rol": rol, "K4_val_karari": karar, "n": 1, "ana_n": 1, "set_sayisi": len(sets),
                    "setler": "8 set" if len(sets) == 8 else ",".join(s[:6] for s in sets),
                    "seedler": f"{seedler[0]}–{seedler[-1]}", "kaynak": f"metrics.json ({kuyruk}); {notu}",
                    "G_val": o["G"], "G_val_std_seed": o["G_std_seed"], "GA95_lo": o["GA_lo"], "GA95_hi": o["GA_hi"],
                    "wilcoxon_p_vs_C": o["p"], "n_cift": o["n_cift"], "pozitif/negatif": f"{o['pozitif']}/{o['negatif']}",
                    "d_clf_val": o["d_clf"], "d_reg_val": o["d_reg"], "acc_val_ort": o["skor_clf_ort"],
                    "acc_val_std_seed": o["skor_clf_std"], "R2_val_ort": o["skor_reg_ort"], "R2_val_std_seed": o["skor_reg_std"],
                    "G_val_seed": o["G_seed"],
                    "F1@100_ayni_altkume_G_val": f1_alt[key][1] if key in f1_alt else None})
    # k3 baseline = k5 C val (aynı seed) — ek_val'in C referansı tutarlı mı
    ek_val("k3-baseline-c", "baseline-hist", K.S5, None, "A kolu: xgboost 3.4.1 kütüphane varsayılanı (hist)", "yan kol (K3)",
           "REPLİKASYON YAN KOLU", "teste girmedi")
    ek_val("final", "h05-abl-t3", K.S5, None, "H05 abl. Probst T3 (AUC default; 7 set)", "H05 ablasyonu", "ABLASYON",
           "teste girmedi (karar noktası 6)")
    ek_val("tur1-v2", "h01-es-lr005", [5, 6, 7, 8, 9], ("tur1-v2", "baseline"),
           "H01 TAZE split s5–9 (kendi C s5–9'una eşleştirilmiş)", "H01 keşif-yanlılığı kontrolü", "TUT (destek)",
           "B10: s5–9 yalnız bu satırda")

    TEST.sort(key=lambda r: -(r["G_test"] or 0))
    VAL.sort(key=lambda r: -(r["G_val"] or 0))
    K.yaz(SON / "leaderboard-test.csv", [{k: (K.r4(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in TEST])
    K.yaz(SON / "leaderboard-val-final.csv", [{k: (K.r4(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in VAL])

    # ── markdown ──
    def tablo_test(rows):
        L = ["| # | kol | n | setler | G_test ± std (seed) | GA95 | p vs C (çift) | +/− | Δclf / Δreg (ham, test) | acc / R² test | "
             "G_val | G_val − G_test | aynı alt kümede F1@100 G_test | K4 (val) kararı | test notu |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            if r["kol"] == C:
                L.append(f"| {i} | **{r['ad']}** | 1 | 8 set | **0** (tanım) | — | — | — | — | {f(r['acc_test_ort'], 4)} / "
                         f"{f(r['R2_test_ort'], 4)} | 0 | — | — | BASELINE | {r['test_notu']} |")
                continue
            alt = "" if r["set_sayisi"] == 8 else f"{r['F1@100_ayni_altkume_G_test']:.3f}"
            L.append(f"| {i} | {'**' + r['ad'] + '**' if r['kol'] == F1 else r['ad']} | {r['n']} | {r['setler']} | "
                     f"{f(r['G_test'], 3, True)} ± {f(r['G_test_std_seed'])} | [{f(r['GA95_lo'], 3, True)}, {f(r['GA95_hi'], 3, True)}] | "
                     f"{pf(r['wilcoxon_p_vs_C'])} ({r['n_cift']}) | {r['pozitif/negatif']} | {f(r['d_clf_test'], 4, True)} / "
                     f"{f(r['d_reg_test'], 4, True)} | {f(r['acc_test_ort'], 4)} / {f(r['R2_test_ort'], 4)} | {f(r['G_val'], 3, True)} | "
                     f"{f(r['G_val_eksi_G_test'], 3, True)} | {alt or '(8 set)'} | {r['K4_val_karari']} | {r['test_notu']} |")
        return L

    ana = [r for r in TEST if r["ana_n"]]
    egri = [r for r in TEST if r["kol"] in (F1, F2, F3, "rs-g (val-argmax)", "h02-tpe (val-argmax)", "tpe-cs")]
    L = ["# Leaderboard — TEST (K5 kilitli oturum, tek açılış) · seed 0–4 eşleştirilmiş", "",
         "*Üretici: `scripts/analiz/leaderboard_final.py` (donmuş `k5_analiz.py`'yi yalnız içe aktarır; yeni koşum ve test erişimi yok). "
         "Kaynak: `runs/*_k5-test_s{0..4}/test_skorlari.csv` (3 485 satır, val eşitliği 3 485/3 485). "
         "Test erişim günlüğü 40 satır (değişmedi).*", "",
         "**Okuma.** G_test = (1/|S|) Σ_j ort_s (test_kol − test_C)/gT_j; gT_j = Grinsztajn RS400 *test* boşluğu (`bosluk.csv`). "
         "G > 1, \"boşluğun ötesi\" değil, \"Grinsztajn'ın 400 iterasyonluk RS'sinin test kazancından fazlası\" demektir (karar.md §2.2). "
         "Δ ve p yalnız aynı seed'in C'sine göre (s0–4; 8 set × 5 = 40 çift; alt kümeli kollarda 5·|S|). "
         "\"G_val\" aynı satırların val sütunu (aynı seçim, aynı seed), payda g_j (RS400 val boşluğu). "
         "Alt kümeli kolların G'si 8-set G'siyle doğrudan kıyaslanamaz → yan sütunda aynı alt kümede F1@100.", "",
         "## 1. Kol başına ana satır (kartın karar n'i)", ""] + tablo_test(ana) + [
         "", "## 2. Bütçe ızgarası (F1, F2, F3, rs-g, h02-tpe, tpe-cs; n ∈ {1, 2, 5, 10, 20, 50, 100})", "",
         "| kol | " + " | ".join(f"n={n}" for n in K.NS100) + " |", "|---|" + "---|" * len(K.NS100)]
    for kol in (F1, F2, F3, "rs-g (val-argmax)", "h02-tpe (val-argmax)", "tpe-cs"):
        h = {r["n"]: r for r in egri if r["kol"] == kol}
        L.append(f"| {KOLLAR[kol][0]} | " + " | ".join(
            (f"{h[n]['G_test']:+.3f} ± {h[n]['G_test_std_seed']:.3f} (val {h[n]['G_val']:+.3f})" if n in h else "—") for n in K.NS100) + " |")
    L += ["", "Hücre: G_test ± std(seed) (val G). n = 1 bütün aramalı kollarda deneme 0 = C'dir (G = 0); yalnız F2'nin n = 1 değeri "
          "\"C + deneme-içi ES\"tir. rs-g ile h02-tpe ve rs-g-cs ile tpe-cs ilk 10 denemeyi paylaşır (TPE'nin rastgele başlangıcı = RS'nin "
          "ilk 10'u), bu yüzden n ≤ 10'da eşittir. F1'de deneme 1–5 kör LLM önerileri, 6–9 L_s'dir (karar.md §11).", "",
          "**Payda uyarısı.** G_val − G_test sütunu farklı paydalarla (g_j vs gT_j) hesaplanır; ham kazancın val→test kaybını değil, iki "
          "birimdeki konumu karşılaştırır (karar.md §2.2: RS400'ün val boşluğu testte ≈ %48 küçülür). Ham val→test düşüşü: "
          "`k5-ek/val_test_dusus.csv`.", "",
          "## 3. Tam liste", "", "Bütün (kol, n) satırları: `sonuclar/leaderboard-test.csv` "
          f"({len(TEST)} satır; sütunlar: G_test, std, GA95, Wilcoxon p, +/− çift, ham Δclf/Δreg, acc/R² ort ± std, G_val, val→test farkı, "
          "aynı alt kümede F1@100).", "",
          "## 4. Notlar", "",
          "- Kart kararları val'de verildi ve testle değişmedi (k5-plan §0.2). \"test notu\" sütunu karar.md §4'ün özetidir.",
          "- Bu tablo ön-kayıtlı karşıtlıkların yerine geçmez: P1/S1–S4 ve Ek D karşıtlıkları `k5-sonuc.md` ve `k5-ek/*.csv`'dedir "
          "(ör. H04/H06/H07'nin kararı ebeveyne göre ΔG'dir; burada C'ye göre G verilir).",
          "- H06 satırı ansambl tahminidir (rol `ens`); üyeler (`uye`) sayılmadı.",
          "- H05 7 sette (Bike_Sharing bellek nedeniyle hariç); H03/rs-g-valsec 5 sette (küçük-4 + house); H09 küçük-4; H11 3 sette.", ""]
    (SON / "leaderboard-test.md").write_text("\n".join(L), encoding="utf-8")

    def tablo_val(rows):
        L = ["| # | kol | n | seed | setler | G_val ± std (seed) | GA95 | p vs C (çift) | +/− | Δclf / Δreg (ham, val) | acc / R² val | "
             "aynı alt kümede F1@100 G_val | K4 kararı |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            if r["kol"] == C:
                L.append(f"| {i} | **{r['ad']}** | 1 | 0–4 | 8 set | **0** (tanım) | — | — | — | — | {f(r['acc_val_ort'], 4)} / "
                         f"{f(r['R2_val_ort'], 4)} | — | BASELINE |")
                continue
            alt = "(8 set)" if r["set_sayisi"] == 8 else f(r.get("F1@100_ayni_altkume_G_val"))
            L.append(f"| {i} | {'**' + r['ad'] + '**' if r['kol'] == F1 else r['ad']} | {r['n']} | {r['seedler']} | {r['setler']} | "
                     f"{f(r['G_val'], 3, True)} ± {f(r['G_val_std_seed'])} | [{f(r['GA95_lo'], 3, True)}, {f(r['GA95_hi'], 3, True)}] | "
                     f"{pf(r['wilcoxon_p_vs_C'])} ({r['n_cift']}) | {r['pozitif/negatif']} | {f(r['d_clf_val'], 4, True)} / "
                     f"{f(r['d_reg_val'], 4, True)} | {f(r['acc_val_ort'], 4)} / {f(r['R2_val_ort'], 4)} | {alt} | {r['K4_val_karari']} |")
        return L
    vana = [r for r in VAL if r["ana_n"]]
    L = ["# Leaderboard — VAL (final, B10 düzeltilmiş) · seed 0–4 eşleştirilmiş", "",
         "*Üretici: `scripts/analiz/leaderboard_final.py`. Bu dosya eski `leaderboard.md` / `leaderboard-tur1-*.md`'nin yerine makale "
         "tablolarında kullanılır; eskiler silinmedi (bkz. `LEADERBOARD-NOTU.md`).*", "",
         "**B10 düzeltmesi.** Eski leaderboard'da baseline **n = 10** idi (s0–4 + taze s5–9) ve \"Δ vs baseline\" eşleştirilmemiş, "
         "farklı split kümelerinin ortalamaları arasındaydı; ayrıca metrik tek bir set ortalamasıydı (`val_score_ort_reg`). Burada:",
         "- her kolun Δ'sı **aynı seed'in C'sine** göre (seed 0–4, 8 set × 5 = 40 çift);",
         "- taze split'ler (s5–9) yalnız **H01 taze** satırında ve yalnız kendi C s5–9'una göre;",
         "- metrik G_val (payda g_j = Grinsztajn RS400 val boşluğu) + ham Δclf/Δreg.", "",
         "Val değerleri K5 oturumunun `val` sütunundan (refit modelin val'i = kayıtlı val, 3 485/3 485 repr-eşit; C ve F1@100 ayrıca "
         "`metrics.json` ile 80/80 birebir denetlendi). Bu yüzden test leaderboard'uyla **aynı seçim, aynı seed**dir. K5'e girmeyen "
         "val kolları (A kolu, H05 abl. T3, H01 taze) `metrics.json`'dan okunur.", "",
         "## 1. Kol başına ana satır", ""] + tablo_val(vana) + [
         "", "## 2. Tam liste", "", f"`sonuclar/leaderboard-val-final.csv` ({len(VAL)} satır; bütün n'ler).", "",
         "## 3. Notlar", "",
         "- Val G'leri iyimser üst sınırdır (seçim val'de yapıldı; B1). Tez test sayılarıyla kurulur (`leaderboard-test.md`).",
         "- H01 taze s5–9 satırı keşif yanlılığı kontrolüdür (H01 keşif ölçümü ön-kayıttan önce yapıldı; karar.md §10.7).",
         "- A kolu (xgboost 3.4.1 kütüphane varsayılanı) yalnız val'de ölçüldü; teste girmedi.", ""]
    (SON / "leaderboard-val-final.md").write_text("\n".join(L), encoding="utf-8")
    print(f"test {len(TEST)} satır, val {len(VAL)} satır; val denetimi maks |fark| {max(den)}")
    for r in ana:
        print(f"{r['ad'][:40]:40s} n={r['n']:3d} G_test {r['G_test']:+.3f}  G_val {r.get('G_val', 0):+.3f}")
    for r in VAL[-5:] + [x for x in VAL if x["seedler"] != "0–4" or "metrics" in x["kaynak"]]:
        print("VAL", r["ad"][:50], r["seedler"], f"{r['G_val']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
