"""K5 DONMUŞ ANALİZ BETİĞİ (k5-plan §3, §4; karar noktası 8). Test açılmadan ÖNCE yazıldı, sahte (val→test kopyası) girdiyle
uçtan uca sınandı, sha256'sı günlüğe yazıldı ve salt-okunur yapıldı. Kuyruk `k5` bitince şef bu betiği DEĞİŞTİRMEDEN koşar:

    env/.venv/bin/python scripts/analiz/k5_analiz.py

Girdi:
  runs/*/ (config kuyruk = 'k5', varyant = 'k5-test', .done rc = 0) → test_skorlari.csv (k5_test_kos.py); seed 0–4, seed başına 1
  data/test_erisim_gunlugu.tsv (beklenen tam 40 satır, çağıran k5_test_kos.py; plan §0.1)
  sonuclar/hata-analizi-ek/bosluk.csv (gT_j = bosluk_test_rs400; g_j = bosluk_val_rs400), tahlil-final-ek/k5_test_cipa_tolerans.csv
  (opsiyonel) runs/<k5-test>/tahmin_test/<set>.npz → test ECE15/Brier (betimsel)
Çıktı: sonuclar/k5-sonuc.md + sonuclar/k5-ek/*.csv + k5-ek/karar.json.

Tanımlar (plan §3 birebir):
  G_test = (1/8) Σ_j ort_s (test_kol − test_C)/gT_j ; z = Δ_test/gT_j üzerinde 40 çiftlik iki yönlü Wilcoxon; set-katmanlı
  seed-bootstrap %95 GA (2000, karşıtlık başına taze default_rng(12345)); AUBC karşıtlığı: (j, s) başına ızgara ortalaması Δ.
  P1 = F1@100 − C (α .05). Holm ailesi {S1 F1@50 − C, S2 F1@100 − F2@100, S3 AUBC100 F1 − F2, S4 F1@100 − F3@100}.
  Ölçülebilir-4 = Magic, electricity, house, Bike (bosluk.csv olculebilir); küçük-4 = bank, compas, eye, cpu.
Karar sırası (plan §4): C (C1, C2) → A (A1–A4; tez varyantı) → B (B1–B4). §4.4 görülmemiş eşiklerinden biri ya da mekanik ihlal
varsa etiket ERTELENİR (İNCELE) — betik yine her şeyi hesaplar ve "ön-etiketi" yazar.
Uygulama kararları (plan metninin bıraktığı boşluklar; test görülmeden bağlandı, rapor sonunda listelenir): bkz. UYGULAMA_NOTLARI.

  --kok <WS>    : runs/ ve data/ kökü (sahte sınama için scratch WS)
  --sahte       : yalnız scratch: sahte_skorlari.csv (val→test kopyası) okunur; çıktı --kok altına; her başlık 'SAHTE' damgalı
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
SETS = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
        "cpu_act", "house_sales", "Bike_Sharing_Demand"]
CLF, REG = SETS[:5], SETS[5:]
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
BUYUK4 = [j for j in SETS if j not in KUCUK4]
OLCULEBILIR4 = ["MagicTelescope", "electricity", "house_sales", "Bike_Sharing_Demand"]
H11SET = ["compas-two-years", "eye_movements", "Bike_Sharing_Demand"]
SET7 = [j for j in SETS if j != "Bike_Sharing_Demand"]
S5 = [0, 1, 2, 3, 4]
NS100 = [1, 2, 5, 10, 20, 50, 100]
NS50 = [1, 2, 5, 10, 20, 50]
B = 2000
GT_PLAN = {"MagicTelescope": .00685, "electricity": .00755, "bank-marketing": .00525, "compas-two-years": .01766,
           "eye_movements": .01876, "cpu_act": .00361, "house_sales": .01400, "Bike_Sharing_Demand": .00735}
G_PLAN = {"MagicTelescope": .00908, "electricity": .00565, "bank-marketing": .02108, "compas-two-years": .03353,
          "eye_movements": .03947, "cpu_act": .00708, "house_sales": .01494, "Bike_Sharing_Demand": .00758}
TOL_PLAN = {"MagicTelescope": .0152, "electricity": .0054, "bank-marketing": .0173, "compas-two-years": .0214,
            "eye_movements": .0174, "cpu_act": .0053, "house_sales": .0043, "Bike_Sharing_Demand": .0032}
F1, F2, F3, C = "h08-tpe-llm-n100 (F1)", "rs-g-es-n100 (F2, M3)", "rs-g-cs-n100 (F3)", "baseline (C)"
H06 = "h06-tpe-cs-top5"
A2_ESIK = 0.50                     # karar noktası 2 (kullanıcı onayı)
UYGULAMA_NOTLARI = [
    "U1 'İşaret val'dekiyle aynı ya da 0' = test ortalamasının işareti val'inkine eşit YA DA test %95 GA'sı 0'ı içeriyor.",
    "U2 B2 'küçük-4'te |G_test| test SE'sinin içinde' = |G_küçük4| ≤ SE (SE = küçük-4 seed-düzeyi G'nin std/√5; 1 SE).",
    "U3 B1 'anlamlı büyük' = d_(j,s) = [val−test](F1@100) − [val−test](C) üzerinde 40 çift iki yönlü Wilcoxon p < .05 ve ort > 0; "
    "'küçük-4'te toplanmış' = küçük-4 ort(d) > büyük-4 ort(d).",
    "U4 A4 'anlamlı ters işaret' = iki yönlü p < .05 VE ortalama < 0 (TPE, LLM: z = Δ/gT 40 çift; CS: H03 birincil 20 çift ham Δ).",
    "U5 A-tam / A-sınırlı: S2 / S3 için Holm-düzeltilmiş p < .05 VE G > 0 (tez cümlesi 'geçer' / 'üstündür' der).",
    "U6 §4.4 'compas test > .72', 'bank test > .8295' = (kol, n) başına seed maksimumu (tahlil-final gorulmemis_esikler.csv ile aynı).",
    "U7 §4.4 eşikleri bütün test kollarına (C hariç; H06 ansamblı dahil; H11 yalnız kendi 3 setinde) ve kolun her n'ine uygulanır. "
    "H11 eşikleri (set ±.010, havuz > .0075) hem birincil (ordinal − F1@100) hem ikincil (yerel − hist_ohe) için.",
    "U8 C1: 5-seed C test ortalaması − Grinsztajn default test ortalaması (k5_test_cipa_tolerans.csv), tolerans 2σ√(1/k+1/5); "
    "fold eşleşmeli ikincil kontrol (seed f ↔ Grinsztajn iterasyon f) yalnız fold değeri bulunan clf setlerde ve k = 1 setlerde.",
    "U9 H06 'küçük-val kazancı test ≥ val' = küçük-4'te ham Δ (h06 ansamblı − tpe-cs @50) test ortalaması ≥ val ortalaması.",
    "U10 H09 ön-kayıt n = 50'de denetlenir (kartın ana n'i); n = 20 betimsel. (iii) = küçük-4 set sayısı (ebeveyn düşüşü > varyant).",
    "U11 H03 GA: 20 çiftin 10 000 tekrarlı çift-bootstrap'ı (default_rng(12345)); %95 ve %90 yüzdelik.",
    "U12 Test bütçe eğrisinin duvar-saati ekseni sonuclar/final-egri.csv sure_kum_sn_ort ile birleştirilir (val koşumları, paralel 1).",
    "U13 Bir karşıtlıkta GEÇERSİZ (val eşitliği tutmayan) hücre varsa o karşıtlık eksik çiftlerle hesaplanır ve 'eksik' işaretlenir; "
    "A3 zaten başarısız olur.",
]


def yaz(yol: Path, satirlar: list):
    if not satirlar:
        return
    keys = []
    for r in satirlar:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(satirlar)


def r4(x, k=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return float(round(float(x), k))


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ═════════════════════════════════ girdi ═════════════════════════════════
def kosumlari_bul(kok: Path, sahte: bool):
    out = {}
    for d in sorted((kok / "runs").iterdir()):
        cfg, done = d / "config.json", d / ".done"
        if not (cfg.exists() and done.exists()):
            continue
        c, j = jl(cfg), jl(done)
        if c.get("kuyruk") != "k5" or c.get("varyant") != "k5-test":
            continue
        if j.get("rc") != 0:
            out.setdefault("_basarisiz", []).append(d.name)
            continue
        s = int(c["seed"])
        assert s not in out, f"seed {s} için birden fazla rc=0 k5-test koşumu: {out.get(s)} {d.name}"
        out[s] = d
    return out


def skorlari_oku(runs: dict, sahte: bool):
    ad = "sahte_skorlari.csv" if sahte else "test_skorlari.csv"
    R = []
    for s in S5:
        assert s in runs, f"seed {s} k5-test koşumu yok"
        for r in csv.DictReader(open(runs[s] / ad, encoding="utf-8")):
            assert r["mod"] == ("sahte" if sahte else "test"), f"mod {r['mod']}"
            R.append(r)
    return R


class Tablo:
    """(kol, rol, n) → set → np.array(5) (test / val); GEÇERSİZ hücre NaN."""

    def __init__(self, R):
        self.T, self.V, self.gecersiz = {}, {}, 0
        for r in R:
            k = (r["kol"], r["rol"], int(r["n"]))
            j, s = r["set"], int(r["seed"])
            for D, alan in ((self.T, "test"), (self.V, "val")):
                D.setdefault(k, {}).setdefault(j, np.full(5, np.nan))
            gecerli = r["val_yeniden_esit"] == "1" and r["test"] != ""
            self.gecersiz += int(not gecerli)
            if r["rol"] == "uye":
                continue
            prev = self.T[k][j][s]
            tv = float(r["test"]) if gecerli else np.nan
            if not np.isnan(prev):
                assert prev == tv, f"çift kayıt {k} {j} s{s}"
            self.T[k][j][s] = tv
            self.V[k][j][s] = float(r["val"])

    def t(self, kol, n, rol=None):
        rol = rol or ("ens" if kol == H06 else "secim")
        return self.T[(kol, rol, n)]

    def v(self, kol, n, rol=None):
        rol = rol or ("ens" if kol == H06 else "secim")
        return self.V[(kol, rol, n)]

    def var(self, kol, n):
        return (kol, "ens" if kol == H06 else "secim", n) in self.T


# ═════════════════════════════════ istatistik ═════════════════════════════════
def g_ozet(D: dict, payda: dict, sets=None):
    """tahlil_final.py::g_ozet'in test eşi. D: set → np.array(5) ham Δ (NaN = eksik)."""
    sets = sets or list(D)
    rng = np.random.default_rng(12345)
    eksik = int(sum(np.isnan(D[j]).sum() for j in sets))
    Gj = {j: float(np.nanmean(D[j]) / payda[j]) for j in sets}
    z = np.concatenate([D[j][~np.isnan(D[j])] / payda[j] for j in sets])
    nz = int(np.sum(z != 0))
    w = stats.wilcoxon(z) if nz > 0 else None
    seedG = [float(np.nanmean([D[j][i] / payda[j] for j in sets])) for i in range(5)]
    boot = []
    for _ in range(B):
        boot.append(np.mean([np.nanmean(D[j][rng.integers(0, 5, 5)]) / payda[j] for j in sets]))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    clf = [j for j in sets if j in CLF]
    reg = [j for j in sets if j in REG]
    return {"G_ort": float(np.mean(list(Gj.values()))), "G_std_seed": float(np.std(seedG, ddof=1)), "G_seed": seedG,
            "GA95": [float(lo), float(hi)], "wilcoxon_n": int(len(z)), "sifirdisi": nz,
            "wilcoxon_p": float(w.pvalue) if w else 1.0, "pozitif": int((z > 0).sum()), "negatif": int((z < 0).sum()),
            "d_clf": float(np.mean([np.nanmean(D[j]) for j in clf])) if clf else None,
            "d_reg": float(np.mean([np.nanmean(D[j]) for j in reg])) if reg else None,
            "Gj": Gj, "Dj": {j: float(np.nanmean(D[j])) for j in sets}, "Dj_pozitif": {j: int((D[j] > 0).sum()) for j in sets},
            "eksik": eksik}


def ks_satir(ad, o, **ek):
    return {"karsitlik": ad, **ek, "G_ort": r4(o["G_ort"]), "G_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]),
            "GA_hi": r4(o["GA95"][1]), "wilcoxon_p": float(f"{o['wilcoxon_p']:.4g}"), "n_cift": o["wilcoxon_n"],
            "sifirdisi": o["sifirdisi"], "pozitif": o["pozitif"], "negatif": o["negatif"],
            "seed_G": " ".join(f"{x:+.3f}" for x in o["G_seed"]), "d_clf": r4(o["d_clf"], 5), "d_reg": r4(o["d_reg"], 5),
            "eksik_hucre": o["eksik"]}


def holm(p: dict) -> dict:
    k = sorted(p, key=lambda x: p[x])
    m = len(k)
    out, onceki = {}, 0.0
    for i, a in enumerate(k):
        adj = min(1.0, (m - i) * p[a])
        onceki = max(onceki, adj)
        out[a] = onceki
    return out


def tost(d, marj, t):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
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


def isaret_tutar(test_o, val_o):
    """U1: test işareti = val işareti ya da test %95 GA'sı 0'ı içeriyor."""
    tg, vg = test_o["G_ort"], val_o["G_ort"]
    return int(np.sign(tg) == np.sign(vg) or (test_o["GA95"][0] <= 0 <= test_o["GA95"][1]))


# ═════════════════════════════════ ana ═════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=str(WS))
    ap.add_argument("--sahte", action="store_true")
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    if a.sahte:
        assert kok != WS, "--sahte yalnız scratch kökünde"
    out_md = kok / "sonuclar" / "k5-sonuc.md"
    OUT = kok / "sonuclar" / "k5-ek"
    OUT.mkdir(parents=True, exist_ok=True)
    DAMGA = "SAHTE (val → test kopyası; GERÇEK SONUÇ DEĞİL) — " if a.sahte else ""

    # ── sabitler (plan ile assert) ──
    GT, G = {}, {}
    for r in csv.DictReader(open(WS / "sonuclar" / "hata-analizi-ek" / "bosluk.csv", encoding="utf-8")):
        GT[r["set"]], G[r["set"]] = float(r["bosluk_test_rs400"]), float(r["bosluk_val_rs400"])
        assert (r["olculebilir(bosluk_test400>std)"] == "True") == (r["set"] in OLCULEBILIR4)
    for j in SETS:
        assert abs(GT[j] - GT_PLAN[j]) < 1e-12 and abs(G[j] - G_PLAN[j]) < 1e-12, j
    CIPA = {r["set"]: r for r in csv.DictReader(open(WS / "sonuclar" / "tahlil-final-ek" / "k5_test_cipa_tolerans.csv",
                                                     encoding="utf-8"))}
    for j in SETS:
        assert abs(float(CIPA[j]["tolerans_5seed_vs_kfold"]) - TOL_PLAN[j]) < 1e-12, j

    runs = kosumlari_bul(kok, a.sahte)
    basarisiz = runs.pop("_basarisiz", [])
    R = skorlari_oku(runs, a.sahte)
    T = Tablo(R)
    rapor = {"sahte": a.sahte, "runs": {s: runs[s].name for s in S5}, "basarisiz_k5_kosumlari": basarisiz}

    # ── 0. mekanik ──
    M = []
    n_sat = len(R)
    n_esit = sum(r["val_yeniden_esit"] == "1" for r in R)
    gun_yol = kok / "data" / "test_erisim_gunlugu.tsv"
    gun = [ln.split("\t") for ln in gun_yol.read_text(encoding="utf-8").splitlines() if ln.strip()] if gun_yol.exists() else []
    cagiranlar = sorted({Path(g[3]).name for g in gun if len(g) > 3})
    ciftler = {(g[1], int(g[2])) for g in gun}
    gun_ok = (len(gun) == 40 and cagiranlar == ["k5_test_kos.py"] and len(ciftler) == 40
              and ciftler == {(j, s) for j in SETS for s in S5})
    if a.sahte:
        gun_ok_rapor = "sahte: günlük denetimi atlandı (scratch)"
    else:
        gun_ok_rapor = f"{len(gun)} satır; çağıran {cagiranlar}; tekil (set, seed) {len(ciftler)}"
    mek_ok = (n_esit == n_sat) and (gun_ok or a.sahte) and not basarisiz
    M.append({"denetim": "val_yeniden_esit (satır)", "olculen": f"{n_esit}/{n_sat}", "beklenen": "tamamı", "durum": n_esit == n_sat})
    M.append({"denetim": "test_erisim_gunlugu.tsv", "olculen": gun_ok_rapor, "beklenen": "40 satır, yalnız k5_test_kos.py, 8 set × 5 seed bir kez",
              "durum": gun_ok or a.sahte})
    M.append({"denetim": "rc≠0 k5-test koşumu", "olculen": len(basarisiz), "beklenen": 0, "durum": not basarisiz})
    for s in S5:
        m = jl(runs[s] / "metrics.json")
        for k in ("val_yeniden_esit_oran", "gecersiz_satir_n", "test_erisim_n", "test_erisim_gunluk_tutarli", "rss_maks_mb",
                  "maliyet_tahmin_orani", "tekil_refit_esit", "config_anahtar_esit", "kayit_tutarli", "agac_esit", "hazir_esit"):
            if k in m:
                M.append({"denetim": f"s{s} {k}", "olculen": m[k], "beklenen": "", "durum": ""})
    yaz(OUT / "mekanik.csv", M)
    rapor["mekanik"] = {"val_esit": f"{n_esit}/{n_sat}", "gunluk": gun_ok_rapor, "gunluk_ok": gun_ok, "mekanik_ok": mek_ok}

    def Dk(kol, n, ref=C, nref=1, sets=SETS, alan="t"):
        f = T.t if alan == "t" else T.v
        return {j: f(kol, n)[j] - f(ref, nref)[j] for j in sets}

    def aubc_D(kol, grid, ref=None, sets=SETS, alan="t"):
        f = T.t if alan == "t" else T.v
        D = {}
        for j in sets:
            a_ = np.mean([f(kol, n)[j] for n in grid], axis=0)
            b_ = f(C, 1)[j] if ref is None else np.mean([f(ref, n)[j] for n in grid], axis=0)
            D[j] = a_ - b_
        return D

    # ═════════ §3 birincil + Holm ═════════
    KS, ANA = [], {}
    tanim = {"P1": ("F1 @100 − C", Dk(F1, 100)), "S1": ("F1 @50 − C", Dk(F1, 50)),
             "S2": ("F1 @100 − F2 @100 (M3)", Dk(F1, 100, F2, 100)), "S3": ("AUBC100 F1 − F2", aubc_D(F1, NS100, F2)),
             "S4": ("F1 @100 − F3 @100", Dk(F1, 100, F3, 100))}
    tanim_val = {"P1": Dk(F1, 100, alan="v"), "S1": Dk(F1, 50, alan="v"), "S2": Dk(F1, 100, F2, 100, alan="v"),
                 "S3": aubc_D(F1, NS100, F2, alan="v"), "S4": Dk(F1, 100, F3, 100, alan="v")}
    for kod, (ad, D) in tanim.items():
        ANA[kod] = g_ozet(D, GT)
        ANA[kod + "_val"] = g_ozet(tanim_val[kod], G)   # aynı karşıtlık val'de (val paydası g_j; betimsel)
    HP = holm({k: ANA[k]["wilcoxon_p"] for k in ("S1", "S2", "S3", "S4")})
    for kod, (ad, D) in tanim.items():
        o = ANA[kod]
        KS.append(ks_satir(f"{kod} {ad}", o, rol="birincil" if kod == "P1" else "ikincil (Holm S1–S4)",
                           p_holm=None if kod == "P1" else float(f"{HP[kod]:.4g}"),
                           G_val=r4(ANA[kod + "_val"]["G_ort"]), alt_kume="8 set (40 çift)"))
        for ak, sets in (("electricity hariç (35 çift)", [j for j in SETS if j != "electricity"]),
                         ("ölçülebilir-4 (20 çift)", OLCULEBILIR4), ("küçük-4 (20 çift)", KUCUK4), ("büyük-4 (20 çift)", BUYUK4)):
            oo = g_ozet({j: D[j] for j in sets}, GT, sets)
            ANA[(kod, ak)] = oo
            KS.append(ks_satir(f"{kod} {ad}", oo, rol="betimsel alt küme", alt_kume=ak))
    # betimsel ek karşıtlıklar (plan §3 tablosu "—" satırı ve ana figür)
    ek = {"F2 @100 − C": Dk(F2, 100), "F3 @100 − C": Dk(F3, 100), "F1 @100 − F1 @50": Dk(F1, 100, F1, 50),
          "AUBC50 F1 − F2": aubc_D(F1, NS50, F2), "AUBC100 F1 − F3": aubc_D(F1, NS100, F3),
          "F1 @100 − tpe-cs @50 (betimsel; farklı n)": Dk(F1, 100, "tpe-cs", 50)}
    for ad, D in ek.items():
        o = g_ozet(D, GT)
        ANA[ad] = o
        KS.append(ks_satir(ad, o, rol="betimsel", alt_kume="8 set (40 çift)"))
    yaz(OUT / "karsitliklar_test.csv", KS)
    # set dökümü
    SD = []
    for kod in ("P1", "S1", "S2", "S4"):
        o = ANA[kod]
        for j in SETS:
            SD.append({"karsitlik": f"{kod} {tanim[kod][0]}", "set": j, "d_ham_ort": r4(o["Dj"][j], 5), "G_j_test": r4(o["Gj"][j], 3),
                       "pozitif_seed": o["Dj_pozitif"][j], "gT_j": GT[j]})
    yaz(OUT / "set_dokum.csv", SD)

    # ═════════ test bütçe eğrisi (ana figür verisi) ═════════
    EG = []
    fe = {}
    fe_yol = WS / "sonuclar" / "final-egri.csv"
    if fe_yol.exists():
        for r in csv.DictReader(open(fe_yol, encoding="utf-8")):
            fe[(r["kol"], r["secim"], int(r["n"]))] = r
    for kod, kol, fk in (("F1", F1, "F1"), ("F2", F2, "F2"), ("F3", F3, "F3"), ("h02-tpe va", "h02-tpe (val-argmax)", "h02-tpe"),
                         ("rs-g va", "rs-g (val-argmax)", "rs-g")):
        for n in NS100:
            if not T.var(kol, n):
                continue
            o, ov = g_ozet(Dk(kol, n), GT), g_ozet(Dk(kol, n, alan="v"), G)
            fr = fe.get((fk, "CS" if fk in ("F1", "F2", "F3") else "val-argmax", n)) or {}
            EG.append({"kol": kod, "n": n, "G_test": r4(o["G_ort"]), "G_test_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]),
                       "GA_hi": r4(o["GA95"][1]), "G_val": r4(ov["G_ort"]), "d_clf_test": r4(o["d_clf"], 5), "d_reg_test": r4(o["d_reg"], 5),
                       "sure_kum_sn_ort (final-egri)": fr.get("sure_kum_sn_ort", "")})
    for kod, kol, sets in (("C", C, SETS), ("H01 lr .05 + iç-ES", "h01-es-lr005", SETS), ("H05 Probst T7 (7 set)", "h05-probst", SET7),
                           ("LLM-d1", "LLM-d1 (F1 deneme 1)", SETS), ("C + ES (F2 n = 1)", F2, SETS)):
        n = 1
        o, ov = g_ozet(Dk(kol, n, sets=sets), GT, sets), g_ozet(Dk(kol, n, sets=sets, alan="v"), G, sets)
        EG.append({"kol": kod, "n": 1, "G_test": r4(o["G_ort"]), "G_test_std_seed": r4(o["G_std_seed"]), "GA_lo": r4(o["GA95"][0]),
                   "GA_hi": r4(o["GA95"][1]), "G_val": r4(ov["G_ort"]), "d_clf_test": r4(o["d_clf"], 5), "d_reg_test": r4(o["d_reg"], 5),
                   "sure_kum_sn_ort (final-egri)": ""})
    yaz(OUT / "test_egri.csv", EG)

    # ═════════ val → test düşüşü (her kol ve n) ═════════
    VT = []
    for (kol, rol, n) in sorted(T.T):
        if rol == "uye":
            continue
        sets = [j for j in SETS if j in T.T[(kol, rol, n)]]
        da = {j: (T.V[(kol, rol, n)][j] - T.T[(kol, rol, n)][j]) - (T.v(C, 1)[j] - T.t(C, 1)[j]) for j in sets}
        row = {"kol": kol, "n": n, "setler": len(sets),
               "a_ham_iyimserlik_ort": r4(np.mean([np.nanmean(da[j]) for j in sets]), 5),
               "a_kucuk4": r4(np.mean([np.nanmean(da[j]) for j in sets if j in KUCUK4]), 5) if any(j in KUCUK4 for j in sets) else None,
               "a_buyuk4": r4(np.mean([np.nanmean(da[j]) for j in sets if j in BUYUK4]), 5) if any(j in BUYUK4 for j in sets) else None}
        if kol != C:
            gv = float(np.mean([np.nanmean(T.V[(kol, rol, n)][j] - T.v(C, 1)[j]) / G[j] for j in sets]))
            gt = float(np.mean([np.nanmean(T.T[(kol, rol, n)][j] - T.t(C, 1)[j]) / GT[j] for j in sets]))
            row.update({"G_val": r4(gv), "G_test": r4(gt), "b_G_val_eksi_G_test": r4(gv - gt)})
            for grp, gs in (("kucuk4", KUCUK4), ("buyuk4", BUYUK4)):
                ss = [j for j in sets if j in gs]
                if ss:
                    row[f"b_{grp}"] = r4(np.mean([np.nanmean(T.V[(kol, rol, n)][j] - T.v(C, 1)[j]) / G[j] for j in ss]) -
                                         np.mean([np.nanmean(T.T[(kol, rol, n)][j] - T.t(C, 1)[j]) / GT[j] for j in ss]))
        VT.append(row)
    yaz(OUT / "val_test_dusus.csv", VT)

    # ═════════ §4.1 C ═════════
    C1 = []
    disarida, asiri = 0, 0
    for j in SETS:
        cp = CIPA[j]
        mu = float(np.nanmean(T.t(C, 1)[j]))
        sap = mu - float(cp["cipa_test_ort (seed 0..k−1)"])
        tol = float(cp["tolerans_5seed_vs_kfold"])
        dis, asr = abs(sap) > tol, abs(sap) > 2 * tol
        disarida += int(dis); asiri += int(asr)
        folds = [float(x) for x in cp["cipa_fold_test"].split()] if cp["cipa_fold_test"] else []
        k = int(cp["k"])
        if not folds and k == 1:
            folds = [float(cp["cipa_test_ort (seed 0..k−1)"])]
        fold_satir = []
        for f, fv in enumerate(folds):
            d = float(T.t(C, 1)[j][f]) - fv
            fold_satir.append(f"s{f}: Δ {d:+.4f} ({'≤' if abs(d) <= float(cp['tolerans_fold_esle (2σ_binom/2σ_R2)']) else '>'} tol; "
                              f"{'birebir' if abs(d) < 5e-5 else 'farklı'})")
        C1.append({"set": j, "C_test_ort_5seed": r4(mu, 5), "cipa_test_ort": float(cp["cipa_test_ort (seed 0..k−1)"]), "k": k,
                   "sapma": r4(sap, 5), "tolerans": tol, "disarida": int(dis), "2x_tolerans_asildi": int(asr),
                   "C_test_seed": " ".join(f"{x:.4f}" for x in T.t(C, 1)[j]),
                   "fold_eslesmeli (ikincil)": " | ".join(fold_satir) if fold_satir else "fold değeri yok"})
    yaz(OUT / "cipa_C1.csv", C1)
    c1 = disarida >= 2 or asiri > 0
    o_rsg = g_ozet(Dk("rs-g (val-argmax)", 100), GT)
    c2 = not (0.5 <= o_rsg["G_ort"] <= 1.1)
    C_tetik = c1 or c2
    rapor["C"] = {"C1_tetik": c1, "C1_disarida_set": disarida, "C1_2x_asan": asiri, "C2_tetik": c2, "C2_rsg_G_test100": o_rsg["G_ort"]}

    # ═════════ §4.4 görülmemiş eşikleri ═════════
    GE = []

    def ge(kart, esik, deger, sinir, yon=">"):
        asildi = (deger > sinir) if yon == ">" else (deger < sinir)
        GE.append({"kart": kart, "esik": esik, "deger": r4(deger, 5), "sinir": sinir, "asildi": int(bool(asildi))})

    for (kol, rol, n) in sorted(T.T):
        if rol == "uye" or kol == C:
            continue
        sets = [j for j in SETS if j in T.T[(kol, rol, n)]]
        D = {j: T.T[(kol, rol, n)][j] - T.t(C, 1)[j] for j in sets}
        lab = f"{kol}@{n}"
        for j in sets:
            ge("H01/H04", f"{lab} {j} ham Δ_test vs C > .025", float(np.nanmean(D[j])), .025)
        cl, rg = [j for j in sets if j in CLF], [j for j in sets if j in REG]
        if cl:
            ge("H02", f"{lab} Δclf_test vs C > .036", float(np.mean([np.nanmean(D[j]) for j in cl])), .036)
        if rg:
            ge("H02", f"{lab} Δreg_test vs C > .016", float(np.mean([np.nanmean(D[j]) for j in rg])), .016)
        for j in [x for x in OLCULEBILIR4 if x != "electricity" and x in sets]:
            ge("H02/H04", f"{lab} {j} G_test_j > 1.5 (ölçülebilir-4, elec hariç)", float(np.nanmean(D[j]) / GT[j]), 1.5)
        if "compas-two-years" in sets:
            ge("Z5", f"{lab} compas test (seed maks) > .72", float(np.nanmax(T.T[(kol, rol, n)]["compas-two-years"])), .72)
        if "bank-marketing" in sets:
            ge("H01 Ek D", f"{lab} bank test (seed maks) > .8295", float(np.nanmax(T.T[(kol, rol, n)]["bank-marketing"])), .8295)
    ge("Z5", "C@1 compas test (seed maks) > .72", float(np.nanmax(T.t(C, 1)["compas-two-years"])), .72)
    ge("H01 Ek D", "C@1 bank test (seed maks) > .8295", float(np.nanmax(T.t(C, 1)["bank-marketing"])), .8295)
    for n in (10, 20, 50):
        for j in KUCUK4:
            ge("H03", f"Δ_test(CV − valsec)@{n} {j} > .010", float(np.nanmean(T.t("h03-cvsec", n)[j] - T.t("rs-g-valsec", n)[j])), .010)
    H11D = {"ordinal (birincil; − F1@100)": {j: T.t("h11-ordinal", 100)[j] - T.t(F1, 100)[j] for j in H11SET},
            "yerel (ikincil; − hist_ohe)": {j: T.t("h11-yerel", 100)[j] - T.t("h11-hist_ohe", 100)[j] for j in H11SET},
            "hist_ordinal (betimsel; − hist_ohe)": {j: T.t("h11-hist_ordinal", 100)[j] - T.t("h11-hist_ohe", 100)[j] for j in H11SET},
            "hist_ohe (betimsel; − F1@100)": {j: T.t("h11-hist_ohe", 100)[j] - T.t(F1, 100)[j] for j in H11SET}}
    for ad in list(H11D)[:2]:
        for j in H11SET:
            ge("H11", f"{ad} {j} Δ̄_test > .010", float(np.nanmean(H11D[ad][j])), .010)
            ge("H11", f"{ad} {j} Δ̄_test < −.010", float(np.nanmean(H11D[ad][j])), -.010, "<")
        ge("H11", f"{ad} havuz Δ̄_test > .0075", float(np.nanmean(np.concatenate([H11D[ad][j] for j in H11SET]))), .0075)
    ge("mekanik", "val_yeniden_esit ≠ 1 olan satır sayısı > 0", float(n_sat - n_esit), 0)
    if not a.sahte:
        ge("mekanik", "test erişim günlüğü satırı ≠ 40 (|satır − 40|)", float(abs(len(gun) - 40)), 0)
    yaz(OUT / "gorulmemis_esikler_test.csv", GE)
    asilan = [g for g in GE if g["asildi"]]
    rapor["gorulmemis_asilan"] = asilan

    # ═════════ §4.2 A ═════════
    P1 = ANA["P1"]
    A1 = P1["wilcoxon_p"] < .05 and P1["GA95"][0] > 0
    A2 = P1["G_ort"] >= A2_ESIK
    A3 = (not asilan) and (not C_tetik) and n_esit == n_sat and (gun_ok or a.sahte)
    # A4 bileşenleri
    o_tpe, o_tpe_v = g_ozet(Dk("h02-tpe (val-argmax)", 100, "rs-g (val-argmax)", 100), GT), \
        g_ozet(Dk("h02-tpe (val-argmax)", 100, "rs-g (val-argmax)", 100, alan="v"), G)
    o_llm, o_llm_v = g_ozet(aubc_D(F1, NS50, "tpe-cs"), GT), g_ozet(aubc_D(F1, NS50, "tpe-cs", alan="v"), G)
    h3 = np.concatenate([T.t("h03-cvsec", 50)[j] - T.t("rs-g-valsec", 50)[j] for j in KUCUK4])
    h3v = np.concatenate([T.v("h03-cvsec", 50)[j] - T.v("rs-g-valsec", 50)[j] for j in KUCUK4])
    h3 = h3[~np.isnan(h3)]
    w3 = stats.wilcoxon(h3) if np.any(h3 != 0) else None
    p3 = float(w3.pvalue) if w3 else 1.0
    rng = np.random.default_rng(12345)
    bt = np.array([h3[rng.integers(0, len(h3), len(h3))].mean() for _ in range(10000)])
    h3_ga95, h3_ga90 = np.percentile(bt, [2.5, 97.5]), np.percentile(bt, [5, 95])
    if h3.mean() > 0 and p3 < .05:
        h3_et = "TUT"
    elif -.002 <= h3_ga90[0] and h3_ga90[1] <= .002:
        h3_et = "EŞDEĞER"
    else:
        h3_et = "BELİRSİZ"
    A4_ters = {"TPE (h02-tpe va − rs-g va @100)": o_tpe["wilcoxon_p"] < .05 and o_tpe["G_ort"] < 0,
               "CS (H03 birincil, 20 çift)": p3 < .05 and h3.mean() < 0,
               "LLM warm-start (H08 ΔAUBC_cs vs tpe-cs)": o_llm["wilcoxon_p"] < .05 and o_llm["G_ort"] < 0}
    A4 = not any(A4_ters.values())
    A_tum = A1 and A2 and A3 and A4
    S2_ok = HP["S2"] < .05 and ANA["S2"]["G_ort"] > 0
    S3_ok = HP["S3"] < .05 and ANA["S3"]["G_ort"] > 0
    varyant = None
    if A_tum:
        varyant = "A-tam" if S2_ok else ("A-sınırlı" if S3_ok else "A-temel")
    # "≈ k kat daha az deneme": F1'in G_test@n ≥ F2 G_test@100 olduğu en küçük ızgara n'i
    g_f2_100 = g_ozet(Dk(F2, 100), GT)["G_ort"]
    n_esit_f1 = next((n for n in NS100 if g_ozet(Dk(F1, n), GT)["G_ort"] >= g_f2_100), None)
    k_kat = (100 / n_esit_f1) if n_esit_f1 else None
    X = 100 * P1["G_ort"]
    TEZ = {"A-tam": f"Kör LLM warm-start'lı TPE ve küçük-val setlerinde CV seçimiyle kurulan orkestrasyon, default XGBoost'un "
                    f"Grinsztajn test boşluğunun %{X:.0f}'ini kapatır ve aynı deneme bütçesindeki tuned RS'yi (ES'li) geçer.",
           "A-sınırlı": f"Kör LLM warm-start'lı TPE ve küçük-val setlerinde CV seçimiyle kurulan orkestrasyon, default XGBoost'un "
                        f"Grinsztajn test boşluğunun %{X:.0f}'ini kapatarak default'u geçer. n = 100'de tuned RS'den ayırt edilemez, "
                        f"ama bütçe eğrisi boyunca (AUBC) üstündür ve aynı düzeye ≈ {k_kat if k_kat is None else round(k_kat, 1)} kat "
                        f"daha az denemeyle ulaşır.",
           "A-temel": f"Kör LLM warm-start'lı TPE ve küçük-val setlerinde CV seçimiyle kurulan orkestrasyon, default XGBoost'un "
                      f"Grinsztajn test boşluğunun %{X:.0f}'ini kapatarak default'u geçer. Kazanç aynı bütçeli tuned RS düzeyindedir. "
                      f"Orkestrasyonun katkısı aramanın kendisindedir."}
    rapor["A"] = {"A1": A1, "A2": A2, "A3": A3, "A4": A4, "A4_ters": A4_ters, "S2_holm_ok": S2_ok, "S3_holm_ok": S3_ok,
                  "varyant": varyant, "k_kat": k_kat, "n_esit_F1_vs_F2@100": n_esit_f1}

    # ═════════ §4.3 B ═════════
    dB1 = {j: (T.v(F1, 100)[j] - T.t(F1, 100)[j]) - (T.v(C, 1)[j] - T.t(C, 1)[j]) for j in SETS}
    zb1 = np.concatenate([dB1[j][~np.isnan(dB1[j])] for j in SETS])
    wb1 = stats.wilcoxon(zb1) if np.any(zb1 != 0) else None
    pb1 = float(wb1.pvalue) if wb1 else 1.0
    b1_k4 = float(np.mean([np.nanmean(dB1[j]) for j in KUCUK4]))
    b1_b4 = float(np.mean([np.nanmean(dB1[j]) for j in BUYUK4]))
    B1 = pb1 < .05 and zb1.mean() > 0 and b1_k4 > b1_b4
    o_olc, o_k4 = ANA[("P1", "ölçülebilir-4 (20 çift)")], ANA[("P1", "küçük-4 (20 çift)")]
    se_k4 = o_k4["G_std_seed"] / np.sqrt(5)
    olc_anlamli = o_olc["wilcoxon_p"] < .05 and o_olc["GA95"][0] > 0
    k4_anlamli = o_k4["wilcoxon_p"] < .05 and o_k4["GA95"][0] > 0
    B2 = olc_anlamli and (not k4_anlamli) and abs(o_k4["G_ort"]) <= se_k4   # "yalnız ölçülebilir-4'te anlamlı" + U2
    B3 = P1["G_std_seed"] >= abs(P1["G_ort"])
    pos_set = sum(int(P1["Dj"][j] > 0) for j in SETS)
    B4 = pos_set <= 4
    rapor["B"] = {"B1": B1, "B1_p": pb1, "B1_ort": float(zb1.mean()), "B1_kucuk4": b1_k4, "B1_buyuk4": b1_b4,
                  "B2": B2, "B2_olc4_p": o_olc["wilcoxon_p"], "B2_olc4_GA": o_olc["GA95"], "B2_kucuk4_G": o_k4["G_ort"],
                  "B2_kucuk4_SE": float(se_k4), "B3": B3, "B3_std": P1["G_std_seed"], "B4": B4, "B4_pozitif_set": pos_set}

    # ═════════ çıkış ═════════
    if C_tetik:
        cikis = "C — TEKRARLANAMADI adayı (İNCELE teşhisi zorunlu; sürerse C)"
    elif A_tum:
        cikis = f"A — GEÇTİ ({varyant})"
    else:
        cikis = "B — GEÇEMEDİ, ANLAŞILDI (mekanizma: " + (", ".join(k for k in ("B1", "B2", "B3", "B4") if rapor["B"][k]) or "B1–B4'ün hiçbiri sağlanmadı") + ")"
    ertele = bool(asilan) or not mek_ok
    rapor["cikis_on_etiket"] = cikis
    rapor["etiket_ertelendi_INCELE"] = ertele

    # ═════════ §4.5 D-denetimi + Ek D ayrıntıları ═════════
    TD, EKD = [], []

    def td(kaynak, tahmin, olculen, icinde, not_=""):
        TD.append({"kaynak": kaynak, "tahmin": tahmin, "olculen": olculen, "tahmin_icinde": "evet" if icinde else "HAYIR",
                   "not": not_})

    def ara(x, lo, hi):
        return lo <= x <= hi

    o_f1f2_e = ANA[("S2", "electricity hariç (35 çift)")]
    td("Tahlilci (D2)", "G_test(F1@100) ∈ [0.4, 1.3], merkez .85", f"{P1['G_ort']:.3f}", ara(P1["G_ort"], .4, 1.3))
    td("Tahlilci (D2)", "F1 − F2 @100 ∈ [−.15, +.40], merkez +.15", f"{ANA['S2']['G_ort']:+.3f}", ara(ANA["S2"]["G_ort"], -.15, .40))
    td("Tahlilci (D2)", "F1 − F2 @100 electricity hariç ∈ [−.15, +.30], merkez +.08", f"{o_f1f2_e['G_ort']:+.3f}",
       ara(o_f1f2_e["G_ort"], -.15, .30))
    o_h01 = g_ozet(Dk("h01-es-lr005", 1), GT)
    td("H01", "Δ_test clf ∈ [+.003, +.010]", f"{o_h01['d_clf']:+.5f}", ara(o_h01["d_clf"], .003, .010))
    td("H01", "Δ_test reg ∈ [+.002, +.008]", f"{o_h01['d_reg']:+.5f}", ara(o_h01["d_reg"], .002, .008))
    td("H01", "G_test ∈ [.4, 1.0]", f"{o_h01['G_ort']:.3f}", ara(o_h01["G_ort"], .4, 1.0))
    o_h02, o_h02v = g_ozet(aubc_D("h02-tpe (val-argmax)", NS100, "rs-g (val-argmax)"), GT), \
        g_ozet(aubc_D("h02-tpe (val-argmax)", NS100, "rs-g (val-argmax)", alan="v"), G)
    td("H02", "Δ_test AUBC (tpe − rs-g) ∈ [−.05, +.10] G", f"{o_h02['G_ort']:+.3f}", ara(o_h02["G_ort"], -.05, .10))
    td("H02", "işaret val'dekiyle aynı ya da 0 (U1)", f"test {o_h02['G_ort']:+.3f} GA [{o_h02['GA95'][0]:+.3f}, {o_h02['GA95'][1]:+.3f}]; val {o_h02v['G_ort']:+.3f}",
       isaret_tutar(o_h02, o_h02v))
    td("H02", "rs-g G_test@100 ∈ [.5, 1.1]", f"{o_rsg['G_ort']:.3f}", ara(o_rsg["G_ort"], .5, 1.1))
    iy_tpe = float(np.mean([np.nanmean(T.v("h02-tpe (val-argmax)", 100)[j] - T.t("h02-tpe (val-argmax)", 100)[j]) for j in KUCUK4]))
    iy_rs = float(np.mean([np.nanmean(T.v("rs-g (val-argmax)", 100)[j] - T.t("rs-g (val-argmax)", 100)[j]) for j in KUCUK4]))
    td("H02", "küçük-val val − test iyimserliği TPE ≥ RS (@100, ham)", f"tpe {iy_tpe:+.5f} · rs-g {iy_rs:+.5f}", iy_tpe >= iy_rs)
    house3 = float(np.nanmean(T.t("h03-cvsec", 50)["house_sales"] - T.t("rs-g-valsec", 50)["house_sales"]))
    td("H03", "birincil kural (n = 50, küçük-4 × 5 = 20 çift): TUT / EŞDEĞER / BELİRSİZ",
       f"Δ̄ {h3.mean():+.5f}, p {p3:.3g}, %90 GA [{h3_ga90[0]:+.5f}, {h3_ga90[1]:+.5f}] → {h3_et}", True, "etiket; aralık tahmini yok")
    td("H03", "house |Δ_test| < .001 (negatif kontrol)", f"{house3:+.5f}", abs(house3) < .001)
    iy_vs = float(np.nanmean(np.concatenate([T.v("rs-g-valsec", 50)[j] - T.t("rs-g-valsec", 50)[j] for j in KUCUK4])))
    iy_cv = float(np.nanmean(np.concatenate([T.v("h03-cvsec", 50)[j] - T.t("h03-cvsec", 50)[j] for j in KUCUK4])))
    td("H03", "Ek D 4: val iyimserliği valsec > 0, CV ≈ 0 (küçük-4, @50)", f"valsec {iy_vs:+.5f} · CV {iy_cv:+.5f}", iy_vs > 0,
       "CV ≈ 0 betimsel")
    o_h4t, o_h4tv = g_ozet(Dk("h04-tpe-es", 50, "tpe-cs", 50), GT), g_ozet(Dk("h04-tpe-es", 50, "tpe-cs", 50, alan="v"), G)
    o_h4r = g_ozet(Dk("rs-g-es", 50, "rs-g-cs", 50), GT)
    o_h4c = g_ozet(Dk("rs-g-es", 1), GT)
    et4 = o_h4t["G_ort"] - o_h4r["G_ort"]
    td("H04", "test ΔG_TPE (h04-tpe-es − tpe-cs @50) ∈ [−.15, +.20]", f"{o_h4t['G_ort']:+.3f}", ara(o_h4t["G_ort"], -.15, .20))
    td("H04", "işaret val ile aynı ya da 0 (U1)", f"test {o_h4t['G_ort']:+.3f}; val {o_h4tv['G_ort']:+.3f}", isaret_tutar(o_h4t, o_h4tv))
    td("H04", "G_test@1 (C + ES) > 0", f"{o_h4c['G_ort']:+.3f}", o_h4c["G_ort"] > 0)
    td("H04", "etkileşim ΔG_TPE − ΔG_RS ≤ 0", f"{et4:+.3f} (ΔG_RS {o_h4r['G_ort']:+.3f})", et4 <= 0)
    o_h5 = g_ozet(Dk("h05-probst", 1, sets=SET7), GT, SET7)
    o_h5v = g_ozet(Dk("h05-probst", 1, sets=SET7, alan="v"), G, SET7)
    td("H05", "G_test (7 set) ∈ [−.1, +.6]", f"{o_h5['G_ort']:+.3f}", ara(o_h5["G_ort"], -.1, .6))
    td("H05", "electricity G_test_j < G_val_j", f"test {o_h5['Gj']['electricity']:+.3f} · val {o_h5v['Gj']['electricity']:+.3f}",
       o_h5["Gj"]["electricity"] < o_h5v["Gj"]["electricity"])
    td("H05", "bank/compas Δ_test ≤ 0 olabilir (betimsel)", f"bank {o_h5['Dj']['bank-marketing']:+.5f} · compas {o_h5['Dj']['compas-two-years']:+.5f}",
       True, "betimsel")
    o_h6, o_h6v = g_ozet(Dk(H06, 50, "tpe-cs", 50), GT), g_ozet(Dk(H06, 50, "tpe-cs", 50, alan="v"), G)
    k6t = float(np.mean([o_h6["Dj"][j] for j in KUCUK4]))
    k6v = float(np.mean([o_h6v["Dj"][j] for j in KUCUK4]))
    td("H06", "ΔG_test (top-5 − tpe-cs @50) ∈ [−.05, +.20]", f"{o_h6['G_ort']:+.3f}", ara(o_h6["G_ort"], -.05, .20))
    td("H06", "küçük-val kazancı test ≥ val (U9; ham Δ)", f"test {k6t:+.5f} · val {k6v:+.5f}", k6t >= k6v)
    o_h7t, o_h7tv = g_ozet(Dk("tpe-dar", 50, "tpe-cs", 50), GT), g_ozet(Dk("tpe-dar", 50, "tpe-cs", 50, alan="v"), G)
    o_h7r = g_ozet(Dk("rs-dar", 50, "rs-g-cs", 50), GT)
    et7 = o_h7t["G_ort"] - o_h7r["G_ort"]
    td("H07", "test ΔG_TPE (tpe-dar − tpe-cs @50) ∈ [−.25, +.20]", f"{o_h7t['G_ort']:+.3f}", ara(o_h7t["G_ort"], -.25, .20))
    td("H07", "işaret val ile aynı ya da 0 (U1)", f"test {o_h7t['G_ort']:+.3f}; val {o_h7tv['G_ort']:+.3f}", isaret_tutar(o_h7t, o_h7tv))
    td("H07", "test ΔG_RS (rs-dar − rs-g-cs @50) > 0", f"{o_h7r['G_ort']:+.3f}", o_h7r["G_ort"] > 0)
    td("H07", "etkileşim ≤ 0", f"{et7:+.3f}", et7 <= 0)
    td("H07", "electricity Δ_test (tpe-dar − tpe-cs) ≤ 0", f"{o_h7t['Dj']['electricity']:+.5f}", o_h7t["Dj"]["electricity"] <= 0)
    o_h8_50, o_h8_d1 = g_ozet(Dk(F1, 50, "tpe-cs", 50), GT), g_ozet(Dk("LLM-d1 (F1 deneme 1)", 1), GT)
    td("H08", "test ΔAUBC_cs (F1 − tpe-cs, n ≤ 50) ∈ [−.05, +.25]", f"{o_llm['G_ort']:+.3f}", ara(o_llm["G_ort"], -.05, .25))
    td("H08", "işaret val'dekiyle aynı ya da 0 (U1)", f"test {o_llm['G_ort']:+.3f}; val {o_llm_v['G_ort']:+.3f}", isaret_tutar(o_llm, o_llm_v))
    td("H08", "test ΔG@50 ∈ [−.10, +.10]", f"{o_h8_50['G_ort']:+.3f}", ara(o_h8_50["G_ort"], -.10, .10))
    td("H08", "LLM-d1 G_test > 0", f"{o_h8_d1['G_ort']:+.3f}", o_h8_d1["G_ort"] > 0)
    ezb = ["MagicTelescope", "electricity", "bank-marketing"]
    ez_a = float(np.mean([o_llm["Gj"][j] for j in ezb]))
    ez_b = float(np.mean([o_llm["Gj"][j] for j in SETS if j not in ezb]))
    td("H08", "ezber alt grubu {Magic, elec, bank} ΔAUBC_cs G_j ort vs diğer 5 (betimsel)", f"{ez_a:+.3f} vs {ez_b:+.3f} (fark {ez_a - ez_b:+.3f})",
       True, "betimsel; 'belirgin büyük' yorumu tahlilcinin")
    for n9 in (50, 20):
        Dt = {j: T.t("h09-tpe-cvobj", n9)[j] - T.t("tpe-cs", n9)[j] for j in KUCUK4}
        Dv = {j: T.v("h09-tpe-cvobj", n9)[j] - T.v("tpe-cs", n9)[j] for j in KUCUK4}
        g9t = float(sum(np.nanmean(Dt[j]) / GT[j] for j in KUCUK4) / 8)
        g9v = float(sum(np.nanmean(Dv[j]) / G[j] for j in KUCUK4) / 8)
        dus = sum(int(np.nanmean(T.v("tpe-cs", n9)[j] - T.t("tpe-cs", n9)[j]) > np.nanmean(T.v("h09-tpe-cvobj", n9)[j] -
                                                                                                  T.t("h09-tpe-cvobj", n9)[j])) for j in KUCUK4)
        nt = "" if n9 == 50 else "betimsel (U10)"
        td("H09", f"@{n9} test ΔG_küçük4 (h09 − tpe-cs, /8) ∈ [−.10, +.20], merkez +.03", f"{g9t:+.3f}", ara(g9t, -.10, .20) if n9 == 50 else True, nt)
        td("H09", f"@{n9} (test-ΔG − val-ΔG) ∈ [−.05, +.20], merkez +.05", f"{g9t - g9v:+.3f} (val {g9v:+.3f})",
           ara(g9t - g9v, -.05, .20) if n9 == 50 else True, nt)
        td("H09", f"@{n9} set başına val − test düşüşü ebeveynde > varyant (küçük-4 set sayısı)", f"{dus}/4",
           dus == 4 if n9 == 50 else True, nt)
    H11T = []
    for ad, D in H11D.items():
        alld = np.concatenate([D[j] for j in H11SET])
        o = tost(alld, .005, 1.7613)
        H11T.append({"kol": ad, "kapsam": "HAVUZ 15 çift", "d_ort": r4(o["d_ort"], 5), "s": r4(o["s"], 5), "GA90_lo": r4(o["GA90_lo"], 5),
                     "GA90_hi": r4(o["GA90_hi"], 5), "etiket_±.005": o["etiket"], "GA95_0_disinda": o["GA95_0_disinda"]})
        for j in H11SET:
            oj = tost(D[j], .005, 2.1318)
            H11T.append({"kol": ad, "kapsam": j, "d_ort": r4(oj["d_ort"], 5), "s": r4(oj["s"], 5), "GA90_lo": r4(oj["GA90_lo"], 5),
                         "GA90_hi": r4(oj["GA90_hi"], 5), "etiket_±.005": oj["etiket"], "GA95_0_disinda": oj["GA95_0_disinda"]})
        if ad.startswith("ordinal"):
            td("H11", "birincil test Δ̄ (ordinal − ebeveyn, 15 çift) ∈ [−.004, +.004]", f"{o['d_ort']:+.5f}", ara(o["d_ort"], -.004, .004))
            td("H11", "aynı TOST (±.005, 15 çift) → etiket (P(EŞDEĞER) ≈ .75)", f"%90 GA [{o['GA90_lo']:+.5f}, {o['GA90_hi']:+.5f}] → {o['etiket']}",
               True, "etiket")
            rapor["H11_test_birincil"] = o
        if ad.startswith("yerel"):
            td("H11", "ikincil (yerel − hist_ohe) TOST etiketi", f"%90 GA [{o['GA90_lo']:+.5f}, {o['GA90_hi']:+.5f}] → {o['etiket']}", True, "etiket")
    yaz(OUT / "H11_tost_test.csv", H11T)
    yaz(OUT / "H03_test.csv", [{"n": 50, "cift": len(h3), "d_ort": r4(h3.mean(), 6), "wilcoxon_p": float(f"{p3:.4g}"),
                                "GA95_lo": r4(h3_ga95[0], 6), "GA95_hi": r4(h3_ga95[1], 6), "GA90_lo": r4(h3_ga90[0], 6),
                                "GA90_hi": r4(h3_ga90[1], 6), "etiket": h3_et, "house_d": r4(house3, 6),
                                "val_d_ort (aynı çiftler)": r4(float(np.nanmean(h3v)), 6)}] +
        [{"n": n, "set": j, "d_ort": r4(float(np.nanmean(T.t("h03-cvsec", n)[j] - T.t("rs-g-valsec", n)[j])), 6)}
         for n in (10, 20, 50) for j in KUCUK4 + ["house_sales"]])
    for ad, o in (("H02 ΔAUBC100 tpe − rs-g (va)", o_h02), ("H02 tpe − rs-g @100 (va; A4 TPE)", o_tpe), ("H04 ΔG_TPE @50", o_h4t),
                  ("H04 ΔG_RS @50", o_h4r), ("H04 C+ES @1 − C", o_h4c), ("H05 T7 − C (7 set)", o_h5), ("H06 top-5 − tpe-cs @50", o_h6),
                  ("H07 ΔG_TPE @50", o_h7t), ("H07 ΔG_RS @50", o_h7r), ("H08 ΔAUBC_cs (A4 LLM)", o_llm), ("H08 ΔG@50", o_h8_50),
                  ("H08 LLM-d1 − C", o_h8_d1), ("H01 − C", o_h01), ("C2 rs-g va @100 − C", o_rsg)):
        EKD.append(ks_satir(ad, o))
    yaz(OUT / "ek_d_karsitliklar.csv", EKD)
    yaz(OUT / "tahmin_denetimi.csv", TD)

    # ═════════ kalibrasyon (betimsel; tahmin_test varsa) ═════════
    KAL = []
    if not a.sahte:
        def ece15(y, p):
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
        for ad, kol, n in (("C", C, 1), ("F1@100", F1, 100), ("F1@50", F1, 50), ("F2@100", F2, 100), ("F3@100", F3, 100),
                           ("H01", "h01-es-lr005", 1), ("H05 T7", "h05-probst", 1)):
            for j in CLF:
                ec, br = [], []
                for s in S5:
                    no = [r["anahtar_no"] for r in R if r["kol"] == kol and int(r["n"]) == n and r["set"] == j and int(r["seed"]) == s
                          and r["rol"] == "secim"]
                    p = runs[s] / "tahmin_test" / f"{j}.npz"
                    if not no or not p.exists():
                        continue
                    z = np.load(p)
                    if f"p1_{no[0]}" not in z.files:
                        continue
                    y = z["y_test"].astype(int)
                    pp = z[f"p1_{no[0]}"].astype(float)
                    ec.append(ece15(y, pp)); br.append(float(np.mean((pp - y) ** 2)))
                if ec:
                    KAL.append({"kol": ad, "set": j, "n_seed": len(ec), "ECE15_test_ort": r4(np.mean(ec)), "Brier_test_ort": r4(np.mean(br))})
        yaz(OUT / "kalibrasyon_test.csv", KAL)

    # ═════════ rapor ═════════
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rapor["betik_sha256"] = sha
    rapor["UYGULAMA_NOTLARI"] = UYGULAMA_NOTLARI
    (OUT / "karar.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

    def evet(b):
        return "**evet**" if b else "hayır"

    L = [f"# {DAMGA}K5 Test Sonucu — konu 6.1 (donmuş analiz: `scripts/analiz/k5_analiz.py`)", "",
         f"*Betik sha256 `{sha}` · plan `sonuclar/k5-plan.md` (b61c9a1b…) · koşumlar: "
         + ", ".join(f"s{s} `{runs[s].name}`" for s in S5) + "*", "",
         "## 0. Mekanik", "",
         f"- val eşitliği (refit modelin val'i = kayıtlı val, repr): **{n_esit}/{n_sat}**",
         f"- test erişim günlüğü: {gun_ok_rapor} → {'TEMİZ' if (gun_ok or a.sahte) else '**İHLAL (ikinci açılış / eksik)**'}",
         f"- rc≠0 k5-test koşumu: {len(basarisiz)}", "",
         "## 1. Çıkış (plan §4: önce C, sonra A, sonra B)", "",
         f"**Ön-etiket: {cikis}**" + ("  \n**ETİKET ERTELENDİ → İNCELE** (§4.4 eşiği aşıldı ya da mekanik ihlal; aşağıda)" if ertele else ""), "",
         "### C — tekrarlanabilirlik", "",
         f"- C1 default test çıpası: tolerans dışı set {disarida}/8, 2×tolerans aşan {asiri} → tetik: {evet(c1)} (`k5-ek/cipa_C1.csv`)",
         f"- C2 rs-g (val-argmax) G_test@100 = {o_rsg['G_ort']:.3f} ∈ [0.5, 1.1]? → tetik: {evet(c2)}", "",
         "### A — birincil ve koşullar", "",
         "| # | karşıtlık | G_test | std(seed) | GA95 | Wilcoxon p | Holm p | G_val |", "|---|---|---|---|---|---|---|---|"]
    for kod in ("P1", "S1", "S2", "S3", "S4"):
        o = ANA[kod]
        L.append(f"| {kod} | {tanim[kod][0]} | {o['G_ort']:+.3f} | {o['G_std_seed']:.3f} | [{o['GA95'][0]:+.3f}, {o['GA95'][1]:+.3f}] | "
                 f"{o['wilcoxon_p']:.3g} | {'—' if kod == 'P1' else f'{HP[kod]:.3g}'} | {ANA[kod + '_val']['G_ort']:+.3f} |")
    L += ["", f"- A1 anlamlılık (P1 p < .05 ve GA alt > 0): {evet(A1)}",
          f"- A2 pratik marj G_test(F1@100) = {P1['G_ort']:.3f} ≥ {A2_ESIK}: {evet(A2)}",
          f"- A3 bayraksız (§4.4 aşılan {len(asilan)}; C yeşil {not C_tetik}; val eşitliği %100 {n_esit == n_sat}): {evet(A3)}",
          f"- A4 ablasyon tutarlı (anlamlı ters işaret yok): {evet(A4)} — " + "; ".join(f"{k}: {'TERS' if v else 'ters değil'}" for k, v in A4_ters.items()),
          f"- Tez varyantı: **{varyant or '—'}**" + (f" — \"{TEZ[varyant]}\"" if varyant else ""),
          f"- Ham: Δclf {P1['d_clf']:+.5f}, Δreg {P1['d_reg']:+.5f}; electricity hariç G {ANA[('P1', 'electricity hariç (35 çift)')]['G_ort']:+.3f}; "
          f"ölçülebilir-4 G {o_olc['G_ort']:+.3f} (p {o_olc['wilcoxon_p']:.3g}); küçük-4 G {o_k4['G_ort']:+.3f} (küçük-4'te gT < test std — önceden beyan)",
          "", "### B — mekanizma analizleri (her biri raporlanır)", "",
          f"- B1 seçim iyimserliği: d ort {zb1.mean():+.5f} (p {pb1:.3g}); küçük-4 {b1_k4:+.5f} vs büyük-4 {b1_b4:+.5f} → {evet(B1)}",
          f"- B2 test gürültüsü/doygunluk: ölçülebilir-4 p {o_olc['wilcoxon_p']:.3g}, küçük-4 |G| {abs(o_k4['G_ort']):.3f} vs SE {se_k4:.3f} → {evet(B2)}",
          f"- B3 varyans > etki: std {P1['G_std_seed']:.3f} vs |G| {abs(P1['G_ort']):.3f} → {evet(B3)}",
          f"- B4 tek şampiyon yok: F1 > C olan set {pos_set}/8 (≤ 4?) → {evet(B4)}", "",
          f"## 2. §4.4 görülmemiş eşikleri — aşılan {len(asilan)} / {len(GE)}", ""]
    if asilan:
        L += ["| kart | eşik | değer | sınır |", "|---|---|---|---|"] + [f"| {g['kart']} | {g['esik']} | {g['deger']} | {g['sinir']} |" for g in asilan]
    else:
        L.append("Aşılan yok (`k5-ek/gorulmemis_esikler_test.csv`).")
    L += ["", "## 3. §4.5 ön-kayıtlı test tahminleri — D-denetimi", "", "| kaynak | tahmin | ölçülen | içinde | not |", "|---|---|---|---|---|"]
    L += [f"| {t['kaynak']} | {t['tahmin']} | {t['olculen']} | {t['tahmin_icinde']} | {t['not']} |" for t in TD]
    L += ["", "## 4. Test bütçe eğrisi (ana figür verisi: `k5-ek/test_egri.csv`)", "", "| kol | n | G_test | GA95 | G_val |", "|---|---|---|---|---|"]
    L += [f"| {e['kol']} | {e['n']} | {e['G_test']} | [{e['GA_lo']}, {e['GA_hi']}] | {e['G_val']} |" for e in EG
          if e["kol"] in ("F1", "F2", "F3") or (e["n"] == 1 and "va" not in e["kol"])]
    L += ["", "## 5. Dosyalar", "", "`k5-ek/`: karsitliklar_test.csv, set_dokum.csv, test_egri.csv, val_test_dusus.csv, cipa_C1.csv, "
          "gorulmemis_esikler_test.csv, tahmin_denetimi.csv, ek_d_karsitliklar.csv, H03_test.csv, H11_tost_test.csv, kalibrasyon_test.csv, "
          "mekanik.csv, karar.json", "", "## 6. Uygulama notları (test görülmeden bağlandı)", ""] + [f"- {u}" for u in UYGULAMA_NOTLARI]
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{DAMGA}çıkış ön-etiketi: {cikis}; ertelendi={ertele}; aşılan eşik {len(asilan)}; val eşit {n_esit}/{n_sat}")
    print(f"yazıldı: {out_md} + {OUT}/ ; betik sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
