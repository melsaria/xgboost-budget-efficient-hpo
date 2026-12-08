"""K5 ABLASYON + BETİMSEL EKLER (analiz, mod 3; test SONRASI, ön-kayıt DIŞI, betimsel).

Yeni koşum ya da test erişimi YOK: yalnız K5 kilitli oturumunun kayıtlı çıktıları (runs/*k5-test_s*/test_skorlari.csv) okunur.
Donmuş betik scripts/analiz/k5_analiz.py (sha256 dc5546f3…) DEĞİŞTİRİLMEDEN modül olarak içe aktarılır; tablo okuma (Tablo) ve
istatistik (g_ozet: 40 çift Wilcoxon z = Δ/gT, set-katmanlı seed-bootstrap %95 GA, 2000, taze default_rng(12345)) aynen
kullanılır. Doğrulama: donmuş betiğin k5-ek çıktılarındaki dört karşıtlık birebir yeniden üretilir (assert).

    python scripts/analiz/k5_ablasyon.py

Çıktı: sonuclar/ablasyon.csv (zincir + geri-alma), sonuclar/karar-ek-betimsel.csv (fold-eşli G, payda duyarlılığı, H08 ezber
set dökümü). Bu çıktıların hiçbiri K5 etiketini, kart kararlarını ya da ön-kayıtlı ölçütleri değiştirmez (k5-plan §0.2).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_analiz as K  # noqa: E402  (donmuş betik; yalnız içe aktarılır)

C, F1, F2, F3 = K.C, K.F1, K.F2, K.F3
RSG, TPE, TPECS, RSGCS = "rs-g (val-argmax)", "h02-tpe (val-argmax)", "tpe-cs", "rs-g-cs"


def main():
    runs = K.kosumlari_bul(WS, False)
    runs.pop("_basarisiz", None)
    T = K.Tablo(K.skorlari_oku(runs, False))
    GT, G, B = {}, {}, {}
    for r in csv.DictReader(open(WS / "sonuclar/hata-analizi-ek/bosluk.csv", encoding="utf-8")):
        GT[r["set"]], G[r["set"]], B[r["set"]] = float(r["bosluk_test_rs400"]), float(r["bosluk_val_rs400"]), r

    def D(a, na, b, nb, alan="t"):
        f = T.t if alan == "t" else T.v
        return {j: f(a, na)[j] - f(b, nb)[j] for j in K.SETS}

    def aubc(a, b, grid, alan="t"):
        f = T.t if alan == "t" else T.v
        return {j: np.mean([f(a, n)[j] for n in grid], axis=0) - np.mean([f(b, n)[j] for n in grid], axis=0) for j in K.SETS}

    def oz(Dt, Dv):
        return K.g_ozet(Dt, GT), K.g_ozet(Dv, G)

    # ── doğrulama: donmuş betik çıktılarıyla birebir ──
    chk = {"S4": (oz(D(F1, 100, F3, 100), D(F1, 100, F3, 100, "v"))[0], .3956),
           "H08 ΔAUBC_cs": (K.g_ozet(aubc(F1, TPECS, K.NS50), GT), .2509),
           "H02 tpe−rsg@100": (K.g_ozet(D(TPE, 100, RSG, 100), GT), .2160),
           "C2 rsg@100": (K.g_ozet(D(RSG, 100, C, 1), GT), .6965)}
    for ad, (o, hedef) in chk.items():
        assert abs(round(o["G_ort"], 4) - hedef) < 1e-9, (ad, o["G_ort"], hedef)

    satir = []

    def ekle(tur, adim, aciklama, kol, ref, Dt, Dv, n, kaynak):
        ot, ov = oz(Dt, Dv)
        satir.append({"tur": tur, "adim": adim, "aciklama": aciklama, "kol": kol, "referans": ref, "n": n,
                      "G_test": K.r4(ot["G_ort"]), "G_test_std_seed": K.r4(ot["G_std_seed"]), "GA95_lo": K.r4(ot["GA95"][0]),
                      "GA95_hi": K.r4(ot["GA95"][1]), "wilcoxon_p": float(f"{ot['wilcoxon_p']:.4g}"),
                      "pozitif/negatif": f"{ot['pozitif']}/{ot['negatif']}", "d_clf_test": K.r4(ot["d_clf"], 5),
                      "d_reg_test": K.r4(ot["d_reg"], 5), "G_val": K.r4(ov["G_ort"]), "G_val_GA95": f"[{ov['GA95'][0]:.3f}, {ov['GA95'][1]:.3f}]",
                      "kaynak": kaynak})

    # ── (1) İleri zincir @50 (her adım tek değişken; G vs C) ──
    z = [("Z0", "C (default; n = 1)", C, 1), ("Z1", "+ arama: RS, Grinsztajn uzayı, val-argmax", RSG, 50),
         ("Z2", "+ TPE (RS → TPE; H02)", TPE, 50), ("Z3", "+ CS seçimi (küçük-4'te 5-kat CV; H03)", TPECS, 50),
         ("Z4", "+ kör LLM warm-start (H08) = F1@50", F1, 50), ("Z5", "+ bütçe 50 → 100 = F1@100 (kazanan)", F1, 100)]
    for ad, ac, kol, n in z:
        if kol == C:
            satir.append({"tur": "zincir-kümülatif", "adim": ad, "aciklama": ac, "kol": C, "referans": C, "n": 1, "G_test": 0.0,
                          "G_val": 0.0, "kaynak": "tanım gereği"})
            continue
        ekle("zincir-kümülatif", ad, ac, kol, C, D(kol, n, C, 1), D(kol, n, C, 1, "v"), n, "test_skorlari.csv (K5)")
    for (a0, _, k0, n0), (a1, ac, k1, n1) in zip(z[:-1], z[1:]):
        ekle("zincir-adım", f"{a0}→{a1}", ac, k1, k0, D(k1, n1, k0, n0), D(k1, n1, k0, n0, "v"), f"{n1} vs {n0}",
             "test_skorlari.csv (K5); eşleştirilmiş adım farkı")
    # @100 kısa zincir (CS adımı @100'de ölçülmedi: tpe-cs n = 100'e uzatılmadı)
    ekle("zincir-@100", "RS→TPE @100", "TPE adımı @100 (val-argmax; A4 TPE bileşeni)", TPE, RSG, D(TPE, 100, RSG, 100),
         D(TPE, 100, RSG, 100, "v"), 100, "= k5-ek ek_d 'H02 tpe − rs-g @100'")
    ekle("zincir-@100", "TPE va → F1 @100", "CS + LLM birlikte (ayrıştırılamaz; tpe-cs@100 yok)", F1, TPE, D(F1, 100, TPE, 100),
         D(F1, 100, TPE, 100, "v"), 100, "test_skorlari.csv (K5)")
    # AUBC (bütçe eğrisi boyunca) adımlar
    ekle("zincir-AUBC", "RS→TPE AUBC100", "H02 birincil (ızgara {1..100})", TPE, RSG, aubc(TPE, RSG, K.NS100),
         aubc(TPE, RSG, K.NS100, "v"), "AUBC100", "= k5-ek ek_d 'H02 ΔAUBC100'")
    ekle("zincir-AUBC", "TPE va→tpe-cs AUBC50", "CS adımı, eğri boyunca", TPECS, TPE, aubc(TPECS, TPE, K.NS50),
         aubc(TPECS, TPE, K.NS50, "v"), "AUBC50", "test_skorlari.csv (K5)")
    ekle("zincir-AUBC", "tpe-cs→F1 AUBC50", "LLM adımı, eğri boyunca (A4 LLM bileşeni)", F1, TPECS, aubc(F1, TPECS, K.NS50),
         aubc(F1, TPECS, K.NS50, "v"), "AUBC50", "= k5-ek ek_d 'H08 ΔAUBC_cs'")

    # ── (2) Geri-alma (kazanandan / en yakın ebeveynden bir bileşen çıkar) ──
    ekle("geri-alma", "−bütçe (100→50)", "F1@50 − F1@100", F1, F1, D(F1, 50, F1, 100), D(F1, 50, F1, 100, "v"), "50 vs 100", "K5")
    ekle("geri-alma", "−LLM @50", "tpe-cs@50 − F1@50", TPECS, F1, D(TPECS, 50, F1, 50), D(TPECS, 50, F1, 50, "v"), 50, "K5")
    ekle("geri-alma", "−CS @50", "h02-tpe va@50 − tpe-cs@50", TPE, TPECS, D(TPE, 50, TPECS, 50), D(TPE, 50, TPECS, 50, "v"), 50, "K5")
    ekle("geri-alma", "−TPE @50", "rs-g-cs@50 − tpe-cs@50 (ikisi de CS)", RSGCS, TPECS, D(RSGCS, 50, TPECS, 50),
         D(RSGCS, 50, TPECS, 50, "v"), 50, "K5")
    ekle("geri-alma", "−TPE−LLM @100", "F3@100 − F1@100 (= −S4)", F3, F1, D(F3, 100, F1, 100), D(F3, 100, F1, 100, "v"), 100, "K5")
    ekle("geri-alma (M3)", "+ES (RS altında) @100", "F2@100 − F3@100 (deneme-içi ES; H04 yan kolu)", F2, F3,
         D(F2, 100, F3, 100), D(F2, 100, F3, 100, "v"), 100, "K5")
    # H03 birincil (ham Δ, küçük-4 × 5 = 20 çift) — donmuş betikteki etiket (k5-ek/H03_test.csv) referans alınır
    h3 = np.concatenate([T.t("h03-cvsec", 50)[j] - T.t("rs-g-valsec", 50)[j] for j in K.KUCUK4])
    satir.append({"tur": "geri-alma (H03 birincil)", "adim": "CS − valsec, RS @50, küçük-4 (ham Δ)", "aciklama":
                  "k5-ek/H03_test.csv: BELİRSİZ, p .514, %90 GA [−.00147, +.00667]", "kol": "h03-cvsec", "referans": "rs-g-valsec",
                  "n": 50, "d_clf_test": K.r4(float(np.mean(h3)), 5), "kaynak": "= k5-ek H03_test.csv"})
    K.yaz(WS / "sonuclar" / "ablasyon.csv", satir)

    # ── (3) Betimsel ekler: fold-eşli G, payda duyarlılığı, Grinsztajn RS400 düzeyi ──
    ek = []
    for kol, n in ((F1, 100), (F1, 50), (F2, 100), (F3, 100), (RSG, 100), (TPE, 100)):
        Dt = D(kol, n, C, 1)
        g5 = np.mean([np.mean(Dt[j]) / GT[j] for j in K.SETS])
        gk = {j: np.mean(Dt[j][:int(B[j]["k_fold"])]) / GT[j] for j in K.SETS}
        gfull = np.mean([np.mean(Dt[j]) / float(B[j]["bosluk_test_tamhavuz"]) for j in K.SETS])
        lvl = {j: float(np.mean(T.t(kol, n)[j][:int(B[j]["k_fold"])]) - float(B[j]["rs400_test_ort"])) for j in K.SETS}
        ek.append({"tur": "payda/fold", "kol": kol, "n": n, "G_test_5seed (birincil tanım)": K.r4(g5),
                   "G_test_fold<k (Grinsztajn fold'ları)": K.r4(np.mean(list(gk.values()))),
                   "G_test_fold<k elec hariç": K.r4(np.mean([gk[j] for j in K.SETS if j != "electricity"])),
                   "G_test_payda_tamhavuz": K.r4(gfull),
                   "kol_fold<k − RS400 test (set)": " ".join(f"{j[:5]}:{lvl[j]:+.4f}" for j in K.SETS),
                   "|fark|<.001 set sayısı": sum(abs(v) < .001 for v in lvl.values())})
    o = K.g_ozet(aubc(F1, TPECS, K.NS50), GT)
    ov = K.g_ozet(aubc(F1, TPECS, K.NS50, "v"), G)
    for j in K.SETS:
        ek.append({"tur": "H08 ezber set dökümü (ΔAUBC_cs, F1 − tpe-cs, n ≤ 50)", "kol": j, "n": "AUBC50",
                   "G_j_test": K.r4(o["Gj"][j]), "G_j_val": K.r4(ov["Gj"][j]),
                   "ezber_alt_grubu": j in ("MagicTelescope", "electricity", "bank-marketing")})
    K.yaz(WS / "sonuclar" / "karar-ek-betimsel.csv", ek)
    for r in satir + ek:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
