"""kuyruk/final.beklenti.json üreticisi — final turu (F1–F5; tahlil-tur3 §7, SIRALAMA §7) kartların Ek C kurallarının TEK
kuyruk için birleşimi + öneki yeniden kullanmanın mekanik eşitlikleri. Kuyruk satırlarından ve final tam koşumlarından ÖNCE bir
kez çalıştırılır; gerçek dosya varsa üzerine yazmaz.
  --yol X       : başka bir yola yaz (scratch kapı sınaması)
  --onek P      : varyant adlarına önek (scratch'te ön-uçuş koşumları 'onucusF-' önekli)
  --n-deneme N  : (yalnız scratch) n_deneme kuralının değeri; ön-uçuş n=53 ile koşuldu
Eşikler kartların Ek C'sinden AYNEN (H04, H05, H08, H11; n = 100'e taşınanlar kaynakta türetimiyle); Ek C dışı kurallar
yalnız uygulama mekaniği ve _sapmalar'da beyan edilir."""
import argparse
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
K4, K5, K8, K11 = "H04 Ek C", "H05 Ek C", "H08 Ek C", "H11 Ek C"
F1, F2, F3, F4, F5 = "h08-tpe-llm-n100", "rs-g-es-n100", "rs-g-cs-n100", "h11-kodlama", "h05-abl-t3"
ONUCUS = ("ön-uçuş 2026-10-07 (runs/*_onucusF-*_s0, kuyruk final-onucus; F1–F3 8 set n=53, H11 3 set θ@n53, F5 7 set) + "
          "duman (runs/*_duman-*_s0, kuyruk final-duman)")


def ik(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


def kurallar_temel(n_deneme=100):
    return [
        {"tur": "sonlu"},
        {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": f"accuracy tanımı gereği [0,1] ({K4})"},
        {"tur": "kollar_farkli"},
        # ── F1 (H08 Ek C; boru hattı n = 100) ──
        {"tur": "aralik", "varyant": F1, "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K8}: tpe-cs .7795±.0062 (tahlil-tur2 kol_ozet) − .010 taban − tek seed payı; üst: H02 Ek C tavanı baseline + .036. "
                   "n=50 ölçülen h08 .7733–.7831 (tahlil-tur3)"},
        # ── F2 / F3 (H04 Ek C; n = 100) ──
        {"tur": "aralik", "varyant": F2, "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K4}: rs-g-es yon_vs baseline en_az +.005 → baseline .7623 (tahlil-tur2 kol_ozet) + .005 − tek seed payı "
                   "(baseline seed aralığı .7587–.7661) ≈ .760; üst: tavan baseline + .036 = .798 (H02 Ek C)"},
        {"tur": "aralik", "varyant": F3, "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K4}: rs-g-cs aralığı [.765, .795] (n=50) − tek seed payı .005 (n=50 ölçülen .7684–.7789, tahlil-tur2); "
                   "üst: H02 Ek C tavanı baseline + .036"},
        {"tur": "yon_vs", "varyant": F2, "referans": F3, "beklenen": "+", "en_az": -0.010,
         "kaynak": f"{K4}: yon_vs rs-g-es vs rs-g-cs en_az −.010 (mekanik taban: ES+refit havuzu clf ort.da 1 puan kötüleştiremez)"},
        {"tur": "tavan", "varyant": F2, "referans": F3, "en_cok": 0.010,
         "kaynak": f"{K4}: tavan rs-g-es vs rs-g-cs .010 (ΔG_RS > .50 İNCELE ≈ ham clf .009)"},
        {"tur": "yon_vs", "varyant": F1, "referans": F2, "beklenen": "+", "en_az": -0.010,
         "kaynak": "H02 kartı Beklenen etki: TPE − RS Δclf@100 ∈ [−.002, +.004]; mekanik taban −.010 (H04 Ek C ilkesi). "
                   "n=50 ölçülen h08 − rs-g-es clf +.0039 (tahlil-tur3/tur2 kol_ozet)"},
        {"tur": "tavan", "varyant": F1, "referans": F2, "en_cok": 0.015,
         "kaynak": "H07 Ek C: Grinsztajn uzayında TPE−RS clf Δ: n=50 CS .0047 (tahlil-tur2), n=100 val-argmax .0077 (tahlil-tur1) × 2"},
        # ── F5 (H05 Ek C, ablasyon (1) T3; baseline kuyrukta yok → aralik) ──
        {"tur": "aralik", "varyant": F5, "alt": 0.736, "ust": 0.789,
         "kaynak": f"{K5} (h05-probst kuralları T3'e aynen): yon_vs baseline en_az −.020, tavan baseline + .020; baseline .7623 "
                   "(tahlil-tur2 kol_ozet; seed .7587–.7661) ± tek seed payı .006"},
        # ── F4 H11 (Ek C birebir) ──
        {"tur": "aralik", "varyant": F4, "alt": 0.63, "ust": 0.72,
         "kaynak": f"{K11}: compas/eye ordinal ort.: C val ≈ .658 (compas çıpa) / .645 (eye, hata-analizi) + h08@50 G_j ≈ .5–.7 × g_j; "
                   "alt: C − tek seed payı; üst: compas görülmemiş .72 (tahlil-tur3)"},
        # ── ikincil (varyant süzgeci yok → yazan bütün kollar) ──
        ik("val_score_ort_reg", 0.9194, 0.96, f"{K4} (H02 Ek C) — F1–F3 yazar; H11/F5 bu anahtarı yazmaz"),
        ik("val_score__compas-two-years", 0.58, 0.72, f"{K4}: Z5 gürültü tavanı; {K8} görülmemiş compas val > .72"),
        ik("val_score__eye_movements", 0.57, 0.735, f"{K4} (H01 Ek C)"),
        ik("val_score__bank-marketing", 0.755, 0.861, f"{K4} (H01 Ek C)"),
        ik("G_cs_vsC@n100_llm", 0.5, 1.6,
           "F1: alt = H02 Ek C İNCELE bandı alt ucu (tuned RS bile G@100 ≥ .5); üst = görülmemiş: H02 kartı ΔG(TPE−RS)@100 > .5 → "
           "rs-g G@100 ≈ .85 + .5 + tek seed payı ≈ 1.6 (tur3 kapısındaki G_cs_vsC@n50 üst sınırıyla aynı). n=50 h08 1.027±.102"),
        ik("G_cs_vsC@n100_rsges", 0.2, 1.5,
           "F2: H02 Ek C 'rs-g G_ort@100 ∉ [0.5, 1.2] → İNCELE' (5-seed ort.) ± tek seed payı 2×.149 (rs-g-cs@50 seed std, tahlil-tur3)"),
        ik("G_cs_vsC@n100_rsgcs", 0.2, 1.5, "F3: aynı (H02 Ek C bandı ± 2×.149)"),
        ik("cs_mekanik_ihlal_n", 0, 0, f"{K4}/{K8}: val(CS) > val(val-argmax) imkânsız (H03 kill c)"),
        ik("cv_sn_aday_set", 0.0, 12.0, "tur3 kapısıyla aynı: tur-2 paralel-1 TPE konf. 6.02 s × 2 (ES iç-içe CV tur-2 maks seed 7.03 s)"),
        ik("maliyet_tahmin_orani", 0.0, 2.0,
           "kart/tahlil seed-başı tahmini × 2 (tur-1 B7 dersi): F1 2053, F2 1840, F3 748 s (tahlil-tur3 §8), H11 60 s (kart), "
           f"F5 100 s (tahlil-tur3 §8). Ölçülen: {ONUCUS}"),
        ik("llm_oneri_aralik_ici", 1, 1, f"{K8}: kör önerici protokolü adım 3"),
        ik("llm_oneri_sayisi", 5, 5, f"{K8}: kart"),
        ik("llm_arac_cagrisi_n", 0, 0, f"{K8}: körlük (adım 1)"),
        ik("llm_l69_ayni", 1, 1, f"{K8}: deneme 0, 6–9 = ebeveyn (bit-bit)"),
        ik("es_val_kesisim_n", 0, 0, f"{K4}: sızıntı koruması (ES kolu)"),
        ik("es_tavan_payi", 0.02, 0.95, f"{K4}: ES işliyor mu (RS lr<1e-2 payı %62)"),
        ik("sure_orani_rsges_vs_rsg", 0.0, 2.5, f"{K4}: tahmin 1.25 × 2 (deneme 50–99; payda tur-1 rs-g, betimsel)"),
        # H11 Ek C (birebir)
        ik("h11_ebeveyn_yeniden_esit", 1, 1, f"{K11}: deterministik refit; F1 secilen_yeniden_fit_esit ile aynı kural"),
        ik("h11_secim_ayni", 1, 1, f"{K11}: θ = F1 n=100 CS seçimi; seçim yeniden yapılmaz"),
        ik("h11_kat_sutun_ok", 1, 1, f"{K11}: data_manifest: kat. sütun 8/3/5; ordinal genişlik 11/23/11; OHE = sayısal + train'de gözlenen kategori"),
        ik("h11_ordinal_kod_ok", 1, 1, f"{K11}: kodlar 0..k−1, k ≤ 4 (data_manifest)"),
        ik("h11_yerel_kat_n_ok", 1, 1, f"{K11}: booster feature_types 'c' sayısı = 8/3/5"),
        ik("h11_tree_method_ok", 1, 1, f"{K11}: exact: ebeveyn/ordinal/c_ordinal; hist: hist_ohe/hist_ordinal/yerel (booster config)"),
        ik("h11_te_kullanildi", 0, 0, f"{K11}: kart: TE yok"),
        ik("h11_test_yuklendi", 0, 0, f"{K11}: M4; veri.load(test=None)"),
        ik("h11_d_ordinal_ort", -0.012, 0.012, f"{K11}: Z8 tek-seed std (≤ .004) + eye hücre gürültüsü (tahlil-tur3 Y4, ≤ .04) / 3"),
        ik("h11_d_ordinal__compas-two-years", -0.03, 0.03, f"{K11}: Z8 compas std .004 × ~7; sütun eşleme hatası dedektörü"),
        ik("h11_d_ordinal__eye_movements", -0.04, 0.04, f"{K11}: eye hücre maks |Δ| .042 (tahlil-tur3 Y4)"),
        ik("h11_d_ordinal__Bike_Sharing_Demand", -0.012, 0.012, f"{K11}: Z8 Bike std .0019 × ~6; görülmemiş .010"),
        ik("h11_d_yerel_ort", -0.012, 0.012, f"{K11}: birincil kolla aynı gerekçe"),
        ik("h11_rss_maks_mb", 0, 2000, f"{K11}: 3 GB RAM; tur2-v2 Bike > 2 GB çöküşü"),
        # H05 ablasyon (1) (H05 Ek C'nin T7 anahtarlarının T3 karşılığı)
        ik("probst_t3_param_esit", 1, 1, f"{K5}: probst_param_esit karşılığı — Tablo 3 sözlüğü = kurulan model (yalnız F5 yazar)"),
        ik("agac_sayisi_t3", 4168, 4168, f"{K5}: agac_sayisi_probst karşılığı — Probst 2019 Tablo 3 nrounds 4168 (H05 Ablasyon planı (1))"),
        ik("h05t3_bike_haric", 1, 1, "kullanıcı kararı 2026-10-06: H05 Bike hariç 7 set (tur2-v3 h05_bike_haric kuralıyla aynı)"),
        # ── uygulama mekaniği (Ek C dışı; _sapmalar (5)) ──
        ik("n100_onek_esit", 1, 1, "uygulama: F1–F3 önek 0–49 (F3: 0–99) HP'leri L_s / ebeveyn trials ile eşit (eğitimsiz; onek_dogrula.py 5 seed × 8 set = 1)"),
        ik("h08_onek_esit", 1, 1, "tahlil-tur3 §7 F1 önerisi: eğitimsiz TPE yeniden oynatmada deneme 10–49 önerileri kayıtlı HP'lerle bit-bit (yalnız F1)"),
        ik("n50_esit", 1, 1, "uygulama: n ≤ 50 seçimleri + val'leri ebeveyn koşumunun metrics.json'ıyla repr eşit (F1–F3)"),
        ik("onek_refit_esit", 1, 1, "uygulama: ebeveynin n=50 seçiminin bugünkü yeniden fit'i kayıtlı val'e repr eşit (ES kolunda ağaç sayısı da)"),
        ik("secilen_yeniden_fit_esit", 1, 1, "uygulama (M7 tahmini): n_max seçiminin yeniden fit'i koşum içi / tur-1 val'ine repr eşit"),
        ik("c_baseline_esit", 1, 1, "uygulama: deneme 0 (C) val'i = seed'in tur-2 baseline val_score__<set>'i (F1, F3)"),
        ik("h03_n50_tutarli", 1, 1, "uygulama: F3 n ∈ {20, 50} seçimleri ve cv_skor@n50 = tur-1 H03 = tur-2 rs-g-cs (yalnız F3)"),
        ik("n_deneme", n_deneme, n_deneme, "SIRALAMA §0 / §7: final n = 100 (F1–F3 yazar)"),
        ik("rss_maks_mb", 0, 2000, "H11 Ek C bellek kuralının bütün kollara uzatılması: 3.9 GB makine (≈1.6–2 GB kullanılabilir); "
                                   f"tur2-v2 Bike > 2 GB çöküşü. Ölçülen ({ONUCUS}): 340–553 MB"),
    ]


def kurallar(onek="", n_deneme=100):
    a1 = kurallar_temel(n_deneme) + [{"tur": "min_kosum", "n": 5}]
    a2 = kurallar_temel(n_deneme) + [{"tur": "min_kosum", "n": 5}]
    a3 = kurallar_temel(n_deneme)
    a3.insert(2, {"tur": "farkli_seedler_farkli"})
    a3 += [{"tur": "min_kosum", "n": 15}]
    if onek:
        for L in (a1, a2, a3):
            for r in L:
                for k in ("varyant", "referans"):
                    if k in r:
                        r[k] = onek + r[k]
    return a1, a2, a3


SAPMALAR = [
    "(1) Ebeveynler (tur3 h08-tpe-llm, tur2 rs-g-es/rs-g-cs/h05-probst/baseline) bu kuyrukta koşmaz "
    "(varyantlar/ortak/kardes_haritasi_final.json, sha256 867ba1c6…). Ebeveyne/baseline'a göre sınırlar 'aralik' ve kola özgü "
    "G_cs_vsC@n100_* ikincil anahtarlarıyla kaynaklı yazıldı; 'yon_vs'/'tavan' yalnız kuyruk içi kollar arasında "
    "(F2 ↔ F3: H04 Ek C; F1 ↔ F2: H02/H07). Kararlar tahlil betiğinin işidir.",
    "(2) 'sure_orani' türü KULLANILMAZ (tahlil-tur2 R yanlılığı dersi; kollar farklı iş yapıyor). Maliyet: maliyet_tahmin_orani "
    "≤ 2.0 (kol başına kendi tahmini) + aşama 1 sonu bütçe kapısı satırı.",
    "(3) 'ikincil_aralik' varyant süzgeci almaz → kola özgü anahtar adları (G_cs_vsC@n100_llm/_rsges/_rsgcs, h08_onek_esit, "
    "h03_n50_tutarli, h11_*, probst_t3_param_esit, agac_sayisi_t3, h05t3_bike_haric). Ortak adlar (cv_sn_aday_set, "
    "maliyet_tahmin_orani, cs_mekanik_ihlal_n, val_score__*, rss_maks_mb) yazan bütün kollarda aynı sınırla.",
    "(4) Aşama 3 kapısı kuyruk tarafından otomatik çağrılmaz (son aşama) → yazar ELLE: beklenti_kontrol.py --kuyruk final --asama 3. "
    "'farkli_seedler_farkli' yalnız aynı aşamadaki seed'leri karşılaştırır → yalnız aşama 3 listesinde.",
    "(5) Ek C dışı eklenen kurallar yalnız uygulama mekaniği: n100_onek_esit, h08_onek_esit (tahlil-tur3 §7 önerisi), n50_esit, "
    "onek_refit_esit, secilen_yeniden_fit_esit, c_baseline_esit, h03_n50_tutarli = 1; n_deneme = 100; rss_maks_mb ≤ 2000 "
    "(H11 Ek C kuralının bütün kollara uzatılması). Duman + ön-uçuşta hepsi beklendiği gibi (1 / 0 / 340–553 MB).",
    "(6) Bütçe kapısı (yazar talimatı: 'kalan 30 sa bütçesine göre; izdüşüm 30 − 20.8 − K5 1.0 ≈ 8.2 sa'i aşarsa DUR'): "
    "beklenti_kontrol duvar saati sınamaz; aşama 1'in SON satırı 'butce-kapisi' (butce_kapisi.py --toplam-carpan 5) aşama-1 "
    "duvarı × 5 TOPLAM izdüşümünü eşiğe karşı sınar, aşarsa rc=3 → kapı 'mekanik: rc≠0' İHLAL → aşama 2 başlamaz; yazar "
    "kullanıcıya önceden bağlı kesme sırasını sunar: (1) rs-g-cs-n100 (F3), (2) h11-kodlama (H11); M3 rs-g-es-n100 kesilmez. "
    "Eşik değeri ve final kurulum düşümü kuyruk satırının etiketinde ve yürütücü dönüşündedir. Satır val metriği yazmadığı "
    "için bilimsel kurallara ve min_kosum'a girmez.",
    "(7) G_cs_vsC@n<N>_* = (1/8)Σ_j (val_score__j@n<N> − baseline val_score__j)/g_j; baseline = seed'in tur-2 baseline koşumu "
    "(final haritası). 8 sette = val_Gw_cs@n<N> − baseline val_Gw. Kapı içindir; karar tahlil betiğinden.",
    "(8) H08 llm_* anahtarları dondurulmuş oneriler.json'dan (her koşumda sha256 = 4d2e44e7… doğrulanır; 9/9 dosya sha256 OK "
    "2026-10-07 09:49 UTC). F1, tur3 h08'in 0–49 yörüngesini eğitimsiz yeniden oynatıp aynı study'yi SÜRDÜRÜR (ask/tell): "
    "sampler RNG'si ve geçmiş ebeveyninkiyle aynı olduğundan 50–99, aynı kodun taze bir n = 100 koşumunun vereceği yörüngedir "
    "(onek_dogrula.py: deneme 50 önerisi iki bağımsız oynatmada aynı, 5 seed × 8 set). tahlil-tur3'teki 'add_trial' önerisi "
    "geçmişi aynı kurar ama RNG durumunu kurmaz; bu yüzden ask/tell yeniden oynatma seçildi (öneri h08_onek_esit'i kapsar).",
    "(9) h11-kodlama'nın val_score_ort_clf değeri yalnız 2 sette (compas, eye) ordinal kolun ortalamasıdır; 8-set kollarla "
    "karşılaştırılmaz, 'aralik' varyant süzgeçlidir (H11 Ek C _sapmalar (1)). H11 her seed'de F1'den SONRA ve paralel 1 FIFO "
    "gereği F2/F5 ile asla eşzamanlı değil (H11 Ek C (4)); F1 aynı seed'i bulunamazsa ya da rc≠0 ise H11 hata verir.",
    "(10) h05-abl-t3 (F5) h05-probst'un T7 vektörü yerine Probst 2019 Tablo 3 (AUC) vektörüyle; 7 set (Bike hariç; kullanıcı "
    "kararı). val_score_ort_clf 5 clf ortalaması (8-set kollarla aynı tanım); val_Gw7/val_score_ort_reg7 yazılır, val_score_ort_reg "
    "yazılmaz. Bellek: RLIMIT_DATA 2 GB altında cpu_act'te bad_alloc (sanal bellek sayımı); gerçek tepe RSS 500–553 MB "
    "(bekçi ölçümü + ön-uçuş), kuyrukta RLIMIT yok.",
    "(11) min_kosum: aşama 1–2 = 5 (bütçe satırı sayılmaz), aşama 3 = 15 (5 kol × s2–4).",
    "(12) Kuyruk sırası (her aşamada): h08-tpe-llm-n100 → h11-kodlama → rs-g-es-n100 → rs-g-cs-n100 → h05-abl-t3 "
    "(+ aşama 1 sonunda butce-kapisi); aşama 3 seed-major (s2: 5 kol, s3, s4). Paralel 1 (bellek), FIFO.",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yol", default=None)
    p.add_argument("--onek", default="")
    p.add_argument("--n-deneme", type=int, default=100)
    a = p.parse_args()
    yol = Path(a.yol) if a.yol else WS / "kuyruk" / "final.beklenti.json"
    if not a.yol and yol.exists():
        sys.exit(f"{yol} zaten var — ön-kayıt değiştirilmez")
    if not a.yol:
        assert a.n_deneme == 100 and not a.onek, "gerçek dosya yalnız n_deneme=100, öneksiz"
    a1, a2, a3 = kurallar(a.onek, a.n_deneme)
    B = {
        "_aciklama": "ÖN-KAYIT (final turu, K5 öncesi): kuyruk final satırları eklenmeden ve hiçbir final tam koşumu başlamadan ÖNCE "
                     "yazıldı; sonradan değiştirilmez. Kaynak: hipotezler/H04.md, H05.md (ablasyon (1)), H08.md, H11.md (ön-kayıt "
                     "09:42:23 UTC) Ek C + SIRALAMA §7 + tahlil-tur3 §7–8 + karar_protokolu_durumu 'Kararlar' (2026-10-07 09:33). "
                     "Aşama yapısı: 1 = seed 0, 5 kol (+ bütçe kapısı satırı); 2 = seed 1, 5 kol; 3 = seed 2–4, 15 koşum. Duman "
                     "(final-duman) + ön-uçuş (final-onucus) kuyruk dışında, foreground. Dondurulmuş girdiler: "
                     "varyantlar/h08-llm/oneriler.json (sha256 4d2e44e7…), varyantlar/ortak/kardes_haritasi_final.json, "
                     "varyantlar/h02-hpo/liste_s{0..4}.json.",
        "_sapmalar": SAPMALAR,
        "metrik": "val_score_ort_clf", "yon": "max",
        "asama": {
            "1": {"aciklama": f"seed 0: {F1}, {F4}, {F2}, {F3}, {F5} + butce-kapisi", "kurallar": a1},
            "2": {"aciklama": "seed 1: aynı 5 kol (aşama 1 listesiyle aynı, açık yazıldı)", "kurallar": a2},
            "3": {"aciklama": "seed 2–4 × 5 kol = 15 koşum; aşama 1 listesi + farkli_seedler_farkli; kapı ELLE (son aşama)",
                  "kurallar": a3},
        },
    }
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(B, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"yazıldı: {yol} (aşama 1: {len(a1)} kural, 2: {len(a2)}, 3: {len(a3)})")


if __name__ == "__main__":
    main()
