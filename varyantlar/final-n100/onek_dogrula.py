#!/usr/bin/env python
"""Final n = 100 kollarının önek yeniden kullanımını EĞİTİMSİZ doğrular (kuyruktan önce; 5 seed × 8 set).

  h08-tpe-llm-n100 : tur3 h08 trials 0–49 → TPE yeniden oynatma (ask == kayıtlı HP, tell kayıtlı val) [h08_onek_esit];
                     ardından deneme 50'nin önerisi bir "taze" ikinci oynatmayla da aynı mı (sampler RNG belirlenimi)
                     [h08_deneme50_belirlenimci]; cv_skorlari 0–49 eksiksiz [cv_onek_tam].
  rs-g-es-n100     : tur2 rs-g-es trials 0–49 = L_s[0..49] [n100_onek_esit]; cv_skorlari 0–49 eksiksiz.
  rs-g-cs-n100     : tur-1 rs-g trials 0–99 = L_s[0..99]; tur2 rs-g-cs cv_skorlari 0–9 eksiksiz; rs-g-cs n=50 seçimleri
                     ve cv_skor@n50 = tur-1 H03 [h03_n50_tutarli]; L_s[50..99] = liste dosyası (sha256 kayıtlı).
Çıktı: stdout + --json yolu (scratch). Model eğitimi YOK.

  python varyantlar/final-n100/onek_dogrula.py --json <scratch>/onek_dogrula.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "h08-llm"))
import n100_ortak as no  # noqa: E402
from n100_ortak import co, ortak, hpo_kos  # noqa: E402
from n100_kos import param_esit  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seedler", default="0,1,2,3,4")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    import optuna
    import llm_kos as llm
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dist = hpo_kos.optuna_uzay()
    O, sha = llm.oneriler_oku()
    setler = list(ortak.SETLER)
    sonuc = {"oneriler_sha256": sha}
    t0 = time.time()
    for s_ in a.seedler.split(","):
        seed = int(s_)
        L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{seed}.json", 100)
        r = {"liste_sha256": ld["sha256_liste"]}
        # ── F1 ──
        P = no.harita("h08-tpe-llm", seed)
        prow = co.trials_oku(P, setler, 50)
        fark, d50 = [], []
        for s in setler:
            Lp = list(L[:10])
            for q, i in enumerate(llm.LLM_IDX):
                Lp[i] = llm.oneri_config(O[s]["oneriler"][q])
            oneriler = []
            for tekrar in range(2):
                st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + seed))
                for i in range(10):
                    st.enqueue_trial(hpo_kos.izdusum(Lp[i]))
                for i in range(50):
                    t = st.ask(dist)
                    rw = prow[s][i]
                    bek = hpo_kos.izdusum(Lp[i]) if i < 10 else co.satir_param(rw)
                    if tekrar == 0 and (t.params != bek or (i < 10 and not param_esit(rw, Lp[i]))):
                        fark.append((s, i))
                    st.tell(t, float(rw["val"]))
                oneriler.append(st.ask(dist).params)
            d50.append(oneriler[0] == oneriler[1])
        kc = co.cv_oku(P / "cv_skorlari.csv")
        r["F1"] = {"ebeveyn": P.name, "h08_onek_esit": int(not fark), "fark": fark[:5],
                   "h08_deneme50_belirlenimci": int(all(d50)),
                   "cv_onek_tam": int(all((s, i) in kc for s in ortak.KUCUK4 for i in range(50)))}
        # ── F2 ──
        P2 = no.harita("rs-g-es", seed)
        p2 = co.trials_oku(P2, setler, 50)
        f2 = [(s, i) for s in setler for i in range(50)
              if not param_esit(p2[s][i], L[i]) or p2[s][i]["kaynak"] != ("C" if i == 0 else "liste")]
        kc2 = co.cv_oku(P2 / "cv_skorlari.csv")
        r["F2"] = {"ebeveyn": P2.name, "n100_onek_esit": int(not f2), "fark": f2[:5],
                   "cv_onek_tam": int(all((s, i) in kc2 for s in ortak.KUCUK4 for i in range(50)))}
        # ── F3 ──
        P3 = no.harita("rs-g-cs", seed)
        em3 = no.metrics(P3)
        rsg = co.tur1_run("rs-g", seed)
        r3 = co.trials_oku(rsg, setler, 100)
        f3 = [(s, i) for s in setler for i in range(100) if not param_esit(r3[s][i], L[i])]
        kc3 = co.cv_oku(P3 / "cv_skorlari.csv")
        h03 = co.tur1_run("h03-cvsec", seed)
        hm = json.loads((h03 / "metrics.json").read_text(encoding="utf-8"))
        tut = all(repr(em3[f"cv_skor__{s}@n50"]) == repr(hm[f"cv_skor__{s}@n50"])
                  and em3[f"secilen_deneme__{s}@n{N}"] == hm[f"secilen_deneme__{s}@n{N}"]
                  for s in ortak.KUCUK4 for N in (20, 50))
        r["F3"] = {"ebeveyn": P3.name, "rsg_run": rsg.name, "h03_run": h03.name, "n100_onek_esit": int(not f3),
                   "fark": f3[:5], "cv_0_9_tam": int(all((s, i) in kc3 for s in ortak.KUCUK4 for i in range(10))),
                   "h03_n50_tutarli": int(tut)}
        sonuc[f"s{seed}"] = r
        print(f"s{seed}: F1 onek={r['F1']['h08_onek_esit']} d50={r['F1']['h08_deneme50_belirlenimci']} "
              f"cv={r['F1']['cv_onek_tam']} | F2 onek={r['F2']['n100_onek_esit']} cv={r['F2']['cv_onek_tam']} | "
              f"F3 onek={r['F3']['n100_onek_esit']} cv0-9={r['F3']['cv_0_9_tam']} h03={r['F3']['h03_n50_tutarli']} "
              f"t={time.time()-t0:.0f}s", flush=True)
    hepsi = all(v == 1 for k, r in sonuc.items() if k.startswith("s") for blok in r.values() if isinstance(blok, dict)
                for kk, v in blok.items() if isinstance(v, int) and kk not in ("fark",))
    sonuc["hepsi_1"] = int(hepsi)
    print("HEPSİ 1" if hepsi else "EŞİTSİZLİK VAR", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if hepsi else 1


if __name__ == "__main__":
    sys.exit(main())
