"""benchmark_total.csv (493 MB) -> 8 set XGBoost satirlari + model__* HP sutunlari (chunksize+usecols; 3 GB RAM).
Cikti: sonuclar/hata-analizi-ek/xgb_8set_hp.csv"""
from pathlib import Path
import pandas as pd
WS = Path(__file__).resolve().parents[2]
ESLEME = {  # literatur-cipa §3.6
    ("MagicTelescope", "numerical_classification_medium"), ("electricity", "numerical_classification_medium"),
    ("bank-marketing", "numerical_classification_medium"), ("compas-two-years", "categorical_classification_medium"),
    ("eye_movements", "categorical_classification_medium"), ("cpu_act", "numerical_regression_medium"),
    ("house_sales", "numerical_regression_medium"), ("Bike_Sharing_Demand", "categorical_regression_medium")}
HP = ["model__n_estimators", "model__max_depth", "model__learning_rate", "model__gamma", "model__min_child_weight",
      "model__subsample", "model__colsample_bytree", "model__colsample_bylevel", "model__reg_alpha", "model__reg_lambda",
      "early_stopping_rounds", "model__early_stopping"]
COLS = ["data__keyword", "benchmark", "model_name", "hp", "sweep_name", "_step", "transformed_target", "max_train_samples",
        "mean_val_score", "mean_test_score", "mean_train_score", "val_scores", "test_scores", "n_iter", "mean_time"] + HP
parcalar = []
for ch in pd.read_csv(WS / "notlar/ham/benchmark_total.csv", usecols=lambda c: c in COLS, chunksize=50000, low_memory=False):
    ch = ch[ch["model_name"] == "XGBoost"]
    m = [(k, b) in ESLEME for k, b in zip(ch["data__keyword"], ch["benchmark"])]
    parcalar.append(ch[m])
df = pd.concat(parcalar)
df.to_csv(WS / "sonuclar/hata-analizi-ek/xgb_8set_hp.csv", index=False)
print(df.groupby(["data__keyword", "hp"]).size())
print(df[HP].describe().T)
print(df["max_train_samples"].value_counts())
