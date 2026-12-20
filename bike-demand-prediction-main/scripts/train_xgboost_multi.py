import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

proc = "data/processed"
train_df = pd.read_csv(f"{proc}/train_multi.csv")
val_df = pd.read_csv(f"{proc}/validation_multi.csv")
test_df = pd.read_csv(f"{proc}/test_multi.csv")

drop_cols = {"cnt", "casual", "registered", "dteday", "dt"}
feature_cols = [c for c in train_df.columns if c not in drop_cols]

for df in (train_df, val_df, test_df):
    df["vehicle_type"] = df["vehicle_type"].astype("category")

X_train, y_train = train_df[feature_cols], train_df["cnt"]
X_val, y_val = val_df[feature_cols], val_df["cnt"]
X_test, y_test = test_df[feature_cols], test_df["cnt"]

model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    enable_categorical=True,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

pred_test = np.clip(model.predict(X_test), 0, None)
rmse_all = root_mean_squared_error(y_test, pred_test)
mae_all = mean_absolute_error(y_test, pred_test)
print(f"Test RMSE: {rmse_all:.4f} | Test MAE: {mae_all:.4f}")

rows = []
for vtype, grp in test_df.assign(pred=pred_test).groupby("vehicle_type", observed=False):
    rows.append({
        "vehicle_type": str(vtype),
        "rows": len(grp),
        "test_rmse": round(float(root_mean_squared_error(grp["cnt"], grp["pred"])), 4),
        "test_mae": round(float(mean_absolute_error(grp["cnt"], grp["pred"])), 4),
    })
metrics_df = pd.DataFrame(rows).sort_values("vehicle_type")
metrics_df.to_csv("results/metrics/xgboost_multi_by_vehicle_type.csv", index=False)
print(metrics_df.to_string(index=False))

joblib.dump(model, "models/best_model_xgboost_multi.pkl")
meta = {
    "feature_cols": feature_cols,
    "vehicle_types": sorted(train_df["vehicle_type"].astype(str).unique().tolist()),
}
with open("models/multi_feature_cols.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("Saved models & metrics successfully.")
