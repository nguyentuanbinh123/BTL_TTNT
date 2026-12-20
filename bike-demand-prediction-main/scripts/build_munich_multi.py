import os
import numpy as np
import pandas as pd

munich_dir = os.path.join("data", "external", "munich")
mapping = {
    "trips_miles.parquet": "car",
    "trips_sharenow.parquet": "car",
    "trips_mvgrad.parquet": "bike",
    "trips_tier.parquet": "e-scooter",
    "trips_voi.parquet": "e-scooter",
}

parts = []
for fname, vtype in mapping.items():
    path = os.path.join(munich_dir, fname)
    df = pd.read_parquet(path, columns=["starttime"])
    ts = pd.to_datetime(df["starttime"], unit="s", utc=True, errors="coerce").dropna()
    dt_hr = ts.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.floor("h")
    agg = dt_hr.value_counts().rename_axis("dt").reset_index(name="cnt")
    agg["vehicle_type"] = vtype
    print(f"{fname} -> {vtype}: {len(agg)} gio, {agg['dt'].min()} .. {agg['dt'].max()}, total={agg['cnt'].sum()}")
    parts.append(agg)

hour_df = (
    pd.concat(parts, ignore_index=True)
    .groupby(["vehicle_type", "dt"], as_index=False)["cnt"]
    .sum()
    .sort_values(["vehicle_type", "dt"])
    .reset_index(drop=True)
)

hour_df["dteday"] = hour_df["dt"].dt.strftime("%Y-%m-%d")
hour_df["hr"] = hour_df["dt"].dt.hour
hour_df["hour"] = hour_df["hr"]
hour_df["day_of_week"] = hour_df["dt"].dt.day_of_week
hour_df["month"] = hour_df["dt"].dt.month
hour_df["year"] = hour_df["dt"].dt.year
hour_df["is_weekend"] = hour_df["day_of_week"].isin([5, 6]).astype(int)
hour_df["rush_hour"] = hour_df["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)

for lag in [1, 2, 3, 24, 168]:
    hour_df[f"cnt_lag_{lag}"] = hour_df.groupby("vehicle_type")["cnt"].shift(lag)

hour_df["cnt_roll_mean_24"] = (
    hour_df.groupby("vehicle_type")["cnt"]
    .transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
)

out_dir = os.path.join("data", "processed")
os.makedirs(out_dir, exist_ok=True)
hour_df.to_csv(os.path.join(out_dir, "vehicles_hour.csv"), index=False)

feat_df = hour_df.dropna().reset_index(drop=True)
print(
    "hour_df:", hour_df.shape,
    "| feat_df (full lag_168):", feat_df.shape,
    "| counts:", hour_df["vehicle_type"].value_counts().to_dict(),
)

uniq_dt = np.sort(feat_df["dt"].unique())
n = len(uniq_dt)
if n < 10:
    raise RuntimeError("Khong du moc thoi gian hop le de chia 70/15/15.")

t_end = uniq_dt[int(n * 0.70)]
v_end = uniq_dt[int(n * 0.85)]

feat_df[feat_df["dt"] < t_end].to_csv(os.path.join(out_dir, "train_multi.csv"), index=False)
feat_df[(feat_df["dt"] >= t_end) & (feat_df["dt"] < v_end)].to_csv(
    os.path.join(out_dir, "validation_multi.csv"), index=False
)
feat_df[feat_df["dt"] >= v_end].to_csv(os.path.join(out_dir, "test_multi.csv"), index=False)
print("Saved train_multi.csv, validation_multi.csv, test_multi.csv successfully.")
