from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from scipy import stats
import matplotlib.pyplot as plt
import plotly.graph_objects as go

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(42)

n_days = 365
start = datetime.today() - timedelta(days=n_days)
dates = pd.date_range(start=start, periods=n_days, freq="D")
trend = np.linspace(100, 200, n_days)
season = 15 * np.sin(np.arange(n_days) * 2 * np.pi / 7)
noise = np.random.normal(0, 10, n_days)
values = trend + season + noise

anom_idx = np.random.choice(np.arange(n_days), size=10, replace=False)
values[anom_idx] += np.random.choice([-80, -50, 50, 90, 120], size=10)

series = pd.DataFrame({"date": dates, "value": values})

z = stats.zscore(series["value"])
series["anomaly_z"] = (np.abs(z) > 2.8).astype(int)

X = series[["value"]].values
iso = IsolationForest(contamination=0.03, random_state=42)
series["anomaly_iforest"] = (iso.fit_predict(X) == -1).astype(int)

plt.figure(figsize=(10, 4))
plt.plot(series["date"], series["value"], label="value")
plt.scatter(series.loc[series["anomaly_z"] == 1, "date"],
            series.loc[series["anomaly_z"] == 1, "value"],
            s=50, label="z-score anomaly")
plt.title("Anomaly Detection — z-score")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "anomalies_zscore.png", dpi=140)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(series["date"], series["value"], label="value")
plt.scatter(series.loc[series["anomaly_iforest"] == 1, "date"],
            series.loc[series["anomaly_iforest"] == 1, "value"],
            s=50, label="IF anomaly", marker="x")
plt.title("Anomaly Detection — IsolationForest")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "anomalies_iforest.png", dpi=140)
plt.close()

fig = go.Figure()
fig.add_trace(go.Scatter(x=series["date"], y=series["value"], name="value"))
fig.add_trace(go.Scatter(x=series.loc[series["anomaly_z"] == 1, "date"],
                         y=series.loc[series["anomaly_z"] == 1, "value"],
                         mode="markers", name="z-score anomaly"))
fig.add_trace(go.Scatter(x=series.loc[series["anomaly_iforest"] == 1, "date"],
                         y=series.loc[series["anomaly_iforest"] == 1, "value"],
                         mode="markers", name="IF anomaly"))
fig.update_layout(title="Anomaly Detection — Interactive")
fig.write_html(str(OUTPUT_DIR / "anomalies_interactive.html"))

series.to_csv(OUTPUT_DIR / "series_with_anomalies.csv", index=False)
print("✅ Детекция аномалий завершена. Артефакты в:", OUTPUT_DIR)