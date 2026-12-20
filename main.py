from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mathematical_model import build_design_matrix, fit_ols, predict, regression_diagnostics, ZONES
from optimization import optimize_allocation, allocation_summary
from metrics import regression_metrics

def main():
    data = pd.read_csv(ROOT / "data" / "demand_data.csv")
    current = pd.read_csv(ROOT / "data" / "current_drivers.csv")

    # Temporal split: first 24 days for training, last 6 days for testing.
    train = data[data["day_index"] < 24].copy()
    test = data[data["day_index"] >= 24].copy()
    X_train = build_design_matrix(train)
    y_train = train["demand"].to_numpy(dtype=float)
    beta = fit_ols(X_train, y_train)

    X_test = build_design_matrix(test)
    y_test = test["demand"].to_numpy(dtype=float)
    y_pred = np.maximum(predict(X_test, beta), 0)
    metrics = regression_metrics(y_test, y_pred)
    diagnostics = regression_diagnostics(X_train, y_train, beta)

    # Forecast the next operating window (illustrative scenario).
    # Demand is predicted for each zone at 08:00 on a weekday with light rain,
    # no special event. These are scenario inputs, not live Uber data.
    scenario = pd.DataFrame({
        "hour": [8] * len(ZONES),
        "is_weekend": [0] * len(ZONES),
        "rain": [1] * len(ZONES),
        "special_event": [0] * len(ZONES),
        "zone": ZONES,
    })
    scenario_X = build_design_matrix(scenario)
    forecast = np.maximum(predict(scenario_X, beta), 0)

    current_map = current.set_index("zone")["available_drivers"]
    current_counts = np.array([int(current_map[z]) for z in ZONES])
    total_fleet = int(current_counts.sum())
    recommended = optimize_allocation(forecast, total_fleet)
    summary = allocation_summary(forecast, current_counts, recommended)

    result = pd.DataFrame({
        "zone": ZONES,
        "predicted_demand": np.round(forecast, 1),
        "current_drivers": current_counts,
        "recommended_drivers": recommended,
        "change": recommended - current_counts,
    })
    (ROOT / "results").mkdir(exist_ok=True)
    result.to_csv(ROOT / "results" / "allocation_recommendation.csv", index=False)

    print("\n=== UBER SMART DRIVER ALLOCATION AI ===")
    print("Datele sunt simulate în scop educațional; nu sunt date interne Uber.")
    print("\nIndicatori de predicție pe setul de testare:")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")
    print(f"Rangul matricei X: {diagnostics['rank_x']} / {diagnostics['features']}")
    print(f"det(X^T X): {diagnostics['determinant_xtx']:.4e}")
    print("\nRecomandare de distribuire:")
    print(result.to_string(index=False))
    print("\nImpact estimat:")
    print(f"Șoferi care ar trebui relocați: {summary['drivers_to_move']}")
    print(f"Cerere neacoperită - distribuție curentă (proxy): {summary['current_unserved_demand_proxy']:.1f}")
    print(f"Cerere neacoperită - distribuție recomandată (proxy): {summary['recommended_unserved_demand_proxy']:.1f}")

    # Forecast evaluation chart
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_pred, alpha=0.25)
    low = min(y_test.min(), y_pred.min())
    high = max(y_test.max(), y_pred.max())
    plt.plot([low, high], [low, high])
    plt.xlabel("Cerere reală simulată")
    plt.ylabel("Cerere estimată")
    plt.title("Evaluarea predicției cererii")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "forecast_evaluation.png", dpi=160)
    plt.close()

    # Driver allocation chart
    x = np.arange(len(ZONES))
    width = 0.36
    plt.figure(figsize=(9, 5))
    plt.bar(x - width/2, current_counts, width, label="Șoferi disponibili")
    plt.bar(x + width/2, recommended, width, label="Alocare recomandată")
    plt.xticks(x, ZONES, rotation=20, ha="right")
    plt.ylabel("Număr de șoferi")
    plt.title("Distribuția actuală vs. recomandarea AI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "driver_allocation.png", dpi=160)
    plt.close()

    print("\nGraficele și tabelul au fost salvate în folderul results/.")

if __name__ == "__main__":
    main()
