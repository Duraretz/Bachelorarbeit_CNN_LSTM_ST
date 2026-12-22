from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from s2_SA_model_utils import predict_distribution


MODEL_RUNS = Path(__file__).resolve().parent / "model_runs"
RUNS = [
    "SA_CNN_LSTM_6layer_9params_10ini_data_200_new_hyperparameter_like_BB_20261119_025653",
    "SA_CNN_LSTM_6layer_14params_10ini_data_200_new_hyperparameter_all_var_20261122_205541",
]


def export_predictions(run_dir):
    testdaten = joblib.load(run_dir / "TestData_dict.pkl")
    scaler_y_by_well = joblib.load(run_dir / "scaler_y_by_well.pkl")
    tabellen = {}

    for well_id, scaler_y in scaler_y_by_well.items():
        x_test = testdaten[f"X_test_{well_id}"]
        y_test = testdaten[f"Y_test_{well_id}"]
        window_size = x_test.shape[1]
        ziele = testdaten[f"obs_Dataframe_{well_id}"].iloc[window_size:]
        obs = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()
        if len(ziele) != len(x_test) or not np.allclose(obs, ziele["GWL"], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Zieldaten und rückskalierte Beobachtungen prüfen: {well_id}")
        tabellen[well_id] = pd.DataFrame({"GWL_obs_cm": obs}, index=ziele.index)

    # Jede Initialisierung einmal laden und auf alle Messstellen anwenden.
    spalten = []
    for ini in range(10):
        model = load_model(run_dir / f"model_weights_SA_run_{ini}.keras", compile=False)
        spalte = f"GWL_pred_run_{ini}_cm"
        spalten.append(spalte)
        for well_id, tabelle in tabellen.items():
            pred = predict_distribution(testdaten[f"X_test_{well_id}"], model, 1)
            tabelle[spalte] = scaler_y_by_well[well_id].inverse_transform(pred).ravel()
        del model
        print(f"{run_dir.name}: Run {ini} ausgewertet", flush=True)

    zielordner = run_dir / "predictions_pro_messstelle"
    zielordner.mkdir(exist_ok=True)
    for well_id, tabelle in tabellen.items():
        tabelle.insert(1, "GWL_pred_median_cm", np.nanmedian(tabelle[spalten], axis=1))
        tabelle.to_csv(zielordner / f"{well_id}.csv", index_label="Date")
    print(f"{len(tabellen)} Messstellen gespeichert in {zielordner}")


if __name__ == "__main__":
    for run in RUNS:
        export_predictions(MODEL_RUNS / run)
