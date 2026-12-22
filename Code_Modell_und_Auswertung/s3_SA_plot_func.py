# --- Imports and setup ---
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import tensorflow as tf
import matplotlib.dates as mdates
import time
import logging
from sklearn.cluster import KMeans

# Set robust font fallbacks for HPC environments where DejaVu may be missing
mpl.rcParams['font.family'] = ['sans-serif']
mpl.rcParams['font.sans-serif'] = [
    'Liberation Sans', 'Arial', 'Helvetica', 'Nimbus Sans', 'FreeSans', 'DejaVu Sans'
]
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
# import seaborn as sns
import pandas as pd
import shap  # For SHAP values

# Workaround for Python 3.12+ zipfile cp437 encoding issue
import zipfile
try:
    import codecs
    codecs.lookup('cp437')
except LookupError:
    # If cp437 not available, use utf-8
    zipfile.ZipFile._metadata_encoding = lambda self: 'utf-8'

from s1_SA_data_prep import *  # Custom Funktionen import
from s2_SA_model_utils import *

def plot_loss_curves(model_dir, BL_abbr, show_plot=False):
    """
    Plot and save training and validation loss curves from a saved training history file.
    Args:
        model_dir (str): Directory where the training history file is stored.
        BL_abbr (str): Abbreviation for the model/baseline, used in filename.
        show_plot (bool): If True, display the plot interactively.
    """
    #erstellt zwei dic
    final_loss = []
    final_val_loss = []

    all_losses = []
    all_val_losses = []
    
    nan = np.nan  # for possible use in eval

    # Read loss values from the training history file
    #öffnet trainingshistory_CNN_SA_.txt und 
    with open(os.path.join(model_dir, f'traininghistory_CNN_{BL_abbr}.txt')) as f:
        lines = f.readlines() #liest alle zeilen in einer liste
        for i, line in enumerate(lines): #geht jede zeile durch i position und line ihr inhalt
            # The next line after the marker contains the loss list
            if 'final_loss_median_model' in line: #wenn final_loss_median_model gefunden wird liest es automatisch die zeilen darunter ein
                final_loss = eval(lines[i + 1]) 
            if 'final_val_loss_median_model' in line:
                final_val_loss = eval(lines[i + 1])
            if line.strip() == "loss":
                all_losses.append(eval(lines[i + 1])[0])
            if line.strip() == "val_loss":
                all_val_losses.append(eval(lines[i + 1])[0])

    fontsize = 16

    # Plot training and validation loss
    try:
        plt.figure(figsize=(12, 6))
        for loss in all_losses:
            plt.plot(
                loss, color="#244062",
                alpha=0.15, linewidth=1,
                label="_nolegend_"
            )

        for val_loss in all_val_losses:
            plt.plot(
                val_loss, color="#EA3355",
                alpha=0.15, linewidth=2.5,
                label="_nolegend_"
            )
        plt.plot(final_loss, color="#244062", linewidth=2.5,
         label="Trainingsverlust")
        plt.plot(final_val_loss, color="#EA3355", linewidth=2.5,
         label="Validierungsverlust")
        plt.ylabel('Verlust (MSE)', fontsize=fontsize)
        plt.xlabel('Epoche', fontsize=fontsize)
        plt.tick_params(axis='both', labelsize=fontsize)
        plt.legend(loc="upper right", fontsize=fontsize)
        plt.grid(axis='y', color='gray', alpha=0.2, linewidth=0.7)
        #plt.title('Trainingsverlauf des Medianmodells', fontsize=fontsize)
        plt.tight_layout()
        plt.savefig(
            os.path.join(model_dir, "loss_curves_.png"),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )
        if show_plot:
            plt.show()
        plt.close()
    except Exception as e:
        print(f"[WARNING] Plotting error in plot_loss_curves: {e}")

def simulate_wells(
    well_ids,
    TestData_dict,
    GLOBAL_SETTINGS,
    model_dir,
    output_dir,
    scaler_y_by_well, #habe ich dazugefügt um einen scaler dazu zuholen, test
    inimax=None,
    number_of_wells=None,
    columns_to_keep=None,
    BL_abbr="SA",
    name_plot="ST",
    save_fig=False
):
    """
    Simuliert für Daten die nicht im training verwendet wurden und berrechnet bewertungs matriken
    """
    #such alle modelle im modellordner
    model_files = sorted(
        glob.glob(
            os.path.join(
                model_dir,
                f"model_weights_{BL_abbr}_run_*.keras"
            )
        )
    )

    if not model_files:
        raise FileNotFoundError(
            f"Keine Modelle gefunden in:\n{model_dir}"
        )

    # Falls inimax nicht angegeben wurde wird inimax auf die anzahl an Modelle gesetzt die gefunden wurden
    if inimax is None:
        inimax = len(model_files)

    # so viele Modelle wie inimax benutzen max
    model_files = model_files[:inimax]

    print(f"Gefundene Modelle: {len(model_files)}")

    #falls keine number of wells übergeben wurde benutzt der code alle ids die gefunden wurden
    if number_of_wells is None:
        number_of_wells = len(well_ids)

    scores_dict = {}

    #ein schleife die alle IDs durchgeht
    for number_of_well in range(number_of_wells):

        WELL_ID = well_ids[number_of_well]

        print(f"\nAnalysiere Brunnen {WELL_ID}")

        #holt sich die skalierten werte: X_ eingabe werte, Y_ GWL werte für die jeweilige ID
        X_test = TestData_dict[f'X_test_{WELL_ID}']
        Y_test = TestData_dict[f'Y_test_{WELL_ID}']

        #holt sich die unskalierte tabelle aus dem testzeitraum der ID
        data = TestData_dict[
            f'obs_Dataframe_{WELL_ID}'
        ].copy()

        #erstellt eine Tabelle die erst beginnt erst nach einem windows_size (58)
        TestData_cut = data.iloc[
            GLOBAL_SETTINGS["window_size"]:
        ]

        #erstell anhand von data einen scaler für GWL der nur ein scaler aus testdaten ist
        #als test einen run mit dem scaler_y vom anfangn und später noch einen run mit dem alten scaler(der erste code) machen
        # _, scaler_y, _ = scale_dataset_indiv(
        #     data,
        #     target_column="GWL"
        # )
        
        scaler_y = scaler_y_by_well[WELL_ID] #neuer scaler aus dem prepro code, mit diesem wurden die daten gut zurück gerechnet nach print ausgabe
        #noch keine andere controlle gemacht

        #ab hier überprüfung wie gut der scaler ist wenn man die daten zurück rechnet
        gwl_back = scaler_y.inverse_transform(
            np.asarray(Y_test).reshape(-1, 1)
        ).ravel()

        gwl_original = TestData_cut["GWL"].to_numpy()

        print(
            f"{WELL_ID}: Rückrechnung stimmt:",
            np.allclose(
                gwl_back, gwl_original,
                rtol=1e-5, atol=1e-6
            )
        )
        print(
            "Maximale absolute Abweichung:",
            np.max(np.abs(gwl_back - gwl_original))
        )
        #bis hier ist die überprüfung kann später wieder entfernt werden wenn sich für einen scaler entschieden wurde

        #erstellt ein array, zeilen = Windows in ID, Spalten = Modelle/inimax,für alle vorhersagen  alle modell für die aktuelle ID
        sim_members = np.zeros(
            (len(X_test), len(model_files))
        )

        #den inhalt auf nan setzen
        sim_members[:] = np.nan

        #erstellt gleiches array wie oben, wird aber dann für die standard abweichung benutzt
        sim_std = np.zeros(
            (len(X_test), len(model_files))
        )

        sim_std[:] = np.nan

        #geht jetzt für die aktuelle id jedes Modell durch
        for ini, model_file in enumerate(model_files):

            # Modell laden
            loaded_model = tf.keras.models.load_model(
                model_file,
                compile=False
            )

            #erstellt mit dem akutellen geladenen Modell 1 vorhersagen für aktuelle ID
            y_pred_distribution = predict_distribution(
                X_test,
                loaded_model,
                1 
            )

            # Alle skalierten Vorhersagen speichern # nur zum test
            if number_of_well == number_of_wells - 1 and ini == len(model_files) - 1:
                np.savetxt(
                    os.path.join(
                        model_dir,
                        f"predict_100mal_{BL_abbr}_{WELL_ID}_run_{ini}.txt"
                    ),
                    y_pred_distribution,
                    fmt="%.17g",
                    delimiter="\t",
                    header=(
                        "100 vorhersagen für jeden zeitschritt einer csv und einer Ini"
                        "Werte: skalierte GWL-Vorhersagen"
                    )
                )
                #bis hier test kann später gelöscht werden wenn klar ist ob predict verschiedene ergebnisse macht oder nicht

            #rechnet die skalierten modell vorhersagen in ursprüngliche GWl zurück, speichert sie in sim
            sim = scaler_y.inverse_transform(
                y_pred_distribution
            )

            # Mittelwert und Standardabweichung der hundert predicts
            sim_members[:, ini] = np.mean(
                sim,
                axis=1
            )

            #berechnet für jedes testfenster die standardabweichung, der 100 predicts
            sim_std[:, ini] = np.std(
                sim,
                axis=1
            )

            # Speicher wieder freigeben, für die variable loaded_model
            del loaded_model

        #berechnet den median, pro zeitschritt, alle Modelldurchläufe eines csv 
        sim_mean = np.nanmedian(
            sim_members,
            axis=1
        )

        #multipliziert die std und bildet daraus den mittelwert, pro zeitschritt, alle Modelldurchläufe eines csv,wird nicht später verwendet ???
        sim_mean_uncertainty = np.nanmean(
            1.96 * sim_std,
            axis=1
        )

        #ermittelt für jeden zeitpunkt die größte vorhersage unter allen modellen
        sim_max = np.nanmax(
            sim_members,
            axis=1
        )

        #ermittelt für jeden zeitpunkt die kleinste vorhersage unter allen modellen
        sim_min = np.nanmin(
            sim_members,
            axis=1
        )

        #formt es in einen anderen datenformat um -> 2d array
        sim = sim_mean.reshape(-1, 1)

        #rechnet die skalierten GWL werte in ursprüngliche Einheit um und speichert sie in obs
        obs = scaler_y.inverse_transform(
            Y_test.reshape(-1, 1)
        )
        
        #berechnet Vorhersagefehler pro zeitpunkt,Positiv: Vorhersage ist größer als Messwert,Negativ: Vorhersage ist kleiner, vorhersage = 0, stimmt
        err = sim - obs
        
        #berechnet den fehler relativ zum GWL spannweite(zwischen 1-0-(-1) 1 entspricht 100% spannweite zu groß simuliert
        err_rel = (
            (sim - obs)
            / (np.max(data["GWL"]) - np.min(data["GWL"]))
        )

        #mittelwert der beobachteten werte
        obs_mean = np.mean(obs)
        #abweichung jeder beobachtung von dem mittelwert
        err_nash = obs - obs_mean
        #berechnet NSE, vergleicht die quadrierten sim fehler mit quadriert mittelwert fehler und vergleicht wie weit sie auseinader liegen 
        #gegen 1 ist das beste ergebniss, null genau wie mittelwert, und unter 0 schlechter als mittelwert, kann minus unendlich groß werden
        NSE = 1 - (np.sum(err**2) / np.sum(err_nash**2))

        #berechnet eine lineare regression zwischen sim und obs, wie gut lassen sich die vorhersagen durch die gerade(linie) beschreiben
        r = stats.linregress(
            sim[:, 0],
            obs[:, 0]
        )

        # durch quadrieren entsteht ein wert zwischen 0 und 1, 
        # Je näher an 1, desto stärker der lineare Zusammenhang (korrelation) zwischen
        # Vorhersagen und Beobachtungen; kann trzd große fehler machen, bzw dauerhaft falsch sein aber gleiche schwankungen in gwl.
        R2 = r.rvalue ** 2

        #quadriert alle fehler, negativ und positive sind dadurch gleich, und große fallen mehr ins gewicht, bildet dann mean und zieht quadratwurzel
        #je kleiner rmse desto besser, 0 wäre perfekt vorhersage, dieselbe einheit wie GWL, also abhängig davon
        RMSE = np.sqrt(
            np.mean(err ** 2)
        )

        #quadriert alle relativen fehler, negativ und positive sind dadurch gleich, 
        #und große fallen mehr ins gewicht, bildet dann mean und zieht quadratwurzel
        #je kleiner rRMSE desto besser, 0 wäre perfekt vorhersage, in Prozent der spannweite des GWl(nur testzeitraum) der ID
        rRMSE = (
            np.sqrt(np.mean(err_rel ** 2))
            * 100
        )

        #berechnet den durchschnittlichen vorzeichen fehler, 
        #also ob eher zu klein oder eher zu groß geschätzt wird, 
        #negative und positive fehler können sich ausgleichen
        Bias = np.mean(err)

        #berechnet den durchschnittlichen vorzeichen fehler in Prozent der GWL Spannweite des testzeitraums, 
        #also ob eher zu klein oder eher zu groß geschätzt wird, 
        #negative und positive fehler können sich ausgleichen
        rBias = (
            np.mean(err_rel)
            * 100
        )

        #erstellt eine tabelle mit sechs spalten für die kennzahlen,
        #speichert diese tabelle im dictionary unter der aktuellen ID
        scores = pd.DataFrame(
            [[
                R2,
                NSE,
                RMSE,
                rRMSE,
                Bias,
                rBias
            ]],
            columns=[
                "R2",
                "NSE",
                "RMSE",
                "rRMSE",
                "Bias",
                "rBias"
            ]
        )
        scores_dict[WELL_ID] = scores

        #erstellt eine leere abbildung 20 zoll breite, 6 zoll höhe
        plt.figure(figsize=(20, 6))

        #zeichnet ein schattiertes Band zwischen sim_min und sim_max
        plt.fill_between(
            TestData_cut.index,
            sim_min,
            sim_max,
            alpha=0.3,
            color="lightseagreen",
            label="Modellspannweite"
        )

        #der simulierte median der inimax durchgänge werden angezeigt.
        # Zeichnet für jeden Zeitpunkt den simulierten Median als Punkt
        plt.plot(
            TestData_cut.index,
            sim,
            marker=".",
            linestyle="-",
            markersize=8,
            linewidth=1.7,
            color="lightseagreen",
            label="Simulierter Median"
        )
    
        #zeichnet die beobachteten GWL werte als schwarze Linie("k")
        plt.plot(
            TestData_cut.index,
            obs,
            "k",
            label="Beobachtete Werte",
            linewidth=1.7
        )

        #setzt die y achsen beschriftung
        plt.ylabel(
            "GWL [cm unter Messpunkt]",
            fontsize=17
        )

        #setzt die x achsen beschriftung
        plt.xlabel(
            "Datum",
            fontsize=17
        )

        #erstellt einen text block
        text = (
            f"R² = {R2:.2f}   NSE = {NSE:.2f}   RMSE = {RMSE:.2f} cm\n"
            f"rRMSE = {rRMSE:.2f} %   Bias = {Bias:.2f} cm   rBias = {rBias:.2f} %"
        )

        plt.gca().text(
            0.02, 0.98,
            text,
            transform=plt.gca().transAxes,
            va="top",
            fontsize=15,
            bbox=dict(facecolor="white", alpha=0.3)
        )

        #setzt den box mit der legende auf 98% der breite und 98% der höhe(achsen)
        plt.legend(
            fontsize=15,
            bbox_to_anchor=(0.98, 0.98),
            loc="upper right",
            framealpha=0.3
        )

        plt.grid()
        ax = plt.gca()

        # Eine Beschriftung alle drei Monate
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

        # Anzeige als Monat und Jahr, z. B. 01.2021
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))

        # Beschriftungen drehen, damit sie sich nicht überlagern
        plt.xticks(rotation=45, ha="right", fontsize=15)

        #begrenz die größe des plots auf die Zeitachse
        plt.margins(x=0.02)
        
        plt.tight_layout()

        if save_fig:

            from_year = TestData_cut.index.min().year
            to_year = TestData_cut.index.max().year

            filename = (
                f"{BL_abbr}_{WELL_ID}_CNN_run_"
                f"{from_year}_{to_year}.png"
            )

            plt.savefig(
                os.path.join(output_dir, filename),
                dpi=300
            )

        plt.close()

    return scores_dict

def plot_score_boxplots(df, model_dir, fontsize=16, show_plot=False,
                        relative_as_fraction=False):
    """Speichert für jede Kennzahl einen einzelnen Boxplot als PNG."""
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    os.makedirs(model_dir, exist_ok=True)

    achsenlabels = {
        "R2":    "R²",
        "NSE":   "NSE",
        "RMSE":  "RMSE (cm)",
        "rRMSE": "rRMSE (%)",
        "Bias":  "Bias (cm)",
        "rBias": "rBias [%)",
    }

    for spalte, ylabel in achsenlabels.items():
        werte = df[spalte].replace([np.inf, -np.inf], np.nan).dropna()

        if relative_as_fraction and spalte in ("rRMSE", "rBias"):
            werte = werte * 100

        fig, ax = plt.subplots(figsize=(4, 5), constrained_layout=True)

        ax.boxplot(
            werte,
            widths=0.45,
            patch_artist=True,
            boxprops=dict(facecolor="#FFD7DF", edgecolor="black", linewidth=1.5),
            whiskerprops=dict(color="black", linewidth=1.5),
            capprops=dict(color="black", linewidth=1.5),
            medianprops=dict(color="#244062", linewidth=2),
            flierprops=dict(
                marker="o", markerfacecolor="#FFD7DF",
                markeredgecolor="black", markersize=4
            )
        )

        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=fontsize - 2)

        # Gleichmäßig verteilte, blassgraue Linien hinter der Box
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E2E2", linewidth=0.8)

        output_path = os.path.join(model_dir, f"boxplot_{spalte}.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Boxplot gespeichert: {output_path}")

        if show_plot:
            plt.show()

        plt.close(fig)


def save_shap_to_file(shap_vals, input_data, output_path):
    """Save SHAP values and input data to a text file"""
    with open(output_path, "w") as f:
        f.write('shap_vals\n')
        for row in shap_vals:
            f.write(' '.join(map(str, row)) + '\n')
        f.write('input_data\n')
        for row in input_data:
            f.write(' '.join(map(str, row)) + '\n')


def compute_and_save_shap_values_robust(median_model, X_train, X_test_all, model_dir, columns_to_keep,
                                       nsamples=100, background_size=100, use_kmeans_background=True,
                                       hide_logging=True, stability_check=True):
    """Grouped Kernel SHAP: one contribution per variable over its whole window.

    The signature and output text format remain compatible with the existing caller.
    Plot colours use window means. stability_check checks additivity; values are
    never clipped or replaced by zeros on failure. Feature names must follow the
    actual input tensor's feature order. Uses SHAP's legacy DenseData group API.
    """
    import os
    import time
    import logging
    import warnings
    from datetime import datetime
    import numpy as np
    import shap
    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning
    from shap.utils._legacy import DenseData


    start = time.perf_counter()

    def log_shap(message):
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [SHAP] {message}", flush=True)

    #wandelt die Daten in Arrays um, prüft ob alles mit den eingabe daten passt
    X_train = np.asarray(X_train)
    X_test_all = np.asarray(X_test_all)
    if X_train.ndim != 3 or X_test_all.ndim != 3:
        raise ValueError("SHAP requires arrays shaped (samples, timesteps, features).")
    if len(X_train) == 0 or len(X_test_all) == 0:
        raise ValueError("Training and test data must not be empty.")
    n_steps, n_features = X_train.shape[1:]
    if n_steps < 1 or n_features < 1 or X_test_all.shape[1:] != (n_steps, n_features):
        raise ValueError("Training and test window shapes do not match.")
    expected = tuple(median_model.input_shape)
    if len(expected) != 3 or any(e is not None and e != a for e, a in zip(expected[1:], (n_steps, n_features))):
        raise ValueError(f"Model expects {expected}, data have {X_train.shape}.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test_all).all():
        raise ValueError("Input contains NaN or inf.")
    if background_size < 1:
        raise ValueError("background_size must be positive.")
    
    #merkmals namen festlegen und GWL entfernen
    feature_names = [c for c in columns_to_keep if c != 'GWL']
    if len(feature_names) != n_features:
        raise ValueError("Feature names do not match the input feature count.")
    if hide_logging:
        logging.getLogger('shap').setLevel(logging.ERROR)
    
    log_shap(f"START | Testsequenzen: {len(X_test_all)} | Fenster: {n_steps} | "
             f"SHAP-Gruppen: {n_features} | nsamples: {nsamples} | Hintergrundgröße: {background_size}")
    
    #alle Fenster flach darstellen
    train_flat = X_train.reshape(len(X_train), -1)
    test_flat = X_test_all.reshape(len(X_test_all), -1)

    #vergleichs Hintergrund erstellen/ zufällig auswählen
    if use_kmeans_background and len(train_flat) > background_size:
        background = KMeans(n_clusters=background_size, random_state=42, n_init=10).fit(train_flat).cluster_centers_
    else:
        indices = np.random.choice(len(train_flat), min(background_size, len(train_flat)), replace=False)
        background = train_flat[indices]

    #Werte der gleichen Variable gruppieren 
    groups = [np.arange(j, n_steps * n_features, n_features) for j in range(n_features)]
    grouped_background = DenseData(background, feature_names, groups)

    #vorhersage Funktion, formt die daten wieder zurück in Ursprungsformat und ruft das Modell auf
    def stable_predict(x):
        sequences = np.asarray(x).reshape(-1, n_steps, n_features)
        pred = np.asarray(median_model.predict(sequences, verbose=0))
        if pred.shape not in ((len(sequences),), (len(sequences), 1)):
            raise ValueError(f"Expected one scalar model output per window, got {pred.shape}.")
        if not np.isfinite(pred).all():
            raise ValueError("Model prediction contains NaN or inf.")
        return pred.reshape(-1)

    #Vohersage testen mit bis zu 5 hintergundfenstern und Explainer erstellen
    test_pred = stable_predict(background[:5])
    log_shap(f"Vorhersagetest OK | Bereich: [{test_pred.min():.6f}, {test_pred.max():.6f}]")
    explainer = shap.KernelExplainer(stable_predict, grouped_background)

    #anlegen von dic und variablen festlegen
    all_shap_values = []
    batch_size = min(1000, len(test_flat))
    calculation_start = time.perf_counter()

    #Shap blockweise berechnen max. 1000 pro block
    for i in range(0, len(test_flat), batch_size):
        end_idx = min(i + batch_size, len(test_flat))
        batch_data = test_flat[i:end_idx]

        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=ConvergenceWarning)
            warnings.filterwarnings('error', message='Linear regression equation is singular.*', category=UserWarning)
            batch_shap = explainer.shap_values(batch_data, nsamples=nsamples, l1_reg=0, silent=True)

        #überprüft die SHAP werte und Form
        if isinstance(batch_shap, list):
            batch_shap = batch_shap[0]
        batch_shap = np.asarray(batch_shap)
        if batch_shap.ndim == 3 and batch_shap.shape[-1] == 1:
            batch_shap = batch_shap[..., 0]
        if batch_shap.shape != (len(batch_data), n_features) or not np.isfinite(batch_shap).all():
            raise ValueError(f"Invalid grouped SHAP output: {batch_shap.shape}.")

        #überprüft die Testfenster ob zu große Abweichung sind
        if stability_check:
            # Wie SHAP jedes Testfenster einzeln vorhersagen
            predicted = np.array([
                stable_predict(row[None, :])[0]
                for row in batch_data
            ])
        
            reconstructed = (
                float(np.asarray(explainer.expected_value).item())
                + batch_shap.sum(axis=1)
            )
        
            difference = np.abs(predicted - reconstructed)
        
            log_shap(
                f"Prüfung | größte Abweichung: {difference.max():.8g} | "
                f"SHAP-Bereich: [{batch_shap.min():.6g}, "
                f"{batch_shap.max():.6g}]"
            )
        
            if not np.allclose(
                predicted, reconstructed, rtol=1e-4, atol=1e-5
            ):
                # Identische Eingaben erneut vorhersagen
                repeated = np.array([
                    stable_predict(row[None, :])[0]
                    for row in batch_data
                ])

                log_shap(
                    "Abweichung bei wiederholter Vorhersage: "
                    f"{np.max(np.abs(predicted - repeated)):.8g}"
                )

                raise ValueError(
                    "SHAP-Prüfung fehlgeschlagen; "
                    "Abweichungen stehen im Log."
                )

        #ergebnisse sammeln und log ausgaben, fortschritt anzeigen
        all_shap_values.append(batch_shap)
        elapsed = time.perf_counter() - calculation_start
        remaining = elapsed / end_idx * (len(test_flat) - end_idx)
        log_shap(f"{end_idx}/{len(test_flat)} Sequenzen berechnet | Vergangen: {elapsed/60:.1f} min | Rest ca.: {remaining/60:.1f} min")

    #verbindet alle SHAP ergebnisse 
    shap_vals = np.concatenate(all_shap_values, axis=0)
    X_plot = X_test_all.mean(axis=1)
    os.makedirs(model_dir, exist_ok=True)
    output_path = os.path.join(model_dir, 'shapvalues_improved.txt')
    save_shap_to_file(shap_vals, X_plot, output_path)
    log_shap(f"FERTIG | Form: {shap_vals.shape} | Bereich: [{shap_vals.min():.3g}, {shap_vals.max():.3g}] | Gesamt: {(time.perf_counter()-start)/60:.1f} min | {output_path}")
    return shap_vals, X_plot


#noch nicht angepasst
def plot_shap_from_txt(txt_path, columns_to_keep, model_dir, custom_labels=None, show_plot=True):
    """
    Loads SHAP values and input data from a .txt file and plots a SHAP summary plot.
    Args:
        txt_path: Path to the .txt file containing SHAP values and input data.
        columns_to_keep: List of feature names.
        model_dir: Directory where the plot will be saved.
        custom_labels: List of custom y-axis labels for the SHAP plot (optional).
        show_plot: Whether to display the plot (default: True).
    """
    import shap  # For SHAP values

    with open(txt_path, 'r') as f:
        lines = f.readlines()
    # Find the split between shap_vals and input_data
    shap_start = lines.index('shap_vals\n') + 1
    input_start = lines.index('input_data\n') + 1
    shap_lines = lines[shap_start:input_start-1]
    input_lines = lines[input_start:]
    # Convert to numpy arrays
    shap_vals = np.array([list(map(float, line.strip().split())) for line in shap_lines])
    input_data = np.array([list(map(float, line.strip().split())) for line in input_lines])
    # Plot
    try:
        feature_names = custom_labels if custom_labels is not None else columns_to_keep
        #shap.summary_plot(shap_vals, input_data, feature_names=feature_names, show=False)
        shap.summary_plot(
            shap_vals,
            input_data,
            feature_names=feature_names,
            color_bar_label="Merkmalswert",
            show=False
        )
        fig = plt.gcf()
        colorbar_ax = fig.axes[-1]
        colorbar_ax.set_yticks(colorbar_ax.get_yticks())
        colorbar_ax.set_yticklabels(["Niedrig", "Hoch"])
        
        plt.xlabel("SHAP-Wert (skalierter Grundwasserstand)", fontsize=12)
        # Make horizontal grid lines dotted and linewidth 1
        ax = plt.gca()
        ax.yaxis.grid(True, linestyle=':', linewidth=1)
        plt.savefig(f"{model_dir}/shap_values_plot.png", dpi=300)
        if show_plot:
            plt.show()
        plt.close()
    except Exception as e:
        print(f"[WARNING] Plotting error in plot_shap_from_txt: {e}")