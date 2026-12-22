#Code und datenstruktur Inspiriert und viel übernommen von Eckert & Rudolph (2026)

from numpy.random import seed
import tensorflow as tf

#alles hier legt fest wie die grafiken aussehen sollen
import matplotlib
matplotlib.use('Agg') # speichert plots ohne Bildschirm
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR) #nur richtige fehler werden angezeigt, warnung und infos werden unterdrückt
import matplotlib as mpl
mpl.rcParams['font.family'] = ['sans-serif']
mpl.rcParams['font.sans-serif'] = [
    'Liberation Sans', 'Arial', 'Helvetica', 'Nimbus Sans', 'FreeSans', 'DejaVu Sans'
] #wichtig für hpc
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

import numpy as np
import os, glob, shutil, re
import random
import pandas as pd
import datetime
from scipy import stats
import matplotlib.pyplot as plt#
from pathlib import Path

# Keras/tensorflow layers, wichtig für das Modell 
from keras.models import Sequential #erlaubt neuronales netszwer schicht für schicht aufzubauen
from keras.layers import Dense, Flatten, BatchNormalization #ermöglicht diese elemente zu nutzen
from tensorflow.keras.layers import Conv1D, MaxPooling1D #ermöglicht eine eindimensionale faltung,dadurch erkennung von muster, maxpooling reduziert die datenmenge
from tensorflow.keras.models import load_model #damit kann ein bereits trainiertes modell geladen werden

# Scikit-learn for data prep
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import MinMaxScaler 

import shap  # For SHAP values, SHapley Additive exPlanations

# List available GPUs (for info)
# Configure TensorFlow to use GPU memory growth (prevents allocating all GPU memory at once)
# der folgende code ist tensorflow eine gpu erkennt und wie diese verwendet werden soll
gpus = tf.config.list_physical_devices('GPU')
print("GPUs available:", gpus)

if gpus:
    try:
        # Enable memory growth for each GPU,bedeutet es wird nicht sofort alles genutzt sondern erst mal nur ein teil und kann dann erhöht werden
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Configured {len(gpus)} GPU(s) with memory growth enabled")
        
        # Print GPU details
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
            try:
                gpu_details = tf.config.experimental.get_device_details(gpu)
                print(f"    Details: {gpu_details}")
            except: #fängt fehler ab und speichert sie dann ab in e
                pass
    except RuntimeError as e:
        print(f"Error configuring GPUs: {e}")
else:
    print("WARNING: No GPUs detected. Training will run on CPU.")
    print("This may be due to:")
    print("  1. Container not run with --nv flag")
    print("  2. CUDA libraries not properly mounted") #muss mich hier vielleicht noch darum kümmern CUDA ist von NVIDIA und muss zusammenpassen
    print("  3. TensorFlow not built with GPU support")
    print("  4. CUDA version mismatch")

# Import project modules
from s1_SA_data_prep import * 
from s2_SA_model_utils import *
from s3_SA_plot_func import *

# Set working directory
pwd = os.getcwd()
print("Working directory set to:", pwd)

# --- Data and settings ---
# Read metadata from Stations/wells
# List of all wells

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Input data directory (all CSVs)
input_dir = "oos_data/*.csv" #anpassen
model_dir = "model_runs/SA_CNN_LSTM_6layer_9params_10ini_data_200_new_hyperparameter_like_BB_20261119_025653"  #anpassen

input_name = Path(input_dir).parent.name
output_dir = str(Path(model_dir) / f"Auswertung_{input_name}_{timestamp}")

os.makedirs(output_dir, exist_ok=True)

# List of well IDs from filenames
well_ids = [os.path.basename(file).split('_')[0] for file in glob.glob(input_dir)]

# Count files
files = glob.glob(input_dir)  
print("Total number of files: ", len(files))

# --- Model hyperparameters (from previous optimization) ---
best_params =  {'batchsize': 320, 'densesize': 72, 'filters': 168, 'windowsize': 70} #anpassen

# Extract and ensure integer type for model usage, Stellt sicher das alle hyperparameter keine kommastellen haben und in dem richtigen datentypen gespeichert sind (int)
batchsize_int = int(best_params['batchsize'])
densesize_int = int(best_params['densesize'])
windowsize_int = int(best_params['windowsize'])
filters_int = int(best_params['filters'])

#anpassen
# Global settings for model building
GLOBAL_SETTINGS = {
    'inimax': 10,  # number of initializations for uncertainty, 10 ursprünglicher wert
    'batch_size': batchsize_int,
    'kernel_size': 3,  # must be odd, wie viele zeitschritte CNN-filter anschaut
    'dense_size': densesize_int,
    'filters': filters_int,
    'window_size': windowsize_int,
    'clip_norm': True, # False
    'clip_value': 1, #stabilisiert das training und verhindert zu große lernschritte
    'epochs': 250, #250 ursprünglicher wert
    'learning_rate': 1e-5, #wie stark die gewichte sich verändern dürfen
    'test_start': pd.to_datetime('2019-01-01', format='%Y-%m-%d'), 
    'test_end': pd.to_datetime('2024-12-31', format='%Y-%m-%d'),
    'num_cnn_layers': 6,
    'lstm_units': [128, 64], #[32, 16],
    'model_dir_note': "10ini_data_200_new_hyperparameter" #anpassen
}

#anpassen
columns_to_keep = [
    'tas_3x3_mean',
    'pr_3x3_sum',
    'hurs_3x3_mean',
    'sm_30_3x3_mean',
    'sm_60_3x3_mean',
    'sm_90_3x3_mean',
    'elevation_msl',
    'kf_remap_number',
    # 'GWN1000_mm_yr',
    # 'slope_deg',
    # 'aspect_deg',
    # 'twi',
    # 'imperviousness_perc',
    'GWL'
]

print("Columns to train on: ", columns_to_keep)

#anpassen
static_cols = [
    'elevation_msl',
    'kf_remap_number',
    # 'GWN1000_mm_yr',
    # 'slope_deg',
    # 'aspect_deg',
    # 'twi'
] 

# --- Model output directory ---
path = "model_runs/"
# Always append a timestamp to avoid accidental overwrites if note isn't changed

#Funktion in s1: liest von allen brunnen statische Spalten ein und erstellt einen scaler damit später daten 1-0 skaliert werden können
scaler_static, _ = scaler_statics_global(
    input_dir="data_200/*.csv",
    static_cols=static_cols,
    columns_to_keep=columns_to_keep
)

source_dir = "oos_data" #anpassen
training_files = glob.glob(source_dir+"/*.csv")
target_column = "GWL"

##speichert ID von Brunnen ab, was vor weeklyData steht
well_ids = []

for file_name in os.listdir(source_dir):
    if os.path.isfile(os.path.join(source_dir, file_name)):
        match = re.match(r"^(\d+)_weeklyData_", file_name)
        if match:
            well_ids.append(match.group(1))

# Dictionaries to store per-well data
TestData_dict= {}

scaler_y_by_well = {}#von mir eingefügt,kolya, damit danach wieder richtige daten zugeordnet werden können

#geht jede csv einzeln durch, 
for file in glob.glob(input_dir):
    interim_data = read_and_process_data(file, columns_to_keep) #Funktion s1, behählt colmuns_to_keep und berreinigt daten
    well_id = os.path.basename(file).split('_')[0] #id einspeichern

    # --- STATIC SCALING ---
    interim_data_static = interim_data[static_cols].iloc[0:1] #statische spalten auswählen und die erste zeile auswählen
    interim_data_static_n = scaler_static.transform(interim_data_static) #benutz scaler von anfang um daten auf 1-0 zu skalieren

    # Apply scaled static values to all time steps
    interim_data_scaled_statics = interim_data.copy() #kopiert alle daten nicht nur static
    for i, col in enumerate(static_cols):
        interim_data_scaled_statics[col] = interim_data_static_n[0, i] #erstellt kopie und die werte werden durch skalierte werte ersetzt

    # --- DYNAMIC + TARGET SCALING ---
    dynamic_and_target_cols = [col for col in interim_data.columns if col not in static_cols] #wählt alle nicht statischen spalten aus
    interim_data_dynamic = interim_data_scaled_statics[dynamic_and_target_cols] #speicher in der variable dynamische und GWl 
    
    #s1 Funktion skaliert alle daten von 1 bis -1 , scaler_y skaliert GWL und skalver_x den Input, 
    #interim_data_dynamic_n speicherung der skalierte Werte
    fit_data = split_data(
        interim_data_dynamic,
        GLOBAL_SETTINGS["window_size"],
        GLOBAL_SETTINGS["test_start"],
        GLOBAL_SETTINGS["test_end"]
    )[0]

    scaler_x, scaler_y, interim_data_dynamic_n = scale_dataset_indiv(
        interim_data_dynamic,
        target_column=target_column,
        fit_data=fit_data
    )
    
    scaler_y_by_well[well_id] = scaler_y #speichert den GWL scaler unter ihrer Well ID für spätere Umrechnung
    
    # Reattach scaled static features, fügt für alle zeitschritte die Static data wieder an
    interim_data_static_n_full = pd.DataFrame(
        np.repeat(interim_data_static_n, len(interim_data), axis=0),
        columns=static_cols,
        index=interim_data.index
    )
    interim_data_n = pd.concat([interim_data_dynamic_n, interim_data_static_n_full], axis=1) #fügt daten(statisch, dynamisch und GWL wieder zusammen)

    # Reorder: dynamic + static + target, spalten reinfolge ändern und neu ordnen, nichts an den daten ändert sich
    dynamic_cols = [col for col in interim_data_dynamic_n.columns if col != "GWL"]
    ordered_cols = dynamic_cols + list(static_cols) + ["GWL"]
    interim_data_n = interim_data_n[ordered_cols]



    # Split data into train/val/opt/test (unscaled)
    # s1 splittet die daten und gibt die daten + _ext zurück (diese enthalten die vorangegangene windowsize)
    TrainingData, ValData, ValData_ext, OptData, OptData_ext, TestData, TestData_ext = split_data(
        interim_data, 
        GLOBAL_SETTINGS["window_size"],
        GLOBAL_SETTINGS["test_start"],
        GLOBAL_SETTINGS["test_end"]
    )       

    # Split data into train/val/opt/test (scaled), das gleiche wie davor nur skaliert: _n 
    TrainingData_n, ValData_n, ValData_ext_n, OptData_n, OptData_ext_n, TestData_n, TestData_ext_n = split_data(
        interim_data_n, 
        GLOBAL_SETTINGS["window_size"],
        GLOBAL_SETTINGS["test_start"],
        GLOBAL_SETTINGS["test_end"]
    )          

    #s1 erstellt für die windows_size gleitendes Fenster welches über die daten geht X_ ,Y_ ist GWL eine Zeile weiter
  
    X_test_interim_n, Y_test_interim_n = to_sequential(TestData_n, GLOBAL_SETTINGS["window_size"],)

    #speichert daten für jede ID, für Val, Opt, Test, speichert für alle unskaliert aber auch skaliert
    TestData_dict[f'obs_Dataframe_{well_id}'] = TestData
    TestData_dict[f'X_test_{well_id}'] = X_test_interim_n
    TestData_dict[f'Y_test_{well_id}'] = Y_test_interim_n

# Print number of training, validation, test, and optimization samples before training
try:
    print(f"Number of training samples: {X_train.shape[0]}")
    print(f"Number of validation samples: {X_val.shape[0]}")
    #angepasst test hat davor nur die letzte id angezeigt
    print("Number of test samples:",sum(TestData_dict[f'X_test_{well_id}'].shape[0] for well_id in well_ids)) 
    print(f"Number of optimization samples: {X_opt.shape[0]}")
except Exception as e:
    print(f"[WARNING] Error printing dataset sizes: {e}")

#hier evtl das woanders trainiertemodell einalden und ab hier ausprobieren für trainiertes modell testen


#Wertet den test datensatz aus und erstellt für allte metriken ergebnisse
try:
    scores_dict = simulate_wells(
        well_ids=well_ids, #eine liste aller Ids der wells gespeichert am anfang des codes könnte man runterkopieren
        TestData_dict=TestData_dict, #test daten für jede ID
        GLOBAL_SETTINGS=GLOBAL_SETTINGS, 
        model_dir=model_dir,
        output_dir=output_dir,
        scaler_y_by_well=scaler_y_by_well, #von mir hinzugefügt, test für neuen scaler
        inimax=GLOBAL_SETTINGS['inimax'],
        number_of_wells=len(well_ids), 
        columns_to_keep=columns_to_keep,
        BL_abbr="SA",#anpassen
        name_plot="ST OOS", #anpassen
        save_fig=True #anpassen
    )
except Exception as e:
    print(f"[ERROR] Failed to run test set simulation and plotting: {e}")
    print("[WARNING] Continuing with remaining analysis...")
    scores_dict = {}  # Set empty dict to avoid downstream errors

#fügt alle kennzahlen in die tabelle df zusammen
try:
    df = pd.concat(scores_dict, names=["ID"]).reset_index(level=1, drop=True).reset_index()
except Exception as e:
    print(f"[ERROR] Failed to convert scores dictionary to DataFrame: {e}")
    print("[WARNING] Skipping score analysis...")
    df = pd.DataFrame()  # Empty DataFrame to avoid downstream errors

# Save scores DataFrame to file, speichert den datenframe df in eine csv
file = "scores_df.csv"
try:
    if not df.empty:
        df.to_csv(os.path.join(output_dir, file), index=False)
        # Print R² and RMSE statistics
        print("R² Statistics:")
        print("Mean:", df['R2'].mean())
        print("Min:", df['R2'].min())
        print("Max:", df['R2'].max())

        print("RMSE Statistics:")
        print("Mean:", df['RMSE'].mean())
        print("Min:", df['RMSE'].min())
        print("Max:", df['RMSE'].max())
    else:
        print("[WARNING] Scores DataFrame is empty, skipping statistics and CSV save")
except Exception as e:
    print(f"[WARNING] Failed to save scores or print statistics: {e}")
    try:
        # Try to load existing file if it exists
        if os.path.exists(os.path.join(model_dir, "scores_df.csv")):
            df = pd.read_csv(os.path.join(model_dir, "scores_df.csv"))
            print("Loaded existing scores_df.csv file")
        else:
            print("[WARNING] No scores file available")
    except Exception as e2:
        print(f"[ERROR] Could not load scores file: {e2}")

try:
    oos_scores = pd.read_csv(os.path.join(output_dir, "scores_df.csv"))
    plot_score_boxplots(oos_scores, output_dir, show_plot=True)
except Exception as e:
    print(f"Fehler beim Erstellen der OOS-Boxplots: {e}")

print("fertig")