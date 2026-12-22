# --- Imports and setup ---

# seed
from numpy.random import seed
seed(1+347823)
import tensorflow as tf
tf.random.set_seed(1+63493)

# Standard libraries
import numpy as np
import os, glob, shutil
import random
import pandas as pd
import datetime
from scipy import stats
import matplotlib.pyplot as plt
import time

# Keras/TensorFlow imports for model construction
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Flatten
from keras.layers import BatchNormalization  # Batch normalization for stable training --> hat matthias so geraten
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.models import load_model


# Import project modules
from s1_SA_data_prep import *  # Custom data preparation utilities


def build_cnn_lstm_model(ini, GLOBAL_SETTINGS, X_train, Y_train, X_val, Y_val, model_dir):
    """
    Build and train a CNN-LSTM model for groundwater level prediction.
    The architecture is dynamically controlled by GLOBAL_SETTINGS.
    Combines CNN layers for feature extraction and LSTM layers for temporal dependencies.
    inspired by Wunsch et al 2022 on github https://github.com/AndreasWunsch/Long-Term-GWL-Simulations

    Parameters:
    - ini: random seed initialization (for reproducibility)
    - GLOBAL_SETTINGS: dict with model hyperparameters
    - X_train, Y_train: training data
    - X_val, Y_val: validation data

    Returns:
    - model: Trained Keras model
    - history: Training history object
    """
    
    # Set random seed for reproducibility
    seed(ini + 872527)
    tf.random.set_seed(ini + 87747)

    # Define input layer,erstellt ein eingabebeispiel mit windowsize(also 52 zeitschritte) und input variabelen (wenn alle 42)
    inp = tf.keras.Input(shape=(GLOBAL_SETTINGS["window_size"], X_train.shape[2]))
    
    #  CNN + LSTM layers setup
    x = inp
    for i in range(GLOBAL_SETTINGS["num_cnn_layers"]):
        x = tf.keras.layers.Conv1D( #lernt zeitliche muster
            filters=GLOBAL_SETTINGS["filters"], #anzahl gelernter Muster bzw. ausgabe kanäle
            kernel_size=GLOBAL_SETTINGS["kernel_size"], # wie viele benachbarten Zeitpositionen ein Filter gleichzeitig betrachtet
            activation='relu', #setzt negative ergebnisse auf 0, nochmal genauer anschauen
            padding='same', #Erhält sequenzlänge, ersetzt ränder bei bedarf mit nullen damit anzahl an Zeitschritte gleich bleibt
            kernel_regularizer=tf.keras.regularizers.l2(1e-4)  # bestrafft große filtergewichte,L2 regularization to prevent overfitting
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)  # Normalize activations for stable training
        
        x = tf.keras.layers.MaxPool1D(padding='same')(x) #fässt zwei benachbarte Zeitposition zusammen und behält den größeren wert (filter reagiert stärker)

        # Use higher dropout for the last CNN layer
        #setzt random werte auf null, so muss das Modell lernen sich auf mehr also nur einen hinweis zu verlassen, 
        if i == GLOBAL_SETTINGS["num_cnn_layers"] - 1:
            x = tf.keras.layers.Dropout(0.5)(x)  # Higher dropout for last layer
        else:
            x = tf.keras.layers.Dropout(0.1)(x)  # Dropout for regularization


    #ab hier nur kontroll code
    if ini == 0:
        with open(
            f"{model_dir}/lstm_input_run_{ini}.txt",
            "w",
            encoding="utf-8"
        ) as info_file:
            info_file.write(
                f"Ursprüngliche Zeitschritte: {GLOBAL_SETTINGS['window_size']}\n"
            )
            info_file.write(
                f"Anzahl CNN-Schichten: {GLOBAL_SETTINGS['num_cnn_layers']}\n"
            )
            info_file.write(f"Zeitschritte vor der ersten LSTM: {x.shape[1]}\n")
            info_file.write(f"Kanäle pro Zeitschritt: {x.shape[2]}\n")
            #bis hier
    
    #Zwei LSTM schichten, die werte von CNN schichten bekommen
    x = tf.keras.layers.LSTM(
        GLOBAL_SETTINGS["lstm_units"][0],
        return_sequences=True, #gibt jeden verbleibenden Zeitschritt weiter
        kernel_regularizer=tf.keras.regularizers.l2(1e-4) # bestrafft große filtergewichte
    )(x)
    x = tf.keras.layers.LSTM(
        GLOBAL_SETTINGS["lstm_units"][1],
        return_sequences=False, #gibt nur letzte ausgabe weiter
        kernel_regularizer=tf.keras.regularizers.l2(1e-4) # bestrafft große filtergewichte
    )(x)
    x = tf.keras.layers.Dropout(0.3)(x) #setzt wie oben random werte auf null

    # Dense layers for final regression output
    #verarbietet die 64 LSTM ausgabe in werte anzahl von dense_size
    x = tf.keras.layers.Dense(
        GLOBAL_SETTINGS["dense_size"], #aus 64 LSTM werten werden anzahl von dense_size(gerade 192)
        activation='relu', #negative werden auf null gesetzt
        kernel_regularizer=tf.keras.regularizers.l2(1e-4) # bestrafft große filtergewichte
    )(x)
    output1 = tf.keras.layers.Dense(1, activation='linear')(x)  # Output layer for regression, erstellt den finalen GWL wert

    # Compile the model, fässt alle schichten zu einem modell zusammen
    model = tf.keras.Model(inputs=inp, outputs=output1)

    ## use elarning rate decay for better generalization , legt fest das lernrate während training immer kleiner wird.   
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate = GLOBAL_SETTINGS["learning_rate"], #start wert für Lernrate
        decay_steps = 10000, #nach x gewichtsupdates 
        decay_rate = 0.96, #sinkt um x * Lernrate
        staircase=False, #erfolgt kontinuierlich und nicht in sprüngen
        name="ExponentialDecay", #bennenung
    )
    #adam optimizer,passt gewichte während training an, verwendet dafür gradienten(sind multiplikatoren die während des Trainings entstehen)
    optimizer = tf.keras.optimizers.Adam( 
        learning_rate=lr_schedule,#GLOBAL_SETTINGS["learning_rate"],
        epsilon=1e-6, #für stabilität damit nicht durch kleiner werte geteilt wird
        clipnorm=GLOBAL_SETTINGS["clip_norm"] #begrenzt das die gradienten nicht zu groß werden
    )

    #bereitet das modell für das training vor, verwendet mse als fehlermaß 
    model.compile(loss='mse', optimizer=optimizer, metrics=['mse'])

    # Early stopping to prevent overfitting (restores best weights)
    #beendet das training vorzeitig, wenn validierung nicht besser wird
    es = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', mode='min', #sagt das kleinere Werte besser sind
        verbose=1, patience=15, restore_best_weights=True #verbose, gibt meldung aus, nach 15 versuchen ohne verbesserung, best wird gespeichert nicht last
    )

    # Shuffle training data to ensure randomness in each run
    #fenster (window, oder sequenzen) werden als ganzes gemischt, innerhalb bleiben schritte erhalten aber sie werden random aufgerufen
    idx = tf.random.shuffle(tf.range(tf.shape(X_train)[0]))
    X_train = tf.gather(X_train, idx)
    Y_train = tf.gather(Y_train, idx)

    # Train the model
    history = model.fit(
        X_train, Y_train, validation_data=(X_val, Y_val),  
        epochs=GLOBAL_SETTINGS["epochs"], 
        verbose=1,  # 0: silent, 1: progress bar, 2: one line per epoch
        batch_size=GLOBAL_SETTINGS["batch_size"], callbacks=[es]
    )
    
    return model, history


def predict_distribution(X, model, n):
    """
    Run the model n times on input X to estimate prediction distribution (for uncertainty).
    Returns stacked predictions.
    inspired by Wunsch et al 2022 on github https://github.com/AndreasWunsch/Long-Term-GWL-Simulations
    """
    #alles hier bis auf den ende checkt und setzt nur einstellungen auf standard falls keine vorhanden
    if hasattr(model, 'steps_per_execution'): 
        if model.steps_per_execution is None:
            model.steps_per_execution = 1
    else:
        model.steps_per_execution = 1
    
    if hasattr(model, 'jit_compile'):
        if model.jit_compile is None:
            model.jit_compile = False
    else:
        model.jit_compile = False
    
    if hasattr(model, 'run_eagerly'):
        if model.run_eagerly is None:
            model.run_eagerly = False
    else:
        model.run_eagerly = False
    
    # Ensure correct dtype and use predict() API to avoid Keras input structure warnings
    X_np = np.asarray(X).astype(np.float32)
    preds = [
        model.predict(X_np, batch_size=8, verbose=0) #berechnet vorhersage 8 pro batch, dropout ist standard mäßig aus wodurch hier eigentlich nur gleiche ergebnisse berechnet werden
        for _ in range(n) #wiederholt es n mal und sammelt sie in preds
    ]
    return np.hstack(preds)

    
def simulate_testset(
    path, model_dir,
    X_train, Y_train, 
    X_val, Y_val,
    scaler_y_by_well, val_layout,
    BL_abbr, GLOBAL_SETTINGS, inimax=10
):
    '''
    Train and evaluate multiple (default 10) model initializations to estimate model uncertainty.
    Saves training history and model weights for each run.
    Returns median model index, performance scores, predictions, and uncertainty estimates.
    inspired by Wunsch et al 2022 on github https://github.com/AndreasWunsch/Long-Term-GWL-Simulations

    Parameters:
    - path: (unused, for compatibility)
    - model_dir: directory to save models and logs
    - X_train, Y_train: training data
    - X_val, Y_val: validation data
    - scaler_data: data for fitting scaler (for inverse transform)
    - BL_abbr: abbreviation for federal state (for file naming)
    - GLOBAL_SETTINGS: dict with model hyperparameters
    - inimax: number of model initializations (ensemble size)

    Returns:
    - median_idx: index of the median model (by validation loss)
    - scores: DataFrame with R2, RMSE, Bias
    - sim1: median model predictions (reshaped)
    - obs1: true values (reshaped)
    - inimax: number of initializations
    - sim_members: predictions from all ensemble members
    - sim_members_uncertainty: uncertainty array (mean ± 1.96*std)
    - sim_mean_uncertainty: mean uncertainty across ensemble
    - final_loss: training loss curve of median model
    - final_val_loss: validation loss curve of median model
    - val_loss_final_epoch: final val loss for each run
    '''
    # Ensure scale_dataset_indiv is available (for scaling targets)
    try:
        scale_dataset_indiv
    except NameError:
        raise NameError("scale_dataset_indiv is not defined. Please import or define it before calling simulate_testset.")

    #erstellt 2 (tabellen)arrays, zeile pro val beispiel, spalte pro inimax
    sim_members = np.zeros((len(X_val), inimax))
    sim_members[:] = np.nan
    
    sim_std = np.zeros((len(X_val), inimax))
    sim_std[:] = np.nan

    #erstellt zwei (tabellen)arrays, zeilen = epoch, spalten = inimax
    loss_members = np.zeros((GLOBAL_SETTINGS['epochs'], inimax))
    loss_members[:] = np.nan

    val_loss_members = np.zeros((GLOBAL_SETTINGS['epochs'], inimax))
    val_loss_members[:] = np.nan

    # erstellt ein array mit inimax nullen, also 10 nullen
    val_loss_final_epoch = np.zeros(inimax)  # Array to store final validation losses for each run

    # initialise a artificial scaler, we just need that here for error calculations and not for actual interpretation
    #_, scaler_y, _ = scale_dataset_indiv(scaler_data, target_column="GWL") #funktion ist in s1

    #rechnet skalierte val werte wieder zurück in GWL, 
    def inverse_validation(values):
        values = np.asarray(values).reshape(len(values), -1)

        if sum(count for _, count in val_layout) != len(values):
            raise ValueError("Messstellen-Zuordnung passt nicht zur Datenlänge.")

        result = np.empty_like(values, dtype=float)
        start = 0

        for well_id, count in val_layout:
            end = start + count

            if count > 0:
                block = values[start:end]
                result[start:end] = (
                    scaler_y_by_well[well_id]
                    .inverse_transform(block.reshape(-1, 1))
                    .reshape(block.shape)
                )

            start = end

        return result

    # Open file to log training history for all runs
    f = open(model_dir + '/traininghistory_CNN_' + BL_abbr + '.txt', "w") #speichert trainingshistory daten
    
    build_model_func = build_cnn_lstm_model #speichert welches Modell verwendet werden soll
    
    for ini in range(inimax):

        #zeit messen anfang
        training_start = time.perf_counter()
        
        # Build and train model for this initialization
        model, history = build_model_func(ini, GLOBAL_SETTINGS, X_train, Y_train, X_val, Y_val, model_dir=model_dir) #ruft build_cnn_lstm_model() auf in s2

        #zeitmessung ende
        training_duration = time.perf_counter() - training_start

        #erstellung eines txt wo trainingsdauer, geplante epochen, tatsächliche epochen, beste und letzte epoche mit loss val_loss 
        epochs_done = len(history.history["loss"])
        last_epoch = history.epoch[-1] + 1
        best_index = int(np.nanargmin(history.history["val_loss"]))
        best_epoch = history.epoch[best_index] + 1

        with open(
            f"{model_dir}/training_info_run_{ini}.txt",
            "w",
            encoding="utf-8"
        ) as info_file:
            info_file.write(f"Modelllauf: {ini}\n")
            info_file.write(f"Trainingsdauer: {training_duration / 60:.2f} Minuten\n")
            info_file.write(f"Geplante Epochen: {GLOBAL_SETTINGS['epochs']}\n")
            info_file.write(f"Ausgeführte Epochen: {epochs_done}\n")
            info_file.write(f"Training beendet nach Epoche: {last_epoch}\n")
            info_file.write(f"Beste Epoche nach val_loss: {best_epoch}\n")

            info_file.write("\nKennzahlen an der besten Epoche:\n")
            for name, values in history.history.items():
                info_file.write(f"{name}: {values[best_index]:.8g}\n")

            info_file.write("\nKennzahlen an der letzten Epoche:\n")
            for name, values in history.history.items():
                info_file.write(f"{name}: {values[-1]:.8g}\n")  
        
        # Store loss and val_loss for this run (pad with NaN if early stopped)
        #erstellt zwei arrays mit den loss und val_loss rest bleibt nan falls early stop
        loss = np.zeros((1, GLOBAL_SETTINGS['epochs'])); loss[:, :] = np.nan
        loss[0, 0:np.shape(history.history['loss'])[0]] = history.history['loss']
        val_loss = np.zeros((1, GLOBAL_SETTINGS['epochs'])); val_loss[:, :] = np.nan
        val_loss[0, 0:np.shape(history.history['val_loss'])[0]] = history.history['val_loss']
        
        # Log losses to file for later analysis
        #in die txt datei wird loss und val_loss reingeschrieben, und in den log 
        print('loss', file=f)
        print(loss.tolist(), file=f)
        print('val_loss', file=f)
        print(val_loss.tolist(), file=f)
        
        # Store losses for ensemble statistics for each initialization into 1 array
        #speichert verlustkurven des Modelllaufes in ein gemeinsames array wo später alle drinnen stehen
        val_loss_members[:, ini] = val_loss
        loss_members[:, ini] = loss

        # Save the best (minimum) validation loss for this run
        #minimum val_loss speichern (besten)
        val_loss_final_epoch[ini] = np.nanmin(val_loss)
        
        # Save model weights for this run (for later use or analysis)
        model.save(f"{model_dir}/model_weights_{BL_abbr}_run_{ini}.keras")
        
        # Estimate prediction distribution by running model 100 times (for uncertainty)
        #führt 100 predictions durch und berechnet dadurch unsicherheit
        y_pred_distribution = predict_distribution(X_val, model, 1) #aufruf s2

        #berechnet die vorhersage wieder auf die skalar zurück
        #sim = scaler_y.inverse_transform(y_pred_distribution)  # Inverse transform to original scale
        sim = inverse_validation(y_pred_distribution)
        
        #berechnet für alle 100 prediction den mittelwert, und die standardabweichung
        sim_members[:, ini], sim_std[:, ini] = sim.mean(axis=1), sim.std(axis=1)  # Store mean and std

    f.close()

    # Select the median model (by validation loss) for reporting and further analysis
    #wählt das median model aus mit den mittleren validierungsverlust
    median_idx = np.argsort(val_loss_final_epoch)[len(val_loss_final_epoch) // 2]
    print(f"Median model index: {median_idx} with validation loss: {val_loss_final_epoch}")

    #holt die verlust kurven des median modells
    final_val_loss = val_loss_members[:, median_idx]
    final_loss = loss_members[:, median_idx]

    # Save summary info for the median model to training history file
    # schreibt in trainingshistory median modell index, loss kurve und val loss kurve
    with open(os.path.join(model_dir, f'traininghistory_CNN_{BL_abbr}.txt'), "a") as f:
        print('median_idx', file=f)
        print(median_idx, file=f)
        print('final_loss_median_model', file=f)
        print(final_loss.tolist(), file=f)
        print('final_val_loss_median_model', file=f)
        print(final_val_loss.tolist(), file=f)

    #werden alle wahrscheinlich nicht mehr benutzt!!!
    # Calculate uncertainty: 1.96*std for 95% confidence interval
    sim_members_uncertainty = 1.96 * sim_std
    sim_mean = np.nanmedian(sim_members, axis=1)
    sim_mean_uncertainty = np.nanmean(1.96 * sim_std, axis=1)

    # Calculate performance metrics (R2, RMSE, NSE, Bias) for the median model
    sim = np.asarray(sim_mean.reshape(-1, 1))
    #obs = np.asarray(scaler_y.inverse_transform(Y_val.reshape(-1, 1)))
    obs = inverse_validation(Y_val)
    err = sim - obs

    r = stats.linregress(sim[:, 0], obs[:, 0])
    R2 = r.rvalue ** 2
    RMSE = np.sqrt(np.mean(err ** 2))
    Bias = np.mean(err)

    # Store scores in a DataFrame for easy reporting
    scores = pd.DataFrame(np.array([[R2, RMSE, Bias]]), columns=['R2','RMSE','Bias'])
    
    sim1 = sim
    obs1 = obs

    # Return all relevant results for further analysis or plotting
    return (
        median_idx, scores, sim1, obs1, inimax, 
        sim_members, sim_members_uncertainty, sim_mean_uncertainty,
        final_loss, final_val_loss, val_loss_final_epoch
    )