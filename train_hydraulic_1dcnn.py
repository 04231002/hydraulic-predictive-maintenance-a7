import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, mean_absolute_percentage_error
)

# Set seed untuk reprodusibilitas
np.random.seed(42)
tf.random.set_seed(42)

# ==============================================================================
# 1. LOAD & PREPROCESSING 20 FILE TXT DATASET UCI HYDRAULIC SYSTEMS
# ==============================================================================
SENSOR_FILES = [
    'PS1.txt', 'PS2.txt', 'PS3.txt', 'PS4.txt', 'PS5.txt', 'PS6.txt', # 100 Hz (6000)
    'EPS1.txt',                                                       # 100 Hz (6000)
    'FS1.txt', 'FS2.txt',                                             # 10 Hz  (600)
    'TS1.txt', 'TS2.txt', 'TS3.txt', 'TS4.txt',                       # 1 Hz   (60)
    'VS1.txt',                                                        # 1 Hz   (60)
    'CE.txt', 'CP.txt', 'SE.txt'                                      # 1 Hz   (60)
]

def load_hydraulic_data(data_dir="./dataset_uci"):
    """
    Membaca 17 file sensor dan menyelaraskan frekuensi menjadi tensor (2205, 60, 17)
    menggunakan block-averaging ke 1 Hz (60 timesteps).
    """
    aligned_sensors = []
    for fname in SENSOR_FILES:
        fpath = os.path.join(data_dir, fname)
        raw = np.loadtxt(fpath) # shape: (2205, N_points)
        n_samples, n_points = raw.shape
        if n_points == 6000:
            # 100 Hz -> 1 Hz (rata-rata tiap 100 titik)
            resampled = raw.reshape(n_samples, 60, 100).mean(axis=2)
        elif n_points == 600:
            # 10 Hz -> 1 Hz (rata-rata tiap 10 titik)
            resampled = raw.reshape(n_samples, 60, 10).mean(axis=2)
        else:
            # Sudah 1 Hz (60 titik)
            resampled = raw
        aligned_sensors.append(resampled)

    # Stack menjadi tensor 3D: (2205, 60, 17)
    X = np.stack(aligned_sensors, axis=-1)

    # Baca profile.txt (kolom: 0=Cooler, 1=Valve, 2=Pump Leakage, 3=Accumulator, 4=Stable Flag)
    profile = np.loadtxt(os.path.join(data_dir, 'profile.txt'))
    # Contoh fokus evaluasi pada komponen Hydraulic Accumulator (kolom indeks 3)
    # Nilai kelas: 130 (Optimal), 115 (Slightly reduced), 100 (Severely reduced), 90 (Close to total failure)
    y_raw = profile[:, 3]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le

# ==============================================================================
# 2. ARSITEKTUR 1D-CNN & FUNGSI EVALUASI METRIK (MAE, MSE, RMSE, MAPE)
# ==============================================================================
def build_1d_cnn(input_shape, num_classes, filters1=64, filters2=128,
                 kernel_size=3, dense_units=64, dropout_rate=0.3, lr=0.001):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(filters=filters1, kernel_size=kernel_size, padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=filters2, kernel_size=kernel_size, padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.GlobalAveragePooling1D(),

        layers.Dense(dense_units, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def evaluate_predictions(y_true, y_prob, num_classes):
    """
    Menghitung metrik klasifikasi (Accuracy, Macro F1) serta metrik regresi/error
    (MAE, MSE, RMSE, MAPE) dari ekspektasi indeks degradasi kontinu.
    """
    y_pred = np.argmax(y_prob, axis=1)
    acc = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average='macro') * 100

    # Konversi ke skala skor kondisi kontinu (1.0 s/d num_classes) agar MAPE valid (hindari pembagian 0)
    class_values = np.arange(1, num_classes + 1, dtype=float)
    y_true_cont = y_true.astype(float) + 1.0
    y_pred_cont = np.sum(y_prob * class_values, axis=1)

    mae = mean_absolute_error(y_true_cont, y_pred_cont)
    mse = mean_squared_error(y_true_cont, y_pred_cont)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true_cont, y_pred_cont) * 100

    return {
        "Accuracy (%)": round(acc, 2),
        "Macro F1 (%)": round(f1, 2),
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAPE (%)": round(mape, 2)
    }

# ==============================================================================
# 3. GENETIC ALGORITHM (SELEKSI KANAL SENSOR)
# ==============================================================================
def run_ga_feature_selection(X_train, y_train, X_val, y_val, num_classes, pop_size=8, generations=5):
    n_sensors = X_train.shape[2]
    population = np.random.randint(0, 2, size=(pop_size, n_sensors))
    # Pastikan minimal 4 sensor aktif pada setiap kromosom
    for i in range(pop_size):
        if population[i].sum() < 4:
            population[i, np.random.choice(n_sensors, 4, replace=False)] = 1

    best_mask = None
    best_fitness = -1.0

    for gen in range(generations):
        fitness_scores = []
        for mask in population:
            idx = np.where(mask == 1)[0]
            if len(idx) == 0:
                fitness_scores.append(0)
                continue
            model = build_1d_cnn((60, len(idx)), num_classes, filters1=32, filters2=64)
            model.fit(X_train[:, :, idx], y_train, epochs=8, batch_size=64, verbose=0)
            _, val_acc = model.evaluate(X_val[:, :, idx], y_val, verbose=0)
            # Fitness = Akurasi validasi - penalti kecil jumlah sensor
            fitness = val_acc - 0.002 * (len(idx) / n_sensors)
            fitness_scores.append(fitness)
            if fitness > best_fitness:
                best_fitness = fitness
                best_mask = mask.copy()

        # Seleksi Tournament & Crossover
        fitness_scores = np.array(fitness_scores)
        top_idx = np.argsort(fitness_scores)[-pop_size//2:]
        parents = population[top_idx]
        next_pop = list(parents)
        while len(next_pop) < pop_size:
            p1, p2 = parents[np.random.choice(len(parents), 2, replace=False)]
            pt = np.random.randint(1, n_sensors - 1)
            child = np.concatenate([p1[:pt], p2[pt:]])
            if np.random.rand() < 0.2: # Mutasi
                m_bit = np.random.randint(0, n_sensors)
                child[m_bit] = 1 - child[m_bit]
            if child.sum() >= 4:
                next_pop.append(child)
        population = np.array(next_pop)

    selected_indices = np.where(best_mask == 1)[0]
    return selected_indices

# ==============================================================================
# 4. PARTICLE SWARM OPTIMIZATION (OPTIMASI HYPERPARAMETER 1D-CNN)
# ==============================================================================
def run_pso_hyperparameter(X_train, y_train, X_val, y_val, num_classes, n_particles=6, iterations=4):
    # Bounds: [filters1, filters2, kernel_size_idx, dense_units, dropout, log10_lr]
    lb = np.array([32, 64, 0, 32, 0.1, -4.0])
    ub = np.array([128, 256, 2, 128, 0.5, -2.0])
    kernel_choices = [3, 5, 7]

    pos = np.random.uniform(lb, ub, (n_particles, len(lb)))
    vel = np.zeros_like(pos)
    pbest_pos = pos.copy()
    pbest_score = np.full(n_particles, -np.inf)
    gbest_pos = None
    gbest_score = -np.inf

    for it in range(iterations):
        for i in range(n_particles):
            f1 = int(round(pos[i, 0] / 16) * 16)
            f2 = int(round(pos[i, 1] / 16) * 16)
            k = kernel_choices[int(round(pos[i, 2]))]
            du = int(round(pos[i, 3] / 16) * 16)
            dr = float(pos[i, 4])
            lr = float(10 ** pos[i, 5])

            model = build_1d_cnn(X_train.shape[1:], num_classes, f1, f2, k, du, dr, lr)
            model.fit(X_train, y_train, epochs=10, batch_size=64, verbose=0)
            _, val_acc = model.evaluate(X_val, y_val, verbose=0)

            if val_acc > pbest_score[i]:
                pbest_score[i] = val_acc
                pbest_pos[i] = pos[i].copy()
            if val_acc > gbest_score:
                gbest_score = val_acc
                gbest_pos = pos[i].copy()

        # Update kecepatan & posisi partikel
        w, c1, c2 = 0.7, 1.4, 1.4
        r1, r2 = np.random.rand(n_particles, len(lb)), np.random.rand(n_particles, len(lb))
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, lb, ub)

    best_params = {
        "filters1": int(round(gbest_pos[0] / 16) * 16),
        "filters2": int(round(gbest_pos[1] / 16) * 16),
        "kernel_size": kernel_choices[int(round(gbest_pos[2]))],
        "dense_units": int(round(gbest_pos[3] / 16) * 16),
        "dropout_rate": round(float(gbest_pos[4]), 3),
        "lr": round(float(10 ** gbest_pos[5]), 6)
    }
    return best_params

# ==============================================================================
# 5. FUZZY INFERENCE SYSTEM (DECISION-SUPPORT LAYER KELOMPOK A7)
# ==============================================================================
def fuzzy_maintenance_decision(prob_vector):
    """
    Menerjemahkan output probabilitas softmax 1D-CNN menjadi 4 keputusan wajib A7:
    Healthy | Minor Degradation | Maintenance Required | Critical
    """
    # Hitung indeks keparahan (0 = sehat, 1 = rusak parah)
    weights = np.linspace(0, 1, len(prob_vector))
    severity_score = np.sum(prob_vector * weights) * 100  # Skala 0 - 100
    confidence = np.max(prob_vector) * 100

    # Fuzzifikasi & Rule Evaluation (Mamdani-style scoring)
    if severity_score < 25 and confidence >= 70:
        return "Healthy", round(severity_score, 2)
    elif severity_score < 55:
        return "Minor Degradation", round(severity_score, 2)
    elif severity_score < 80:
        return "Maintenance Required", round(severity_score, 2)
    else:
        return "Critical", round(severity_score, 2)

# ==============================================================================
# 6. EKSEKUSI 5 MODEL EKSPERIMEN PEMBANDING WAJIB
# ==============================================================================
if __name__ == "__main__":
    # Pastikan folder dataset berisi 17 file sensor + profile.txt
    X, y, label_encoder = load_hydraulic_data(data_dir="./dataset_uci")
    num_classes = len(np.unique(y))

    # Stratified Split: 70% Train, 15% Val, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

    # Standardisasi Z-Score per kanal sensor berdasarkan statistik Train
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.reshape(-1, 17)).reshape(X_train.shape)
    X_val_s = scaler.transform(X_val.reshape(-1, 17)).reshape(X_val.shape)
    X_test_s = scaler.transform(X_test.reshape(-1, 17)).reshape(X_test.shape)

    es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    results_summary = []

    # --- MODEL A: Baseline 1D-CNN ---
    model_a = build_1d_cnn((60, 17), num_classes)
    model_a.fit(X_train_s, y_train, validation_data=(X_val_s, y_val), epochs=40, batch_size=32, callbacks=[es], verbose=0)
    prob_a = model_a.predict(X_test_s, verbose=0)
    res_a = {"Model": "A. Baseline 1D-CNN", **evaluate_predictions(y_test, prob_a, num_classes)}
    results_summary.append(res_a)

    # --- MODEL B: GA + 1D-CNN ---
    selected_idx = run_ga_feature_selection(X_train_s, y_train, X_val_s, y_val, num_classes)
    print("Sensor terpilih oleh GA:", [SENSOR_FILES[i] for i in selected_idx])
    model_b = build_1d_cnn((60, len(selected_idx)), num_classes)
    model_b.fit(X_train_s[:, :, selected_idx], y_train, validation_data=(X_val_s[:, :, selected_idx], y_val),
                epochs=40, batch_size=32, callbacks=[es], verbose=0)
    prob_b = model_b.predict(X_test_s[:, :, selected_idx], verbose=0)
    res_b = {"Model": "B. GA + 1D-CNN", **evaluate_predictions(y_test, prob_b, num_classes)}
    results_summary.append(res_b)

    # --- MODEL C: PSO + 1D-CNN ---
    best_hp_all = run_pso_hyperparameter(X_train_s, y_train, X_val_s, y_val, num_classes)
    print("Hyperparameter Optimal PSO (17 Sensor):", best_hp_all)
    model_c = build_1d_cnn((60, 17), num_classes, **best_hp_all)
    model_c.fit(X_train_s, y_train, validation_data=(X_val_s, y_val), epochs=40, batch_size=32, callbacks=[es], verbose=0)
    prob_c = model_c.predict(X_test_s, verbose=0)
    res_c = {"Model": "C. PSO + 1D-CNN", **evaluate_predictions(y_test, prob_c, num_classes)}
    results_summary.append(res_c)

    # --- MODEL D: GA + PSO + 1D-CNN ---
    best_hp_ga = run_pso_hyperparameter(X_train_s[:, :, selected_idx], y_train, X_val_s[:, :, selected_idx], y_val, num_classes)
    print("Hyperparameter Optimal GA + PSO:", best_hp_ga)
    model_d = build_1d_cnn((60, len(selected_idx)), num_classes, **best_hp_ga)
    model_d.fit(X_train_s[:, :, selected_idx], y_train, validation_data=(X_val_s[:, :, selected_idx], y_val),
                epochs=40, batch_size=32, callbacks=[es], verbose=0)
    prob_d = model_d.predict(X_test_s[:, :, selected_idx], verbose=0)
    res_d = {"Model": "D. GA + PSO + 1D-CNN", **evaluate_predictions(y_test, prob_d, num_classes)}
    results_summary.append(res_d)

    # --- MODEL E: GA + PSO + 1D-CNN + Fuzzy Logic ---
    fuzzy_outputs = [fuzzy_maintenance_decision(p) for p in prob_d]
    res_e = {"Model": "E. GA + PSO + 1D-CNN + Fuzzy", **evaluate_predictions(y_test, prob_d, num_classes)}
    results_summary.append(res_e)

    # Tampilkan Tabel Perbandingan Akhir
    df_results = pd.DataFrame(results_summary)
    print("\n=== TABEL EKSPERIMEN PEMBANDING WAJIB (KELOMPOK A7) ===")
    print(df_results.to_string(index=False))
    print("\nContoh 5 Output Keputusan Fuzzy (Model E):", fuzzy_outputs[:5])
