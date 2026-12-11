import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

# Set seed untuk reprodusibilitas
np.random.seed(42)
tf.random.set_seed(42)

# ==============================================================================
# 1. LOAD & PREPROCESSING 20 FILE TXT DATASET UCI HYDRAULIC SYSTEMS
# ==============================================================================
SENSOR_FILES = [
    "PS1.txt", "PS2.txt", "PS3.txt", "PS4.txt", "PS5.txt", "PS6.txt",  # 100 Hz (6000)
    "EPS1.txt",                                                        # 100 Hz (6000)
    "FS1.txt", "FS2.txt",                                              # 10 Hz  (600)
    "TS1.txt", "TS2.txt", "TS3.txt", "TS4.txt",                        # 1 Hz   (60)
    "VS1.txt",                                                         # 1 Hz   (60)
    "CE.txt", "CP.txt", "SE.txt",                                      # 1 Hz   (60)
]


def load_hydraulic_data(data_dir="./dataset_uci"):
    """
    Membaca 17 file sensor dan menyelaraskan frekuensi menjadi tensor (2205, 60, 17)
    menggunakan block-averaging ke 1 Hz (60 timesteps).
    """
    aligned_sensors = []
    for fname in SENSOR_FILES:
        fpath = os.path.join(data_dir, fname)
        raw = np.asarray(np.loadtxt(fpath), dtype=np.float64)
        n_samples, n_points = int(raw.shape[0]), int(raw.shape[1])
        if n_points == 6000:
            resampled = raw.reshape(n_samples, 60, 100).mean(axis=2)
        elif n_points == 600:
            resampled = raw.reshape(n_samples, 60, 10).mean(axis=2)
        else:
            resampled = raw
        aligned_sensors.append(resampled)

    X_data = np.stack(aligned_sensors, axis=-1)
    profile = np.asarray(np.loadtxt(os.path.join(data_dir, "profile.txt")), dtype=np.float64)
    y_raw = profile[:, 3]
    le = LabelEncoder()
    y_enc = np.asarray(le.fit_transform(y_raw), dtype=np.int64)
    return X_data, y_enc, le


# ==============================================================================
# 2. ARSITEKTUR 1D-CNN & FUNGSI EVALUASI METRIK (MAE, MSE, RMSE, MAPE)
# ==============================================================================
def build_1d_cnn(
    input_shape,
    n_classes,
    filters1=64,
    filters2=128,
    kernel_size=3,
    dense_units=64,
    dropout_rate=0.3,
    lr=0.001,
):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(filters=int(filters1), kernel_size=int(kernel_size), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=int(filters2), kernel_size=int(kernel_size), padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.GlobalAveragePooling1D(),

        layers.Dense(int(dense_units), activation="relu"),
        layers.Dropout(float(dropout_rate)),
        layers.Dense(int(n_classes), activation="softmax"),
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=float(lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_predictions(y_true, y_prob, n_classes):
    """
    Menghitung metrik klasifikasi (Accuracy, Macro F1) serta metrik regresi/error
    (MAE, MSE, RMSE, MAPE) dari ekspektasi indeks degradasi kontinu.
    """
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob_arr, axis=1)

    acc = float(accuracy_score(y_true_arr, y_pred)) * 100.0
    f1 = float(f1_score(y_true_arr, y_pred, average="macro")) * 100.0

    class_values = np.arange(1, int(n_classes) + 1, dtype=np.float64)
    y_true_cont = y_true_arr.astype(np.float64) + 1.0
    y_pred_cont = np.sum(y_prob_arr * class_values, axis=1)

    mae = float(mean_absolute_error(y_true_cont, y_pred_cont))
    mse = float(mean_squared_error(y_true_cont, y_pred_cont))
    rmse = float(np.sqrt(mse))
    mape = float(mean_absolute_percentage_error(y_true_cont, y_pred_cont)) * 100.0

    return {
        "Accuracy (%)": round(acc, 2),
        "Macro F1 (%)": round(f1, 2),
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAPE (%)": round(mape, 2),
    }


# ==============================================================================
# 3. GENETIC ALGORITHM (SELEKSI KANAL SENSOR)
# ==============================================================================
def run_ga_feature_selection(x_tr, y_tr, x_va, y_va, n_classes, pop_size=8, generations=5):
    n_sensors = int(x_tr.shape[2])
    pop_n = int(pop_size)
    gen_n = int(generations)
    population = np.random.randint(0, 2, size=(pop_n, n_sensors))

    for i in range(pop_n):
        if int(population[i].sum()) < 4:
            chosen = np.random.choice(n_sensors, size=4, replace=False)
            population[i, chosen] = 1

    best_mask = population[0].copy()
    best_fitness = -1.0

    for _ in range(gen_n):
        fitness_scores = []
        for mask in population:
            idx = np.where(mask == 1)[0]
            if len(idx) == 0:
                fitness_scores.append(0.0)
                continue
            model = build_1d_cnn((int(x_tr.shape[1]), len(idx)), n_classes, filters1=32, filters2=64)
            model.fit(x_tr[:, :, idx], y_tr, epochs=8, batch_size=64, verbose=0)
            _, val_acc = model.evaluate(x_va[:, :, idx], y_va, verbose=0)
            fitness = float(val_acc) - 0.002 * (len(idx) / n_sensors)
            fitness_scores.append(fitness)
            if fitness > best_fitness:
                best_fitness = fitness
                best_mask = mask.copy()

        scores_arr = np.asarray(fitness_scores, dtype=np.float64)
        half_n = max(2, pop_n // 2)
        top_idx = np.argsort(scores_arr)[-half_n:]
        parents = population[top_idx]
        next_list = [p.copy() for p in parents]

        while len(next_list) < pop_n:
            p_idx = np.random.choice(len(parents), size=2, replace=False)
            p1 = parents[int(p_idx[0])]
            p2 = parents[int(p_idx[1])]
            pt = int(np.random.randint(1, n_sensors - 1))
            child = np.concatenate([p1[:pt], p2[pt:]]).copy()
            if float(np.random.rand()) < 0.2:
                m_bit = int(np.random.randint(0, n_sensors))
                child[m_bit] = 1 - child[m_bit]
            if int(child.sum()) >= 4:
                next_list.append(child)

        population = np.asarray(next_list)

    selected_indices = np.where(best_mask == 1)[0]
    return selected_indices


# ==============================================================================
# 4. PARTICLE SWARM OPTIMIZATION (OPTIMASI HYPERPARAMETER 1D-CNN)
# ==============================================================================
def run_pso_hyperparameter(x_tr, y_tr, x_va, y_va, n_classes, n_particles=6, iterations=4):
    lb = np.array([32.0, 64.0, 0.0, 32.0, 0.1, -4.0], dtype=np.float64)
    ub = np.array([128.0, 256.0, 2.0, 128.0, 0.5, -2.0], dtype=np.float64)
    kernel_choices = [3, 5, 7]
    n_part = int(n_particles)
    n_iter = int(iterations)
    dim = int(lb.shape[0])

    pos = np.random.uniform(lb, ub, size=(n_part, dim))
    vel = np.zeros_like(pos)
    pbest_pos = pos.copy()
    pbest_score = np.full(n_part, -np.inf, dtype=np.float64)
    gbest_pos = pos[0].copy()
    gbest_score = -np.inf

    for _ in range(n_iter):
        for i in range(n_part):
            f1 = int(np.clip(round(float(pos[i, 0]) / 16.0) * 16, 32, 128))
            f2 = int(np.clip(round(float(pos[i, 1]) / 16.0) * 16, 64, 256))
            k_idx = int(np.clip(round(float(pos[i, 2])), 0, len(kernel_choices) - 1))
            k = int(kernel_choices[k_idx])
            du = int(np.clip(round(float(pos[i, 3]) / 16.0) * 16, 32, 128))
            dr = float(np.clip(pos[i, 4], 0.1, 0.5))
            lr = float(10.0 ** float(np.clip(pos[i, 5], -4.0, -2.0)))

            model = build_1d_cnn(x_tr.shape[1:], n_classes, f1, f2, k, du, dr, lr)
            model.fit(x_tr, y_tr, epochs=10, batch_size=64, verbose=0)
            _, val_acc = model.evaluate(x_va, y_va, verbose=0)
            val_score = float(val_acc)

            if val_score > float(pbest_score[i]):
                pbest_score[i] = val_score
                pbest_pos[i] = pos[i].copy()
            if val_score > gbest_score:
                gbest_score = val_score
                gbest_pos = pos[i].copy()

        w, c1, c2 = 0.7, 1.4, 1.4
        r1 = np.random.uniform(0.0, 1.0, size=(n_part, dim))
        r2 = np.random.uniform(0.0, 1.0, size=(n_part, dim))
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, lb, ub)

    best_k_idx = int(np.clip(round(float(gbest_pos[2])), 0, len(kernel_choices) - 1))
    best_params = {
        "filters1": int(np.clip(round(float(gbest_pos[0]) / 16.0) * 16, 32, 128)),
        "filters2": int(np.clip(round(float(gbest_pos[1]) / 16.0) * 16, 64, 256)),
        "kernel_size": int(kernel_choices[best_k_idx]),
        "dense_units": int(np.clip(round(float(gbest_pos[3]) / 16.0) * 16, 32, 128)),
        "dropout_rate": round(float(np.clip(gbest_pos[4], 0.1, 0.5)), 3),
        "lr": round(float(10.0 ** float(np.clip(gbest_pos[5], -4.0, -2.0))), 6),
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
    probs = np.asarray(prob_vector, dtype=np.float64)
    weights = np.linspace(0.0, 1.0, num=int(probs.shape[0]))
    severity_score = float(np.sum(probs * weights)) * 100.0
    confidence = float(np.max(probs)) * 100.0

    if severity_score < 25.0 and confidence >= 70.0:
        return "Healthy", round(severity_score, 2)
    if severity_score < 55.0:
        return "Minor Degradation", round(severity_score, 2)
    if severity_score < 80.0:
        return "Maintenance Required", round(severity_score, 2)
    return "Critical", round(severity_score, 2)


def _train_and_eval_cnn(x_tr, y_tr, x_va, y_va, x_te, y_te, n_classes, es_cb, hp=None):
    params = hp if hp is not None else {}
    model = build_1d_cnn((int(x_tr.shape[1]), int(x_tr.shape[2])), n_classes, **params)
    model.fit(
        x_tr,
        y_tr,
        validation_data=(x_va, y_va),
        epochs=40,
        batch_size=32,
        callbacks=[es_cb],
        verbose=0,
    )
    prob = np.asarray(model.predict(x_te, verbose=0), dtype=np.float64)
    metrics = evaluate_predictions(y_te, prob, n_classes)
    return model, prob, metrics


# ==============================================================================
# 6. EKSEKUSI 5 MODEL EKSPERIMEN PEMBANDING WAJIB & SIMPAN ARTEFAK
# ==============================================================================
if __name__ == "__main__":
    X_full, y_full, label_enc = load_hydraulic_data(data_dir="./dataset_uci")
    num_cls = int(len(np.unique(y_full)))

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_full, y_full, test_size=0.30, stratify=y_full, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    n_ch = int(X_train.shape[2])
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.reshape(-1, n_ch)).reshape(X_train.shape)
    X_val_s = scaler.transform(X_val.reshape(-1, n_ch)).reshape(X_val.shape)
    X_test_s = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)

    es = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    results_summary = []

    # MODEL A: Baseline 1D-CNN
    model_a, prob_a, metrics_a = _train_and_eval_cnn(
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, num_cls, es
    )
    results_summary.append({"Model": "A. Baseline 1D-CNN", **metrics_a})

    # MODEL B: GA + 1D-CNN
    selected_idx = run_ga_feature_selection(X_train_s, y_train, X_val_s, y_val, num_cls)
    print("Sensor terpilih oleh GA:", [SENSOR_FILES[int(i)] for i in selected_idx])
    model_b, prob_b, metrics_b = _train_and_eval_cnn(
        X_train_s[:, :, selected_idx],
        y_train,
        X_val_s[:, :, selected_idx],
        y_val,
        X_test_s[:, :, selected_idx],
        y_test,
        num_cls,
        es,
    )
    results_summary.append({"Model": "B. GA + 1D-CNN", **metrics_b})

    # MODEL C: PSO + 1D-CNN
    best_hp_all = run_pso_hyperparameter(X_train_s, y_train, X_val_s, y_val, num_cls)
    print("Hyperparameter Optimal PSO (17 Sensor):", best_hp_all)
    model_c, prob_c, metrics_c = _train_and_eval_cnn(
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, num_cls, es, hp=best_hp_all
    )
    results_summary.append({"Model": "C. PSO + 1D-CNN", **metrics_c})

    # MODEL D: GA + PSO + 1D-CNN
    best_hp_ga = run_pso_hyperparameter(
        X_train_s[:, :, selected_idx], y_train, X_val_s[:, :, selected_idx], y_val, num_cls
    )
    print("Hyperparameter Optimal GA + PSO:", best_hp_ga)
    model_d, prob_d, metrics_d = _train_and_eval_cnn(
        X_train_s[:, :, selected_idx],
        y_train,
        X_val_s[:, :, selected_idx],
        y_val,
        X_test_s[:, :, selected_idx],
        y_test,
        num_cls,
        es,
        hp=best_hp_ga,
    )
    results_summary.append({"Model": "D. GA + PSO + 1D-CNN", **metrics_d})

    # MODEL E: GA + PSO + 1D-CNN + Fuzzy Logic
    fuzzy_outputs = [fuzzy_maintenance_decision(p) for p in prob_d]
    results_summary.append({"Model": "E. GA + PSO + 1D-CNN + Fuzzy", **metrics_d})

    df_results = pd.DataFrame(results_summary)
    print("\n=== TABEL EKSPERIMEN PEMBANDING WAJIB (KELOMPOK A7) ===")
    print(df_results.to_string(index=False))
    print("\nContoh 5 Output Keputusan Fuzzy (Model E):", fuzzy_outputs[:5])

    # Simpan model & artefak ke folder artifacts/
    os.makedirs("artifacts", exist_ok=True)
    model_a.save("artifacts/model_a_baseline.keras")
    model_b.save("artifacts/model_b_ga_cnn.keras")
    model_c.save("artifacts/model_c_pso_cnn.keras")
    model_d.save("artifacts/model_d_ga_pso_cnn.keras")

    joblib.dump(scaler, "artifacts/scaler.joblib")
    joblib.dump(label_enc, "artifacts/label_encoder.joblib")

    summary_payload = {
        "selected_sensor_indices": [int(i) for i in selected_idx],
        "selected_sensors": [SENSOR_FILES[int(i)] for i in selected_idx],
        "best_hp_all": best_hp_all,
        "best_hp_ga": best_hp_ga,
        "classes": [str(c) for c in label_enc.classes_],
        "results_summary": results_summary,
    }
    with open("artifacts/experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("Artefak berhasil disimpan ke folder artifacts/")
