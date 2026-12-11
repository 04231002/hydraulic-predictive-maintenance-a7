import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from tensorflow.keras import callbacks, models

from train_hydraulic_1dcnn import (
    SENSOR_FILES,
    build_1d_cnn,
    evaluate_predictions,
    fuzzy_maintenance_decision,
)

st.set_page_config(
    page_title="Hydraulic Predictive Maintenance - Kelompok 7A",
    page_icon="🛠️",
    layout="wide",
)

TARGET_COLUMNS = {
    "Hydraulic Accumulator (Kolom 3)": 3,
    "Cooler Condition (Kolom 0)": 0,
    "Valve Condition (Kolom 1)": 1,
    "Internal Pump Leakage (Kolom 2)": 2,
}

PSO_BOUNDS = {
    "filters1": (32, 128, "int kelipatan 16"),
    "filters2": (64, 256, "int kelipatan 16"),
    "kernel_size": ([3, 5, 7], [3, 5, 7], "pilihan diskrit"),
    "dense_units": (32, 128, "int kelipatan 16"),
    "dropout_rate": (0.1, 0.5, "float kontinu"),
    "lr_log10": (-4.0, -2.0, "10^x (1e-4 s.d. 1e-2)"),
}


@st.cache_data(show_spinner=False)
def load_dataset_cached(data_dir: str, target_col_idx: int):
    aligned_sensors = []
    for fname in SENSOR_FILES:
        fpath = os.path.join(data_dir, fname)
        raw = np.loadtxt(fpath)
        n_samples, n_points = raw.shape
        if n_points == 6000:
            resampled = raw.reshape(n_samples, 60, 100).mean(axis=2)
        elif n_points == 600:
            resampled = raw.reshape(n_samples, 60, 10).mean(axis=2)
        else:
            resampled = raw
        aligned_sensors.append(resampled)

    X = np.stack(aligned_sensors, axis=-1)
    profile = np.loadtxt(os.path.join(data_dir, "profile.txt"))
    y_raw = profile[:, target_col_idx]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le.classes_, profile


def prepare_splits(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    n_channels = X.shape[2]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.reshape(-1, n_channels)).reshape(X_train.shape)
    X_val_s = scaler.transform(X_val.reshape(-1, n_channels)).reshape(X_val.shape)
    X_test_s = scaler.transform(X_test.reshape(-1, n_channels)).reshape(X_test.shape)
    return X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, scaler


@st.cache_resource(show_spinner=False)
def load_saved_artifacts(artifacts_dir: str = "artifacts"):
    summary_path = os.path.join(artifacts_dir, "experiment_summary.json")
    if not os.path.exists(summary_path):
        return None

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    le_path = os.path.join(artifacts_dir, "label_encoder.joblib")
    saved_scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    saved_le = joblib.load(le_path) if os.path.exists(le_path) else None

    model_specs = [
        ("Model A (Baseline)", "model_a_baseline.keras", np.arange(17)),
        ("Model B (GA + NN)", "model_b_ga_cnn.keras", np.array(summary.get("selected_sensor_indices", np.arange(17)), dtype=int)),
        ("Model C (PSO + NN)", "model_c_pso_cnn.keras", np.arange(17)),
        ("Model D (GA + PSO + NN)", "model_d_ga_pso_cnn.keras", np.array(summary.get("selected_sensor_indices", np.arange(17)), dtype=int)),
    ]

    loaded_models = {}
    for label, fname, s_idx in model_specs:
        mpath = os.path.join(artifacts_dir, fname)
        if os.path.exists(mpath):
            loaded_models[label] = {
                "model": models.load_model(mpath),
                "sensor_idx": s_idx,
            }

    if "Model D (GA + PSO + NN)" in loaded_models:
        loaded_models["Model E (GA + PSO + NN + Fuzzy)"] = loaded_models["Model D (GA + PSO + NN)"]

    return {
        "summary": summary,
        "scaler": saved_scaler,
        "label_encoder": saved_le,
        "models": loaded_models,
    }


def run_ga_with_history(X_train, y_train, X_val, y_val, num_classes, pop_size=8, generations=5):
    rng = np.random.default_rng(42)
    n_features = X_train.shape[2]
    pop = rng.integers(0, 2, size=(pop_size, n_features))
    for i in range(pop_size):
        if pop[i].sum() == 0:
            pop[i, rng.integers(0, n_features)] = 1

    history = []
    best_chrom = pop[0].copy()
    best_fit = -1.0

    def fitness(chrom):
        idx = np.where(chrom == 1)[0]
        if len(idx) == 0:
            return 0.0
        model = build_1d_cnn((60, len(idx)), num_classes)
        model.fit(X_train[:, :, idx], y_train, epochs=6, batch_size=64, verbose=0)
        preds = np.argmax(model.predict(X_val[:, :, idx], verbose=0), axis=1)
        acc = accuracy_score(y_val, preds)
        return float(acc - 0.005 * (len(idx) / n_features))

    for gen in range(1, generations + 1):
        scores = np.array([fitness(c) for c in pop])
        gen_best_idx = int(np.argmax(scores))
        if scores[gen_best_idx] > best_fit:
            best_fit = float(scores[gen_best_idx])
            best_chrom = pop[gen_best_idx].copy()

        history.append({
            "Generasi": gen,
            "Best Fitness": round(best_fit, 4),
            "Mean Fitness": round(float(np.mean(scores)), 4),
            "Jumlah Fitur Terbaik": int(np.sum(best_chrom == 1)),
        })

        next_pop = [best_chrom.copy()]
        while len(next_pop) < pop_size:
            a, b = rng.integers(0, pop_size, size=2)
            p1 = pop[a] if scores[a] >= scores[b] else pop[b]
            c, d = rng.integers(0, pop_size, size=2)
            p2 = pop[c] if scores[c] >= scores[d] else pop[d]

            pt = int(rng.integers(1, n_features))
            child = np.concatenate([p1[:pt], p2[pt:]]).copy()
            mut_mask = rng.random(n_features) < 0.08
            child[mut_mask] = 1 - child[mut_mask]
            if child.sum() == 0:
                child[int(rng.integers(0, n_features))] = 1
            next_pop.append(child)
        pop = np.array(next_pop)

    selected_idx = np.where(best_chrom == 1)[0]
    return selected_idx, best_fit, pd.DataFrame(history)


def decode_pso_particle(vec):
    kernel_choices = [3, 5, 7]
    filters1 = int(np.clip(round(vec[0] / 16.0) * 16, 32, 128))
    filters2 = int(np.clip(round(vec[1] / 16.0) * 16, 64, 256))
    k_idx = int(np.clip(round(vec[2]), 0, len(kernel_choices) - 1))
    kernel_size = int(kernel_choices[k_idx])
    dense_units = int(np.clip(round(vec[3] / 16.0) * 16, 32, 128))
    dropout_rate = float(np.clip(vec[4], 0.1, 0.5))
    lr = float(10 ** np.clip(vec[5], -4.0, -2.0))
    return {
        "filters1": filters1,
        "filters2": filters2,
        "kernel_size": kernel_size,
        "dense_units": dense_units,
        "dropout_rate": round(dropout_rate, 4),
        "lr": lr,
    }


def run_pso_with_history(X_train, y_train, X_val, y_val, num_classes, n_particles=6, iterations=4):
    rng = np.random.default_rng(42)
    lb = np.array([32.0, 64.0, 0.0, 32.0, 0.1, -4.0])
    ub = np.array([128.0, 256.0, 2.0, 128.0, 0.5, -2.0])
    dim = len(lb)

    pos = rng.uniform(lb, ub, size=(n_particles, dim))
    vel = np.zeros((n_particles, dim))
    pbest_pos = pos.copy()
    pbest_score = np.full(n_particles, -1.0)

    def eval_vec(v):
        hp = decode_pso_particle(v)
        model = build_1d_cnn(
            (X_train.shape[1], X_train.shape[2]),
            num_classes,
            filters1=hp["filters1"],
            filters2=hp["filters2"],
            kernel_size=hp["kernel_size"],
            dense_units=hp["dense_units"],
            dropout_rate=hp["dropout_rate"],
            lr=hp["lr"],
        )
        model.fit(X_train, y_train, epochs=6, batch_size=64, verbose=0)
        preds = np.argmax(model.predict(X_val, verbose=0), axis=1)
        return float(accuracy_score(y_val, preds))

    gbest_pos = pbest_pos[0].copy()
    gbest_score = -1.0
    history = []

    w, c1, c2 = 0.7, 1.4, 1.4
    for it in range(1, iterations + 1):
        scores = np.zeros(n_particles)
        for i in range(n_particles):
            sc = eval_vec(pos[i])
            scores[i] = sc
            if sc > pbest_score[i]:
                pbest_score[i] = sc
                pbest_pos[i] = pos[i].copy()
            if sc > gbest_score:
                gbest_score = sc
                gbest_pos = pos[i].copy()

        history.append({
            "Iterasi": it,
            "Best Val Acc": round(gbest_score, 4),
            "Mean Val Acc": round(float(np.mean(scores)), 4),
        })

        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        vel = (
            w * vel
            + c1 * r1 * (pbest_pos - pos)
            + c2 * r2 * (gbest_pos - pos)
        )
        pos = np.clip(pos + vel, lb, ub)

    best_hp = decode_pso_particle(gbest_pos)
    return best_hp, gbest_score, pd.DataFrame(history)


st.title("Hydraulic Predictive Maintenance (1D-CNN + GA + PSO + Fuzzy)")
st.caption("Dashboard Interaktif Kelompok 7A — Dataset UCI Hydraulic Systems (2.205 Siklus, 60 Detik)")

# Sidebar konfigurasi
st.sidebar.header("Konfigurasi Eksperimen")
data_dir = st.sidebar.text_input("Folder Dataset", value="./dataset_uci")
target_label = st.sidebar.selectbox("Komponen Target (`profile.txt`)", list(TARGET_COLUMNS.keys()))
target_col_idx = TARGET_COLUMNS[target_label]

epochs_cnn = st.sidebar.slider("Max Epochs 1D-CNN", min_value=5, max_value=60, value=25, step=5)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)

with st.sidebar.expander("Pengaturan GA & PSO"):
    run_ga = st.checkbox("Jalankan GA (Seleksi Kanal)", value=True)
    ga_pop = st.number_input("GA Population Size", min_value=4, max_value=20, value=6, step=2)
    ga_gen = st.number_input("GA Generations", min_value=2, max_value=15, value=4, step=1)

    run_pso = st.checkbox("Jalankan PSO (Tuning Hyperparameter)", value=True)
    pso_particles = st.number_input("PSO Particles", min_value=3, max_value=15, value=5, step=1)
    pso_iters = st.number_input("PSO Iterations", min_value=2, max_value=10, value=3, step=1)

# Muat artefak tersimpan jika tersedia
saved_bundle = load_saved_artifacts("artifacts")
if saved_bundle is not None:
    summary_info = saved_bundle["summary"]
    if "selected_sensors" in summary_info and "selected_sensors" not in st.session_state:
        st.session_state["selected_sensors"] = summary_info["selected_sensors"]
    if "best_hp_ga" in summary_info and "best_hp_display" not in st.session_state:
        st.session_state["best_hp_display"] = summary_info["best_hp_ga"]
    if "results_summary" in summary_info and "exp_results" not in st.session_state:
        st.session_state["exp_results"] = pd.DataFrame(summary_info["results_summary"])

# Cek ketersediaan dataset penuh vs Demo Mode (sample_data/)
required_files = [os.path.join(data_dir, f) for f in SENSOR_FILES] + [os.path.join(data_dir, "profile.txt")]
missing_files = [f for f in required_files if not os.path.exists(f)]

sample_x_path = "sample_data/X_sample.npy"
sample_y_path = "sample_data/y_sample.npy"
sample_cls_path = "sample_data/classes_sample.npy"
is_demo_mode = False

if missing_files:
    if os.path.exists(sample_x_path) and os.path.exists(sample_y_path) and os.path.exists(sample_cls_path):
        is_demo_mode = True
        st.info("Folder `dataset_uci` tidak ditemukan — dashboard otomatis berjalan dalam **Demo Mode** menggunakan `sample_data/`.")
        X = np.load(sample_x_path)
        y = np.load(sample_y_path)
        classes_raw = np.load(sample_cls_path, allow_pickle=True)
        num_classes = len(classes_raw)
        test_size = 0.5 if len(X) >= 4 else 0.25
        strat = y if (len(np.unique(y)) > 1 and len(X) >= len(np.unique(y)) * 2) else None
        X_train_s, X_test_s, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=strat, random_state=42
        )
        X_val_s, y_val = X_test_s, y_test
        if saved_bundle is not None and saved_bundle["scaler"] is not None:
            scaler = saved_bundle["scaler"]
        else:
            scaler = StandardScaler().fit(X_train_s.reshape(-1, X.shape[2]))
        X_train_s = scaler.transform(X_train_s.reshape(-1, X.shape[2])).reshape(X_train_s.shape)
        X_val_s = scaler.transform(X_val_s.reshape(-1, X.shape[2])).reshape(X_val_s.shape)
        X_test_s = scaler.transform(X_test_s.reshape(-1, X.shape[2])).reshape(X_test_s.shape)
    else:
        st.warning("Dataset penuh maupun `sample_data/` belum tersedia. Anda tetap dapat meninjau tab informasi atau mengunggah CSV 60 baris pada tab simulasi.")
        st.stop()
else:
    X, y, classes_raw, _ = load_dataset_cached(data_dir, target_col_idx)
    num_classes = len(classes_raw)
    X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, scaler = prepare_splits(X, y)

# Isi probabilitas artefak tersimpan jika belum ada hasil eksperimen baru
if saved_bundle is not None and "exp_artifacts" not in st.session_state and saved_bundle["models"]:
    fallback_artifacts = {}
    for m_label, m_info in saved_bundle["models"].items():
        s_idx_m = m_info["sensor_idx"]
        prob_m = m_info["model"].predict(X_test_s[:, :, s_idx_m], verbose=0)
        fallback_artifacts[m_label] = {
            "model": m_info["model"],
            "prob": prob_m,
            "sensor_idx": s_idx_m,
        }
    st.session_state["exp_artifacts"] = fallback_artifacts

tabs = st.tabs([
    "1. Project Overview",
    "2. Dataset Explorer",
    "3. GA Optimization",
    "4. PSO Optimization",
    "5. Neural Network",
    "6. Fuzzy Inference",
    "7. Prediction / Simulation",
    "8. Model Comparison",
])

# 1. Project Overview
with tabs[0]:
    st.subheader("Project Overview")
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown(
            """
- **Judul Proyek:** *Hydraulic Predictive Maintenance* Menggunakan Hybrid **1D-CNN + Genetic Algorithm (GA) + Particle Swarm Optimization (PSO) + Fuzzy Logic**
- **Kelompok:** Kelompok 7A
- **Anggota:** Aditya Ananda Ricky Ujir, Muhammad Arrauf Amin, Samuel Hottua Simanullang
- **Permasalahan (*Problem*):** Deteksi dini penurunan kondisi komponen sistem hidrolik berbasis data deret waktu multi-sensor agar terhindar dari kerusakan fatal, *downtime* tak terduga, dan pemeliharaan reaktif yang mahal.
- **Dataset:** *UCI Condition Monitoring of Hydraulic Systems* (2.205 siklus operasi, masing-masing 60 detik, di-resample ke 1 Hz menjadi tensor `(2205, 60, 17)` dengan *stratified split* 70%/15%/15% dan normalisasi Z-score berbasis data latih).
            """
        )
    with c_right:
        st.markdown(
            """
- **Arsitektur Hybrid (Model A–E):**
  1. **Preprocessing:** *Block-averaging* ke 1 Hz `(2205, 60, 17)` + *Stratified Split* + `StandardScaler`.
  2. **GA (*Feature Selection*):** Memilih subset kanal sensor paling informatif.
  3. **PSO (*Hyperparameter Tuning*):** Mengoptimasi `filters1`, `filters2`, `kernel_size`, `dense_units`, `dropout_rate`, dan `lr`.
  4. **1D-CNN:** Mengekstraksi pola temporal sinyal sensor dan menghasilkan probabilitas *softmax*.
  5. **Fuzzy Logic:** Mengubah probabilitas menjadi *Severity Score* (`0–100`) dan status tindakan (*Healthy*, *Minor Degradation*, *Maintenance Required*, *Critical*).
            """
        )

# 2. Dataset Explorer
with tabs[1]:
    st.subheader("Dataset Explorer")
    if is_demo_mode:
        st.caption("Menampilkan data sampel (`sample_data/`) karena folder `dataset_uci` tidak ada di direktori ini.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Siklus", f"{X.shape[0]}")
    m2.metric("Timesteps (1 Hz)", f"{X.shape[1]} detik")
    m3.metric("Kanal Sensor", f"{X.shape[2]}")
    m4.metric("Missing Values (NaN/Inf)", f"{int(np.isnan(X).sum() + np.isinf(X).sum())}")

    st.markdown("**Distribusi Kelas Target pada `profile.txt`**")
    df_classes = pd.DataFrame({
        "Indeks Label": np.arange(num_classes),
        "Nilai Asli Dataset": classes_raw,
        "Jumlah Siklus": [int(np.sum(y == i)) for i in range(num_classes)],
        "Persentase (%)": [round(float(np.mean(y == i) * 100), 2) for i in range(num_classes)],
    })
    st.dataframe(df_classes, width="stretch", hide_index=True)

    st.markdown("**Statistik Deskriptif Fitur Rata-Rata per Siklus (17 Kanal Sensor)**")
    mean_per_cycle = X.mean(axis=1)
    df_feat = pd.DataFrame(mean_per_cycle, columns=SENSOR_FILES)
    st.dataframe(df_feat.describe().T[["mean", "std", "min", "50%", "max"]].round(4), width="stretch")

    st.markdown("**Matriks Korelasi Antar-Kanal Sensor (Berdasarkan Rata-Rata Siklus)**")
    st.dataframe(df_feat.corr().round(2), width="stretch")

    st.markdown("**Visualisasi Sinyal Sensor per Siklus (1 Hz)**")
    c_s1, c_s2 = st.columns(2)
    sensor_choice = c_s1.selectbox("Pilih Kanal Sensor", SENSOR_FILES, index=0, key="exp_sensor")
    cycle_idx = c_s2.slider("Pilih Indeks Siklus", min_value=0, max_value=max(0, X.shape[0] - 1), value=0, key="exp_cycle")
    s_idx = SENSOR_FILES.index(sensor_choice)
    df_sig = pd.DataFrame({"Detik (1 Hz)": np.arange(1, 61), sensor_choice: X[cycle_idx, :, s_idx]}).set_index("Detik (1 Hz)")
    st.line_chart(df_sig)
    st.caption(f"Siklus #{cycle_idx} — Kelas aktual ({target_label}): **{classes_raw[y[cycle_idx]]}**")

# 3. GA Optimization
with tabs[2]:
    st.subheader("GA Optimization (Seleksi Kanal Sensor)")
    st.write(f"**Parameter GA:** `population_size = {int(ga_pop)}`, `generations = {int(ga_gen)}`, `crossover = single-point`, `mutation_rate = 0.08`, kromosom biner panjang `17` (1 kanal = 1 gen).")
    if "ga_best_fit" in st.session_state:
        st.metric("Best Fitness GA", f"{st.session_state['ga_best_fit']:.4f}")
    if "selected_sensors" in st.session_state:
        st.write("**Fitur / Kanal Sensor Terpilih:**", ", ".join(st.session_state["selected_sensors"]))
    if "ga_hist" in st.session_state:
        st.line_chart(st.session_state["ga_hist"].set_index("Generasi")[["Best Fitness", "Mean Fitness"]])
        st.dataframe(st.session_state["ga_hist"], width="stretch", hide_index=True)
    elif "selected_sensors" not in st.session_state:
        st.info("Jalankan eksperimen pada tab **8. Model Comparison** (dengan opsi GA aktif) untuk melihat kurva konvergensi dan fitur terpilih GA.")

# 4. PSO Optimization
with tabs[3]:
    st.subheader("PSO Optimization (Tuning Hyperparameter 1D-CNN)")
    st.write(f"**Swarm Configuration:** `n_particles = {int(pso_particles)}`, `iterations = {int(pso_iters)}`, `w = 0.7`, `c1 = 1.4`, `c2 = 1.4`.")

    df_space = pd.DataFrame([
        {"Hyperparameter": k, "Batas Bawah / Opsi": str(v[0]), "Batas Atas / Opsi": str(v[1]), "Tipe / Skala": v[2]}
        for k, v in PSO_BOUNDS.items()
    ])
    st.markdown("**Search Space Hyperparameter**")
    st.dataframe(df_space, width="stretch", hide_index=True)

    if "pso_best_score" in st.session_state:
        st.metric("Best Validation Accuracy (PSO)", f"{st.session_state['pso_best_score']:.4f}")
    if "best_hp_display" in st.session_state:
        st.markdown("**Hyperparameter Terbaik Ditemukan**")
        st.json(st.session_state["best_hp_display"])
    if "pso_hist" in st.session_state:
        st.line_chart(st.session_state["pso_hist"].set_index("Iterasi")[["Best Val Acc", "Mean Val Acc"]])
        st.dataframe(st.session_state["pso_hist"], width="stretch", hide_index=True)
    elif "best_hp_display" not in st.session_state:
        st.info("Jalankan eksperimen pada tab **8. Model Comparison** (dengan opsi PSO aktif) untuk melihat kurva konvergensi dan hyperparameter terbaik.")

# 5. Neural Network
with tabs[4]:
    st.subheader("Neural Network (1D-CNN)")
    st.markdown(
        """
- **Struktur Lapisan Utama:** `Conv1D` pertama (`ReLU`) $\rightarrow$ `BatchNormalization` $\rightarrow$ `MaxPooling1D(pool_size=2)` $\rightarrow$ `Conv1D` kedua (`ReLU`) $\rightarrow$ `BatchNormalization` $\rightarrow$ `GlobalAveragePooling1D` $\rightarrow$ `Dropout` $\rightarrow$ `Dense` (`ReLU`) $\rightarrow$ `Dense(num_classes, activation="softmax")`.
- **Optimizer & Loss:** `Adam` dengan `sparse_categorical_crossentropy`, dipantau dengan `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)`.
        """
    )
    if "nn_histories" in st.session_state and st.session_state["nn_histories"]:
        chosen_nn = st.selectbox("Pilih Model untuk Melihat Training/Validation Curve", list(st.session_state["nn_histories"].keys()))
        hist_df = st.session_state["nn_histories"][chosen_nn]
        c_acc, c_loss = st.columns(2)
        with c_acc:
            st.markdown("**Accuracy Curve (Train vs Validation)**")
            st.line_chart(hist_df[[col for col in hist_df.columns if "accuracy" in col]])
        with c_loss:
            st.markdown("**Loss Curve (Train vs Validation)**")
            st.line_chart(hist_df[[col for col in hist_df.columns if "loss" in col]])
        if "exp_results" in st.session_state:
            row_m = st.session_state["exp_results"][st.session_state["exp_results"]["Model"].str.startswith(chosen_nn[0])]
            st.dataframe(row_m, width="stretch", hide_index=True)
    else:
        st.info("Jalankan eksperimen pada tab **8. Model Comparison** untuk melihat kurva pelatihan dan metrik evaluasi.")

# 6. Fuzzy Inference
with tabs[5]:
    st.subheader("Fuzzy Inference System (Model E Decision Layer)")
    st.markdown(
        """
- **Variabel Input:** Vektor probabilitas *softmax* dari 1D-CNN (`prob_vector`) dan tingkat kepercayaan prediksi maksimum (`confidence = max(prob_vector) * 100`).
- **Membership & Severity Score (`0–100`):** Mengagregasi bobot degradasi antar-kelas menjadi indeks keparahan (`severity_score`, skala `0–100`).
- **Aturan Keputusan (*Fuzzy Rules*):**
  1. **Healthy:** `severity_score < 25` **AND** `confidence >= 70%` $\rightarrow$ kondisi optimal / aman.
  2. **Minor Degradation:** `severity_score < 55` (selain *Healthy*) $\rightarrow$ penurunan ringan, perlu pemantauan.
  3. **Maintenance Required:** `severity_score < 80` $\rightarrow$ degradasi sedang, jadwalkan pemeliharaan.
  4. **Critical:** `severity_score >= 80` $\rightarrow$ tingkat keparahan tinggi, perlu tindakan segera.
        """
    )
    sample_probs = np.zeros(num_classes)
    sample_probs[-1] = 0.85
    if num_classes > 1:
        sample_probs[0] = 0.15
    st_demo, sev_demo = fuzzy_maintenance_decision(sample_probs)
    st.caption(f"Contoh evaluasi cepat (`prob_vector` demo): Status = **{st_demo}**, Severity Score = **{sev_demo}/100**.")

# 7. Prediction / Simulation
with tabs[6]:
    st.subheader("Prediction / Simulation (Input Manual atau CSV $\rightarrow$ 1D-CNN $\rightarrow$ Fuzzy)")
    if "exp_artifacts" not in st.session_state or not st.session_state["exp_artifacts"]:
        st.info("Silakan jalankan minimal satu model di tab **8. Model Comparison** (atau sediakan artefak di folder `artifacts/`) agar model terlatih siap digunakan.")
    else:
        artifacts = st.session_state["exp_artifacts"]
        model_choice = st.selectbox("Pilih Model Terlatih", list(artifacts.keys()), index=len(artifacts) - 1, key="sim_model")
        entry = artifacts[model_choice]
        s_idx_model = entry["sensor_idx"]

        sim_mode = st.radio("Sumber Data Input", ["Input Manual (Slider Nilai Rata-Rata Kanal)", "Unggah File CSV (60 baris x N kanal)"], horizontal=True)

        X_input_raw = None
        if sim_mode.startswith("Input Manual"):
            st.caption("Atur nilai rata-rata sinyal (sebelum scaling) untuk setiap kanal sensor pada siklus 60 detik:")
            manual_vals = []
            cols_m = st.columns(3)
            for i, fname in enumerate(SENSOR_FILES):
                col_base = float(X[:, :, i].mean())
                col_min = float(X[:, :, i].min())
                col_max = float(X[:, :, i].max())
                val = cols_m[i % 3].number_input(
                    fname,
                    min_value=round(col_min, 3),
                    max_value=round(col_max, 3),
                    value=round(col_base, 3),
                    step=0.01,
                    key=f"man_{fname}",
                )
                manual_vals.append(val)
            X_input_raw = np.tile(np.array(manual_vals, dtype=np.float32), (1, 60, 1))
        else:
            uploaded_csv = st.file_uploader("Unggah CSV (60 baris = 60 detik, kolom sesuai nama sensor atau urutan 17 sensor)", type=["csv"])
            if uploaded_csv is not None:
                df_up = pd.read_csv(uploaded_csv)
                st.dataframe(df_up.head(10), width="stretch")
                if df_up.shape[0] == 60 and df_up.shape[1] >= 17:
                    if all(c in df_up.columns for c in SENSOR_FILES):
                        arr_up = df_up[SENSOR_FILES].to_numpy(dtype=np.float32)
                    else:
                        arr_up = df_up.iloc[:, :17].to_numpy(dtype=np.float32)
                    X_input_raw = arr_up[np.newaxis, :, :]
                else:
                    st.error("Format CSV harus memiliki 60 baris (60 detik) dan minimal 17 kolom sensor.")

        if X_input_raw is not None and st.button("Prediksi & Evaluasi Fuzzy", type="primary"):
            X_input_scaled = scaler.transform(X_input_raw.reshape(-1, 17)).reshape(X_input_raw.shape)
            X_input_sub = X_input_scaled[:, :, s_idx_model]
            prob_out = entry["model"].predict(X_input_sub, verbose=0)[0]
            pred_idx = int(np.argmax(prob_out))
            f_status, f_sev = fuzzy_maintenance_decision(prob_out)

            k1, k2, k3 = st.columns(3)
            k1.metric("Prediksi Kelas 1D-CNN", f"{classes_raw[pred_idx]}")
            k2.metric("Keputusan Fuzzy", f_status)
            k3.metric("Severity Score", f"{f_sev} / 100")

            df_p = pd.DataFrame({
                "Kelas": [str(c) for c in classes_raw],
                "Probabilitas Softmax": np.round(prob_out, 4),
            }).set_index("Kelas")
            st.bar_chart(df_p)

# 8. Model Comparison
with tabs[7]:
    st.subheader("Model Comparison (Baseline vs GA+NN vs PSO+NN vs GA+PSO+NN + Fuzzy)")
    if st.button("Jalankan Semua Eksperimen Model", type="primary", key="btn_run_all"):
        es = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        results_summary = []
        artifacts = {}
        nn_histories = {}

        with st.spinner("Melatih Model A (Baseline 1D-CNN)..."):
            model_a = build_1d_cnn((60, 17), num_classes)
            hist_a = model_a.fit(
                X_train_s, y_train,
                validation_data=(X_val_s, y_val),
                epochs=epochs_cnn, batch_size=batch_size, callbacks=[es], verbose=0,
            )
            nn_histories["Model A (Baseline 1D-CNN)"] = pd.DataFrame(hist_a.history)
            prob_a = model_a.predict(X_test_s, verbose=0)
            results_summary.append({"Model": "A. Baseline 1D-CNN", **evaluate_predictions(y_test, prob_a, num_classes)})
            artifacts["Model A (Baseline)"] = {"model": model_a, "prob": prob_a, "sensor_idx": np.arange(17)}

        if run_ga:
            with st.spinner("Menjalankan GA untuk seleksi kanal & melatih Model B..."):
                selected_idx, ga_best_fit, ga_hist = run_ga_with_history(
                    X_train_s, y_train, X_val_s, y_val, num_classes,
                    pop_size=int(ga_pop), generations=int(ga_gen),
                )
                st.session_state["ga_hist"] = ga_hist
                st.session_state["ga_best_fit"] = ga_best_fit
                st.session_state["selected_sensors"] = [SENSOR_FILES[i] for i in selected_idx]

                model_b = build_1d_cnn((60, len(selected_idx)), num_classes)
                hist_b = model_b.fit(
                    X_train_s[:, :, selected_idx], y_train,
                    validation_data=(X_val_s[:, :, selected_idx], y_val),
                    epochs=epochs_cnn, batch_size=batch_size, callbacks=[es], verbose=0,
                )
                nn_histories["Model B (GA + 1D-CNN)"] = pd.DataFrame(hist_b.history)
                prob_b = model_b.predict(X_test_s[:, :, selected_idx], verbose=0)
                results_summary.append({"Model": "B. GA + 1D-CNN", **evaluate_predictions(y_test, prob_b, num_classes)})
                artifacts["Model B (GA + NN)"] = {"model": model_b, "prob": prob_b, "sensor_idx": selected_idx}
        else:
            selected_idx = np.arange(17)

        if run_pso:
            with st.spinner("Menjalankan PSO untuk tuning hyperparameter & melatih Model C..."):
                best_hp_all, pso_best_sc, pso_hist = run_pso_with_history(
                    X_train_s, y_train, X_val_s, y_val, num_classes,
                    n_particles=int(pso_particles), iterations=int(pso_iters),
                )
                st.session_state["pso_hist"] = pso_hist
                st.session_state["pso_best_score"] = pso_best_sc
                st.session_state["best_hp_display"] = best_hp_all

                model_c = build_1d_cnn((60, 17), num_classes, **best_hp_all)
                hist_c = model_c.fit(
                    X_train_s, y_train,
                    validation_data=(X_val_s, y_val),
                    epochs=epochs_cnn, batch_size=batch_size, callbacks=[es], verbose=0,
                )
                nn_histories["Model C (PSO + 1D-CNN)"] = pd.DataFrame(hist_c.history)
                prob_c = model_c.predict(X_test_s, verbose=0)
                results_summary.append({"Model": "C. PSO + 1D-CNN", **evaluate_predictions(y_test, prob_c, num_classes)})
                artifacts["Model C (PSO + NN)"] = {"model": model_c, "prob": prob_c, "sensor_idx": np.arange(17), "hp": best_hp_all}

        if run_ga and run_pso:
            with st.spinner("Menjalankan PSO pada fitur GA & melatih Model D & E..."):
                best_hp_ga, pso_ga_sc, pso_ga_hist = run_pso_with_history(
                    X_train_s[:, :, selected_idx], y_train,
                    X_val_s[:, :, selected_idx], y_val, num_classes,
                    n_particles=int(pso_particles), iterations=int(pso_iters),
                )
                st.session_state["pso_hist"] = pso_ga_hist
                st.session_state["pso_best_score"] = pso_ga_sc
                st.session_state["best_hp_display"] = best_hp_ga

                model_d = build_1d_cnn((60, len(selected_idx)), num_classes, **best_hp_ga)
                hist_d = model_d.fit(
                    X_train_s[:, :, selected_idx], y_train,
                    validation_data=(X_val_s[:, :, selected_idx], y_val),
                    epochs=epochs_cnn, batch_size=batch_size, callbacks=[es], verbose=0,
                )
                nn_histories["Model D (GA + PSO + 1D-CNN)"] = pd.DataFrame(hist_d.history)
                prob_d = model_d.predict(X_test_s[:, :, selected_idx], verbose=0)
                res_d = evaluate_predictions(y_test, prob_d, num_classes)
                results_summary.append({"Model": "D. GA + PSO + 1D-CNN", **res_d})
                results_summary.append({"Model": "E. GA + PSO + 1D-CNN + Fuzzy", **res_d})
                artifacts["Model D (GA + PSO + NN)"] = {"model": model_d, "prob": prob_d, "sensor_idx": selected_idx, "hp": best_hp_ga}
                artifacts["Model E (GA + PSO + NN + Fuzzy)"] = {"model": model_d, "prob": prob_d, "sensor_idx": selected_idx, "hp": best_hp_ga}

        st.session_state["exp_results"] = pd.DataFrame(results_summary)
        st.session_state["exp_artifacts"] = artifacts
        st.session_state["nn_histories"] = nn_histories

    if "exp_results" in st.session_state:
        st.dataframe(st.session_state["exp_results"], width="stretch", hide_index=True)
        df_plot = st.session_state["exp_results"].set_index("Model")
        num_cols = [c for c in df_plot.columns if df_plot[c].dtype in [np.float64, np.float32, int, float]]
        if num_cols:
            st.bar_chart(df_plot[num_cols])