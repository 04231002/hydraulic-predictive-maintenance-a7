# Hydraulic Predictive Maintenance (1D-CNN + GA + PSO + Fuzzy Logic)

**Kelompok 7A**
- Aditya Ananda Ricky Ujir
- Muhammad Arrauf Amin
- Samuel Hottua Simanullang

## Ringkasan Proyek
Sistem *predictive maintenance* untuk memantau kondisi komponen sistem hidrolik menggunakan dataset **UCI Condition Monitoring of Hydraulic Systems** (2.205 siklus kerja, durasi 60 detik per siklus, di-resample ke 1 Hz menjadi tensor `(2205, 60, 17)`). Fokus utama evaluasi berada pada **Hydraulic Accumulator** (4 kelas tekanan: `130`, `115`, `100`, `90`), serta mendukung target lain pada `profile.txt` (*Cooler Condition*, *Valve Condition*, *Internal Pump Leakage*).

## Arsitektur Hybrid (Model A–E)
1. **Preprocessing**: *Block-averaging* ke 1 Hz `(2205, 60, 17)`, *Stratified Split* (`70%` train, `15%` validation, `15%` test), dan standarisasi Z-score (`StandardScaler`) berbasis data latih.
2. **Model A (Baseline 1D-CNN)**: Jaringan konvolusi 1D pada seluruh 17 kanal sensor.
3. **Model B (GA + 1D-CNN)**: *Genetic Algorithm* menyeleksi kanal sensor paling relevan sebelum pelatihan 1D-CNN.
4. **Model C (PSO + 1D-CNN)**: *Particle Swarm Optimization* mengoptimasi *hyperparameter* (`filters1`, `filters2`, `kernel_size`, `dense_units`, `dropout_rate`, dan *learning rate*).
5. **Model D (GA + PSO + 1D-CNN)**: Menggabungkan seleksi kanal sensor GA dan optimasi *hyperparameter* PSO.
6. **Model E (GA + PSO + 1D-CNN + Fuzzy Logic)**: Menambahkan lapisan *Fuzzy Inference* untuk menghitung *Severity Score* (`0–100`) dan menetapkan status tindakan (*Healthy*, *Minor Degradation*, *Maintenance Required*, *Critical*).

## Cara Menjalankan Secara Lokal
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_hydraulic_1dcnn.py
streamlit run app.py
