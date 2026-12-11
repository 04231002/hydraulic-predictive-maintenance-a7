"""Satu file. Training: python a7.py [--quick]   Dashboard: streamlit run a7.py"""
import pickle, glob, pandas as pd, streamlit as st
from streamlit.runtime import exists
import numpy as np
f = np.interp
Y = np.linspace(0, 100, 501)
OUT = {"Healthy": f(Y,[10,35],[1,0]), "Minor Degradation": f(Y,[15,30,50,65],[0,1,1,0]),
       "Maintenance Required": f(Y,[50,65,70,85],[0,1,1,0]), "Critical": f(Y,[65,90],[0,1])}
RULES = ["Severity rendah & confidence tinggi -> Healthy",
         "Severity rendah & confidence rendah -> Minor", "Severity sedang -> Minor",
         "Severity tinggi -> Maintenance", "Severity sangat tinggi -> Critical"]

def severity_sets(s):
    return (f(s,[15,35],[1,0]), f(s,[15,35,45,65],[0,1,1,0]),
            f(s,[45,65,70,90],[0,1,1,0]), f(s,[70,90],[0,1]))

def decide(prob):
    """Mamdani (min-max) + centroid. Kelas 0 harus berarti sehat."""
    s = float(np.dot(prob, np.linspace(0, 100, len(prob))))
    c = float(np.max(prob) * 100)
    lo = f(c,[50,80],[1,0]); hi = 1 - lo
    h, m, r, k = severity_sets(s)
    strength = [min(h,hi), max(min(h,lo), m), r, k]
    agg = np.max([np.minimum(w, mf) for w, mf in zip(strength, OUT.values())], axis=0)
    score = float((Y*agg).sum() / agg.sum())
    label = list(OUT)[int(np.searchsorted([25,55,80], score, side="right"))]
    return label, round(score,2), round(s,2), round(c,2)

import argparse, os, pickle, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

SENSORS = "PS1 PS2 PS3 PS4 PS5 PS6 EPS1 FS1 FS2 TS1 TS2 TS3 TS4 VS1 CE CP SE".split()
# nama: (kolom profile.txt, nilai berurutan dari SEHAT ke PALING RUSAK)
TARGETS = {"cooler": (0,[100,20,3]), "valve": (1,[100,90,80,73]),
           "pump": (2,[0,1,2]), "accumulator": (3,[130,115,100,90])}

def load(d):
    if not os.path.exists(f"{d}/profile.txt"):
        import urllib.request, zipfile
        print("Dataset belum ada, mengunduh dari UCI...")
        url = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
        urllib.request.urlretrieve(url, "uci447.zip")
        zipfile.ZipFile("uci447.zip").extractall(d)
    X = np.stack([np.loadtxt(f"{d}/{s}.txt").reshape(2205,60,-1).mean(2) for s in SENSORS], -1)
    return X, np.loadtxt(f"{d}/profile.txt")

def build(shape, n, f1=64, f2=128, k=3, du=64, dr=0.3, lr=1e-3):
    from tensorflow.keras import layers, models, optimizers
    m = models.Sequential([layers.Input(shape),
        layers.Conv1D(f1,k,padding="same"), layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling1D(2),
        layers.Conv1D(f2,k,padding="same"), layers.BatchNormalization(), layers.ReLU(),
        layers.GlobalAveragePooling1D(), layers.Dense(du,activation="relu"), layers.Dropout(dr),
        layers.Dense(n,activation="softmax")])
    m.compile(optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def fit(D, idx, hp, epochs):
    import tensorflow as tf
    from tensorflow.keras import callbacks
    tf.keras.backend.clear_session()
    m = build((60,len(idx)), D["n"], **hp)
    es = callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    h = m.fit(D["Xtr"][:,:,idx], D["ytr"], validation_data=(D["Xva"][:,:,idx], D["yva"]),
              epochs=epochs, batch_size=32, callbacks=[es], verbose=0)
    return m, h.history

def val_acc(D, idx, hp, epochs):
    return max(fit(D, idx, hp, epochs)[1]["val_accuracy"])

def ga(D, rng, pop, gens, ep):
    cache, curve, best = {}, [], (-1, None)
    def score(c):
        key = tuple(c)
        if key not in cache:
            cache[key] = val_acc(D, np.flatnonzero(c), dict(f1=32,f2=64), ep) - 0.0015*c.sum()/17
        return cache[key]
    def fix(c):
        if c.sum() < 4: c[rng.choice(np.flatnonzero(c==0), 4-c.sum(), replace=False)] = 1
        return c
    P = [fix(rng.integers(0,2,17)) for _ in range(pop)]
    for _ in range(gens):
        s = [score(c) for c in P]
        i = int(np.argmax(s))
        if s[i] > best[0]: best = (s[i], P[i].copy())
        curve.append(best[0])
        pick = lambda: P[max(rng.choice(pop,3,replace=False), key=lambda j: s[j])]
        new = [best[1].copy()]                                   # elitisme
        while len(new) < pop:
            a, b = pick(), pick()
            child = a.copy()
            if rng.random() < 0.8:                               # single-point crossover
                p = rng.integers(1,16); child = np.r_[a[:p], b[p:]]
            if rng.random() < 0.2:
                j = rng.integers(17); child[j] ^= 1
            new.append(fix(child))
        P = new
    return {"fitness": best[0], "mask": best[1], "curve": curve}

def decode(p):
    r = lambda v: int(round(v/16)*16)
    return dict(f1=r(p[0]), f2=r(p[1]), k=[3,5,7][int(round(p[2]))], du=r(p[3]),
                dr=float(p[4]), lr=float(10**p[5]))

def pso(D, idx, rng, n, its, ep):
    lb, ub = np.array([32,64,0,32,.1,-4]), np.array([128,256,2,128,.5,-2])
    x = rng.uniform(lb,ub,(n,6)); v = np.zeros_like(x)
    pb, ps, g, gs, curve = x.copy(), np.full(n,-1.0), None, -1, []
    for _ in range(its):
        for i in range(n):
            s = val_acc(D, idx, decode(x[i]), ep)
            if s > ps[i]: ps[i], pb[i] = s, x[i].copy()
            if s > gs: gs, g = s, x[i].copy()
        curve.append(gs)
        v = 0.7*v + 1.4*rng.random((n,6))*(pb-x) + 1.4*rng.random((n,6))*(g-x)
        x = np.clip(x+v, lb, ub)
    return {"fitness": gs, "hp": decode(g), "curve": curve}

def evaluate(y, prob):
    labels = list(range(prob.shape[1]))
    pred = prob.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    n = prob.shape[1]
    t, e = y + 1.0, prob @ np.arange(1, n+1) - (y + 1.0)    # skala kelas 1..n (1 = sehat)
    err = {"MAE": np.abs(e).mean(), "MSE": (e**2).mean(), "RMSE": np.sqrt((e**2).mean()),
           "MAPE": (np.abs(e)/t).mean()*100}
    return {"Accuracy": accuracy_score(y,pred), "Precision": p, "Recall": r, "F1": f1, **err}, confusion_matrix(y,pred,labels=labels)

def run(name, X, prof, a):
    import tensorflow as tf
    col, order = TARGETS[name]
    y = np.array([order.index(int(v)) for v in prof[:,col]])
    ids = np.arange(len(y))
    if a.split == "chrono":
        tr, va, te = np.split(ids, [1543,1874])
    else:
        tr, tmp = train_test_split(ids, test_size=.3, stratify=y, random_state=42)
        va, te = train_test_split(tmp, test_size=.5, stratify=y[tmp], random_state=42)
    mu, sd = X[tr].mean((0,1)), X[tr].std((0,1)) + 1e-8
    Z = (X-mu)/sd
    D = dict(n=len(order), Xtr=Z[tr], ytr=y[tr], Xva=Z[va], yva=y[va])
    q = a.quick
    pop, gens, part, its, ep, final, runs = (4,2,2,2,1,2,2) if q else (10,10,8,6,8,50,a.runs)
    gas, pso_all, pso_ga = [], [], []
    for s in range(runs):
        tf.keras.utils.set_random_seed(s); rng = np.random.default_rng(s)
        gas.append(ga(D,rng,pop,gens,ep))
    bg = max(gas, key=lambda r: r["fitness"]); sel = np.flatnonzero(bg["mask"]); full = np.arange(17)
    for s in range(runs):
        tf.keras.utils.set_random_seed(s); rng = np.random.default_rng(s)
        pso_all.append(pso(D,full,rng,part,its,ep)); pso_ga.append(pso(D,sel,rng,part,its,ep))
    best = lambda L: max(L, key=lambda r: r["fitness"])
    configs = {"A. Baseline": (full,{}), "B. GA+NN": (sel,{}),
               "C. PSO+NN": (full,best(pso_all)["hp"]), "D. GA+PSO+NN": (sel,best(pso_ga)["hp"])}
    res = {}
    tf.keras.utils.set_random_seed(42)
    for label,(idx,hp) in configs.items():
        m, hist = fit(D, idx, hp, final)
        prob = m.predict(Z[te][:,:,idx], verbose=0)
        met, cm = evaluate(y[te], prob)
        res[label] = dict(metrics=met, cm=cm, history=hist, hp=hp, idx=idx)
    m.save(f"artifacts/{name}.keras")                            # model D
    stat = lambda L: dict(best=max(r["fitness"] for r in L), mean=np.mean([r["fitness"] for r in L]),
                          std=np.std([r["fitness"] for r in L]), curves=[r["curve"] for r in L])
    out = dict(order=order, results=res, mu=mu, sd=sd, idx=sel, mask=bg["mask"],
               ga=stat(gas), pso=stat(pso_ga), pso_full=stat(pso_all),
               X_test=X[te], y_test=y[te], fuzzy=[decide(p)[0] for p in prob],
               counts=np.bincount(y), missing=int(np.isnan(X).sum()),
               corr=np.corrcoef(X.mean(1).T))
    pickle.dump(out, open(f"artifacts/{name}.pkl","wb"))
    for k,v in res.items(): print(name, k, {m: round(float(x),4) for m,x in v["metrics"].items()})

def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_uci"); ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--split", choices=["stratified","chrono"], default="stratified")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS)); ap.add_argument("--quick", action="store_true")
    a = ap.parse_known_args()[0]      # aman di Colab/Jupyter
    os.makedirs("artifacts", exist_ok=True)
    X, prof = load(a.data)
    for t in a.targets: run(t, X, prof, a)

def error_dari_cm(cm):
    """MAE/MSE/RMSE/MAPE dari kelas prediksi (skala 1 = sehat), untuk artifacts lama."""
    cm = np.asarray(cm, float); i, j = np.indices(cm.shape); n = cm.sum()
    d = np.abs(i - j)
    return {"MAE": (cm*d).sum()/n, "MSE": (cm*d**2).sum()/n,
            "RMSE": np.sqrt((cm*d**2).sum()/n), "MAPE": (cm*d/(i+1)).sum()/n*100}

def ui():
    st.set_page_config(page_title="Hydraulic PdM A7", page_icon="🛢️", layout="wide")
    navy, amber = "#12355B", "#E8A317"
    html = f"""<style>
    .hero{{background:{navy};color:#fff;padding:24px 28px;border-radius:12px;border-bottom:6px solid {amber};margin-bottom:14px}}
    .hero h1{{color:#fff;margin:0;font-size:1.9rem;padding:0}} .hero p{{margin:6px 0 0}}
    [data-testid="stMetric"]{{border:1px solid #8884;border-left:5px solid {amber};border-radius:8px;padding:10px 14px}}
    .badge{{padding:18px;border-radius:10px;color:#fff;font-size:1.6rem;font-weight:700;text-align:center}}
    </style><div class="hero"><h1>Intelligent Hydraulic Predictive Maintenance</h1>
    <p>Kelompok A7: Muhammad Arrauf Amin, Samuel Hottua Simanullang, Aditya Ananda Ricky Ujir</p></div>"""
    st.markdown("".join(l.strip() for l in html.splitlines()), unsafe_allow_html=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob("artifacts/*.pkl"))
    if not names:
        st.error(f"Belum ada hasil training di {os.path.abspath('artifacts')}. Jalankan: python a7.py --quick --targets accumulator"); st.stop()
    name = st.sidebar.selectbox("Komponen", names, format_func=str.title)
    A = pickle.load(open(f"artifacts/{name}.pkl","rb"))
    cls, res = [str(v) for v in A["order"]], A["results"]
    lama = False
    for v in res.values():
        if "MAE" not in v["metrics"]:
            v["metrics"].update(error_dari_cm(v["cm"])); lama = True
    D = res["D. GA+PSO+NN"]
    st.sidebar.caption("Urutan kelas dari sehat ke rusak: " + ", ".join(cls))
    c = st.columns(4)
    c[0].metric("Akurasi (model D)", f"{D['metrics']['Accuracy']:.2%}")
    c[1].metric("F1 macro (model D)", f"{D['metrics']['F1']:.2%}")
    c[2].metric("Sensor terpilih GA", f"{len(A['idx'])} dari 17")
    c[3].metric("Siklus data uji", len(A["y_test"]))
    t = st.tabs(["Overview","Dataset","GA","PSO","1D-CNN","Fuzzy","Prediksi","Perbandingan"])
    with t[0]:
        st.subheader("Masalah")
        st.write("Perbaikan setelah rusak menyebabkan downtime, sedangkan penggantian berkala membuang komponen yang masih layak. Sistem ini memperkirakan kondisi komponen dari data sensor.")
        st.subheader("Dataset")
        st.write("UCI 447, Condition Monitoring of Hydraulic Systems: 2205 siklus 60 detik, 17 kanal sensor.")
        st.subheader("Arsitektur hybrid")
        st.graphviz_chart('digraph{rankdir=LR;node[shape=box,style="rounded,filled",fillcolor="#E8A317"];Dataset->Preprocessing->GA->PSO->"1D-CNN"->Fuzzy->Dashboard}')
    with t[1]:
        st.metric("Missing values", A["missing"])
        st.subheader("Distribusi target")
        st.bar_chart(pd.DataFrame({"jumlah": A["counts"]}, index=cls), color=amber)
        st.table(pd.DataFrame({"jumlah": A["counts"], "persen": np.round(100*A["counts"]/A["counts"].sum(),2)}, index=cls))
        st.subheader("Sinyal sensor per siklus")
        a, b = st.columns(2)
        sensor = a.selectbox("Sensor", SENSORS)
        cyc = b.slider("Siklus data uji", 0, len(A["X_test"])-1, 0, key="eda")
        st.line_chart(pd.DataFrame({sensor: A["X_test"][cyc,:,SENSORS.index(sensor)]}))
        st.caption(f"Kelas aktual: {cls[A['y_test'][cyc]]}")
        st.subheader("Statistik data uji")
        st.dataframe(pd.DataFrame(A["X_test"].reshape(-1,17), columns=SENSORS).describe())
        st.subheader("Korelasi antar sensor")
        st.dataframe(pd.DataFrame(A["corr"],SENSORS,SENSORS).style.background_gradient(cmap="RdBu_r",vmin=-1,vmax=1).format("{:.2f}"))
    def opt(tab, key, info):
        with tab:
            s = A[key]; st.info(info)
            for col,k in zip(st.columns(3),["best","mean","std"]): col.metric(f"Fitness {k}", f"{s[k]:.4f}")
            st.subheader("Kurva konvergensi")
            st.line_chart(pd.DataFrame({f"run {i+1}": v for i,v in enumerate(s["curves"])}))
            st.dataframe(pd.DataFrame({f"run {i+1}": v for i,v in enumerate(s["curves"])}).rename_axis("langkah"))
    opt(t[2], "ga", "Kromosom 17 bit, populasi 10, 10 generasi, tournament 3, crossover 0.8, mutasi 0.2. Fitness = akurasi validasi - 0.0015 x (sensor/17).")
    with t[2]:
        st.subheader("Kromosom terbaik")
        st.dataframe(pd.DataFrame([A["mask"]], columns=SENSORS, index=["bit"]))
    opt(t[3], "pso", "8 partikel, 6 iterasi, w=0.7, c1=c2=1.4. Ruang cari: filter 32-128 dan 64-256, kernel 3/5/7, dense 32-128, dropout 0.1-0.5, learning rate 0.0001 sampai 0.01.")
    with t[3]:
        st.subheader("Ruang pencarian")
        st.table(pd.DataFrame([["filters1","32","128"],["filters2","64","256"],["kernel_size","3","7 (3,5,7)"],["dense_units","32","128"],["dropout","0.1","0.5"],["learning rate","0.0001","0.01"]], columns=["parameter","bawah","atas"]))
        st.subheader("Hyperparameter terbaik")
        st.table(pd.DataFrame({"nilai": {k: str(v) for k,v in D["hp"].items()}}))
    with t[4]:
        r = res[st.selectbox("Model", list(res))]
        st.write("Conv1D, BatchNorm, ReLU, MaxPool, Conv1D, BatchNorm, ReLU, GlobalAveragePooling, Dense, Dropout, Softmax")
        base = dict(f1=64,f2=128,k=3,du=64,dr=0.3,lr=0.001)
        st.table(pd.DataFrame({"nilai": {k: str(v) for k,v in {**base, **r["hp"]}.items()}}))
        items = list(r["metrics"].items())
        for row in (items[:4], items[4:]):
            if row:
                for col,(k,v) in zip(st.columns(4), row):
                    col.metric(k, f"{v:.4f}" if k in ("MAE","MSE","RMSE") else f"{v:.2f}%" if k=="MAPE" else f"{v:.2%}")
        h = pd.DataFrame(r["history"]); a, b = st.columns(2)
        a.write("Loss"); a.line_chart(h[["loss","val_loss"]])
        b.write("Akurasi"); b.line_chart(h[["accuracy","val_accuracy"]])
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(r["cm"], [f"aktual {x}" for x in cls], [f"prediksi {x}" for x in cls]).style.background_gradient(cmap="Blues"))
    with t[5]:
        x = np.linspace(0,100,501)
        a, b = st.columns(2)
        a.write("Input: severity"); a.line_chart(pd.DataFrame(dict(zip(["rendah","sedang","tinggi","sangat tinggi"], severity_sets(x))), index=x))
        hi = 1 - np.interp(x,[50,80],[1,0])
        b.write("Input: confidence"); b.line_chart(pd.DataFrame({"rendah":1-hi,"tinggi":hi}, index=x))
        st.write("Output: prioritas maintenance"); st.line_chart(pd.DataFrame(OUT, index=Y))
        st.table(pd.DataFrame({"Rule": RULES}))
    with t[6]:
        mode = st.radio("Sumber input", ["Siklus data uji","Input manual","Unggah CSV"], horizontal=True)
        if mode == "Siklus data uji":
            x = A["X_test"][st.slider("Indeks siklus", 0, len(A["X_test"])-1, 0)]
        elif mode == "Input manual":
            st.caption("Nilai rata-rata tiap sensor, dianggap konstan 60 detik. Hanya untuk simulasi, bentuk sinyal asli tidak terwakili.")
            avg, cols = A["X_test"].mean((0,1)), st.columns(3)
            vals = [cols[j%3].number_input(n, value=float(avg[j]), format="%.3f", key=f"{name}_{n}") for j,n in enumerate(SENSORS)]
            x = np.tile(vals, (60,1))
        else:
            up = st.file_uploader("CSV 60 baris, 17 kolom sensor dengan header", type="csv")
            if up is None: x = None
            else:
                df = pd.read_csv(up)
                if set(SENSORS) <= set(df.columns) and len(df)==60: x = df[SENSORS].to_numpy(float)
                else: x = None; st.error("CSV harus 60 baris dengan kolom: "+", ".join(SENSORS))
        if x is not None:
            st.line_chart(pd.DataFrame(x,columns=SENSORS)[st.multiselect("Sensor",SENSORS,["PS1","FS1","TS1"])])
        if x is not None and st.button("Prediksi kondisi", type="primary"):
            import tensorflow as tf
            model = tf.keras.models.load_model(f"artifacts/{name}.keras")
            prob = model.predict(((x-A["mu"])/A["sd"])[None][:,:,A["idx"]], verbose=0)[0]
            label, score, sev, conf = decide(prob)
            color = {"Healthy":"#1B7F4B","Minor Degradation":"#9A6B00","Maintenance Required":"#C2540A","Critical":"#B3261E"}[label]
            st.markdown(f'<div class="badge" style="background:{color}">{label}</div>', unsafe_allow_html=True)
            for col,(k,v) in zip(st.columns(3), [("Skor fuzzy",score),("Severity",sev),("Confidence (%)",conf)]): col.metric(k,v)
            st.bar_chart(pd.DataFrame({"probabilitas": prob}, index=cls), color=amber)
    with t[7]:
        tbl = pd.DataFrame({k:v["metrics"] for k,v in res.items()}).T
        score = ["Accuracy","Precision","Recall","F1"]
        st.subheader("Nilai desimal (0 sampai 1) dan metrik error")
        full = tbl.copy()
        full.insert(0, "Prediksi benar", [f"{int(np.trace(v['cm']))} dari {int(np.sum(v['cm']))}" for v in res.values()])
        full.loc["E. GA+PSO+NN+Fuzzy"] = full.loc["D. GA+PSO+NN"]
        st.dataframe(full.style.format("{:.4f}", subset=list(tbl.columns)))
        st.subheader("Dalam persen")
        st.dataframe(tbl[score].style.highlight_max(color="#E8A31766").format("{:.2%}"))
        st.bar_chart(tbl[score], stack=False)
        if "MAE" in tbl:
            st.subheader("Metrik error (makin kecil makin baik)")
            st.caption("Dihitung dari kelas prediksi (artifacts lama)." if lama else "Dihitung dari nilai harapan kelas berdasarkan probabilitas softmax.")
            st.dataframe(tbl[["MAE","MSE","RMSE","MAPE"]].style.highlight_min(color="#E8A31766").format("{:.4f}"))
        st.subheader("Model E: model D + keputusan fuzzy")
        st.bar_chart(pd.Series(A["fuzzy"]).value_counts(), color=amber)

if __name__ == "__main__":
    if exists():
        ui()
    else:
        train()
