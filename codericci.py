import subprocess, sys, os, glob, zipfile, warnings

try:
    import wfdb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wfdb"])
    import wfdb

import numpy as np
import scipy.signal as sig
import scipy.stats as st
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

try:
    TRAPZ = np.trapezoid
except AttributeError:
    TRAPZ = np.trapz

# ==============================================================================
# ОФОРМЛЕНИЕ (Times New Roman, крупные шрифты, строгий стиль)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.linewidth": 1.2,       
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
})

ZIP_NAME = "paf-prediction-challenge-database-1.0.0.zip"
DATA_DIR = "./afpdb_data"

def prepare_data_dir():
    zip_candidates = [ZIP_NAME] if os.path.exists(ZIP_NAME) else glob.glob("*.zip")
    for zf_path in zip_candidates:
        if zipfile.is_zipfile(zf_path):
            print(f"Распаковка архива {zf_path}...", flush=True)
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(DATA_DIR)
            break
    for root, _, files in os.walk(DATA_DIR):
        if any(f.endswith(".hea") for f in files):
            return root
    for root, _, files in os.walk("./afpdb"):
        if any(f.endswith(".hea") for f in files):
            return root
    print("ZIP-архив не найден, загрузка записей p01-p50 из PhysioNet...", flush=True)
    wfdb.dl_database("afpdb", dl_dir=DATA_DIR, records=[f"p{i:02d}" for i in range(1, 51)])
    return DATA_DIR

# ==============================================================================
# ОБРАБОТКА СИГНАЛА
# ==============================================================================
def bp_filter(x, fs=128.0):
    b, a = sig.butter(3, (0.5 / (0.5 * fs), 40.0 / (0.5 * fs)), btype="band")
    return sig.filtfilt(b, a, x)

def znorm(x):
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 1e-12 else x - np.mean(x)

def add_awgn(x, snr_db=10.0, seed=1):
    rng = np.random.default_rng(seed)
    noise_std = np.sqrt(np.mean(x ** 2) / (10 ** (snr_db / 10.0)))
    return x + rng.normal(0, noise_std, len(x))

def detect_r_peaks(x, fs=128.0, clean_mode=True):
    b, a = sig.butter(2, (8.0 / (0.5 * fs), 25.0 / (0.5 * fs)), btype="band")
    yf = sig.filtfilt(b, a, x)
    sq = np.diff(yf, prepend=yf[0]) ** 2
    win = int(0.12 * fs)
    integ = np.convolve(sq, np.ones(win) / win, mode="same")
    thr = (0.45 if clean_mode else 0.25) * np.percentile(integ, 96)
    dist = int((0.35 if clean_mode else 0.22) * fs)
    peaks, _ = sig.find_peaks(integ, distance=dist, height=thr, prominence=thr * 0.5)
    return peaks

def compute_hrv(peaks, fs=128.0, filter_outliers=True):
    if len(peaks) < 10:
        return np.nan, np.nan, np.nan, np.array([])
    rr = np.diff(peaks) / fs * 1000.0
    if filter_outliers:
        med_rr = np.median(rr)
        valid = (rr > 0.4 * med_rr) & (rr < 1.8 * med_rr)
        rr = rr[valid] if np.sum(valid) > 10 else rr
    sdnn = float(np.std(rr, ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    t = np.cumsum(rr) / 1000.0
    t = t - t.min()
    if t.max() < 30.0:
        return sdnn, rmssd, np.nan, rr
    tu = np.arange(0, t.max(), 0.25)
    f, psd = sig.welch(sig.detrend(np.interp(tu, t, rr)), fs=4.0, nperseg=min(256, len(tu)))
    lf = TRAPZ(psd[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
    hf = TRAPZ(psd[(f >= 0.15) & (f <= 0.40)], f[(f >= 0.15) & (f <= 0.40)])
    return sdnn, rmssd, (float(lf / hf) if hf > 1e-12 else np.nan), rr

def extract_atrial(x, fs=128.0):
    p = detect_r_peaks(x, fs, clean_mode=True)
    pre, post = int(0.20 * fs), int(0.45 * fs)
    beats = [x[k - pre : k + post] for k in p if k - pre >= 0 and k + post < len(x)]
    if len(beats) < 3:
        return x.copy()
    tmpl, res = np.median(beats, axis=0), x.copy()
    for k in p:
        if k - pre >= 0 and k + post < len(x):
            res[k - pre : k + post] -= tmpl
    return res

# ==============================================================================
# ГРАФ ВИДИМОСТИ И КРИВИЗНА / ПОТОК РИЧЧИ
# ==============================================================================
def build_vg(ts, horizon=None):
    n = len(ts)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n - 1):
        jm = n if horizon is None else min(n, i + horizon + 1)
        sub = ts[i + 1 : jm]
        slopes = (sub - ts[i]) / np.arange(1, len(sub) + 1)
        cum_max = np.maximum.accumulate(slopes)
        vis_idx = np.flatnonzero(np.diff(cum_max, prepend=-np.inf) > 0)
        for offset in vis_idx:
            G.add_edge(i, i + 1 + int(offset), weight=1.0)
    return G

def ricci_curvature_fast(G, alpha=0.5, reg=0.08):
    if G.number_of_edges() == 0:
        return {}
    dist = dict(nx.all_pairs_dijkstra_path_length(G, cutoff=4.0, weight="weight"))
    nbrs = {node: list(G.neighbors(node)) for node in G.nodes()}
    curvs = {}
    for u, v in G.edges():
        duv = dist[u].get(v, G[u][v]["weight"])
        if duv <= 1e-12:
            curvs[(u, v)] = 0.0
            continue
        nu, nv = nbrs[u], nbrs[v]
        su, sv = [u] + nu, [v] + nv
        mu = np.array([alpha] + [(1.0 - alpha) / len(nu)] * len(nu))
        mv = np.array([alpha] + [(1.0 - alpha) / len(nv)] * len(nv))
        C = np.array([[dist[i].get(j, 4.0) for j in sv] for i in su])
        K = np.exp(-C / reg)
        uk, vk = np.ones_like(mu), np.ones_like(mv)
        for _ in range(25):
            uk = mu / (K @ vk + 1e-15)
            vk = mv / (K.T @ uk + 1e-15)
        curvs[(u, v)] = 1.0 - float(np.sum((uk[:, None] * K * vk[None, :]) * C)) / duv
    return curvs

def ricci_flow(G_in, eps=0.1, steps=5):
    G = G_in.copy()
    if G.number_of_edges() == 0:
        return (np.nan,) * 4
    for _ in range(steps):
        cs = ricci_curvature_fast(G)
        ws = []
        for (u, v), k in cs.items():
            wn = max(1e-4, G[u][v]["weight"] * (1.0 - eps * k))
            G[u][v]["weight"] = wn
            ws.append(wn)
        mw = np.mean(ws)
        for u, v in G.edges():
            G[u][v]["weight"] /= mw
    fc = np.array(list(ricci_curvature_fast(G).values()))
    fw = np.array([G[u][v]["weight"] for u, v in G.edges()])
    return (
        float(np.mean(fc)),
        float(np.min(fc)),
        float(np.mean(fc < 0) * 100.0),
        float(np.percentile(fw, 95) - np.percentile(fw, 5)),
    )

# ==============================================================================
# СТАТИСТИКА
# ==============================================================================
def clean_arr(arr):
    a = np.asarray(arr, dtype=float)
    return a[~np.isnan(a)]

def fmt_iqr(arr):
    c = clean_arr(arr)
    if c.size == 0:
        return "—"
    return f"{np.median(c):.3f} [{np.percentile(c, 25):.3f}; {np.percentile(c, 75):.3f}]"

def paired_wilcoxon(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = (~np.isnan(a)) & (~np.isnan(b))
    if np.sum(valid) < 5:
        return np.nan
    try:
        return float(st.wilcoxon(a[valid], b[valid]).pvalue)
    except ValueError:
        return np.nan

def get_stars(p):
    if p is None or np.isnan(p): return "ns"
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "ns"

def rel_shift_pct(a, b):
    ma = np.median(clean_arr(a)) if clean_arr(a).size else np.nan
    mb = np.median(clean_arr(b)) if clean_arr(b).size else np.nan
    if not np.isfinite(ma) or abs(ma) < 1e-12:
        return np.nan
    return (mb - ma) / ma * 100.0

# ==============================================================================
# ОСНОВНОЙ ЦИКЛ (25 парных записей)
# ==============================================================================
ddir = prepare_data_dir()
fs = 128.0
keys = [
    "k1", "km1", "pn1", "dw1",
    "k2", "km2", "pn2", "dw2",
    "krr", "pnrr", "dwrr",
    "kp", "dwp", "kpn",
    "sdnn", "rmssd", "lfhf", "rmssdn",
]
M = {g: {k: [] for k in keys} for g in ("N", "P")}
ex = {}
ex_noise = {}

print("Запуск расчета (25 пар записей p01-p50)...", flush=True)
for idx in range(1, 26):
    for g, nm in (("N", f"p{2 * idx - 1:02d}"), ("P", f"p{2 * idx:02d}")):
        ch1, ch2 = wfdb.rdrecord(os.path.join(ddir, nm)).p_signal.T
        s1, s2 = bp_filter(ch1, fs), bp_filter(ch2, fs)

        a25, b25 = int(25 * 60 * fs), int(25 * 60 * fs) + int(5 * fs)
        sg1, sg2 = znorm(s1[a25:b25:2]), znorm(s2[a25:b25:2])
        if nm in ("p01", "p02"):
            ex[nm] = (sg1, sg2)

        G1, G2 = build_vg(sg1, 64), build_vg(sg2, 64)
        for pf, iv in (("1", ricci_flow(G1)), ("2", ricci_flow(nx.compose(G1, G2)))):
            km, kmin, pneg, dw = iv
            M[g]["k" + pf].append(km)
            M[g]["km" + pf].append(kmin)
            M[g]["pn" + pf].append(pneg)
            M[g]["dw" + pf].append(dw)

        s5m = s1[int(25 * 60 * fs): int(30 * 60 * fs)]
        sd, rm, lh, rr = compute_hrv(detect_r_peaks(s5m, fs, clean_mode=True), fs, filter_outliers=True)
        M[g]["sdnn"].append(sd)
        M[g]["rmssd"].append(rm)
        M[g]["lfhf"].append(lh)
        
        ivr = ricci_flow(build_vg(znorm(rr))) if len(rr) > 10 else (np.nan,) * 4
        kr, _, pnr, dwr = ivr
        M[g]["krr"].append(kr)
        M[g]["pnrr"].append(pnr)
        M[g]["dwrr"].append(dwr)

        a29, b29 = int(29 * 60 * fs), int(29 * 60 * fs) + int(5 * fs)
        pr = extract_atrial(s1[a29 - int(2 * fs): b29 + int(2 * fs)], fs)
        ps = znorm(pr[int(2 * fs): int(2 * fs) + int(5 * fs): 4])
        kpm, _, _, dwpm = ricci_flow(build_vg(ps))
        M[g]["kp"].append(kpm)
        M[g]["dwp"].append(dwpm)

        s5m_noisy = add_awgn(s5m, 10.0, idx)
        _, rmn, _, _ = compute_hrv(
            detect_r_peaks(s5m_noisy, fs, clean_mode=False),
            fs,
            filter_outliers=False,
        )
        M[g]["rmssdn"].append(rmn)

        ps_noisy = znorm(add_awgn(ps, 10.0, idx))
        kpnm, _, _, _ = ricci_flow(build_vg(ps_noisy))
        M[g]["kpn"].append(kpnm)

        if nm in ("p01", "p02"):
            ex_noise[nm] = (ps.copy(), ps_noisy.copy())
        
        print(f"  {nm} [{g}] готово", flush=True)

# ==============================================================================
# ТАБЛИЦЫ
# ==============================================================================
rows_t1 = [
    ("__1-канальный VG ЭКГ (5 с)", None),
    ("<k>",                "k1"),
    ("k_min",              "km1"),
    ("P(k<0), %",          "pn1"),
    ("dw",                 "dw1"),
    ("__2-канальный VG ЭКГ (5 с)", None),
    ("<k>_2ch",            "k2"),
    ("k_min_2ch",          "km2"),
    ("P(k<0)_2ch, %",      "pn2"),
    ("dw_2ch",             "dw2"),
    ("__VG ряда RR (5 мин)", None),
    ("<k>_RR",             "krr"),
    ("P(k<0)_RR, %",       "pnrr"),
    ("dw_RR",              "dwrr"),
    ("__VG предсердного остатка (5 с)", None),
    ("<k>_P",              "kp"),
    ("dw_P",               "dwp"),
    ("__ВСР (5 мин)", None),
    ("SDNN, мс",           "sdnn"),
    ("RMSSD, мс",          "rmssd"),
    ("LF/HF",              "lfhf"),
]

rows_t2 = [
    ("<k>_P",     "kp",    "kpn"),
    ("RMSSD, мс", "rmssd", "rmssdn"),
]

def build_table1_rows():
    out = []
    for label, key in rows_t1:
        if key is None:
            out.append((label.replace("__", ""), "", "", ""))
            continue
        p = paired_wilcoxon(M["N"][key], M["P"][key])
        out.append((label, fmt_iqr(M["N"][key]), fmt_iqr(M["P"][key]), get_stars(p)))
    return out

def build_table2_rows():
    out = []
    for label, kc, kn in rows_t2:
        for g, gname in (("N", "Норма"), ("P", "Пред-ФП")):
            sh = rel_shift_pct(M[g][kc], M[g][kn])
            sh_s = "—" if not np.isfinite(sh) else f"{sh:+.1f}"
            out.append((label, gname, fmt_iqr(M[g][kc]), fmt_iqr(M[g][kn]), sh_s))
    return out

def print_table1():
    rows = build_table1_rows()
    print("\n" + "=" * 112)
    print("ТАБЛИЦА 1. Инварианты VG и ВСР: Med [Q1; Q3]. * p<0.05, ** p<0.01, *** p<0.001")
    print("=" * 112)
    print(f"{'Показатель':<34} | {'Норма (n=25)':<28} | {'Пред-ФП (n=25)':<28} | p")
    print("-" * 112)
    for label, a, b, p in rows:
        if a == "" and b == "" and p == "":
            print(f"\n{label}")
        else:
            print(f"{label:<34} | {a:<28} | {b:<28} | {p}")
    print("=" * 112)

def print_table2():
    rows = build_table2_rows()
    print("\n" + "=" * 112)
    print("ТАБЛИЦА 2. Устойчивость к AWGN (SNR = 10 дБ)")
    print("=" * 112)
    print(f"{'Показатель':<20} | {'Группа':<10} | {'Без шума':<26} | {'При шуме':<26} | Δ, %")
    print("-" * 112)
    for label, g, a, b, sh in rows:
        print(f"{label:<20} | {g:<10} | {a:<26} | {b:<26} | {sh}")
    print("=" * 112)

# ==============================================================================
# РИСУНКИ
# ==============================================================================
def add_stat_bracket(ax, x1, x2, y, h, p_val):
    if np.isnan(p_val) or p_val >= 0.05:
        return
    stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*"
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, c='black')
    ax.text((x1+x2)/2, y+h, f"{stars} (n=25)", ha='center', va='bottom', fontsize=12, fontweight='bold')

def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))

    # --- А ---
    ax = axes[0]
    if "p01" in ex and "p02" in ex:
        sg1_01, sg2_01 = ex["p01"]   # норма
        sg1_02, sg2_02 = ex["p02"]   # пред-ФП

        # Запись p02 (пред-ФП) — теперь ВНИЗУ
        ax.plot(sg1_02, color="black", lw=1.6, label="отв. 1")
        ax.plot(sg2_02 - 4.5, color="gray", lw=1.4, linestyle="--", label="отв. 2")
        ax.text(5, max(sg1_02) + 1.5, "p02 (пред-ФП)",
                fontsize=13, va="bottom", fontweight="bold")

        # Запись p01 (норма) — теперь СВЕРХУ
        off = 14.0
        ax.plot(sg1_01 + off, color="black", lw=1.6)
        ax.plot(sg2_01 + off - 4.5, color="gray", lw=1.4, linestyle="--")
        ax.text(5, max(sg1_01) + off + 1.5, "p01 (норма)",
                fontsize=13, va="bottom", fontweight="bold")

        # Пересчитываем пределы под новое расположение
        y_max_top = max(np.max(sg1_01) + off, np.max(sg2_01) + off - 4.5)
        y_min_bot = min(np.min(sg1_02), np.min(sg2_02) - 4.5)
        ax.set_ylim(y_min_bot - 1.5, y_max_top + 5.0)

    ax.set_title("А. Нормированные 5-с фрагменты ЭКГ", fontsize=14)
    ax.set_xlabel("Отсчёт (64 Гц)")
    ax.set_ylabel("Амплитуда, отн. ед.")
    ax.legend(loc="center right", frameon=False) 
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # --- Б ---
    ax = axes[1]
    data = [clean_arr(M["N"]["pn1"]), clean_arr(M["P"]["pn1"]),
            clean_arr(M["N"]["pn2"]), clean_arr(M["P"]["pn2"])]
    pos = [1, 2, 4, 5]
    
    bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.5),
                    medianprops=dict(color="black", linewidth=2.0),
                    whiskerprops=dict(color="black", linestyle="--", linewidth=1.5),
                    capprops=dict(color="black", linewidth=1.5))
    
    for i in [1, 3]:
        bp["boxes"][i].set_hatch("///")

    ax.set_xticks(pos)
    ax.set_xticklabels(["1-кан N", "1-кан P", "2-кан N", "2-кан P"], fontsize=12)
    ax.set_title("Б. Доля отрицательных рёбер", fontsize=14)
    ax.set_ylabel("P(k<0), %")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    p1 = paired_wilcoxon(M["N"]["pn1"], M["P"]["pn1"])
    p2 = paired_wilcoxon(M["N"]["pn2"], M["P"]["pn2"])
    
    y_max1 = max(np.max(data[0]), np.max(data[1]))
    add_stat_bracket(ax, 1, 2, y_max1 * 1.05, y_max1 * 0.05, p1)
    
    y_max2 = max(np.max(data[2]), np.max(data[3]))
    add_stat_bracket(ax, 4, 5, y_max2 * 1.05, y_max2 * 0.05, p2)

    ax.set_ylim(0, max(y_max1, y_max2) * 1.25)
    
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="black", label="Норма"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="Пред-ФП")
    ], loc="upper left", frameon=False)

    fig.tight_layout()
    return fig

def make_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # --- А ---
    ax = axes[0]
    nm = "p02" if "p02" in ex_noise else ("p01" if "p01" in ex_noise else None)
    if nm is not None:
        ps, ps_noisy = ex_noise[nm]
        t = np.arange(len(ps)) / 32.0
        ax.plot(t, ps + 3.0, color="black", lw=1.6, label="без шума")
        ax.plot(t, ps_noisy, color="gray", lw=1.4, linestyle="--", label="AWGN, SNR = 10 дБ")
        
        ax.set_ylim(-10, 12)
        ax.text(0.2, 10.5, f"{nm} (пред-ФП)", fontsize=13, va="top", fontweight="bold")
        ax.set_title("А. Предсердный остаток (29-я мин)", fontsize=14)
    else:
        ax.text(0.5, 0.5, "нет данных", ha="center", va="center")
        ax.set_title("А. Предсердный остаток", fontsize=14)
        
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Амплитуда, отн. ед.")
    ax.legend(loc="upper right", frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # --- Б ---
    ax = axes[1]
    sh_k = [rel_shift_pct(M[g]["kp"],    M[g]["kpn"])    for g in ("N", "P")]
    sh_r = [rel_shift_pct(M[g]["rmssd"], M[g]["rmssdn"]) for g in ("N", "P")]
    x = np.arange(2)
    w = 0.35
    
    b1 = ax.bar(x - w / 2, sh_k, w, label="<k>_P", 
                color="white", edgecolor="black", hatch="", linewidth=1.5)
    b2 = ax.bar(x + w / 2, sh_r, w, label="RMSSD", 
                color="white", edgecolor="black", hatch="///", linewidth=1.5)
    
    ax.axhline(0, color="black", lw=1.2)

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                ax.text(b.get_x() + b.get_width() / 2, h,
                        f"{h:+.1f}%", ha="center",
                        va="bottom" if h >= 0 else "top",
                        fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(["Норма\n(n=25)", "Пред-ФП\n(n=25)"], fontsize=12)
    ax.set_ylabel("Смещение медианы, %")
    ax.set_title("Б. Устойчивость к AWGN", fontsize=14)
    ax.legend(loc="upper left", frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    return fig

def make_table_figure(title, header, rows, figsize=(12.0, None)):
    n = len(rows)
    if figsize[1] is None:
        figsize = (figsize[0], 1.5 + 0.42 * n)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    is_section = [(r[0] != "" and all(c == "" for c in r[1:])) for r in rows]
    cell_text = [list(r) for r in rows]
    
    table = ax.table(cellText=cell_text, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12) 
    table.scale(1.0, 1.5)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(1.2) 
        if r == 0:
            cell.set_facecolor("#e0e0e0") 
            cell.set_text_props(weight="bold")
        elif 1 <= r <= n and is_section[r - 1]:
            cell.set_facecolor("#f5f5f5") 
            cell.set_text_props(weight="bold")

    ax.set_title(title, fontsize=14, pad=10)
    fig.tight_layout()
    return fig

# ==============================================================================
# ЗАПУСК И СОХРАНЕНИЕ
# ==============================================================================
print_table1()
print_table2()

fig1 = make_fig1()
fig2 = make_fig2()
fig_t1 = make_table_figure(
    "Таблица 1. Med [Q1; Q3] (* p<0.05, ** p<0.01, *** p<0.001)",
    ["Показатель", "Норма (n=25)", "Пред-ФП (n=25)", "p"],
    build_table1_rows(),
)
fig_t2 = make_table_figure(
    "Таблица 2. Устойчивость к AWGN (SNR = 10 дБ)",
    ["Показатель", "Группа", "Без шума", "При шуме", "Δ, %"],
    build_table2_rows(),
    figsize=(11.0, 3.0),
)

os.makedirs("figures", exist_ok=True)
fig1.savefig("figures/fig1.png",        dpi=600, bbox_inches="tight")
fig2.savefig("figures/fig2.png",        dpi=600, bbox_inches="tight")
fig_t1.savefig("figures/table1.png",    dpi=600, bbox_inches="tight")
fig_t2.savefig("figures/table2.png",    dpi=600, bbox_inches="tight")

print("\nГотово. Файлы сохранены в ./figures/")
plt.show()