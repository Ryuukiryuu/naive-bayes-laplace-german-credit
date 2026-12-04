"""Eksperimen: pengaruh Laplace smoothing (alpha=0 vs 1) pada Naive Bayes kategorikal, German Credit.
Jalankan:  python eksperimen_nb_laplace.py                (unduh otomatis via ucimlrepo)
           python eksperimen_nb_laplace.py --csv german.data  (file lokal UCI, spasi-delimited)
Dependensi: pip install numpy pandas scipy scikit-learn statsmodels ucimlrepo
"""
import argparse, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests

SEED, N_SPLITS, N_REPEATS = 42, 10, 10
BINS, ALPHAS = (3, 5, 10), (0.0, 1.0)
CONT = ["A2", "A5", "A13"]                      # durasi, jumlah kredit, usia -> kuantil
METRICS = ["akurasi", "presisi", "recall", "f1", "spesifisitas"]

def load(csv=None):
    if csv:
        df = pd.read_csv(csv, sep=r"\s+", header=None)
        df.columns = [f"A{i}" for i in range(1, 21)] + ["y"]
    else:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=144)
        df = d.data.features.copy(); df.columns = [f"A{i}" for i in range(1, 21)]
        df["y"] = d.data.targets.iloc[:, 0].values
    y = (df.pop("y").values == 1).astype(int)   # 1 = layak (positif), 0 = tidak layak
    return df, y

def encode_domain(df):
    """Kode kategori dari domain seluruh data (tanpa label). Atribut kontinu dibiarkan numerik."""
    cols, ks = {}, {}
    for c in df.columns:
        if c in CONT: cols[c] = df[c].astype(float).values
        else:
            codes, uniq = pd.factorize(df[c], sort=True); cols[c] = codes; ks[c] = len(uniq)
    return cols, ks

def build_X(cols, ks, tr, te, b):
    Xtr, Xte, K = [], [], []
    for c, v in cols.items():
        if c in CONT:
            edges = np.unique(np.quantile(v[tr], np.linspace(0, 1, b + 1)[1:-1]))
            Xtr.append(np.searchsorted(edges, v[tr], side="right"))
            Xte.append(np.searchsorted(edges, v[te], side="right")); K.append(len(edges) + 1)
        else:
            Xtr.append(v[tr]); Xte.append(v[te]); K.append(ks[c])
    return np.column_stack(Xtr), np.column_stack(Xte), K

def fit_counts(X, y, K):
    nH = np.array([(y == h).sum() for h in (0, 1)])
    cnt = [np.array([np.bincount(X[y == h, j], minlength=K[j]) for h in (0, 1)]) for j in range(X.shape[1])]
    return nH, cnt

def predict(Xte, nH, cnt, K, alpha):
    logp = np.log(nH / nH.sum())[None, :].repeat(len(Xte), 0)           # prior tidak dihaluskan
    with np.errstate(divide="ignore"):
        for j in range(Xte.shape[1]):
            p = (cnt[j] + alpha) / (nH[:, None] + alpha * K[j])          # (kelas, kategori), Pers. (2)
            logp += np.log(p[:, Xte[:, j]]).T                            # peluang 0 -> -inf
    both_inf = np.isinf(logp).all(axis=1)
    pred = logp.argmax(axis=1)
    pred[both_inf] = int(nH.argmax())                                    # fallback kelas mayoritas
    return pred, int(both_inf.sum())

def metrics(y, p):
    tp = ((y == 1) & (p == 1)).sum(); tn = ((y == 0) & (p == 0)).sum()
    fp = ((y == 0) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
    d = lambda a, b: a / b if b else 0.0
    pr, rc = d(tp, tp + fp), d(tp, tp + fn)
    return dict(akurasi=(tp + tn) / len(y), presisi=pr, recall=rc, f1=d(2 * pr * rc, pr + rc), spesifisitas=d(tn, tn + fp))

def main(csv):
    df, y = load(csv); cols, ks = encode_domain(df)
    print(f"Data: {len(y)} | layak={y.sum()} tidak layak={(1-y).sum()} | baseline akurasi={y.mean():.3f}")
    rows = []
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        rep, fold = divmod(i, N_SPLITS)
        for b in BINS:
            Xtr, Xte, K = build_X(cols, ks, tr, te, b)
            nH, cnt = fit_counts(Xtr, y[tr], K)
            zero_cells = sum(int((c == 0).sum()) for c in cnt)
            has_zero = np.zeros(len(te), bool)
            for j in range(Xte.shape[1]): has_zero |= (cnt[j][:, Xte[:, j]] == 0).any(axis=0)
            for a in ALPHAS:
                pred, n_inf = predict(Xte, nH, cnt, K, a)
                rows.append(dict(repeat=rep, fold=fold, b=b, alpha=a, **metrics(y[te], pred),
                                 sel_nol=zero_cells, pct_uji_sel_nol=100 * has_zero.mean(), kedua_kelas_nol=n_inf))
    R = pd.DataFrame(rows); R.to_csv("hasil_detail.csv", index=False)
    S = R.groupby(["b", "alpha"])[METRICS + ["sel_nol", "pct_uji_sel_nol", "kedua_kelas_nol"]].agg(["mean", "std"])
    S.to_csv("ringkasan.csv"); print(S.round(4).to_string())
    out = []
    for b in BINS:
        for m in METRICS[:4]:                                              # 4 metrik x 3 b = 12 uji
            g = R[R.b == b].groupby(["repeat", "alpha"])[m].mean().unstack()
            d = g[1.0] - g[0.0]
            try: p = wilcoxon(g[0.0], g[1.0], alternative="two-sided").pvalue
            except ValueError: p = 1.0                                     # semua selisih nol
            out.append(dict(b=b, metrik=m, mean_a0=g[0.0].mean(), mean_a1=g[1.0].mean(),
                            selisih=d.mean(), sd_selisih=d.std(), n_efektif=int((d != 0).sum()), p=p))
    W = pd.DataFrame(out); W["p_holm"] = multipletests(W.p, method="holm")[1]; W["signifikan"] = W.p_holm < 0.05
    W.to_csv("uji_wilcoxon.csv", index=False); print(W.round(4).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); main(ap.parse_args().csv)