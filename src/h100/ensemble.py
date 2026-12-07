"""Ensemble final des runs (LLM + audio), tous les choix faits sur dev avec validation croisée.

Règles (leçons du v2) :
  - les runs « effondrés » (mêmes probabilités pour tous les exemples) sont écartés ;
  - stratégies candidates : moyenne uniforme des membres forts, moyenne pondérée (poids appris sur dev),
    chacune avec ou sans biais par classe ; la stratégie retenue est celle qui a le meilleur wF1 en
    validation croisée à 5 plis sur dev (plis coupés par dialogue), puis elle est réajustée sur tout dev ;
  - le test n'est lu qu'à la fin ; intervalle de confiance à 95 % par bootstrap.
Usage : python ensemble.py --runs prior_runs/* runs/* --out final
"""
import os, sys, json, glob, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
COLS = [f'p_{l}' for l in LABELS]
N = {'dev': 1109, 'test': 2610}


def wf1(y, p): return f1_score(y, p, average='weighted')
def mf1(y, p): return f1_score(y, p, average='macro', labels=range(7), zero_division=0)


def load(dirs):
    runs, ref = {}, None
    for d in dirs:
        name = os.path.basename(os.path.normpath(d))
        if not all(os.path.exists(f'{d}/preds_{s}.csv') for s in N):
            continue
        P = {s: pd.read_csv(f'{d}/preds_{s}.csv') for s in N}
        if any(len(P[s]) != N[s] for s in N):
            print(f'écarté (incomplet) : {name}'); continue
        if ref is None:
            ref = P
        same = all((P[s]['label'].values == ref[s]['label'].values).all() for s in N)
        if same and 'did' in P['dev'] and 'did' in ref['dev']:
            same = all((P[s][['did', 'uid']].values == ref[s][['did', 'uid']].values).all() for s in N)
        if not same:
            print(f'écarté (ordre des exemples différent) : {name}'); continue
        L = {s: np.log(np.clip(P[s][COLS].values, 1e-9, 1)) for s in N}
        spread = np.exp(L['dev']).std(0).max()
        if spread < 0.02 or len(np.unique(L['dev'].argmax(1))) == 1:
            print(f'écarté (effondré : écart-type des probabilités {spread:.4f}) : {name}'); continue
        runs[name] = L
    y = {s: ref[s]['label'].values for s in N}
    return runs, y, ref['dev']['did'].values if 'did' in ref['dev'] else np.arange(N['dev'])


def tune_bias(Ld, yd, grid=np.arange(-1.0, 1.01, 0.1), passes=2):
    b = np.zeros(7); best = wf1(yd, Ld.argmax(1))
    for _ in range(passes):
        for c in range(1, 7):
            for v in grid:
                bb = b.copy(); bb[c] = v
                s = wf1(yd, (Ld + bb).argmax(1))
                if s > best + 1e-9:
                    best, b = s, bb
    return b


def fit_weights(Ls, yd, grid=(0, 0.5, 1, 1.5, 2, 3), passes=2):
    """poids par membre (coordonnées successives), initialisés à 1 sur les membres forts."""
    k = len(Ls)
    single = [wf1(yd, L.argmax(1)) for L in Ls]
    w = np.array([1.0 if s >= max(single) - 0.03 else 0.0 for s in single])
    def score(w_): return wf1(yd, np.tensordot(w_ / max(w_.sum(), 1e-9), np.stack(Ls), 1).argmax(1)) if w_.sum() else 0
    best = score(w)
    for _ in range(passes):
        for i in range(k):
            for v in grid:
                ww = w.copy(); ww[i] = v
                s = score(ww)
                if s > best + 1e-9:
                    best, w = s, ww
    return w / w.sum()


def strategy(name, Ls_dev, yd):
    """renvoie une fonction (liste de log-probas) -> log-probas combinées, ajustée sur (Ls_dev, yd)."""
    single = [wf1(yd, L.argmax(1)) for L in Ls_dev]
    if name.startswith('uniforme'):
        w = np.array([1.0 if s >= max(single) - 0.03 else 0.0 for s in single]); w /= w.sum()
    else:
        w = fit_weights(Ls_dev, yd)
    comb = lambda Ls: np.tensordot(w, np.stack(Ls), 1)
    b = tune_bias(comb(Ls_dev), yd) if name.endswith('+ biais') else np.zeros(7)
    return (lambda Ls: comb(Ls) + b), w, b


def cv_score(name, Ls_dev, yd, did, k=5, seed=0):
    dl = np.unique(did); rs = np.random.RandomState(seed); rs.shuffle(dl)
    folds = np.array_split(dl, k)
    pred = np.zeros(len(yd), dtype=int)
    for f in folds:
        te = np.isin(did, f); tr = ~te
        fn, _, _ = strategy(name, [L[tr] for L in Ls_dev], yd[tr])
        pred[te] = fn([L[te] for L in Ls_dev]).argmax(1)
    return wf1(yd, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', default='final')
    a = ap.parse_args()
    dirs = sorted({d for pat in a.runs for d in glob.glob(pat) if os.path.isdir(d)})
    runs, y, did = load(dirs)
    names = list(runs)
    print('membres retenus :', names)
    Ld = [runs[n]['dev'] for n in names]; Lt = [runs[n]['test'] for n in names]

    rows = []
    def row(nm, ld, lt, cv=np.nan):
        pt = lt.argmax(1)
        rows.append({'système': nm, 'dev wF1': 100 * wf1(y['dev'], ld.argmax(1)), 'CV dev wF1': 100 * cv,
                     'Accuracy': 100 * accuracy_score(y['test'], pt), 'wF1': 100 * wf1(y['test'], pt),
                     'mF1': 100 * mf1(y['test'], pt)})
    for n in names:
        row(n, runs[n]['dev'], runs[n]['test'])

    strategies = ['uniforme', 'uniforme + biais', 'pondéré', 'pondéré + biais'] if len(names) > 1 else ['uniforme', 'uniforme + biais']
    cv = {s: cv_score(s, Ld, y['dev'], did) for s in strategies}
    fits = {}
    for s in strategies:
        fn, w, b = strategy(s, Ld, y['dev'])
        fits[s] = (fn, w, b)
        row(f'Ensemble {s}', fn(Ld), fn(Lt), cv[s])
    best = max(strategies, key=lambda s: cv[s])
    fn, w, b = fits[best]
    Pt = fn(Lt).argmax(1)
    row(f'FINAL = {best} (meilleur en CV)', fn(Ld), fn(Lt), cv[best])

    rs = np.random.RandomState(0)                        # IC bootstrap 95 % du wF1 test
    bs = [wf1(y['test'][i], Pt[i]) for i in (rs.randint(0, N['test'], N['test']) for _ in range(1000))]
    lo, hi = np.percentile(bs, [2.5, 97.5]) * 100

    res = pd.DataFrame(rows).set_index('système')
    res.loc['Article, texte seul (tableau 7)'] = [np.nan, np.nan, 69.9, 69.3, 54.6]
    res.loc['Article, texte + vidéo, graine 42'] = [np.nan, np.nan, 71.1, 70.7, 58.7]
    pd.set_option('display.width', 200)
    print(res.round(1).to_string())
    print(f'\nFINAL : wF1 test {100 * wf1(y["test"], Pt):.1f} (IC 95 % bootstrap [{lo:.1f} ; {hi:.1f}])')
    print('poids :', {n: round(float(x), 3) for n, x in zip(names, w) if x > 0}, '| biais :', np.round(b, 1).tolist())

    os.makedirs(a.out, exist_ok=True)
    res.round(2).to_csv(f'{a.out}/table.csv')
    json.dump({'members': names, 'strategy': best, 'cv_dev_wf1': cv, 'weights': dict(zip(names, map(float, w))),
               'bias': dict(zip(LABELS, map(float, b))), 'test_wf1_ci95': [lo, hi],
               'table': res.round(2).reset_index().to_dict('records')},
              open(f'{a.out}/summary.json', 'w'), indent=2, default=float)
    pd.DataFrame({'label': y['test'], 'pred': Pt}).to_csv(f'{a.out}/preds_test_final.csv', index=False)


if __name__ == '__main__':
    main()
