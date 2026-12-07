"""Figures du rapport UniMER / MELD (run Qwen3.8-27B sur H200 + runs précédents).
Entrées : results/h200_qwen38 (run, analyse GPU), results/v2_kaggle (run C).
Sorties : docs/figures/*.png.   Usage : python src/figures/make_figures.py
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from sklearn.manifold import TSNE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                    # racine du dépôt
DL = RES = os.path.join(ROOT, 'results', 'h200_qwen38')                  # run Qwen3.8-27B + analyse GPU
PRIOR = os.path.join(ROOT, 'results', 'v2_kaggle', 'C_prompt_lastutt_s789')
OUT = os.path.join(ROOT, 'docs', 'figures')
LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
COLS = [f'p_{l}' for l in LABELS]

# palette de référence (catégorielle, ordre fixe) et encres
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']
INK, INK2, MUTED, GRID, BASE, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'axes.edgecolor': BASE, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('écrit', name)


mQ = json.load(open(f'{RES}/runs/qwen38_27b_bf16/metrics.json'))
mC = json.load(open(f'{PRIOR}/metrics.json'))
PQ = {s: pd.read_csv(f'{RES}/runs/qwen38_27b_bf16/preds_{s}.csv') for s in ['dev', 'test']}
PC = {s: pd.read_csv(f'{PRIOR}/preds_{s}.csv') for s in ['dev', 'test']}
summ = json.load(open(f'{RES}/final/summary.json'))
lo, hi = summ['test_wf1_ci95']

# ------------------------------------------------------------------ 1. comparaison des systèmes (test)
systems = [  # (nom, acc, wF1, mF1, groupe)
    ('Gemma-3-12B\n4 bits, T4', 57.5, 60.3, 45.0, 'nous'),
    ('K2-Horizon-7B\nprotocole article', 65.9, 66.9, 52.7, 'nous'),
    ('K2-Horizon-7B\nrecette C', 67.2, 67.0, 52.6, 'nous'),
    ('Ensemble v2\n(C + v1)', 68.9, 68.4, 53.5, 'nous'),
    ('Qwen3.8-27B\nbf16, H200', 100 * mQ['test']['accuracy'], 100 * mQ['test']['weighted_f1'],
     100 * mQ['test']['macro_f1'], 'final'),
    ('Article\ntexte seul', 69.9, 69.3, 54.6, 'article'),
    ('Article\ntexte + vidéo', 71.1, 70.7, 58.7, 'article'),
]
fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(len(systems)); w = 0.26
metric_cols = [CAT[0], CAT[1], CAT[2]]
for k, (mname, col) in enumerate(zip(['Accuracy', 'F1 pondéré (wF1)', 'F1 macro (mF1)'], metric_cols)):
    vals = [s[1 + k] for s in systems]
    bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=col, label=mname, zorder=3)
    for i, b in enumerate(bars):
        if k == 1:  # on n'étiquette que le wF1 (métrique principale)
            ax.text(b.get_x() + b.get_width() / 2, vals[i] + 0.6, f'{vals[i]:.1f}', ha='center', va='bottom',
                    fontsize=8.5, color=INK, fontweight='bold' if systems[i][4] == 'final' else 'normal')
ax.errorbar(x[4], systems[4][2], yerr=[[systems[4][2] - lo], [hi - systems[4][2]]], fmt='none', ecolor=INK, capsize=4,
            lw=1, zorder=4)
ax.axvspan(3.5 + 0.02, 4.5 - 0.02, color='#eef4fc', zorder=0)
ax.axvline(4.5, color=BASE, lw=1, ls=(0, (3, 3)))
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in systems], fontsize=8.5)
ax.set_ylim(40, 76); ax.set_ylabel('score test MELD (%)'); ax.grid(axis='y', zorder=0)
ax.set_title('MELD (test) : notre meilleur modèle atteint 70,0 wF1, au-dessus de l\'article en texte seul')
ax.legend(ncol=3, loc='upper left', fontsize=9)
ax.annotate('IC 95 % (bootstrap)', xy=(4.02, hi), xytext=(4.55, 74.5), fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
save(fig, 'fig1_comparaison_systemes.png')

# ------------------------------------------------------------------ 2. courbes dev pendant l'entraînement
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for (name, m, spe, col) in [('Qwen3.8-27B (H200)', mQ, 141, CAT[0]), ('K2-Horizon-7B, recette C (T4)', mC, 209, CAT[1])]:
    h = pd.DataFrame([{'ep': e['step'] / spe, **e['dev']} for e in m['history']])
    axs[0].plot(h['ep'], 100 * h['weighted_f1'], color=col, lw=2, marker='o', ms=5, label=name)
    axs[1].plot(h['ep'], 100 * h['macro_f1'], color=col, lw=2, marker='o', ms=5, label=name)
    b = m['best_step'] / spe
    axs[0].scatter([b], [100 * h.loc[(h['ep'] - b).abs().idxmin(), 'weighted_f1']], s=90, facecolor='none',
                   edgecolor=INK, lw=1.2, zorder=5)
for a, t in zip(axs, ['F1 pondéré dev (%)', 'F1 macro dev (%)']):
    a.set_xlabel('époques'); a.set_ylabel(t); a.grid(axis='y')
axs[0].axhline(69.3, color=MUTED, ls=(0, (4, 3)), lw=1); axs[0].text(0.5, 69.7, 'article, texte seul (test)', color=INK2,
                                                                      fontsize=8)
axs[0].set_title('wF1 dev : le meilleur point est à 2 époques'); axs[1].set_title('F1 macro dev')
axs[0].legend(fontsize=8.5, loc='lower right')
save(fig, 'fig2_courbes_dev.png')

# perte d'entraînement de Qwen (graphique séparé : une seule échelle par graphique)
h = pd.DataFrame([{'ep': e['step'] / 141, 'loss': e['train_loss']} for e in mQ['history']])
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.plot(h['ep'], h['loss'], color=CAT[0], lw=2, marker='o', ms=5)
ax.set_xlabel('époques'); ax.set_ylabel('perte (moyenne glissante)'); ax.grid(axis='y')
ax.set_title('Qwen3.8-27B : perte d\'entraînement')
save(fig, 'fig2b_perte_entrainement.png')

# ------------------------------------------------------------------ 3. matrice de confusion (test)
y, p = PQ['test']['label'].values, PQ['test']['pred'].values
cm = confusion_matrix(y, p, labels=range(7), normalize='true')
fig, ax = plt.subplots(figsize=(6.4, 5.4))
from matplotlib.colors import LinearSegmentedColormap
blues = LinearSegmentedColormap.from_list('b', ['#f7fafe', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
im = ax.imshow(cm, cmap=blues, vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=8.5,
                color='white' if cm[i, j] > 0.5 else INK)
ax.set_xticks(range(7)); ax.set_xticklabels(LABELS, rotation=40, ha='right'); ax.set_yticks(range(7))
ax.set_yticklabels([f'{l} ({n})' for l, n in zip(LABELS, np.bincount(y, minlength=7))])
ax.set_xlabel('émotion prédite'); ax.set_ylabel('émotion réelle (effectif test)')
ax.spines[:].set_visible(False)
ax.set_title('Qwen3.8-27B, test : matrice de confusion (rappel par ligne)')
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
save(fig, 'fig3_confusion_test.png')

# ------------------------------------------------------------------ 4. F1 par classe
fQ = f1_score(y, p, labels=range(7), average=None)
fC = f1_score(PC['test']['label'], PC['test']['pred'], labels=range(7), average=None)
order = np.argsort(-np.bincount(y, minlength=7))
fig, ax = plt.subplots(figsize=(9, 3.8))
xx = np.arange(7)
ax.bar(xx - 0.2, 100 * fC[order], 0.37, color=CAT[1], label='K2-Horizon-7B, recette C', zorder=3)
ax.bar(xx + 0.2, 100 * fQ[order], 0.37, color=CAT[0], label='Qwen3.8-27B', zorder=3)
for i, k in enumerate(order):
    ax.text(xx[i] + 0.2, 100 * fQ[k] + 1, f'{100 * fQ[k]:.0f}', ha='center', fontsize=8.5)
ax.set_xticks(xx); ax.set_xticklabels([f'{LABELS[k]}\nn={np.bincount(y, minlength=7)[k]}' for k in order])
ax.set_ylabel('F1 test (%)'); ax.grid(axis='y', zorder=0); ax.set_ylim(0, 95)
ax.set_title('F1 par émotion (test) : le gain est le plus net sur les classes moyennes et rares')
ax.legend(fontsize=9)
save(fig, 'fig4_f1_par_classe.png')

# ------------------------------------------------------------------ 5. carte t-SNE des représentations
Z = np.load(f'{DL}/analyse_gpu/feats.npz')
emb = TSNE(n_components=2, perplexity=35, init='pca', random_state=0).fit_transform(Z['test'])
yt, pt = Z['y_test'], Z['p_test'].argmax(1)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
for c in range(7):
    s = yt == c
    axs[0].scatter(emb[s, 0], emb[s, 1], s=7, color=CAT[c], label=f'{LABELS[c]} ({s.sum()})', alpha=0.8,
                   linewidths=0)
axs[0].legend(markerscale=2.5, fontsize=8, loc='best')
axs[0].set_title('Couleur = émotion réelle')
ok = yt == pt
axs[1].scatter(emb[ok, 0], emb[ok, 1], s=6, color='#c3c2b7', label=f'bien classés ({ok.sum()})', linewidths=0)
axs[1].scatter(emb[~ok, 0], emb[~ok, 1], s=9, color='#d03b3b', label=f'erreurs ({(~ok).sum()})', linewidths=0)
axs[1].legend(markerscale=2.5, fontsize=8)
axs[1].set_title('Erreurs (rouge) : surtout là où les classes se mélangent')
fig.suptitle("Qwen3.8-27B : carte t-SNE des représentations de l'énoncé cible (test, 2 610 énoncés)", x=0.01, ha='left', fontweight='bold', fontsize=12)
for a in axs:
    a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
save(fig, 'fig5_tsne_representations.png')

# ------------------------------------------------------------------ 6. score selon la longueur du contexte
ctx = Z['ctx_test']
bins = [(0, 0, '0'), (1, 1, '1'), (2, 3, '2-3'), (4, 6, '4-6'), (7, 10, '7-10'), (11, 99, '11+')]
rows = []
for a_, b_, name in bins:
    s = (ctx >= a_) & (ctx <= b_)
    rows.append((name, s.sum(), 100 * accuracy_score(yt[s], pt[s]), 100 * f1_score(yt[s], pt[s], average='weighted')))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
xx = np.arange(len(rows))
ax.bar(xx, [r[3] for r in rows], 0.6, color=CAT[0], zorder=3)
for i, r in enumerate(rows):
    ax.text(i, r[3] + 1, f'{r[3]:.1f}', ha='center', fontsize=8.5)
    ax.text(i, 3, f'n={r[1]}', ha='center', fontsize=8, color='white')
ax.set_xticks(xx); ax.set_xticklabels([r[0] for r in rows])
ax.set_xlabel('nombre d\'énoncés de contexte avant l\'énoncé cible'); ax.set_ylabel('wF1 test (%)')
ax.set_ylim(0, 90); ax.grid(axis='y', zorder=0)
ax.set_title('Qwen3.8-27B : effet de la position dans le dialogue')
save(fig, 'fig6_contexte.png')

# ------------------------------------------------------------------ 7. calibration (confiance vs exactitude)
conf = Z['p_test'].max(1)
edges = np.linspace(0.2, 1.0, 9)
cx, cy, cn = [], [], []
for a_, b_ in zip(edges[:-1], edges[1:]):
    s = (conf >= a_) & (conf < b_ + (1e-9 if b_ == 1.0 else 0))
    if s.sum() >= 10:
        cx.append(conf[s].mean()); cy.append((yt[s] == pt[s]).mean()); cn.append(s.sum())
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.plot([0.2, 1], [0.2, 1], color=MUTED, ls=(0, (4, 3)), lw=1, label='calibration parfaite')
ax.plot(cx, cy, color=CAT[0], lw=2, marker='o', ms=6, label='Qwen3.8-27B (test)')
ax.set_xlabel('confiance moyenne (proba max)'); ax.set_ylabel('exactitude observée'); ax.grid()
ax.set_title('Calibration'); ax.legend(fontsize=8.5, loc='upper left')
save(fig, 'fig7_calibration.png')

# ------------------------------------------------------------------ 8. importance des mots (gradient x entrée)
S = json.load(open(f'{DL}/analyse_gpu/saliency.json'))


def clean(t):
    return t.replace('Ġ', ' ').replace('Ċ', '⏎ ').replace('▁', ' ')


chosen = [s for s in S if s['label'] == s['pred']][:3] + [s for s in S if s['label'] != s['pred']][:2]


def words(ex):
    """regroupe les sous-tokens en mots (un mot commence par une espace ou un retour à la ligne)."""
    out = []
    t0, t1 = ex['target_span']
    for j, (t, v) in enumerate(zip(ex['tokens'], ex['saliency'])):
        t = clean(t)
        if (not out) or t.startswith(' ') or t.startswith('⏎') or out[-1][0].endswith('⏎ '):
            out.append([t, v, t0 <= j < t1])
        else:
            out[-1][0] += t; out[-1][1] += v; out[-1][2] = out[-1][2] or (t0 <= j < t1)
    return out


H_IN = 1.3 * len(chosen) + 0.9
fig = plt.figure(figsize=(12, H_IN))
r = fig.canvas.get_renderer()
W = fig.bbox.width
lh = 0.3 / H_IN
y_ = 1 - 0.35 / H_IN
fig.text(0.01, y_, 'Importance des mots (gradient × entrée) : plus le fond est bleu, plus le mot pèse dans la '
         'prédiction ; cadre = énoncé cible', fontsize=10.5, fontweight='bold')
y_ -= lh * 0.8
for ex in chosen:
    ws = words(ex)
    last_tgt = max(i for i, w in enumerate(ws) if w[2])
    ws = ws[max(0, last_tgt - 34): last_tgt + 2]          # fin du contexte + énoncé cible
    smax = max(w[1] for w in ws) + 1e-9
    y_ -= lh
    fig.text(0.01, y_, f"réel : {ex['label']}   |   prédit : {ex['pred']} (p = {ex['probs'][ex['pred']]:.2f})",
             fontsize=9, fontweight='bold', color=INK)
    y_ -= lh * 1.1
    x_ = 0.01
    for w_, v, tgt in ws:
        a_ = v / smax
        t = fig.text(x_, y_, w_.strip() or '·', fontsize=8.5, color='white' if a_ > 0.55 else INK,
                     bbox=dict(boxstyle='round,pad=0.2', fc=(0.16, 0.47, 0.84, 0.08 + 0.92 * a_),
                               ec=INK if tgt else 'none', lw=0.9))
        x_ += t.get_window_extent(renderer=r).width / W + 0.007
        if x_ > 0.93:
            x_ = 0.01; y_ -= lh
    y_ -= lh * 0.4
save(fig, 'fig8_importance_tokens.png')

# ------------------------------------------------------------------ 9. schéma de la méthode
fig, ax = plt.subplots(figsize=(12, 3.4)); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 3.4)


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec=BASE, lw=1))
    ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=9.5, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.3, sub, ha='center', va='center', fontsize=7.8, color=INK2)


def arrow(x0, x1, y=1.7):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2))


box(0.05, 1.0, 2.6, 1.4, 'Entrée texte', 'consigne + 40 énoncés de contexte\n(locuteur : énoncé) + énoncé cible',
    '#f3f2ee')
box(2.95, 0.7, 2.9, 2.0, 'Qwen3.8-27B (gelé, bf16)', '64 couches : 48 Gated DeltaNet\n+ 16 attention, H = 5120\n'
    'LoRA r = 64 sur toutes les\nprojections (435 M param.)', '#e8f0fb')
box(6.15, 1.0, 2.45, 1.4, 'Pooling', 'dernier token\n+ moyenne de l\'énoncé cible\n(2 × 5120)', '#f3f2ee')
box(8.9, 1.0, 1.45, 1.4, 'Tête', 'LayerNorm\n+ linéaire → 7', '#f3f2ee')
box(10.65, 1.0, 1.3, 1.4, '7 émotions', 'softmax', '#e9f6ef')
for a_, b_ in [(2.65, 2.95), (5.85, 6.15), (8.6, 8.9), (10.35, 10.65)]:
    arrow(a_, b_)
ax.text(0.1, 0.25, 'Entraînement : CE pondérée (poids^0,5) + label smoothing 0,1 ; AdamW (LoRA 1e-4, tête 1e-3), cosinus '
        'ajusté au temps, batch 48 ; 3 époques (meilleur point : 2 époques, sélection sur le wF1 dev).',
        fontsize=8, color=INK2)
ax.set_title('Méthode : classification d\'émotions par LLM affiné (LoRA) avec pooling de l\'énoncé cible', fontsize=11)
save(fig, 'fig9_schema_methode.png')
