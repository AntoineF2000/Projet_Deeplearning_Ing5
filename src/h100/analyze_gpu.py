"""Analyses qui demandent le modèle sur GPU (à lancer sur l'instance, après l'entraînement).

Produit dans --out (quelques Mo, à télécharger) :
  feats.npz      : représentation vue par le classifieur (dernier token + moyenne de l'énoncé cible, après LayerNorm),
                   réduite par PCA à 50 dimensions, pour dev et test, + étiquettes, prédictions, longueurs de contexte
  saliency.json  : importance de chaque token (gradient x entrée) pour ~16 exemples dev variés
  check.txt      : contrôle : les prédictions recalculées doivent redonner les scores du run
Usage : python analyze_gpu.py --run /workspace/unimer/runs/qwen38_27b_bf16 --data /workspace/unimer/MELD/data/MELD/
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k2_train import examples, encode, Head, LABELS          # mêmes entrées et même tête que l'entraînement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='/workspace/unimer/runs/qwen38_27b_bf16')
    ap.add_argument('--data', default='/workspace/unimer/MELD/data/MELD/')
    ap.add_argument('--out', default='/workspace/unimer/analysis')
    ap.add_argument('--n_sal', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = json.load(open(f'{a.run}/metrics.json'))
    A = m['args']
    from transformers import AutoTokenizer, AutoModel
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(A['model'], trust_remote_code=True)
    bos = tok.bos_token_id
    if bos is None:
        bos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cache = {}

    def T(s):
        if s not in cache:
            cache[s] = tok(s, add_special_tokens=False)['input_ids']
        return cache[s]

    data = {s: examples(pd.read_csv(a.data + f'{s}_sent_emo.csv')) for s in ['dev', 'test']}
    enc = {s: [encode(e, T, bos, A['k'], A['future'], A['max_len'], A['fmt']) for e in v] for s, v in data.items()}

    cuda = torch.cuda.is_available()
    dev = torch.device('cuda' if cuda else 'cpu')
    base = AutoModel.from_pretrained(A['model'], trust_remote_code=True, dtype=torch.bfloat16 if cuda else torch.float32,
                                     device_map={'': 0} if cuda else None, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, f'{a.run}/best/lora').eval()
    H = getattr(base.config, 'text_config', base.config).hidden_size
    head = Head(H, len(LABELS), A['pooling'], exclude_bos=bool(A['exclude_bos'])).to(dev)
    head.load_state_dict(torch.load(f'{a.run}/best/head.pt', map_location=dev))
    head.eval()

    def batch(items):
        L = max(len(x[0]) for x in items)
        ids = torch.full((len(items), L), pad, dtype=torch.long)
        mask = torch.zeros((len(items), L), dtype=torch.long)
        umask = torch.zeros((len(items), L), dtype=torch.long)
        last = torch.zeros(len(items), dtype=torch.long)
        for r, (x, (s0, s1)) in enumerate(items):
            ids[r, :len(x)] = torch.tensor(x); mask[r, :len(x)] = 1; umask[r, s0:s1] = 1; last[r] = len(x) - 1
        return ids.to(dev), mask.to(dev), last.to(dev), umask.to(dev)

    def pooled(h, mask, last, umask):
        ar = torch.arange(h.size(0), device=h.device)
        um = umask.unsqueeze(-1).to(h.dtype)
        f = torch.cat([h[ar, last], (h * um).sum(1) / um.sum(1).clamp(min=1.0)], -1)
        return head.cls[0](f)                                   # LayerNorm : ce que voit la couche linéaire

    # ---- 1. représentations + contrôle des prédictions
    feats, probs = {}, {}
    with torch.no_grad():
        for s in ['dev', 'test']:
            idx = np.argsort([-len(x[0]) for x in enc[s]])
            F = np.zeros((len(idx), 2 * H), dtype=np.float32); P = np.zeros((len(idx), 7), dtype=np.float32)
            for i in range(0, len(idx), 32):
                b = idx[i:i + 32]
                ids, mask, last, umask = batch([enc[s][j] for j in b])
                h = model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.float()
                z = pooled(h, mask, last, umask)
                F[b] = z.cpu().numpy(); P[b] = head.cls[2](z).softmax(-1).cpu().numpy()
            feats[s], probs[s] = F, P
            print(f'[feats] {s} : {F.shape}', flush=True)
    from sklearn.metrics import accuracy_score, f1_score
    y = {s: np.array([e['label'] for e in data[s]]) for s in data}
    lines = []
    for s in ['dev', 'test']:
        p = probs[s].argmax(1)
        lines.append(f"{s}: recalculé acc {accuracy_score(y[s], p):.4f} wF1 {f1_score(y[s], p, average='weighted'):.4f} | "
                     f"run acc {m[s]['accuracy']:.4f} wF1 {m[s]['weighted_f1']:.4f}")
    open(f'{a.out}/check.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines), flush=True)

    # PCA à 50 dimensions (ajustée sur dev+test), calculée sur GPU
    Xall = torch.tensor(np.concatenate([feats['dev'], feats['test']]), device=dev)
    Xc = Xall - Xall.mean(0)
    q = min(50, Xc.shape[0], Xc.shape[1])
    U, S, V = torch.pca_lowrank(Xc, q=q, center=False)
    Z = (Xc @ V[:, :q]).cpu().numpy()
    nd = len(feats['dev'])
    ctx = {s: np.array([e['i'] for e in data[s]]) for s in data}          # nb d'énoncés de contexte avant la cible
    np.savez_compressed(f'{a.out}/feats.npz', dev=Z[:nd], test=Z[nd:], y_dev=y['dev'], y_test=y['test'],
                        p_dev=probs['dev'], p_test=probs['test'], ctx_dev=ctx['dev'], ctx_test=ctx['test'],
                        var_ratio=(S[:q] ** 2 / (Xc ** 2).sum()).cpu().numpy())
    print('[feats] PCA 50 sauvegardée', flush=True)

    # ---- 2. importance des tokens (gradient x entrée) sur des exemples dev variés
    rs = np.random.RandomState(0)
    pdv = probs['dev'].argmax(1)
    pick = []
    for c in range(7):                                         # par classe : un bien classé, un mal classé
        ok = np.where((y['dev'] == c) & (pdv == c))[0]; ko = np.where((y['dev'] == c) & (pdv != c))[0]
        for pool in (ok, ko):
            short = [i for i in pool if len(enc['dev'][i][0]) < 260]
            if short:
                pick.append(int(rs.choice(short)))
    pick = pick[:a.n_sal]
    emb = model.get_input_embeddings()
    out = []
    for i in pick:
        ids, mask, last, umask = batch([enc['dev'][i]])
        e = emb(ids).detach().requires_grad_(True)
        h = model(inputs_embeds=e, attention_mask=mask, use_cache=False).last_hidden_state.float()
        logits = head.cls[2](pooled(h, mask, last, umask))
        c = int(logits.argmax(-1))
        logits[0, c].backward()
        sal = (e.grad.float() * e.float()).sum(-1).abs()[0].detach().cpu().numpy()
        s0, s1 = enc['dev'][i][1]
        out.append({'idx': i, 'label': LABELS[int(y['dev'][i])], 'pred': LABELS[c],
                    'probs': {l: round(float(v), 4) for l, v in zip(LABELS, logits.softmax(-1)[0].tolist())},
                    'tokens': tok.convert_ids_to_tokens(enc['dev'][i][0]), 'saliency': sal.round(5).tolist(),
                    'target_span': [s0, s1]})
        model.zero_grad(set_to_none=True)
    json.dump(out, open(f'{a.out}/saliency.json', 'w'))
    print(f'[saliency] {len(out)} exemples', flush=True)


if __name__ == '__main__':
    main()
