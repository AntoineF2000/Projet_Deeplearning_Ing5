"""Membre « audio » de l'ensemble : représentation d'émotion de la voix + petit classifieur.

Deux sous-commandes (lancées par run_h100.sh) :
  embed : vidéos MELD (.mp4) -> audio 16 kHz mono (ffmpeg) -> un vecteur par énoncé
          --backend e2v   : emotion2vec+ large (funasr ; environnement séparé conseillé)
          --backend wavlm : microsoft/wavlm-large (transformers ; repli sans dépendance nouvelle)
  fit   : régression logistique sur les vecteurs du train, C choisi sur le wF1 dev,
          écrit preds_dev.csv / preds_test.csv au même format que les runs LLM (même ordre d'exemples).
"""
import os, re, sys, json, glob, wave, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
SR = 16000
MAX_S = 30                                   # on coupe les rares clips très longs


def find_clips(raw_dir):
    """{'train/12_3': chemin.mp4, ...} ; le split est lu dans le chemin (train_splits, dev_splits_complete,
    output_repeated_splits_test)."""
    clips = {}
    for f in glob.glob(os.path.join(raw_dir, '**', 'dia*_utt*.mp4'), recursive=True):
        base = os.path.basename(f)
        m = re.fullmatch(r'dia(\d+)_utt(\d+)\.mp4', base)
        if base.startswith('._') or not m:
            continue
        low = f.replace('\\', '/').lower()
        split = 'test' if 'test' in low else 'dev' if '/dev' in low else 'train' if 'train' in low else None
        if split:
            clips[f'{split}/{int(m.group(1))}_{int(m.group(2))}'] = f
    return clips


def to_wav(src, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 44:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-t', str(MAX_S),
                        '-ac', '1', '-ar', str(SR), '-f', 'wav', dst], capture_output=True)
    return r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 44


def read_wav(path):
    with wave.open(path, 'rb') as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x if len(x) >= SR // 10 else np.pad(x, (0, SR // 10 - len(x)))


def embed(args):
    clips = find_clips(args.raw_dir)
    print(f'[audio] {len(clips)} clips trouvés', {s: sum(k.startswith(s) for k in clips) for s in ['train', 'dev', 'test']},
          flush=True)
    if len(clips) < 10000:
        raise SystemExit('[audio] trop peu de clips : vérifier l\'extraction de MELD.Raw')
    wavs = {k: os.path.join(args.wav_dir, k + '.wav') for k in clips}
    with ThreadPoolExecutor(args.workers) as ex:
        ok = dict(zip(clips, ex.map(lambda k: to_wav(clips[k], wavs[k]), clips)))
    keys = [k for k in clips if ok[k]]
    print(f'[audio] {len(keys)} fichiers wav ({len(clips) - len(keys)} échecs ffmpeg)', flush=True)

    feats = []
    if args.backend == 'e2v':
        from funasr import AutoModel
        m = AutoModel(model='emotion2vec/emotion2vec_plus_large', hub='hf', disable_update=True)
        for i, k in enumerate(keys):
            r = m.generate(wavs[k], granularity='utterance', extract_embedding=True)
            feats.append(np.asarray(r[0]['feats'], dtype=np.float32).reshape(-1))
            if i % 2000 == 0:
                print(f'[audio] e2v {i}/{len(keys)}', flush=True)
    else:
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-large')
        net = AutoModel.from_pretrained('microsoft/wavlm-large', dtype=torch.bfloat16).cuda().eval()
        order = sorted(keys, key=lambda k: os.path.getsize(wavs[k]))           # lots de durées proches
        out = {}
        with torch.no_grad():
            for s in range(0, len(order), args.batch):
                ks = order[s:s + args.batch]
                inp = fe([read_wav(wavs[k]) for k in ks], sampling_rate=SR, return_tensors='pt',
                         padding=True, return_attention_mask=True)
                hs = net(inp['input_values'].cuda().to(torch.bfloat16), attention_mask=inp['attention_mask'].cuda(),
                         output_hidden_states=True).hidden_states
                h = torch.stack(hs[6:19]).float().mean(0)                        # couches du milieu : prosodie
                fm = net._get_feature_vector_attention_mask(h.shape[1], inp['attention_mask'].cuda())
                v = (h * fm.unsqueeze(-1)).sum(1) / fm.sum(1, keepdim=True).clamp(min=1)
                for k, x in zip(ks, v.cpu().numpy()):
                    out[k] = x
                if s % (args.batch * 50) == 0:
                    print(f'[audio] wavlm {s}/{len(order)}', flush=True)
        feats = [out[k] for k in keys]
    os.makedirs(os.path.dirname(os.path.abspath(args.emb)), exist_ok=True)
    np.savez(args.emb, keys=np.array(keys), feats=np.stack(feats), backend=args.backend)
    print(f'[audio] vecteurs {np.stack(feats).shape} -> {args.emb}', flush=True)


def fit(args):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    sys.path.insert(0, args.code_dir)
    from k2_train import examples                       # même ordre d'exemples que les runs LLM

    z = np.load(args.emb, allow_pickle=False)
    E = dict(zip(z['keys'].tolist(), z['feats']))
    data = {s: examples(pd.read_csv(os.path.join(args.data, f'{s}_sent_emo.csv'))) for s in ['train', 'dev', 'test']}
    X, Y, miss = {}, {}, {}
    dim = z['feats'].shape[1]
    for s, ex in data.items():
        ks = [f"{s}/{e['did']}_{e['uid']}" for e in ex]
        miss[s] = np.array([k not in E for k in ks])
        X[s] = np.stack([E.get(k, np.full(dim, np.nan, dtype=np.float32)) for k in ks])
        Y[s] = np.array([e['label'] for e in ex])
    mu = np.nanmean(X['train'], 0)
    for s in X:                                          # clips manquants : vecteur moyen
        X[s] = np.where(np.isnan(X[s]), mu, X[s])
    print('[audio] clips manquants :', {s: int(m.sum()) for s, m in miss.items()}, flush=True)

    sc = StandardScaler().fit(X['train'])
    Xs = {s: sc.transform(x) for s, x in X.items()}
    cnt = np.bincount(Y['train'], minlength=7).astype(float)
    w = ((1 - 0.9999) / (1 - 0.9999 ** cnt)) ** 0.5          # mêmes poids de classes que les runs LLM
    sw = (w / w.mean())[Y['train']]
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3]:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xs['train'], Y['train'], sample_weight=sw)
        s_ = f1_score(Y['dev'], clf.predict(Xs['dev']), average='weighted')
        print(f'[audio] C={C}: wF1 dev {s_:.3f}', flush=True)
        if best is None or s_ > best[0]:
            best = (s_, C, clf)
    clf = best[2]
    os.makedirs(args.out, exist_ok=True)
    m = {'best_step': 0, 'select': 'wf1', 'history': [], 'args': {'backend': str(z['backend']), 'C': best[1]}}
    for s in ['dev', 'test']:
        P = clf.predict_proba(Xs[s])
        df = pd.DataFrame({'did': [e['did'] for e in data[s]], 'uid': [e['uid'] for e in data[s]],
                           'text': [e['ut'][e['i']] for e in data[s]], 'label': Y[s], 'pred': P.argmax(1)})
        for j, l in enumerate(LABELS):
            df[f'p_{l}'] = P[:, j]
        df.to_csv(os.path.join(args.out, f'preds_{s}.csv'), index=False)
        p = P.argmax(1)
        m[s] = {'accuracy': accuracy_score(Y[s], p), 'weighted_f1': f1_score(Y[s], p, average='weighted'),
                'macro_f1': f1_score(Y[s], p, average='macro', labels=range(7), zero_division=0)}
        print(f"[audio] {s}: acc {m[s]['accuracy']:.3f} wF1 {m[s]['weighted_f1']:.3f} mF1 {m[s]['macro_f1']:.3f}",
              flush=True)
    json.dump(m, open(os.path.join(args.out, 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['embed', 'fit'])
    ap.add_argument('--raw_dir', default='/workspace/unimer/meld_raw')
    ap.add_argument('--wav_dir', default='/workspace/unimer/meld_wav')
    ap.add_argument('--emb', default='/workspace/unimer/audio_emb.npz')
    ap.add_argument('--backend', choices=['e2v', 'wavlm'], default='e2v')
    ap.add_argument('--workers', type=int, default=min(20, max(4, (os.cpu_count() or 8) - 2)))
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--data', default='/workspace/unimer/MELD/data/MELD')
    ap.add_argument('--code_dir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--out', default='/workspace/unimer/runs/audio')
    a = ap.parse_args()
    embed(a) if a.cmd == 'embed' else fit(a)
