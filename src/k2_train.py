"""UniMER (texte seul) sur MELD avec IFM/K2-Horizon-7B — QLoRA, 2×T4 (Kaggle).

Deux configurations :
  --preset paper   : hyperparamètres des tableaux 9 et 10 de l'article (MELD), au plus près :
                     entrée « [CTX] … [UTT] … [SEP] » sans instruction, k = 40, LoRA r=64/α=128/dropout 0,05
                     sur Q/K/V/O + FFN, class-prototype pooling (proj. 256, dropout 0,3,
                     MLP K×H → 256 → H, init Xavier / N(0, 0,02)), CE pondérée « effective number » β=0,9999
                     + label smoothing 0,15 + KL(p‖U) λ=0,02, AdamW lr 5e-5 (β 0,9/0,999, wd 0,01),
                     cosinus avec 10 % de warmup, norme de gradient 1,0, batch effectif 48, 1 époque,
                     max 1024 tokens, sélection du checkpoint sur le F1 macro dev (patience 3).
  (par défaut)     : variante « améliorée » (prompt de tâche, pooling dernier token + énoncé cible,
                     LR tête 1e-3, poids adoucis, 3 époques) — voir le notebook.
H100 / A100 (un seul GPU) : --precision bf16 --no_gc --tok_budget 12000 --eff_batch 48 (voir h100/run_h100.sh).
Lancement :  torchrun --nproc_per_node=2 k2_train.py --preset paper --seed 42 --out /kaggle/working/paper_s42
"""
import os, sys, re, json, math, time, argparse
from datetime import timedelta
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn

LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']   # même ordre que le TP Gemma
l2i = {l: i for i, l in enumerate(LABELS)}
OPTIONS = 'neutral, joy, surprise, anger, sadness, disgust, fear'

PAPER = dict(fmt='paper', k=40, future=0, pooling='proto', exclude_bos=0, weight_power=1.0, ls=0.15, kl=0.02,
             lr=5e-5, head_lr=5e-5, warmup=0.1, epochs=1, batch=8, acc=3, max_len=1024, lora_r=64,
             lora_dropout=0.05, select='mf1', eval_every=50, patience=3)


# ============================================================================ données
def clean(s):
    s = str(s)
    for a, b in [('’', "'"), ('‘', "'"), ('“', '"'), ('”', '"'),
                 ('—', ' - '), ('–', '-'), ('…', '...'), ('\x92', "'"), ('\x85', '...')]:
        s = s.replace(a, b)
    return re.sub(r'\s+', ' ', s).strip()


def examples(df):
    """Un exemple par énoncé, dans le MÊME ordre que build() du TP Gemma (permet l'ensemble)."""
    ex = []
    for did, g in df.groupby('Dialogue_ID', sort=False):
        g = g.sort_values('Utterance_ID')
        sp = [clean(x) for x in g['Speaker']]
        ut = [clean(x) for x in g['Utterance']]
        em, uid = g['Emotion'].tolist(), g['Utterance_ID'].tolist()
        for i in range(len(ut)):
            ex.append({'did': int(did), 'uid': int(uid[i]), 'sp': sp, 'ut': ut, 'i': i, 'label': l2i[em[i]]})
    return ex


def encode(e, T, bos, k, future, max_len, fmt='prompt'):
    """Ids construits morceau par morceau -> position exacte de l'énoncé cible (span).
    fmt='paper'  : [CTX] contexte [UTT] énoncé [SEP]   (équation 1, sans [MMS] : pas de vidéo)
    fmt='prompt' : consigne en anglais + question finale."""
    sp, ut, i = e['sp'], e['ut'], e['i']
    if fmt == 'paper':
        head, none_ = T('[CTX]'), []
        ctx = [T(f' {sp[j]}: {ut[j]}') for j in range(max(0, i - k), i)]
        tgt_pre, tgt = T(f' [UTT] {sp[i]}:'), T(' ' + ut[i])
        fut = [T(f' {sp[j]}: {ut[j]}') for j in range(i + 1, min(len(ut), i + 1 + future))]
        fut_head, q = T(' [FUT]'), T(' [SEP]')       # [FUT] : énoncés suivants (hors protocole de l'article)
    else:
        head = T('Task: recognize the emotion expressed in a conversation from the TV series Friends.\n\n'
                 'Conversation so far:\n')
        none_ = T('(start of the conversation)\n')
        ctx = [T(f'{sp[j]}: {ut[j]}\n') for j in range(max(0, i - k), i)]
        tgt_pre, tgt = T(f'\nTarget utterance:\n{sp[i]}:'), T(' ' + ut[i])
        fut = [T(f'{sp[j]}: {ut[j]}\n') for j in range(i + 1, min(len(ut), i + 1 + future))]
        fut_head = T('\n\nWhat is said next:\n')
        q = T(f'\n\nQuestion: which emotion does {sp[i]} express in the target utterance? '
              f'Choose one of: {OPTIONS}.\nAnswer: {sp[i]} feels')

    def size():
        return (1 + len(head) + (sum(map(len, ctx)) if ctx else len(none_)) + len(tgt_pre) + len(tgt)
                + ((len(fut_head) + sum(map(len, fut))) if fut else 0) + len(q))

    while size() > max_len and (fut or ctx):        # retire le futur lointain, puis le passé le plus ancien
        if fut:
            fut.pop()
        else:
            ctx.pop(0)
    if size() > max_len:                             # énoncé cible gigantesque (rare) : on le coupe
        tgt = tgt[:max(8, len(tgt) - (size() - max_len))]

    ids = [bos] + head + ([t for c in ctx for t in c] if ctx else none_) + tgt_pre
    s = len(ids)
    ids += tgt
    span = (s, len(ids))
    if fut:
        ids += fut_head + [t for c in fut for t in c]
    ids += q
    return ids[:max_len], span


# ============================================================================ têtes
class ProtoPool(nn.Module):
    """Class-prototype attention pooling, tableau 10 de l'article (« Proto-Lite ») :
    e_t^(k) = p_k^T tanh(W_h h_t + b_h), projection 256 ; alpha = softmax_t ; c_k = sum_t alpha_t^(k) h_t ;
    s = MLP(concat c_k) : K·H -> 256 (GELU, dropout 0,3) -> H ; logits = W_c s + b_c.
    Init : Xavier uniforme, biais 0, prototypes N(0, 0,02)."""
    def __init__(self, H, C, d_att=256, d_mlp=256, p=0.3):
        super().__init__()
        self.W = nn.Linear(H, d_att)
        self.protos = nn.Parameter(torch.randn(C, d_att) * 0.02)
        self.mlp = nn.Sequential(nn.Linear(C * H, d_mlp), nn.GELU(), nn.Dropout(p), nn.Linear(d_mlp, H))
        self.cls = nn.Linear(H, C)
        for m in [self.W, self.mlp[0], self.mlp[3], self.cls]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h, valid, return_attn=False):
        e = torch.tanh(self.W(h)) @ self.protos.T                 # (B, T, C)
        e = e.masked_fill(valid.unsqueeze(-1) == 0, -1e4)
        a = e.softmax(dim=1)                                      # softmax sur les tokens, par classe
        logits = self.cls(self.mlp(torch.einsum('btc,bth->bch', a, h).flatten(1)))
        return (logits, a) if return_attn else logits


class Head(nn.Module):
    def __init__(self, H, C, pooling, exclude_bos=True, p=0.1):
        super().__init__()
        self.pooling, self.exclude_bos = pooling, exclude_bos
        if pooling == 'proto':
            self.proto = ProtoPool(H, C)
        else:
            D = 2 * H if pooling == 'last+utt' else H
            self.cls = nn.Sequential(nn.LayerNorm(D), nn.Dropout(p), nn.Linear(D, C))

    def forward(self, h, mask, last, umask):
        valid = mask.clone()
        if self.exclude_bos:
            valid[:, 0] = 0                   # le BOS (« attention sink », normes énormes) est exclu
        if self.pooling == 'proto':
            return self.proto(h, valid)
        ar = torch.arange(h.size(0), device=h.device)
        feats = []
        if self.pooling in ('last', 'last+utt'):
            feats.append(h[ar, last])
        if self.pooling in ('utt', 'last+utt'):
            um = umask.unsqueeze(-1).to(h.dtype)
            feats.append((h * um).sum(1) / um.sum(1).clamp(min=1.0))
        if self.pooling == 'mean':
            m = valid.unsqueeze(-1).to(h.dtype)
            feats.append((h * m).sum(1) / m.sum(1).clamp(min=1.0))
        return self.cls(torch.cat(feats, -1))


# ============================================================================ main
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--preset', choices=['paper', 'improved'], default='improved')
    preset = pre.parse_known_args()[0].preset

    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=['paper', 'improved'], default='improved')
    ap.add_argument('--model', default='IFM/K2-Horizon-7B')
    ap.add_argument('--revision', default=None, help='hash de commit HF à figer (code distant)')
    ap.add_argument('--data', default='/kaggle/working/MELD/data/MELD/')
    ap.add_argument('--out', default='/kaggle/working/k2_run')
    ap.add_argument('--fmt', choices=['paper', 'prompt'], default='prompt')
    ap.add_argument('--k', type=int, default=40, help='énoncés de contexte passés (article : 40)')
    ap.add_argument('--future', type=int, default=0, help='énoncés FUTURS (les deux formats ; protocole ≠ article)')
    ap.add_argument('--pooling', choices=['last+utt', 'last', 'utt', 'mean', 'proto'], default='last+utt')
    ap.add_argument('--exclude_bos', type=int, default=1)
    ap.add_argument('--layer', type=int, default=-1, help='-1 = sortie finale ; sinon index dans hidden_states')
    ap.add_argument('--weight_power', type=float, default=0.5, help='1 = poids de l\'article, 0 = sans pondération')
    ap.add_argument('--ls', type=float, default=0.1, help='label smoothing')
    ap.add_argument('--kl', type=float, default=0.0, help='poids λ du terme KL(p || uniforme)')
    ap.add_argument('--batch', type=int, default=8, help='micro-batch par GPU')
    ap.add_argument('--acc', type=int, default=2, help='accumulation ; batch effectif = batch*acc*nb_GPU')
    ap.add_argument('--eval_batch', type=int, default=24)
    ap.add_argument('--lr', type=float, default=1e-4, help='LR des adaptateurs LoRA')
    ap.add_argument('--head_lr', type=float, default=1e-3, help='LR de la tête / du pooling')
    ap.add_argument('--warmup', type=float, default=0.06)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--select', choices=['wf1', 'mf1'], default='wf1', help='métrique dev de sélection')
    ap.add_argument('--eval_every', type=int, default=0, help='éval dev tous les N pas (0 = fin d\'époque)')
    ap.add_argument('--patience', type=int, default=1, help='évaluations sans progrès avant arrêt')
    ap.add_argument('--max_len', type=int, default=768)
    ap.add_argument('--lora_r', type=int, default=64)
    ap.add_argument('--lora_dropout', type=float, default=0.05)
    ap.add_argument('--no_gc', action='store_true', help='désactive le gradient checkpointing')
    ap.add_argument('--precision', choices=['4bit', 'bf16', 'fp32'], default='4bit',
                    help='4bit = QLoRA (T4) ; bf16 = poids bf16 (A100/H100) ; fp32 = tests CPU')
    ap.add_argument('--attn', default='sdpa', help='attn_implementation (sdpa, flash_attention_2, eager)')
    ap.add_argument('--tok_budget', type=int, default=0,
                    help='>0 : micro-batches à budget de tokens (taille x longueur max <= budget), 1 GPU seulement')
    ap.add_argument('--eff_batch', type=int, default=0, help="exemples par pas d'optimisation avec --tok_budget")
    ap.add_argument('--max_bs', type=int, default=64, help='exemples max par micro-batch avec --tok_budget')
    ap.add_argument('--fit_minutes', type=float, default=0,
                    help='>0 : mesure le débit puis ajuste le nombre de pas (et le cosinus) à ce budget')
    ap.add_argument('--min_epochs', type=float, default=0,
                    help='avec --fit_minutes : quitte (code 3) si moins d\'époques tiennent dans le budget')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_hours', type=float, default=11.0, help='budget total du run')
    ap.add_argument('--debug', type=int, default=0, help='si >0 : N exemples d\'entraînement seulement')
    if preset == 'paper':
        ap.set_defaults(**PAPER)              # les options passées explicitement restent prioritaires
    args = ap.parse_args()

    # ---- distribué
    distributed = 'RANK' in os.environ
    cuda = torch.cuda.is_available()
    if distributed:
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        dist.init_process_group('nccl', timeout=timedelta(hours=2), device_id=torch.device('cuda', local))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world, local = 0, 1, 0
        if cuda:
            torch.cuda.set_device(local)
    dev = torch.device('cuda', local) if cuda else torch.device('cpu')
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    main_proc = rank == 0
    T_START = time.time()

    def log(*a):
        if main_proc:
            print(*a, flush=True)

    def bcast_flag(v):
        """décision prise par le rang 0, appliquée par tous (évite les blocages NCCL)."""
        if not distributed:
            return bool(v)
        t = torch.tensor([1 if v else 0], device=dev)
        dist.broadcast(t, 0)
        return bool(t.item())

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True     # comme l'article
    torch.backends.cudnn.benchmark = False
    os.makedirs(args.out, exist_ok=True)
    log(f'[setup] {world} GPU | preset {args.preset} | args = {vars(args)}')

    # ---- données
    D = args.data
    data = {s: examples(pd.read_csv(D + f'{s}_sent_emo.csv')) for s in ['train', 'dev', 'test']}
    if args.debug:
        rs = np.random.RandomState(args.seed)
        data['train'] = [data['train'][i] for i in rs.choice(len(data['train']), args.debug, replace=False)]
        for s in ['dev', 'test']:
            data[s] = [data[s][i] for i in rs.choice(len(data[s]), args.debug // 2, replace=False)]
    log('[data] ' + ' | '.join(f'{s} {len(v)}' for s, v in data.items()))

    from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    if args.tok_budget and distributed:
        raise SystemExit('--tok_budget : un seul GPU (les rangs doivent avoir le même nombre de pas)')

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    bos = tok.bos_token_id
    if bos is None and '<|ifm|begin_of_text|>' in tok.get_vocab():
        bos = tok.convert_tokens_to_ids('<|ifm|begin_of_text|>')      # K2-Horizon
    if bos is None:                                                     # Qwen3 : pas de BOS -> <|endoftext|>
        bos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    log(f'[tok] bos = {bos} ({tok.convert_ids_to_tokens(bos)}) | pad = {pad}')
    cache = {}

    def T(s):
        if s not in cache:
            cache[s] = tok(s, add_special_tokens=False)['input_ids']
        return cache[s]

    enc = {s: [encode(e, T, bos, args.k, args.future, args.max_len, args.fmt) for e in v] for s, v in data.items()}
    lens = {s: np.array([len(x[0]) for x in v]) for s, v in enc.items()}
    labels = {s: np.array([e['label'] for e in v]) for s, v in data.items()}
    log(f'[data] tokens/exemple : moy {lens["train"].mean():.0f}, p95 {np.percentile(lens["train"], 95):.0f}, '
        f'max {lens["train"].max()} (max_len {args.max_len})')
    if main_proc:
        ex_ids, (a, b) = enc['train'][min(50, len(enc['train']) - 1)]
        print('[data] exemple d\'entrée :\n' + tok.decode(ex_ids) + '\n[data] énoncé cible = « '
              + tok.decode(ex_ids[a:b]) + ' »', flush=True)

    def collate(split, idx):
        items = [enc[split][i] for i in idx]
        L = max(len(x[0]) for x in items)
        ids = torch.full((len(items), L), pad, dtype=torch.long)
        mask = torch.zeros((len(items), L), dtype=torch.long)
        umask = torch.zeros((len(items), L), dtype=torch.long)
        last = torch.zeros(len(items), dtype=torch.long)
        for r, (x, (a, b)) in enumerate(items):        # padding à droite
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
            umask[r, a:b] = 1
            last[r] = len(x) - 1
        return ids.to(dev), mask.to(dev), last.to(dev), umask.to(dev)

    # ---- modèle 4 bits (une copie par GPU)
    t0 = time.time()
    if args.precision == '4bit':
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.float16)      # T4 : pas de bfloat16
        base = AutoModel.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=True, quantization_config=bnb_cfg,
            dtype=torch.float32,                 # flux résiduel + normes en float32 ; matmuls 4 bits en float16
            device_map={'': local}, attn_implementation=args.attn, low_cpu_mem_usage=True,
        )
        emb = base.get_input_embeddings()        # 250k x 4096, non quantifiée : float16 (2 Go au lieu de 4)
        emb.to(torch.float16)
        emb.register_forward_hook(lambda m, i, o: o.float())
    else:                                        # A100 / H100 : poids bf16 complets, pas de quantification
        base = AutoModel.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=True,
            dtype=torch.bfloat16 if args.precision == 'bf16' else torch.float32,
            device_map={'': local} if cuda else None, attn_implementation=args.attn, low_cpu_mem_usage=True,
        )
    for p_ in base.parameters():
        p_.requires_grad_(False)
    base.config.use_cache = False
    if not args.no_gc:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    torch.cuda.empty_cache()
    log(f'[model] chargé en {time.time() - t0:.0f}s | précision {args.precision} | mémoire GPU{local} : '
        f'{(torch.cuda.memory_allocated(dev) if cuda else 0) / 2**30:.1f} Go')

    torch.manual_seed(args.seed)
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=args.lora_dropout, bias='none',
        # couches du modèle de langue uniquement (Gemma-3 contient aussi un encodeur d'images)
        target_modules=r'(?!.*(vision|visual|siglip|audio|multi_modal|mtp)).*layers\.\d+\.'
                       r'(self_attn\.(q_proj|k_proj|v_proj|o_proj)'
                       r'|linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)'
                       r'|mlp\.(gate_proj|up_proj|down_proj))',
    )
    model = get_peft_model(base, lora)
    if main_proc:
        model.print_trainable_parameters()

    H = getattr(base.config, 'text_config', base.config).hidden_size
    head = Head(H, len(LABELS), args.pooling, exclude_bos=bool(args.exclude_bos)).to(dev)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    params = lora_params + head_params
    if distributed:
        for p in params:
            dist.broadcast(p.data, 0)

    is_gemma3 = getattr(base.config, 'model_type', '') == 'gemma3'

    def forward(split, idx):
        ids, mask, last, umask = collate(split, idx)
        extra = {'token_type_ids': torch.zeros_like(ids)} if is_gemma3 else {}     # Gemma-3 : texte seul
        out = model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=args.layer != -1, **extra)
        h = out.last_hidden_state if args.layer == -1 else out.hidden_states[args.layer]
        return head(h.float(), mask, last, umask)

    # ---- test de cohérence numérique (float16 sur T4)
    with torch.no_grad():
        model.eval()
        lg = forward('train', np.argsort(-lens['train'])[:2])
        ok = bool(torch.isfinite(lg).all())
        log(f'[check] forward sur les 2 plus longs exemples : logits finis = {ok}')
        if not ok:
            raise RuntimeError('Activations non finies en float16 : réduire --max_len ou vérifier le modèle.')
        model.train()

    # ---- perte : CE pondérée (effective number) + label smoothing + λ·KL(p || uniforme)   (éq. 7)
    counts = np.bincount(labels['train'], minlength=len(LABELS)).astype(np.float64)
    beta = 0.9999
    w = ((1 - beta) / (1 - beta ** np.maximum(counts, 1))) ** args.weight_power
    w = w / w.mean()
    log('[loss] poids par classe :', {l: round(float(x), 2) for l, x in zip(LABELS, w)}, f'| λ_KL = {args.kl}')
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=args.ls)
    logK = math.log(len(LABELS))

    def loss_fn(logits, y):
        loss = ce(logits, y)
        if args.kl:
            lp = logits.log_softmax(-1)
            loss = loss + args.kl * ((lp.exp() * lp).sum(-1) + logK).mean()
        return loss

    # ---- batches (même permutation sur tous les GPU, regroupement par longueur)
    N, B = len(enc['train']), args.batch

    def make_batches(epoch):
        g = np.random.RandomState(args.seed + epoch)
        perm = g.permutation(N)
        if args.tok_budget:
            batches = []
            for s in range(0, N, 2000):               # regroupement par longueur dans des blocs de 2000
                c = perm[s:s + 2000]
                c = c[np.argsort(lens['train'][c])]
                cur, mx = [], 0
                for i in c:
                    L_ = int(lens['train'][i])
                    if cur and (len(cur) >= args.max_bs or (len(cur) + 1) * max(mx, L_) > args.tok_budget):
                        batches.append(np.array(cur)); cur, mx = [], 0
                    cur.append(i); mx = max(mx, L_)
                if cur:
                    batches.append(np.array(cur))
            order = g.permutation(len(batches))
            return [batches[i] for i in order]
        tot = math.ceil(N / (world * B)) * world * B
        perm = np.concatenate([perm, perm[:tot - N]])
        shard = perm[rank::world]
        batches = []
        for s in range(0, len(shard), B * 50):
            c = shard[s:s + B * 50]
            c = c[np.argsort(lens['train'][c])]
            batches += [c[i:i + B] for i in range(0, len(c), B)]
        order = np.random.RandomState(args.seed + epoch + 1000 * (rank + 1)).permutation(len(batches))
        return [batches[i] for i in order]

    eff = args.eff_batch or B * args.acc * world

    def make_plan(epoch):
        """liste de pas ; chaque pas = liste de micro-batches (environ `eff` exemples au total)."""
        mbs = make_batches(epoch)
        if not args.tok_budget:
            return [mbs[i:i + args.acc] for i in range(0, len(mbs), args.acc)]
        steps, cur, n = [], [], 0
        for b in mbs:
            cur.append(b); n += len(b)
            if n >= eff:
                steps.append(cur); cur, n = [], 0
        if cur:
            steps.append(cur)
        return steps

    plans = {e: make_plan(e) for e in range(1, args.epochs + 1)}
    steps_per_epoch = len(plans[1])
    opt_steps = sum(len(p) for p in plans.values())
    groups = [{'params': lora_params, 'lr': args.lr}, {'params': head_params, 'lr': args.head_lr}]
    if args.precision == '4bit':
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(groups, betas=(0.9, 0.999), weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01, fused=cuda)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * opt_steps), opt_steps)
    if args.tok_budget:
        mb1 = [b for st_ in plans[1] for b in st_]
        log(f'[train] budget {args.tok_budget} tokens/micro-batch : {len(mb1)} micro-batches/époque, '
            f'{np.mean([len(b) for b in mb1]):.1f} exemples en moyenne')
    log(f'[train] batch effectif {eff} | {steps_per_epoch} pas/époque | {args.epochs} époque(s) | '
        f'éval dev {"tous les " + str(args.eval_every) + " pas" if args.eval_every else "à chaque fin d époque"} '
        f'| sélection sur {args.select} dev')

    def sync_grads(bucket=25_000_000):
        if not distributed:
            return
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        group, size = [], 0
        for p in params + [None]:
            if p is not None:
                group.append(p)
                size += p.numel()
            if group and (p is None or size >= bucket):
                flat = torch.cat([q.grad.flatten() for q in group])
                dist.all_reduce(flat)
                flat /= world
                o = 0
                for q in group:
                    q.grad.copy_(flat[o:o + q.numel()].view_as(q.grad))
                    o += q.numel()
                group, size = [], 0

    from sklearn.metrics import accuracy_score, f1_score, classification_report

    @torch.no_grad()
    def predict(split):
        model.eval(); head.eval()
        idx = np.arange(len(enc[split]))[rank::world]
        idx = idx[np.argsort(-lens[split][idx])]
        out = []
        for s in tqdm(range(0, len(idx), args.eval_batch), desc=f'  éval {split}', unit='batch',
                      disable=not main_proc, file=sys.stdout, mininterval=5, ncols=110, leave=False):
            b = idx[s:s + args.eval_batch]
            out += list(zip(b.tolist(), forward(split, b).float().softmax(-1).cpu().tolist()))
        if distributed:
            allout = [None] * world
            dist.all_gather_object(allout, out)
            out = [x for part in allout for x in part]
        P = np.zeros((len(enc[split]), len(LABELS)))
        for i, p in out:
            P[i] = p
        model.train(); head.train()
        return P

    def scores(y, pred):
        return {'accuracy': accuracy_score(y, pred), 'weighted_f1': f1_score(y, pred, average='weighted'),
                'macro_f1': f1_score(y, pred, average='macro', labels=range(len(LABELS)), zero_division=0),
                'per_class_f1': dict(zip(LABELS, f1_score(y, pred, average=None, labels=range(len(LABELS)),
                                                          zero_division=0).tolist()))}

    def write_preds(split, P):
        rows = pd.DataFrame({'did': [e['did'] for e in data[split]], 'uid': [e['uid'] for e in data[split]],
                             'text': [e['ut'][e['i']] for e in data[split]], 'label': labels[split],
                             'pred': P.argmax(1)})
        for j, l in enumerate(LABELS):
            rows[f'p_{l}'] = P[:, j]
        rows.to_csv(os.path.join(args.out, f'preds_{split}.csv'), index=False)

    # ---- évaluation dev périodique ; le meilleur état (LoRA + tête) est copié en RAM CPU
    key = {'wf1': 'weighted_f1', 'mf1': 'macro_f1'}[args.select]
    st = {'best': -1.0, 'bad': 0, 'best_step': 0, 'hist': [], 'snap': None}

    def evaluate(step, epoch, run_loss):
        P_dev = predict('dev')
        improved = stop = False
        if main_proc:
            sd = scores(labels['dev'], P_dev.argmax(1))
            st['hist'].append({'step': step, 'epoch': epoch, 'train_loss': float(np.mean(run_loss)) if run_loss else None,
                               'dev': {k: v for k, v in sd.items() if k != 'per_class_f1'}})
            msg = (f'[éval] pas {step} (époque {epoch}) | DEV acc {sd["accuracy"]:.3f} wF1 {sd["weighted_f1"]:.3f} '
                   f'mF1 {sd["macro_f1"]:.3f}')
            if sd[key] > st['best']:
                st['best'], st['bad'], st['best_step'], improved = sd[key], 0, step, True
                msg += f'  <- meilleur {args.select}'
            else:
                st['bad'] += 1
                stop = st['bad'] >= args.patience
            if time.time() - T_START > args.max_hours * 3600:
                msg += ' | budget temps atteint'
                stop = True
            tqdm.write(msg, file=sys.stdout)
        if bcast_flag(improved):
            st['snap'] = [p.detach().to('cpu', copy=True) for p in params]
        return bcast_flag(stop)

    def fb(b):                                   # forward + backward d'un micro-batch (sans pas d'optimiseur)
        loss_fn(forward('train', b), torch.tensor(labels['train'][b], device=dev)).backward()

    def clear_grads():
        for p_ in params:
            p_.grad = None

    # ---- test mémoire : micro-batch le plus lourd ; replis : checkpointing, puis budget de tokens / 2
    gc_on = not args.no_gc

    def is_oom(e):
        return isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e).lower()   # Triton : RuntimeError

    for attempt in range(5):
        heavy = max((b for st_ in plans[1] for b in st_), key=lambda b: len(b) * lens['train'][b].max())
        oom = False
        try:
            fb(heavy)
            break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if not is_oom(e):
                raise
            oom = True
        if oom:                                      # hors du bloc except : la mémoire de l'essai raté est libérable
            import gc as _gc
            clear_grads()
            _gc.collect()
            torch.cuda.empty_cache()
            if not gc_on:
                log('[check] mémoire insuffisante : activation du gradient checkpointing')
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                gc_on = True
            elif args.tok_budget > 1000:
                args.tok_budget //= 2
                log(f'[check] mémoire insuffisante : budget ramené à {args.tok_budget} tokens/micro-batch')
                plans = {e: make_plan(e) for e in range(1, args.epochs + 1)}
            else:
                raise RuntimeError('mémoire GPU insuffisante même avec checkpointing et un petit budget de tokens')
    clear_grads()
    steps_per_epoch = len(plans[1])
    opt_steps = sum(len(p) for p in plans.values())
    if cuda:
        log(f'[check] micro-batch le plus lourd ({len(heavy)} x {lens["train"][heavy].max()} tokens) : '
            f'pic mémoire {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} Go')

    # ---- sonde de débit et ajustement du nombre de pas au budget de temps (--fit_minutes)
    if args.fit_minutes:
        mbs = [b for st_ in plans[1] for b in st_]
        probe = [mbs[i] for i in np.random.RandomState(0).choice(len(mbs), min(5, len(mbs)), replace=False)]
        tok, dt = 0, 0.0
        for b in probe:
            fb(b)                                     # 1er passage : compilation des noyaux Triton pour cette forme
            if cuda:
                torch.cuda.synchronize()
            t1 = time.time()
            fb(b)                                     # 2e passage chronométré : vitesse réelle
            if cuda:
                torch.cuda.synchronize()
            tok += len(b) * int(lens['train'][b].max()); dt += time.time() - t1
            clear_grads()
        clear_grads()
        tps = tok / max(dt, 1e-6)                     # tokens (avec remplissage) par seconde, entraînement
        sps = sum(len(b) * int(lens['train'][b].max()) for b in mbs) / len(plans[1]) / tps * 1.03
        eval_s = lens['dev'].sum() / (3.0 * tps)      # une éval dev (forward seul, sans recalcul ni backward)
        per_step = sps + (eval_s / args.eval_every if args.eval_every else 0)
        fit = int(args.fit_minutes * 60 / per_step)
        log(f'[fit] débit {tps:,.0f} tokens/s | {sps:.1f} s/pas | éval dev {eval_s:.0f} s | '
            f'{fit} pas dans {args.fit_minutes:.0f} min = {fit / steps_per_epoch:.2f} époque(s) '
            f'(prévu : {opt_steps} pas)')
        if args.min_epochs and fit / steps_per_epoch < args.min_epochs:
            log(f'[fit] moins de {args.min_epochs} époque(s) dans le budget : abandon (code 3)')
            sys.exit(3)
        if fit < opt_steps:                          # on tronque : le cosinus finira pile à la fin du budget
            left_, newp = fit, {}
            for e in sorted(plans):
                if left_ <= 0:
                    break
                newp[len(newp) + 1] = plans[e][:left_]
                left_ -= len(newp[len(newp)])
            plans, args.epochs = newp, len(newp)
            opt_steps = sum(len(p) for p in plans.values())
        sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * opt_steps), opt_steps)
        log(f'[fit] entraînement : {opt_steps} pas sur {args.epochs} époque(s) (dernière partielle possible)')

    # ---- entraînement
    model.train(); head.train()
    step, skipped, stop = 0, 0, False
    pbar = tqdm(total=opt_steps, desc='Entraînement', unit='pas', disable=not main_proc,
                file=sys.stdout, mininterval=5, ncols=120)
    opt.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        run_loss = []
        plan = plans[epoch]
        for i, mbs in enumerate(plan):
            n_step = sum(len(b) for b in mbs)
            for b in mbs:
                y = torch.tensor(labels['train'][b], device=dev)
                loss = loss_fn(forward('train', b), y)
                (loss * (len(b) / n_step if args.tok_budget else 1.0 / args.acc)).backward()
                run_loss.append(loss.item())
            sync_grads()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            pbar.set_postfix(ep=epoch, perte=f'{np.mean(run_loss[-50:]):.3f}',
                             mem=f'{(torch.cuda.max_memory_allocated(dev) if cuda else 0) / 2**30:.1f}Go',
                             **({'NaN': skipped} if skipped else {}), refresh=False)
            last_of_epoch = i == len(plan) - 1
            late = bcast_flag(time.time() - T_START > args.max_hours * 3600)     # échéance : éval + arrêt
            if (args.eval_every and step % args.eval_every == 0) or (last_of_epoch and not args.eval_every) \
                    or (last_of_epoch and epoch == args.epochs) or late:
                if evaluate(step, epoch, run_loss[-50:]):
                    stop = True
                    break
        if stop:
            log(f'[train] arrêt anticipé au pas {step}')
            break
    pbar.close()

    # ---- restauration du meilleur état, prédictions finales dev + test, sauvegarde
    with torch.no_grad():
        for p, s in zip(params, st['snap']):
            p.data.copy_(s.to(p.device))
    P_dev, P_test = predict('dev'), predict('test')
    if main_proc:
        os.makedirs(os.path.join(args.out, 'best'), exist_ok=True)
        model.save_pretrained(os.path.join(args.out, 'best', 'lora'))
        torch.save(head.state_dict(), os.path.join(args.out, 'best', 'head.pt'))
        write_preds('dev', P_dev)
        write_preds('test', P_test)
        m = {'best_step': st['best_step'], 'select': args.select, 'history': st['hist'], 'skipped_steps': skipped,
             'minutes': (time.time() - T_START) / 60, 'dev': scores(labels['dev'], P_dev.argmax(1)),
             'test': scores(labels['test'], P_test.argmax(1)), 'args': vars(args)}
        with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
            json.dump(m, f, indent=2)
        print(f'\n[fin] meilleur pas {st["best_step"]} (sur {args.select} dev) | {m["minutes"]:.0f} min')
        for s, P in [('dev', P_dev), ('test', P_test)]:
            print(f'\n===== {s} =====')
            print(f"Accuracy {m[s]['accuracy']:.3f} | wF1 {m[s]['weighted_f1']:.3f} | mF1 {m[s]['macro_f1']:.3f}")
            print(classification_report(labels[s], P.argmax(1), labels=range(len(LABELS)), target_names=LABELS,
                                        zero_division=0))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
