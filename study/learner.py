# Learner of the core's action-value network (used for the exploiter, study/exploit.cjs). PyTorch on the CPU.
# Reads packed 42-byte rows (study/exploit.cjs layout), trains the MLP 234 -> H1 -> H2 -> 1 (tanh, sigmoid; the core's
# 'trio-mlp-action-value-v1' format) with Adam on binary cross-entropy against the exact deal value (0, 0.5, 1), starting from
# the given model, and writes the next model in the same JSON format, plus a checkpoint with the optimizer state.
# The stake input (227) is fed as 0, so its weights stay exactly as in the start model (all zero): the network does not
# depend on the stake. `node study/exploit.cjs check` compares the core's predict() on the written JSON with the float64
# predictions saved here.
# Usage: python study/learner.py --init M.json --out N.json --data a.bin,b.bin --samples 2000000 [--ckpt-in C.pt] --ckpt-out D.pt --check-out K.json
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

BIN = list(range(220)) + [224, 225, 226, 228, 229, 230, 231, 232, 233]
SCALAR = [(220, 120.0), (221, 120.0), (222, 26.0), (223, 5.0), (227, 6.0)]
ROW = 42

def decode(rows, dtype=np.float32):
    bits = np.unpackbits(rows[:, :29], axis=1, bitorder='little')[:, :229]
    x = np.zeros((rows.shape[0], 234), dtype)
    x[:, BIN] = bits
    for k, (i, d) in enumerate(SCALAR):
        x[:, i] = rows[:, 29 + k] / d
    x[:, 227] = 0.0
    y = rows[:, 34].astype(np.float32) / 2.0
    return x, y

def build(model, dtype=torch.float32):
    sizes = [model['input']] + model['hidden'] + [1]
    layers = []
    for k in range(len(sizes) - 1):
        lin = torch.nn.Linear(sizes[k], sizes[k + 1], dtype=dtype)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(model['layers'][k]['weights'], dtype=torch.float64))
            lin.bias.copy_(torch.tensor(model['layers'][k]['bias'], dtype=torch.float64))
        layers.append(lin)
        if k < len(sizes) - 2:
            layers.append(torch.nn.Tanh())
    return torch.nn.Sequential(*layers)

def export(net, base, meta):
    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    out = {'format': 'trio-mlp-action-value-v1', 'featureSchema': 'public-card-masks-v1', 'input': base['input'], 'hidden': base['hidden'],
           'layers': [{'bias': [float(v) for v in l.bias.detach().double().tolist()],
                       'weights': [[float(v) for v in row] for row in l.weight.detach().double().tolist()]} for l in lins],
           'training': meta}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--out', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--samples', type=int, default=2000000); ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt-in'); ap.add_argument('--ckpt-out', required=True); ap.add_argument('--check-out', required=True)
    ap.add_argument('--valid-share', type=float, default=0.02)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit('exists: ' + a.out)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    files = a.data.split(',')
    parts = [np.fromfile(f, dtype=np.uint8) for f in files]
    for f, p in zip(files, parts):
        if p.size % ROW:
            sys.exit('corrupt row file ' + f)
    rows = np.concatenate(parts).reshape(-1, ROW)
    newest = parts[-1].size // ROW  # the last file is the newest generation; its tail is held out (descriptive)
    nvalid = int(newest * a.valid_share)
    valid = rows[rows.shape[0] - nvalid:]
    train = rows[:rows.shape[0] - nvalid]
    with open(a.init, encoding='utf-8') as fh:
        base = json.load(fh)
    net = build(base)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    if a.ckpt_in and os.path.exists(a.ckpt_in):
        ck = torch.load(a.ckpt_in, weights_only=False)
        opt.load_state_dict(ck['opt'])
        for g in opt.param_groups:
            g['lr'] = a.lr
    lossf = torch.nn.BCEWithLogitsLoss()

    def vloss():
        with torch.no_grad():
            tot, n = 0.0, 0
            for i in range(0, valid.shape[0], 65536):
                x, y = decode(valid[i:i + 65536])
                tot += float(lossf(net(torch.from_numpy(x)).squeeze(1), torch.from_numpy(y))) * x.shape[0]; n += x.shape[0]
            return tot / max(1, n)

    v0 = vloss()
    steps = max(1, a.samples // a.batch)
    run, nrun = 0.0, 0
    for st in range(steps):
        idx = rng.integers(0, train.shape[0], a.batch)
        x, y = decode(train[idx])
        loss = lossf(net(torch.from_numpy(x)).squeeze(1), torch.from_numpy(y))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += float(loss.detach()); nrun += 1
    v1 = vloss()
    meta = {'run': 'exploiter', 'optimizer': 'adam', 'lr': a.lr, 'batch': a.batch, 'samples': steps * a.batch, 'seed': a.seed,
            'init': os.path.basename(a.init), 'initSha256': hashlib.sha256(open(a.init, 'rb').read()).hexdigest(),
            'data': [os.path.basename(f) for f in files], 'rows': int(rows.shape[0])}
    model = export(net, base, meta)
    tmp = a.out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(model, fh, separators=(',', ':'))
        fh.write('\n')
    os.replace(tmp, a.out)
    torch.save({'opt': opt.state_dict()}, a.ckpt_out)
    # Float64 predictions of the written weights on the first 2000 held-out rows, for study/exploit.cjs check.
    net64 = build(model, torch.float64)
    sample = valid[:2000]
    x, _ = decode(sample, np.float64)
    with torch.no_grad():
        p = torch.sigmoid(net64(torch.from_numpy(x)).squeeze(1)).tolist()
    with open(a.check_out, 'w', encoding='utf-8') as fh:
        json.dump({'rowsFile': files[-1], 'firstRow': int(parts[-1].size // ROW - nvalid), 'predictions': p}, fh)
    out = {'rows': int(rows.shape[0]), 'trainRows': int(train.shape[0]), 'validRows': int(nvalid), 'steps': steps, 'trainLoss': run / max(1, nrun),
           'validLossBefore': v0, 'validLossAfter': v1, 'sec': round(time.time() - t0, 1),
           'outSha256': hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}
    print(json.dumps(out))

if __name__ == '__main__':
    main()
