"""Small image-to-LaTeX model for handwritten school algebra, trained on CPU.

CNN encoder -> 2D feature map with 2D positional encoding -> Transformer decoder.
Data: MathWriting (Google, CC BY-NC-SA 4.0), human-written `train` inks plus
`synthetic` inks, restricted to school-algebra symbols. Test = MathWriting `test`
(human-written), never used for training or model selection (we select on `valid`).
"""
import json, math, os, re, sys, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0); random.seed(0); np.random.seed(0)
HW = "/home/user/hw"
TOK = re.compile(r"\\[a-zA-Z]+|\S")
PAD, BOS, EOS = 0, 1, 2


def load(split):
    z = np.load(f"{HW}/{split}.npz")
    n = len(z["keys"])
    return [z[f"img_{i}"] for i in range(n)], list(z["labels"]), list(z["keys"])


class Vocab:
    def __init__(self, labels):
        toks = sorted({t for l in labels for t in TOK.findall(l)})
        self.itos = ["<pad>", "<bos>", "<eos>"] + toks
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def enc(self, s):
        return [BOS] + [self.stoi[t] for t in TOK.findall(s) if t in self.stoi] + [EOS]

    def dec(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > EOS:
                out.append(self.itos[i])
        return "".join(out)


class PE2D(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):  # x: B,C,H,W
        B, C, H, W = x.shape
        d = C // 2
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        py = torch.arange(H, dtype=torch.float32)[:, None] * div[None]
        px = torch.arange(W, dtype=torch.float32)[:, None] * div[None]
        pe_y = torch.cat([py.sin(), py.cos()], 1)  # H, d
        pe_x = torch.cat([px.sin(), px.cos()], 1)  # W, d
        pe = torch.cat([pe_y[:, None, :].expand(H, W, d), pe_x[None, :, :].expand(H, W, d)], 2)
        return x + pe.permute(2, 0, 1)[None]


def block(ci, co, pool, double=True):
    layers = [nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class Model(nn.Module):
    def __init__(self, vocab_size, d=256):
        super().__init__()
        self.cnn = nn.Sequential(block(1, 32, True, False), block(32, 64, True), block(64, 128, True), block(128, d, False, False))
        self.pe = PE2D(d)
        self.emb = nn.Embedding(vocab_size, d)
        layer = nn.TransformerDecoderLayer(d, 8, 1024, 0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, 3)
        self.out = nn.Linear(d, vocab_size)
        self.d = d

    def encode(self, img, mask):
        f = self.pe(self.cnn(img))                  # B,d,H/8,W/8
        B, C, h, w = f.shape
        mem = f.flatten(2).transpose(1, 2)          # B, h*w, d
        m = F.max_pool2d(mask[:, None].float(), 8)[:, 0] < 0.5   # True = padding
        return mem, m.flatten(1)

    def forward(self, img, mask, tgt):
        mem, mpad = self.encode(img, mask)
        T = tgt.shape[1]
        x = self.emb(tgt) * math.sqrt(self.d) + self._pe1d(T)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = self.dec(x, mem, tgt_mask=causal, tgt_key_padding_mask=tgt == PAD, memory_key_padding_mask=mpad)
        return self.out(h)

    def _pe1d(self, T):
        pos = torch.arange(T, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(T, self.d)
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        return pe

    @torch.no_grad()
    def greedy(self, img, mask, maxlen=48):
        mem, mpad = self.encode(img, mask)
        B = img.shape[0]
        ys = torch.full((B, 1), BOS, dtype=torch.long)
        done = torch.zeros(B, dtype=torch.bool)
        for _ in range(maxlen):
            T = ys.shape[1]
            x = self.emb(ys) * math.sqrt(self.d) + self._pe1d(T)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            h = self.dec(x, mem, tgt_mask=causal, memory_key_padding_mask=mpad)
            nxt = self.out(h[:, -1]).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        return ys[:, 1:].tolist()


def batchify(imgs, seqs, augment=False):
    if augment:
        out = []
        for a in imgs:
            a = a.astype(np.float32)
            if random.random() < 0.5:   # thicken strokes a little
                t = torch.from_numpy(a)[None, None]
                a = F.max_pool2d(t, 3, 1, 1)[0, 0].numpy()
            out.append(a)
        imgs = out
    W = max(a.shape[1] for a in imgs)
    W = int(math.ceil(W / 8) * 8)
    x = torch.zeros(len(imgs), 1, 64, W)
    m = torch.zeros(len(imgs), 64, W)
    for i, a in enumerate(imgs):
        x[i, 0, :, :a.shape[1]] = torch.from_numpy(np.asarray(a, dtype=np.float32)) / 255.0
        m[i, :, :a.shape[1]] = 1
    T = max(len(s) for s in seqs)
    y = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        y[i, :len(s)] = torch.tensor(s)
    return x, m, y


def norm(s):
    return re.sub(r"\s+", "", s)


def evaluate(model, vocab, imgs, labels, bs=64):
    model.eval()
    order = sorted(range(len(imgs)), key=lambda i: imgs[i].shape[1])
    preds = [None] * len(imgs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        x, m, _ = batchify([imgs[i] for i in idx], [[BOS, EOS]] * len(idx))
        for i, p in zip(idx, model.greedy(x, m)):
            preds[i] = vocab.dec(p)
    exact = sum(norm(p) == norm(l) for p, l in zip(preds, labels)) / len(labels)
    model.train()
    return exact, preds


if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    tr_i, tr_l, _ = load("train")
    sy_i, sy_l, _ = load("synthetic")
    va_i, va_l, _ = load("valid")
    vocab = Vocab(tr_l + sy_l + va_l)
    json.dump(vocab.itos, open(f"{HW}/vocab.json", "w"))
    imgs, seqs = tr_i + sy_i, [vocab.enc(l) for l in tr_l + sy_l]
    model = Model(len(vocab.itos))
    print("params", sum(p.numel() for p in model.parameters()), "train", len(imgs), "vocab", len(vocab.itos), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    # bucket by width for speed
    order = sorted(range(len(imgs)), key=lambda i: imgs[i].shape[1])
    bs = 48
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    total_steps_guess = int(sys.argv[2]) if len(sys.argv) > 2 else 9000
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=total_steps_guess, pct_start=0.05)
    t0, step, best = time.time(), 0, -1
    log = open(f"{HW}/train.log", "a")
    epoch = 0
    while time.time() - t0 < hours * 3600 and step < total_steps_guess:
        random.shuffle(batches)
        for b in batches:
            x, m, y = batchify([imgs[i] for i in b], [seqs[i] for i in b], augment=True)
            logits = model(x, m, y[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=PAD, label_smoothing=0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s", file=log, flush=True)
            if step % 1500 == 0 or step >= total_steps_guess or time.time() - t0 > hours * 3600:
                acc, _ = evaluate(model, vocab, va_i[:600], va_l[:600])
                print(f"step {step} valid_exact {acc:.3f} {time.time()-t0:.0f}s", file=log, flush=True)
                if acc > best:
                    best = acc
                    torch.save(model.state_dict(), f"{HW}/model_best.pt")
                if step >= total_steps_guess or time.time() - t0 > hours * 3600:
                    break
        epoch += 1
    print("done best valid", best, file=log, flush=True)
