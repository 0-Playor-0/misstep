"""Model definition for Misstep's handwriting reader (copied from hw/train.py)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS = 0, 1, 2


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


