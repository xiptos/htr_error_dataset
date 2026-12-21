"""CRNN-CTC handwriting recogniser trained on IAM, as a traditional HTR baseline.

The model is a convolutional feature extractor, an optional BiLSTM, and a CTC
output layer. It is trained on IAM lines from the `train` split of
Teklia/IAM-line, after removing every line from a benchmark form (and every
line whose form cannot be identified), plus word crops cut from those lines
with the same gap heuristic as generate_dataset.segment_words, so that the
model also sees isolated words.

Teklia/IAM-line follows the standard writer-independent IAM split. Benchmark
items whose form lies in its validation or test split were therefore written
by writers the model never saw; items from train-split forms were not seen
either (their forms are removed), but other forms by the same writer may have
been. `split.json` records which benchmark forms fall in each group.

One trained network, three decoders (selected per system in systems.py):
  greedy      best path, no lexicon -- reads characters (the BiLSTM still
              learns some character-level context; --rnn-layers 0 removes it)
  lexicon     the dictionary word with the highest CTC likelihood
  lexicon_lm  as `lexicon`, plus a unigram word prior estimated from the
              training transcriptions: log p(image|w) + log P(w)
The difference between `greedy` and the lexicon decoders isolates the effect
of an explicit word prior on an otherwise identical visual model.

    python crnn.py train [--rnn-layers 2] [--out results/crnn]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMG_H = 64
MAX_W = 2048
PAD_FRAC = 0.15  # white border (x height) added around every image, train and test


# ---------------------------------------------------------------- model

class CRNN(nn.Module):
    def __init__(self, n_classes: int, rnn_layers: int = 2, hidden: int = 256):
        super().__init__()

        def block(cin, cout, pool):
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                    *([nn.MaxPool2d(pool)] if pool else [])]

        self.cnn = nn.Sequential(
            *block(1, 64, (2, 2)), *block(64, 128, (2, 2)),
            *block(128, 256, None), *block(256, 256, (2, 1)),
            *block(256, 512, None), *block(512, 512, (2, 1)),
            nn.Dropout2d(0.1),
        )  # H 64 -> 4, W -> W/4
        self.rnn_layers = rnn_layers
        if rnn_layers > 0:
            self.rnn = nn.LSTM(512, hidden, num_layers=rnn_layers, bidirectional=True,
                               dropout=0.2 if rnn_layers > 1 else 0.0, batch_first=True)
            self.head = nn.Linear(2 * hidden, n_classes)
        else:
            self.head = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x)                    # B, C, H', W'
        f = f.mean(dim=2).transpose(1, 2)  # B, W', C
        if self.rnn_layers > 0:
            f, _ = self.rnn(f)
        return self.head(f).log_softmax(-1)  # B, T, classes (blank = 0)


# ---------------------------------------------------------------- images

def prepare_image(img: Image.Image) -> torch.Tensor:
    """Grayscale, white border, height IMG_H, aspect kept, ink = high values."""
    g = img.convert("L")
    b = max(2, round(g.height * PAD_FRAC))
    canvas = Image.new("L", (g.width + 2 * b, g.height + 2 * b), 255)
    canvas.paste(g, (b, b))
    w = max(8, min(MAX_W, round(canvas.width * IMG_H / canvas.height)))
    arr = np.asarray(canvas.resize((w, IMG_H), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(1.0 - arr / 255.0).unsqueeze(0)  # 1, H, W


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    g = img.convert("L")
    if rng.random() < 0.7:
        # horizontal scale + slant. PIL maps output (x, y) to input
        # (x/sx + shear*y + c, y); widen the canvas so no ink is clipped.
        shear = rng.uniform(-0.3, 0.3)
        sx = rng.uniform(0.85, 1.15)
        w = round(sx * (g.width + abs(shear) * g.height))
        c = -shear * g.height if shear > 0 else 0.0
        g = g.transform((max(4, w), g.height), Image.Transform.AFFINE,
                        (1 / sx, shear, c, 0, 1, 0),
                        resample=Image.Resampling.BILINEAR, fillcolor=255)
    return g


def collate(batch):
    imgs, labels = zip(*batch)
    w = max(i.shape[-1] for i in imgs)
    w = -(-w // 64) * 64  # round up: fewer distinct shapes for the MPS kernel cache
    x = torch.zeros(len(imgs), 1, IMG_H, w)
    for k, i in enumerate(imgs):
        x[k, :, :, : i.shape[-1]] = i
    widths = torch.tensor([i.shape[-1] for i in imgs], dtype=torch.long)
    return x, list(labels), widths


def out_len(width: torch.Tensor) -> torch.Tensor:
    """CTC frames for an input width: two 2x2 pools halve the width twice."""
    return torch.clamp(width // 4, min=1)


class BucketSampler(torch.utils.data.Sampler):
    """Batches of similar width (lines with lines, short words with short words),
    so that little compute is spent on padding. Batch order is shuffled."""

    def __init__(self, widths: list[int], batch_px: int, seed: int):
        self.order = np.argsort(widths, kind="stable")
        self.widths = np.asarray(widths)
        self.batch_px = batch_px
        self.rng = random.Random(seed)

    def _batches(self):
        # jitter the order a little each epoch so batches are not identical
        noisy = self.widths * np.array([self.rng.uniform(0.9, 1.1) for _ in self.widths])
        order = np.argsort(noisy, kind="stable")
        batches, cur, cur_max = [], [], 0
        for i in order:
            w = int(self.widths[i])
            if cur and max(cur_max, w) * (len(cur) + 1) > self.batch_px:
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(int(i))
            cur_max = max(cur_max, w)
        if cur:
            batches.append(cur)
        self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self._batches()

    def __len__(self):
        return len(self._batches())


# ---------------------------------------------------------------- data

def load_training_data(seed: int, heldout_frac: float = 0.08):
    """Lines (and word crops) from Teklia/IAM-line train, minus benchmark forms."""
    import pandas as pd
    from datasets import load_dataset
    import generate_dataset as gd

    img = load_dataset(gd.IAM_LINES_IMG, revision=gd.IAM_LINES_IMG_REVISION)
    meta = load_dataset(gd.IAM_LINES_META, split="train", revision=gd.IAM_LINES_META_REVISION)
    counts = Counter(meta["text"])
    form_of = {ex["text"]: gd.writer_id_from_filename(ex["file_name"])
               for ex in meta if counts[ex["text"]] == 1}
    bench = pd.read_csv("dataset/metadata.csv")
    bench_forms = set(bench.writer_id)

    split_of_form = {}
    for sp in img:
        for t in img[sp]["text"]:
            f = form_of.get(t)
            if f:
                split_of_form[f] = sp

    train = img["train"]
    rows = []
    n_bench = n_unknown = 0
    for ex in train:
        f = form_of.get(ex["text"])
        if f is None:
            n_unknown += 1
            continue
        if f in bench_forms:
            n_bench += 1
            continue
        rows.append((f, ex["text"], ex["image"]))
    forms = sorted({f for f, _, _ in rows})
    rng = random.Random(seed)
    rng.shuffle(forms)
    held = set(forms[: max(1, round(len(forms) * heldout_frac))])
    split = {
        "train_lines": sum(f not in held for f, _, _ in rows),
        "heldout_lines": sum(f in held for f, _, _ in rows),
        "dropped_benchmark_form_lines": n_bench,
        "dropped_unknown_form_lines": n_unknown,
        "heldout_forms": sorted(held),
        "benchmark_forms_by_split": {
            sp: sorted(f for f in bench_forms if split_of_form.get(f) == sp)
            for sp in ("train", "validation", "test")
        },
    }
    return rows, held, split


def word_crops(text: str, image: Image.Image):
    """Word crops via the benchmark's own gap heuristic (labels may be noisy)."""
    from generate_dataset import segment_words, binarize, tight_crop
    seg = segment_words(image, text)
    out = []
    for w, crop in seg or []:
        if crop.width < 4:
            continue
        t, _ = tight_crop(crop, binarize(crop))
        if t is not None:
            out.append((w, t))
    return out


class HTRDataset(torch.utils.data.Dataset):
    def __init__(self, samples, charset, train: bool, seed: int):
        self.samples = samples  # (text, PIL image)
        self.index = {c: i + 1 for i, c in enumerate(charset)}
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        text, im = self.samples[i]
        if self.train:
            im = augment(im, self.rng)
        return prepare_image(im), [self.index[c] for c in text if c in self.index]


# ---------------------------------------------------------------- decoding

def greedy_decode(lp: torch.Tensor, charset: list[str]) -> str:
    """lp: T x C log-probs."""
    best = lp.argmax(-1).tolist()
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(charset[k - 1])
        prev = k
    return "".join(out)


class LexiconDecoder:
    """Pick the lexicon word maximising log p(image | word) [+ log P(word)].

    The likelihood is the CTC forward probability. Each lowercase entry is also
    scored Capitalised and in UPPER CASE, and the best of the three is kept, so
    that a capitalised word is not penalised. For speed, candidates are restricted
    to lengths within +-2 of the greedy reading, widened to at least 1-6 letters.
    """

    def __init__(self, charset, words: list[str], unigram: dict[str, float] | None):
        self.index = {c: i + 1 for i, c in enumerate(charset)}
        self.unigram = unigram
        self.by_len: dict[int, list[str]] = {}
        for w in sorted(set(words)):
            self.by_len.setdefault(len(w), []).append(w)
        self._enc_cache: dict[int, tuple] = {}

    def _encoded(self, L: int):
        if L not in self._enc_cache:
            forms, words, targets = [], [], []
            for w in self.by_len.get(L, []):
                for v in {w, w.capitalize(), w.upper()}:
                    if all(c in self.index for c in v):
                        forms.append(v)
                        words.append(w)
                        targets.append([self.index[c] for c in v])
            t = torch.tensor(targets, dtype=torch.long) if targets else torch.zeros(0, L, dtype=torch.long)
            prior = (torch.tensor([self.unigram.get(w, self.unigram["<unk>"]) for w in words])
                     if self.unigram else None)
            self._enc_cache[L] = (forms, words, t, prior)
        return self._enc_cache[L]

    def decode(self, lp: torch.Tensor, greedy: str, chunk: int = 8192) -> str:
        """lp: T x C log-probs on CPU."""
        T = lp.shape[0]
        g = len(greedy) if greedy else 3
        best_score, best_word = -math.inf, ""
        # +-2 around the greedy length, but always at least 1-6 letters, so that a
        # collapsed greedy reading (e.g. a single letter) cannot exclude the answer
        for L in sorted(set(range(1, 7)) | set(range(max(1, g - 2), g + 3))):
            if L > T:
                continue
            forms, words, targets, prior = self._encoded(L)
            for s in range(0, len(forms), chunk):
                tg = targets[s: s + chunk]
                n = tg.shape[0]
                if n == 0:
                    continue
                nll = F.ctc_loss(lp.unsqueeze(1).expand(T, n, -1), tg,
                                 torch.full((n,), T, dtype=torch.long),
                                 torch.full((n,), L, dtype=torch.long),
                                 blank=0, reduction="none", zero_infinity=False)
                score = -nll
                if prior is not None:
                    score = score + prior[s: s + chunk]
                k = int(torch.argmax(score))
                if float(score[k]) > best_score:
                    best_score, best_word = float(score[k]), words[s + k]
        return best_word


def load_for_inference(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CRNN(len(ck["charset"]) + 1, rnn_layers=ck["rnn_layers"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def build_lexicon(ck) -> tuple[list[str], dict[str, float]]:
    from textmetrics import load_english_wordset
    train_counts = Counter(ck["train_word_counts"])
    words = sorted(w for w in load_english_wordset() | set(train_counts) if w.isalpha())
    total = sum(train_counts.values())
    V = len(words) + 1
    unigram = {w: math.log((train_counts.get(w, 0) + 1) / (total + V)) for w in words}
    unigram["<unk>"] = math.log(1 / (total + V))
    return words, unigram


# ---------------------------------------------------------------- training

def cer(pred: str, gt: str) -> float:
    from textmetrics import levenshtein
    return levenshtein(pred, gt) / max(1, len(gt))


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, held, split = load_training_data(args.seed)
    tr_lines = [(t, im) for f, t, im in rows if f not in held]
    va_lines = [(t, im) for f, t, im in rows if f in held]
    tr_words = [w for t, im in tr_lines for w in word_crops(t, im)]
    va_words = [w for t, im in va_lines for w in word_crops(t, im)]
    charset = sorted({c for t, _ in tr_lines for c in t})
    train_word_counts = Counter(w.lower() for t, _ in tr_lines for w in re.findall(r"[A-Za-z]+", t))
    split.update({"train_word_crops": len(tr_words), "heldout_word_crops": len(va_words),
                  "charset": "".join(charset)})
    (out / "split.json").write_text(json.dumps(split, indent=1))
    print(f"train: {len(tr_lines)} lines + {len(tr_words)} words; held-out: {len(va_lines)} lines + "
          f"{len(va_words)} words; charset {len(charset)}; device {device}", flush=True)

    train_ds = HTRDataset(tr_lines + tr_words, charset, train=True, seed=args.seed)
    va_ds = HTRDataset(va_words, charset, train=False, seed=args.seed)

    def scaled_width(im):
        b = 2 * max(2, round(im.height * PAD_FRAC))
        return min(MAX_W, round((im.width + b) * IMG_H / (im.height + b)))

    sampler = BucketSampler([scaled_width(im) for _, im in train_ds.samples], args.batch_px, args.seed)
    dl = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate,
                                     num_workers=args.workers, persistent_workers=args.workers > 0)
    va_sampler = BucketSampler([scaled_width(im) for _, im in va_ds.samples], args.batch_px, args.seed)
    va_dl = torch.utils.data.DataLoader(va_ds, batch_sampler=va_sampler, collate_fn=collate)

    model = CRNN(len(charset) + 1, rnn_layers=args.rnn_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(sampler) + 10
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    best, bad, history = math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, labels, widths in dl:
            x = x.to(device)
            lp = model(x)                               # B, T, C
            T = lp.shape[1]
            tg = torch.tensor([c for l in labels for c in l], dtype=torch.long)
            tl = torch.tensor([len(l) for l in labels], dtype=torch.long)
            il = torch.clamp(out_len(widths), max=T)
            loss = ctc(lp.transpose(0, 1).cpu(), tg, il, tl)  # CTC on CPU (no MPS kernel)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
            if nb % 200 == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                import resource
                rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
                print(f"  epoch {epoch} batch {nb}/{len(sampler)} loss {tot / nb:.3f} "
                      f"({time.time() - t0:.0f}s, peak RSS {rss_gb:.1f} GB)", flush=True)
        model.eval()
        errs = []
        with torch.no_grad():
            for x, labels, widths in va_dl:
                lp = model(x.to(device)).cpu()
                lens = out_len(widths)
                for k, l in enumerate(labels):
                    gt = "".join(charset[c - 1] for c in l)
                    errs.append(cer(greedy_decode(lp[k, : int(lens[k])], charset), gt))
        va_cer = float(np.mean(errs))
        history.append({"epoch": epoch, "loss": tot / nb, "heldout_word_cer": va_cer,
                        "sec": time.time() - t0})
        print(f"epoch {epoch}: loss {tot / nb:.3f}  held-out word CER {va_cer:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if va_cer < best:
            best, bad = va_cer, 0
            torch.save({"state_dict": model.state_dict(), "charset": charset,
                        "rnn_layers": args.rnn_layers, "epoch": epoch, "heldout_word_cer": va_cer,
                        "train_word_counts": dict(train_word_counts), "args": vars(args)},
                       out / args.name)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break
        (out / f"{Path(args.name).stem}_history.json").write_text(json.dumps(history, indent=1))
    print(f"best held-out word CER {best:.4f}; saved {out / args.name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--rnn-layers", type=int, default=2)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-px", type=int, default=12000,
                   help="max (batch size x padded width) per batch, in pixels at height 64")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="results/crnn")
    t.add_argument("--name", default="crnn.pt")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)


if __name__ == "__main__":
    main()
