"""Measure a trained poetry model beyond its loss.

    python evaluate.py runs/<run> [runs/<run2> ...]

For each model:
    loss         per character, on the whole training and validation sets (no random batches)
    known words  share of generated words that appear in the reference text (--vocabulary)
    rhyme        share of verses ending with the same letter as the verse before, in the same poem
    copied       generated verses found word for word in the texts the model was trained on
    longest copy longest run of consecutive words also found there
    agreement    in held-out verses by other poets, replace a word by its other gender (الذي / التي,
                 هذا / هذه, ذلك / تلك) and ask the model which verse is more likely.
                 50% is chance; 100% is out of reach, the two versions are sometimes both correct.
                 (needs --vocabulary, and a model pretrained on it with --val_fraction 0.01)
The same measures on the held-out poems of the dataset give the level of the real poet.
"""
import argparse
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from gpt import load_model
from train import split_text


@torch.no_grad()
def full_loss(model, ids, device):
    """Average loss over the text, cut into consecutive windows"""
    T, total, n = model.cfg.block_size, 0.0, 0
    starts = range(0, len(ids) - T - 1, T)
    for i in range(0, len(starts), 32):
        x = torch.stack([ids[s:s + T] for s in starts[i:i + 32]]).to(device)
        y = torch.stack([ids[s + 1:s + 1 + T] for s in starts[i:i + 32]]).to(device)
        logits, _ = model(x)
        total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        n += y.numel()
    return total / n


GENDER = [("الذي", "التي"), ("هذا", "هذه"), ("ذلك", "تلك")]


def gender_pairs(text):
    """List of (masculine?, verse, same verse with the other gender)"""
    out = []
    for m, f in GENDER:
        for word, other, masculine in ((m, f, True), (f, m, False)):
            pattern = re.compile(rf"(?<!\w)([وفبكل]?){word}(?!\w)")
            for line in text.splitlines():
                if " * " in line and len(pattern.findall(line)) == 1:
                    out.append((masculine, line, pattern.sub(rf"\g<1>{other}", line)))
    return out


@torch.no_grad()
def log_likelihood(model, tok, lines, device):
    """Log-probability of each line, whatever the way it is cut into tokens"""
    out = []
    for i in range(0, len(lines), 64):
        ids = [tok.encode("\n" + l + "\n").long()[:model.cfg.block_size + 1] for l in lines[i:i + 64]]
        x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0)
        y = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=-100)[:, 1:].to(device)
        logits, _ = model(x[:, :-1].to(device))
        loss = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100, reduction="none")
        out += (-loss.sum(1)).tolist()
    return out


def agreement(model, tok, pairs, device):
    """Average of the success rates on masculine and feminine words"""
    right = log_likelihood(model, tok, [p[1] for p in pairs], device)
    wrong = log_likelihood(model, tok, [p[2] for p in pairs], device)
    rates = []
    for gender in (True, False):
        ok = [r > w for (m, _, _), r, w in zip(pairs, right, wrong) if m == gender]
        rates.append(sum(ok) / len(ok))
    return sum(rates) / 2, rates


def poems(text):
    """List of poems, each a list of verses"""
    out = [[]]
    for line in text.splitlines():
        if line.startswith("#"):
            out.append([])
        elif " * " in line and len(line) > 15:
            out[-1].append(line.strip())
    return [p for p in out if p]


def measure(ps, vocabulary, corpus=None):
    words = [w for p in ps for v in p for w in re.findall(r"\w+", v)]
    pairs = [(a, b) for p in ps for a, b in zip(p, p[1:])]
    result = {"verses": sum(map(len, ps)),
              "known words": sum(w in vocabulary for w in words) / max(1, len(words)),
              "rhyme": sum(a[-1] == b[-1] for a, b in pairs) / max(1, len(pairs))}
    if corpus:
        lines = set(corpus.splitlines())
        corpus_words = " " + " ".join(re.findall(r"\w+", corpus)) + " "
        longest = (0, "")
        for v in (v for p in ps for v in p):
            w = re.findall(r"\w+", v)
            for i in range(len(w)):
                while i + longest[0] < len(w) and f" {' '.join(w[i:i + longest[0] + 1])} " in corpus_words:
                    longest = (longest[0] + 1, " ".join(w[i:i + longest[0] + 1]))
        result["copied"] = sum(v in lines for p in ps for v in p)
        result["longest copy"] = longest
    return result


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="run folders or .pt files")
    p.add_argument("--data", default="data/mutanabbi.txt")
    p.add_argument("--vocabulary", default=None,
                   help="text giving the known words, e.g. data/classical.txt (default: the training part of --data)")
    p.add_argument("--samples", type=int, default=16, help="number of texts generated")
    p.add_argument("--chars", type=int, default=600, help="length of each text")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    text = Path(args.data).read_text(encoding="utf-8")
    train_text, val_text, _ = split_text(text, "sections", 0.1)
    reference = train_text
    if args.vocabulary:
        classical = Path(args.vocabulary).read_text(encoding="utf-8")
        reference += classical
        pairs = gender_pairs(split_text(classical, "sections", 0.01)[1])
    vocabulary = set(re.findall(r"\w+", reference))
    print("Al-Mutanabbi, held-out poems:", measure(poems(val_text), vocabulary))

    for c in map(Path, args.checkpoints):
        model, ckpt, tok = load_model(c, args.device)
        model.eval()
        corpora = [Path(d) for d in ckpt.get("trained_on", [ckpt["data"]])]
        missing = [d.as_posix() for d in corpora if not d.exists()]
        if missing:
            print(f"\nwarning: {missing} not found, copies from there are not counted")
        corpus = "\n".join(d.read_text(encoding="utf-8") for d in corpora if d.exists())
        texts = {"train": train_text, "val": val_text}
        ids = {n: tok.encode(t).long() for n, t in texts.items()}
        loss = {n: full_loss(model, ids[n], args.device) * len(ids[n]) / len(texts[n]) for n in ids}
        torch.manual_seed(args.seed)
        start = torch.full((args.samples, 1), tok.index["\n"], device=args.device)
        n_tokens = int(args.chars / ckpt.get("chars_per_token", 1))
        out = model.generate(start, n_tokens, args.temperature).tolist()
        # the last line of each text is cut in the middle, leave it out
        generated = [q for s in out for q in poems(tok.decode(s).rsplit("\n", 1)[0])]
        print(f"\n{c}\n  step {ckpt['step']}, {sum(x.numel() for x in model.parameters()) / 1e6:.2f}M parameters")
        print(f"  loss per character: train {loss['train']:.4f}, validation {loss['val']:.4f}")
        if args.vocabulary:
            score, (masculine, feminine) = agreement(model, tok, pairs, args.device)
            print(f"  gender agreement: {score:.1%} (masculine {masculine:.1%}, feminine {feminine:.1%}, "
                  f"{len(pairs)} verses)")
        print(" ", measure(generated, vocabulary, corpus))


if __name__ == "__main__":
    main()
