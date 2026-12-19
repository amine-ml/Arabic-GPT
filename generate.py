"""Generate text from a trained model.

    python generate.py runs/<run>                          uses best.pt
    python generate.py runs/<run>/step_1000.pt
    python generate.py runs/<run> --meter الطويل            a poem in a given meter (Al-Mutanabbi)
    python generate.py runs/<run> --prompt "..."            continue any text
"""
import argparse
import sys
from pathlib import Path

import torch

from gpt import load_model


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("checkpoint", help="a run folder, or a .pt file")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt", default="\n")
    group.add_argument("--meter", help="shortcut for a '# <meter>' prompt")
    p.add_argument("--chars", type=int, default=600, help="length of the text, in characters (approximate with word pieces)")
    p.add_argument("--temperature", type=float, default=0.8, help="lower: safer, higher: more surprising")
    p.add_argument("--top_k", type=int, default=None, help="sample among the k most likely tokens")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", help="also write the text to this file")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # Windows consoles
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, ckpt, tok = load_model(args.checkpoint, args.device)
    model.eval()

    prompt = f"# {args.meter}\n" if args.meter else args.prompt
    idx = tok.encode(prompt).long()[None].to(args.device)
    n_tokens = int(args.chars / ckpt.get("chars_per_token", 1))
    text = tok.decode(model.generate(idx, n_tokens, args.temperature, args.top_k)[0].tolist()).strip()
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")

    # is it inventing, or reciting? look for the generated lines in everything it was trained on
    for data in map(Path, ckpt.get("trained_on", [ckpt["data"]])):
        if not data.exists():
            print(f"\n[{data} not found, copies not checked]", file=sys.stderr)
            continue
        known = set(data.read_text(encoding="utf-8").splitlines())
        lines = [l for l in text[len(prompt.strip()):].splitlines() if len(l) > 15 and not l.startswith("#")]
        copied = sum(l in known for l in lines)
        print(f"\n[{copied} of {len(lines)} generated lines are copied word for word from {data}]", file=sys.stderr)


if __name__ == "__main__":
    main()
