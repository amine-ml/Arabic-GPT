"""Build data/mutanabbi.txt: download the diwan of Al-Mutanabbi and keep the letters only
(the vowel marks of the source are uneven from poem to poem).

Format: one "# <meter>" line per poem, then one verse per line, "first half * second half".

Source: Arabic Wikisource (public domain, the poet died in 965), in the structured
version of https://github.com/gts2-svg/Wazn, pinned to one commit.
Only the verses, titles and meters are used, not the commentary.
"""
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

COMMIT = "6311ff7642dd3b7e4b6ddfdfb7f1b50f381f39cc"
URL = f"https://raw.githubusercontent.com/gts2-svg/Wazn/{COMMIT}/data/diwans/mutanabbi.json"
HERE = Path(__file__).parent

MARKS = "\u064b-\u0652"                       # tanwin, fatha, damma, kasra, shadda, sukun


def clean(s):
    s = unicodedata.normalize("NFC", s).replace("\u06a9", "\u0643")   # Persian kaf -> Arabic kaf
    s = re.sub(f"[^\u0621-\u063a\u0641-\u064a{MARKS} ]", " ", s)      # drop punctuation and stray signs
    s = re.sub(f"[{MARKS}]", "", s)
    return re.sub(r" +", " ", s).strip()


def key(verse):
    """Spelling-insensitive form of a verse, to find the same poem listed twice."""
    s = clean(" ".join(verse[:2]))
    for a, b in (("[أإآ]", "ا"), ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي"), (" ", "")):
        s = re.sub(a, b, s)
    return s


def main():
    with urllib.request.urlopen(URL) as r:
        poems = json.load(r)["poems"]
    # longest first, so that the fullest version of a repeated poem is the one we keep
    seen, kept = set(), []
    for i in sorted(range(len(poems)), key=lambda i: -len(poems[i]["v"])):
        keys = [key(v) for v in poems[i]["v"]]
        if sum(k in seen for k in keys) >= len(keys) / 2:
            print(f"  duplicate poem skipped ({len(keys)} verses): {poems[i]['t']}")
            continue
        seen.update(keys)
        kept.append(i)
    poems = [poems[i] for i in sorted(kept)]

    text = "\n".join(
        f"# {p['m']}\n" + "".join(f"{clean(v[0])} * {clean(v[1])}\n" for v in p["v"]) for p in poems)
    (HERE / "mutanabbi.txt").write_text(text, encoding="utf-8", newline="\n")
    print(f"mutanabbi.txt: {len(poems)} poems, {sum(len(p['v']) for p in poems)} verses, "
          f"{len(text)} characters, vocabulary of {len(set(text))}")


if __name__ == "__main__":
    main()
