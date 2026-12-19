"""Build the pretraining corpus: classical Arabic poetry, without Al-Mutanabbi.

    data/classical.txt     same format as mutanabbi.txt ("# <meter>", then "first half * second half")

Source: https://github.com/Hzifa33/bayt-al-qaseed-dataset (release v1.0.0, 170 MB download).
Kept: metrical poems from the pre-Islamic to the Ottoman era. Modern poems are left out
(copyright, dialects, free verse).

Al-Mutanabbi's own poems, and poems by others that quote or rework his verses, are removed:
the model is validated on some of his poems, so it must not see them during pretraining.

Needs: pip install pyarrow     and data/mutanabbi.txt (prepare_mutanabbi.py)
"""
import hashlib
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from prepare_mutanabbi import clean, key

URL = "https://github.com/Hzifa33/bayt-al-qaseed-dataset/releases/download/v1.0.0/poems.parquet"
SHA256 = "6d669d9af6406cda41204dc8fddae857c06075dfc110e773840febbc91e405c9"
ERAS = {"الجاهلي", "مخضرم", "الإسلامي", "الأموي", "العباسي", "الأندلسي",
        "الفاطمي", "الأيوبي", "المملوكي", "العثماني"}
HERE = Path(__file__).parent


def download():
    path = HERE / "poems.parquet"
    if not path.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        while block := f.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"{path} is incomplete or has changed: delete it and try again")
    return path


def main():
    path = download()

    # everything Al-Mutanabbi wrote: full verses, and halves long enough not to match by chance
    verses, halves = set(), set()
    for line in (HERE / "mutanabbi.txt").read_text(encoding="utf-8").splitlines():
        if " * " in line:
            a, b = line.split(" * ")
            verses.add(key((a, b)))
            halves.update(k for k in (key((a,)), key((b,))) if len(k) >= 15)

    seen, stats, n_verses = set(), Counter(), 0
    columns = ["poet_name", "era_name", "meter_name", "poem_type_name", "is_free_verse", "body"]
    with open(HERE / "classical.txt", "w", encoding="utf-8", newline="\n") as out:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=columns):
            for p in batch.to_pylist():
                if p["era_name"] not in ERAS or p["poem_type_name"] != "عمودي" or p["is_free_verse"]:
                    continue
                if p["poet_name"] == "المتنبي":
                    stats["by Al-Mutanabbi"] += 1
                    continue
                poem = []
                for line in p["body"].split("\n"):
                    parts = [clean(x) for x in line.split("\t")]
                    if len(parts) == 2 and all(8 <= len(x) <= 60 for x in parts):
                        poem.append(parts)
                if len(poem) < 2:
                    stats["fewer than 2 complete verses"] += 1
                    continue
                keys = [key(v) for v in poem]
                quoted = sum(key((half,)) in halves for v in poem for half in v)
                if quoted >= 2 or any(k in verses for k in keys):
                    stats["quotes Al-Mutanabbi"] += 1
                    continue
                if sum(k in seen for k in keys) >= len(keys) / 2:
                    stats["duplicate"] += 1
                    continue
                seen.update(keys)
                meter = clean(p["meter_name"] or "")
                if stats["kept"]:
                    out.write("\n")
                out.write(f"# {meter}\n" + "".join(f"{a} * {b}\n" for a, b in poem))
                stats["kept"] += 1
                n_verses += len(poem)
    print("poems:", dict(stats))
    size = (HERE / "classical.txt").stat().st_size
    print(f"classical.txt: {stats['kept']} poems, {n_verses} verses, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
