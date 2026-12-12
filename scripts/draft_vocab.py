#!/usr/bin/env python3
"""Build an MTP draft vocabulary (`--mtp-draft-vocab`) from the tokens a corpus uses.

The drafts only propose tokens (the verify pass scores them with the full LM head), so their head
needs the rows of tokens that occur in practice. Each draft step reads every row of it: on
Qwen4-35B-A3B (RTX 5090), the 50k tokens seen in 41M tokens of chat data, plus all ids below
20000, read half the bytes of a 106k-token list, for 1.3-1.7% more decode speed and the same
output.

    scripts/draft_vocab.py OUT.bin CORPUS.jsonl... [--base BASE.bin] [--low 20000] [--top N]

CORPUS: carbon teacher-dataset shards (`--teacher-dataset`: `prompt_ids` and `output_ids` per
line, the outputs counted twice). BASE: an existing vocabulary to stay inside (e.g. one that leaves
out special tokens). OUT: little-endian u32 token ids, sorted.
"""
import argparse
import collections
import json
import struct


def read_ids(path):
    raw = open(path, "rb").read()
    return set(struct.unpack("<%dI" % (len(raw) // 4), raw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("corpus", nargs="+")
    ap.add_argument("--base", help="keep only ids in this vocabulary file")
    ap.add_argument("--low", type=int, default=20000, help="also keep every id below this (common merges)")
    ap.add_argument("--top", type=int, default=0, help="keep only the N most frequent seen tokens (0: all)")
    a = ap.parse_args()
    cnt = collections.Counter()
    for p in a.corpus:
        for line in open(p):
            try:
                s = json.loads(line)
            except ValueError:
                continue
            cnt.update(s.get("prompt_ids", []))
            out = s.get("output_ids", [])
            cnt.update(out)
            cnt.update(out)
    base = read_ids(a.base) if a.base else None
    ranked = [t for t, _ in cnt.most_common() if base is None or t in base]
    if a.top:
        ranked = ranked[: a.top]
    low = {i for i in range(a.low) if base is None or i in base}
    ids = sorted(set(ranked) | low)
    with open(a.out, "wb") as f:
        f.write(struct.pack("<%dI" % len(ids), *ids))
    tot = sum(cnt.values())
    kept = sum(cnt[t] for t in ids)
    print(f"{len(ids)} tokens ({len(ranked)} seen), {kept / max(tot, 1):.4%} of the corpus tokens")


if __name__ == "__main__":
    main()
