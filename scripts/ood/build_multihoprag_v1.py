"""Build MultiHopRAG v1 inputs from the public queries and article corpus.

Appendix B.1 specifies up to five supporting articles, ten documents in all,
and seed 42. This builder retains complete articles and logs their order.
It never inserts annotated facts or the reference answer into the prompt.
"""

import argparse
import json
import random
from pathlib import Path

if __package__:
    from .v1_data import ROOT, render, write_records
else:
    from v1_data import ROOT, render, write_records


def build_rows(queries, corpus, seed=42, require_evidence=False):
    urls, titles = {}, {}
    for i, article in enumerate(corpus):
        if not article["title"].strip() or not article["body"].strip():
            raise ValueError(f"Empty article at position {i}")
        if article.get("url"):
            if article["url"] in urls:
                raise ValueError(f"Duplicate corpus URL at position {i}")
            urls[article["url"]] = i
        titles.setdefault(article["title"], []).append(i)

    rng = random.Random(seed)
    excluded = 0
    for index, item in enumerate(queries):
        evidence = item["evidence_list"]
        if not evidence and require_evidence:
            excluded += 1
            continue
        # Prefer URL identity. A title-only reference must be unambiguous.
        article_ids = []
        for ref in evidence:
            if ref.get("url"):
                pos = urls.get(ref["url"])
            else:
                matches = titles.get(ref.get("title"), [])
                pos = matches[0] if len(matches) == 1 else None
            if pos is None:
                raise ValueError(f"Unresolved evidence in query {index}")
            if ref.get("fact") and ref["fact"] not in corpus[pos]["body"]:
                raise ValueError(f"Article {pos} lacks its annotated evidence for query {index}")
            if pos not in article_ids:
                article_ids.append(pos)
        positive = article_ids[:5]
        # Never reintroduce a sixth supporting document as a distractor.
        pool = [i for i in range(len(corpus)) if i not in article_ids]
        if len(pool) < 10 - len(positive):
            raise ValueError(f"Not enough distinct distractors for query {index}")
        selected = positive + rng.sample(pool, 10 - len(positive))
        rng.shuffle(selected)
        docs = "\n\n".join(
            f"{number}. {corpus[pos]['title']}: {corpus[pos]['body']}"
            for number, pos in enumerate(selected, 1)
        )
        yield render({
            "id": f"mhr_{index}", "name": "multihoprag",
            "question": item["query"], "documents": docs, "answers": [item["answer"]],
            "supporting_ids": [j for j, pos in enumerate(selected, 1) if pos in positive],
            "question_type": item.get("question_type"), "sampling_seed": seed,
            "corpus_indices": selected, "source_gold_count": len(article_ids),
        })
    if excluded:
        print(f"Excluded {excluded} queries without evidence by explicit request")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/multihoprag")
    parser.add_argument("--output", type=Path, default=ROOT / "data/test_ood/multihoprag_v1.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-evidence", action="store_true",
                        help="Restrict to questions with annotated evidence and report exclusions")
    args = parser.parse_args()
    queries, corpus = [json.loads((args.source / name).read_text(encoding="utf-8"))
                       for name in ("MultiHopRAG.json", "corpus.json")]
    write_records(build_rows(queries, corpus, args.seed, args.require_evidence), args.output)


if __name__ == "__main__":
    main()
