"""Additional FanOutQA diagnostic using only the current row's paired articles."""

import argparse
import json
import re
from pathlib import Path

if __package__:
    from .v1_data import ROOT, render, write_records
else:
    from v1_data import ROOT, render, write_records


# Strip wikitext: templates {{...}}, refs <ref>...</ref>, links [[link|alt]] -> alt or link, headers === ===
def strip_wikitext(t: str) -> str:
    # remove <ref>...</ref>
    t = re.sub(r'<ref[^>]*?>.*?</ref>', '', t, flags=re.DOTALL)
    t = re.sub(r'<ref[^/]*?/>', '', t)
    # remove templates: {{anything}}, including nested (greedy, multi-pass)
    for _ in range(8):
        t2 = re.sub(r'\{\{[^{}]*\}\}', '', t, flags=re.DOTALL)
        if t2 == t: break
        t = t2
    # links: [[link|alt]] -> alt; [[link]] -> link
    t = re.sub(r'\[\[([^\[\]\|]+?)\|([^\[\]]+?)\]\]', r'\2', t)
    t = re.sub(r'\[\[([^\[\]\|]+?)\]\]', r'\1', t)
    # external links: [http://... text] -> text
    t = re.sub(r'\[http[^\s\[\]]+\s+([^\[\]]+?)\]', r'\1', t)
    t = re.sub(r'\[http[^\s\[\]]+\]', '', t)
    # bold/italic: '''text''' or ''text''
    t = re.sub(r"'''([^']+)'''", r'\1', t)
    t = re.sub(r"''([^']+)''", r'\1', t)
    # headers: == foo ==
    t = re.sub(r'^=+\s*([^=]+?)\s*=+$', r'\1', t, flags=re.MULTILINE)
    # collapse whitespace
    t = re.sub(r'\n\s*\n+', '\n\n', t)
    t = re.sub(r'[ \t]+', ' ', t)
    return t.strip()


PAGE_SPLIT = re.compile(r'(?=\{\{[Ss]hort description\|)')


def build_rows(records):
    for index, row in enumerate(records):
        pages = [strip_wikitext(page) for page in PAGE_SPLIT.split(row["pos_doc"]) if page.strip()]
        pages = [s for s in pages if s][:8]
        if not pages:
            raise ValueError(f"No readable paired documents for row {index}")
        documents = "\n\n".join(f"{i}. {page[:1200]}" for i, page in enumerate(pages, 1))
        answer = row["answer"]
        if not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False, allow_nan=False)
        yield render({
            "id": f"foq_{index}", "name": "fanoutqa", "question": row["question"],
            "documents": documents, "answers": [answer],
            "supporting_ids": list(range(1, len(pages) + 1)),
            "document_policy": "paired positives, up to 8 pages, first 1200 cleaned characters per page",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/test_ood/fanoutqa_v1.jsonl")
    args = parser.parse_args()
    import pandas as pd

    frame = pd.read_parquet(args.source, columns=["question", "answer", "pos_doc"])
    write_records(build_rows(frame.to_dict("records")), args.output)


if __name__ == "__main__":
    main()
