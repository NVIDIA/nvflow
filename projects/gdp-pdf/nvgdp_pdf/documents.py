# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Prepare your PDFs for task generation: page text and page images, and the document list.

The project ships no documents. You list your PDFs in a JSONL file, one object per line:

    {"pdf": "/data/pdfs/report.pdf", "domain": "Finance/Investing", "document_type": "annual_report"}

`domain` must be one of the domains of the cards in data/sdg (card_domains), spelled as there: a document in
any other domain would get no task, so its row fails here. `document_type` is free text. Each PDF is
prepared by NeMo Gym's GDP.pdf benchmark code (`benchmarks.gdp_pdf.prepare.prepare_document`: LiteParse with
OCR, page images at 150 DPI), so generated tasks and the benchmark deliver documents to the model the same
way. The worker therefore runs where NeMo Gym is importable (workflows/documents/prepare.yaml).

Writes under `output_dir`:
    documents/<sha256>/manifest.json, pages/*.png   one folder per document, reused on a rerun
    documents.jsonl      the document list that task generation reads
    failed.jsonl         PDFs that could not be prepared, with the error
    completion.json      counts

usage: python -m nvgdp_pdf.documents --input <pdf list> --output_dir <folder>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .sdg.storage import file_hash

CARDS = Path(__file__).resolve().parents[1] / "data/sdg"


def card_domains(cards: Path = CARDS) -> list[str]:
    """The domains that have a profile card and a requester card: only their documents get tasks."""
    found = [
        {card["domain"] for card in json.loads((cards / name).read_text())}
        for name in ("profile-cards.json", "requester-cards.json")
    ]
    return sorted(found[0] & found[1])


def gym_prepare_document(pdf: Path, folder: Path) -> Path:
    from benchmarks.gdp_pdf.prepare import prepare_document  # NeMo Gym, present in its image

    return prepare_document(pdf, folder)


def prepare(
    config: dict[str, Any], prepare_document: Callable[[Path, Path], Path] = gym_prepare_document
) -> dict[str, int]:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line) for line in Path(config["input"]).read_text().splitlines() if line.strip()
    ]
    documents: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    seen: set[str] = set()
    domains = card_domains()
    for row in rows:
        pdf = Path(row["pdf"])
        try:
            if row.get("domain") not in domains:
                raise ValueError(
                    f"domain {row.get('domain')!r} has no cards; use one of: {', '.join(domains)}"
                )
            digest = file_hash(pdf)
            if digest in seen:
                continue
            seen.add(digest)
            manifest_path = prepare_document(pdf, output / "documents" / digest)
            pages = len(json.loads(Path(manifest_path).read_text())["pages"])
        except Exception as error:  # noqa: BLE001 - one bad PDF must not stop the rest
            failed.append({**row, "error": f"{type(error).__name__}: {error}"})
            continue
        documents.append(
            {
                "sha256": digest,
                "domain": row["domain"],
                "document_type": row.get("document_type") or "",
                "pdf": str(pdf),
                "document_manifest": str(manifest_path),
                "pages": pages,
            }
        )
    for name, items in (("documents.jsonl", documents), ("failed.jsonl", failed)):
        (output / name).write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        )
    counts = {"listed": len(rows), "prepared": len(documents), "failed": len(failed)}
    (output / "completion.json").unlink(missing_ok=True)
    if documents:  # a run that prepared nothing is not a finished stage
        (output / "completion.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    counts = prepare(vars(parser.parse_args()))
    print(json.dumps(counts))
    if not counts["prepared"]:
        raise SystemExit("No document was prepared; see failed.jsonl")


if __name__ == "__main__":
    main()
