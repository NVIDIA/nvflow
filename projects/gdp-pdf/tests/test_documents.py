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
"""Document preparation: the document list it writes, with the PDF parser replaced by a stand-in."""

import json

from nvgdp_pdf import documents
from nvgdp_pdf.sdg import inputs as sdg_inputs
from nvgdp_pdf.sdg.storage import rows as read_rows


def fake_prepare(pdf, folder):
    if pdf.name == "broken.pdf":
        raise RuntimeError("cannot parse")
    (folder / "pages").mkdir(parents=True)
    pages = []
    for number in (1, 2):
        (folder / "pages" / f"{number}.png").write_bytes(b"png")
        pages.append(
            {"page_number": number, "text": f"page {number}", "image": f"pages/{number}.png"}
        )
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"page_count": 2, "source_dpi": 150, "pages": pages}))
    return manifest


def test_prepare_writes_a_document_list_the_pipeline_accepts(tmp_path):
    rows = []
    for name, content, domain in (
        ("a.pdf", b"first", "Finance/Investing"),
        ("copy-of-a.pdf", b"first", "Finance/Investing"),  # the same file again: listed once
        ("b.pdf", b"second", "Engineering"),
        ("broken.pdf", b"third", "Finance/Investing"),
        ("no-domain.pdf", b"fourth", ""),
        ("no-card.pdf", b"fifth", "Finance"),  # not a card domain: it would get no task
    ):
        (tmp_path / name).write_bytes(content)
        rows.append({"pdf": str(tmp_path / name), "domain": domain, "document_type": "report"})
    listing = tmp_path / "pdfs.jsonl"
    listing.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "out"

    counts = documents.prepare({"input": str(listing), "output_dir": str(output)}, fake_prepare)

    assert counts == {"listed": 6, "prepared": 2, "failed": 3}
    assert json.loads((output / "completion.json").read_text()) == counts
    prepared = read_rows(output / "documents.jsonl")
    assert [(d["domain"], d["pages"], d["document_type"]) for d in prepared] == [
        ("Finance/Investing", 2, "report"),
        ("Engineering", 2, "report"),
    ]
    assert prepared[0]["sha256"] == documents.file_hash(tmp_path / "a.pdf")
    for document in prepared:  # the task-generation check accepts each row as it is
        assert sdg_inputs.check_document(document)["pages"] == 2
    failed = read_rows(output / "failed.jsonl")
    assert [row["error"].split(":")[0] for row in failed] == [
        "RuntimeError",
        "ValueError",
        "ValueError",
    ]
    assert "'Finance' has no cards; use one of: Construction" in failed[2]["error"]
