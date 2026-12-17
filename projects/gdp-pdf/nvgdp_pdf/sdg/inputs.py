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

"""Inputs of task generation: prepared documents, the user draw, and the value of the conditioning slot.

Document preparation is an input. A document row names a manifest with one entry per page
(`page_number`, `text`, `image`); how the text was extracted (embedded text, OCR) is recorded and never
assumed. Nothing here opens the PDF, extracts text or renders pages.

The user draw (one role and one voice per document, cards.assign_cards) uses the same seed whatever the
conditioning, so a document gets the same user with every combination of the switches.
"""

import copy
import json
import os
import random
from pathlib import Path

from .cards import assign_cards
from .storage import digest, rows


def manifest_pages(manifest_path):
    """Pages in order, with each image resolved to an absolute path. Raises on a manifest the pipeline cannot use."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    pages = sorted(manifest.get("pages") or [], key=lambda page: page["page_number"])
    if not pages or [page["page_number"] for page in pages] != list(range(1, len(pages) + 1)):
        raise ValueError(f"Manifest pages must be numbered 1..N without gaps: {manifest_path}")
    result = []
    for page in pages:
        if not isinstance(page.get("text"), str) or not page.get("image"):
            raise ValueError(f"Page {page['page_number']} needs text and image: {manifest_path}")
        image = Path(page["image"])
        result.append(
            {**page, "image": str(image if image.is_absolute() else manifest_path.parent / image)}
        )
    return manifest, result


def check_document(document):
    """What is known about one prepared document, for the run record."""
    manifest, pages = manifest_pages(document["document_manifest"])
    missing = [page["page_number"] for page in pages if not Path(page["image"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Page images missing for pages {missing[:5]}: {document['document_manifest']}"
        )
    return {
        "sha256": document["sha256"],
        "pages": len(pages),
        "text_extraction": manifest.get("text_extraction")
        or manifest.get("parser")
        or "not recorded",
        "text_characters": sum(len(page["text"]) for page in pages),
        "empty_text_pages": [
            page["page_number"] for page in pages if len(page["text"].strip()) < 20
        ],
    }


def document_inputs(document, view_dir):
    """(pages, document text, page images) for a model call, all from the manifest.

    The call helper labels each image with the page number it reads from the file name, so the images are
    linked as 0001.<suffix>, 0002.<suffix>, ... under view_dir. The text block is "Page N" then the page's text.
    """
    _, pages = manifest_pages(document["document_manifest"])
    view_dir = Path(view_dir)
    view_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for page in pages:
        source = Path(page["image"]).resolve()
        link = view_dir / f"{page['page_number']:04d}{source.suffix}"
        if not (link.is_symlink() and os.readlink(link) == str(source)):
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(source)
        images.append(link)
    text = "\n\n".join(f"Page {page['page_number']}\n{page['text']}" for page in pages)
    return pages, text, images


def load_hard_spots(paths, max_sweeps=8, max_parts=6, wrong_value_first=False):
    """{document sha: the hard spots the author is shown} from the score stage's hard-spots.jsonl files.

    A hard spot is one sweep with the parts the student got wrong or left out (student_probe.hard_spots). Shown per
    document: the sweeps with the most parts missed in some tries but not all (those are within the student's
    reach), max_sweeps in all; within a sweep those parts first, the most often missed first, max_parts in all.
    With wrong_value_first, among the parts missed sometimes (and again among those missed always) the ones
    where the student stated a wrong value come before the ones it only left out.
    Documents with no hard spot are not in the result.
    """
    result = {}
    for path in paths:
        for row in rows(path):
            spots = sorted(
                row["spots"],
                key=lambda spot: -100
                * sum(part["wrong_tries"] < part["tries"] for part in spot["parts"])
                - len(spot["parts"]),
            )
            if spots:
                result[row["sha256"]] = [
                    {
                        **spot,
                        "parts": sorted(
                            spot["parts"],
                            key=lambda part: (
                                part["wrong_tries"] == part["tries"],
                                wrong_value_first and not part["said"],
                                -part["wrong_tries"],
                            ),
                        )[:max_parts],
                    }
                    for spot in spots[:max_sweeps]
                ]
    return result


def assign(documents, profiles, styles, conditioning, settings, catalog=None, hard_spots=None):
    """One pair per document: the document, the user draw and the slot's value.

    `conditioning` is the run's two switches ({"skills": ..., "failures": ...}; pipeline.conditioned_on):
    skills    skills for each task, drawn from `catalog` (the skill list with its sampling weights);
    failures  the document's hard spots from `hard_spots` (load_hard_spots). A document where the probe
              found no failure gets no pair: no task is written for it.
    With both off the slot is empty. Documents without a profile or style card for their domain are left
    out, whatever the conditioning.
    """
    from .pipeline import (
        PROJECT,
        conditioned_on,
        prompt_files,
        sample_lengths,
        sample_shapes,
        skill_catalog,
    )

    name = conditioned_on(conditioning)
    with_skills, with_failures = (bool(conditioning.get(key)) for key in ("skills", "failures"))
    if (
        isinstance(catalog, dict) and "skills" in catalog
    ):  # a skill file: the settings name the one to use
        catalog = skill_catalog(PROJECT / prompt_files(settings)["skills"])
    if with_skills and not catalog:
        raise ValueError("Skill conditioning needs the skill catalog")
    if with_failures and hard_spots is None:
        raise ValueError("Failure conditioning needs the student's hard spots")
    limit = settings["documents"].get("max_pages")
    pool = [d for d in documents if not limit or d["pages"] <= limit]
    count = settings["assign"]["tasks_per_document"]
    # The profile and style draws come before the skill draw on the same generator, so they do not depend
    # on the catalog: an empty catalog gives a run without skill conditioning the identical user draw.
    drawn = assign_cards(
        pool,
        profiles,
        styles,
        catalog if with_skills else [],
        settings["assign"]["seed"],
        count,
    )
    shapes = None
    if settings["assign"].get("shapes"):
        by_domain = json.loads((PROJECT / settings["assign"]["shapes"]).read_text())["shapes"]
        shapes = [
            {"domain": domain, "criteria": c, "implicit": i, "avoid": a}
            for domain, found in by_domain.items()
            for c, i, a in found
        ]
    pairs = []
    for pair in drawn:
        sha = pair["document"]["sha256"]
        # The rubric plan depends on the document alone, so it is the same whatever the conditioning.
        plan = (
            sample_shapes(
                shapes,
                pair["document"]["domain"],
                random.Random(f"{settings['assign']['seed']}:shape:{sha}"),
                count,
                settings["validator"]["max_criteria"],
                settings["validator"]["max_avoid"],
            )
            if shapes
            else None
        )
        # So does the planned length of each request.
        words = (
            sample_lengths(
                settings["assign"]["request_words"],
                random.Random(f"{settings['assign']['seed']}:words:{sha}"),
                count,
            )
            if settings["assign"].get("request_words")
            else None
        )
        slot = {}
        if with_skills:
            slot["modes"] = pair["modes"]
        if with_failures:
            if not hard_spots.get(sha):
                continue
            slot["failures"] = copy.deepcopy(hard_spots[sha])
        pairs.append(
            {
                "pair_id": digest([sha, "sdg", name, pair["card_id"]])[:20],
                "document_pair_id": pair["pair_id"],
                "conditioned_on": name,
                "document": pair["document"],
                "tuple": pair["tuple"],
                "card_id": pair["card_id"],
                "conditioning": slot,
                **({"shape": plan} if plan else {}),
                **({"request_words": words} if words else {}),
                # calls.task_row copies `modes` into each task's source record.
                "modes": summarize(name, slot),
            }
        )
    return pairs


def summarize(name, slot):
    """A short record of what the slot held, kept on every task."""
    record = {"conditioned_on": name}
    if "modes" in slot:
        record["per_task"] = slot["modes"]["per_task"]
    if "failures" in slot:
        spots = slot["failures"]
        record["failures"] = {
            "sweeps": len(spots),
            "parts": sum(len(spot["parts"]) for spot in spots),
        }
    return record
