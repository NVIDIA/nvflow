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

"""The user draw: the role, the voice and the skills each document's tasks are written for."""

import collections
import random

from .storage import digest

# How many distinct skills one task stresses, as (skills, weight). Each generated task draws its number of
# skills at these rates.
MODES_PER_TASK = [(1, 19), (2, 23), (3, 24), (4, 20), (5, 9), (6, 1), (7, 1)]


def sample_modes(catalog, rng, tasks=3):
    """For each task draw how many skills it stresses (MODES_PER_TASK), then that many distinct skills weighted
    by how often the student fails at each (`weight`). Definitions are listed once."""
    available = [mode for mode in catalog if mode.get("weight", 0) > 0]
    per_task, used = [], {}
    for _ in range(tasks):
        count = rng.choices(
            [n for n, _ in MODES_PER_TASK], weights=[w for _, w in MODES_PER_TASK], k=1
        )[0]
        pool, chosen = list(available), []
        for _ in range(min(count, len(pool))):
            mode = rng.choices(pool, weights=[m["weight"] for m in pool], k=1)[0]
            chosen.append(mode["id"])
            used[mode["id"]] = mode
            pool.remove(mode)
        per_task.append(chosen)
    return {
        "per_task": per_task,
        "definitions": [
            {key: used[i][key] for key in ["id", "name", "description"]} for i in sorted(used)
        ],
    }


def assign_cards(documents, profiles, styles, catalog, seed=1, tasks_per_document=3):
    """One draw per document: a role from the profile cards of the document's domain (a card for its document
    type when there is one), a voice from that domain's requester cards, and skills per task (sample_modes;
    none for an empty catalog). The role and voice draws come first, so they do not depend on the catalog."""
    by_domain, style_by_domain = collections.defaultdict(list), collections.defaultdict(list)
    for card in profiles:
        by_domain[card["domain"]].append(card)
    for card in styles:
        style_by_domain[card["domain"]].append(card)
    pairs = []
    for document in sorted(documents, key=lambda d: d["sha256"]):
        pool, voices = by_domain.get(document["domain"]), style_by_domain.get(document["domain"])
        if not pool or not voices:
            continue
        rng = random.Random(f"{seed}:{document['sha256']}")
        exact = [
            card
            for card in pool
            if document.get("document_type")
            in [card["document_type"], *card.get("compatible_document_types", [])]
        ]
        rest = [card for card in pool if card not in exact]
        rng.shuffle(exact)
        rng.shuffle(rest)
        profile = (exact + rest)[0]
        style = rng.choice(voices)
        pairs.append(
            {
                "pair_id": digest([document["sha256"], "cards", profile["id"]])[:20],
                "document": document,
                "tuple": {"role": profile["role"], "voice": style["voice"]},
                "modes": sample_modes(catalog, rng, tasks_per_document),
                "card_id": profile["id"] + "|" + style["id"],
            }
        )
    return pairs
