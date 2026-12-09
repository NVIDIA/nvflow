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

"""Source check: which criteria of a task the cited pages support, and how criteria are batched by page."""

import copy


def keep_supported_criteria(task, document, result, verdicts, saved, minimum=4):
    """The task with only the criteria its pages support, or None when it cannot be used.

    A criterion the pages do not support is dropped and recorded; the task survives when the request is
    realistic, has no false premise and at least `minimum` criteria are correct. The checker only judges:
    a kept criterion is the author model's sentence, word for word.
    """
    if result.get("realistic") is not True or result.get("trick") is not False:
        return None
    kept = copy.deepcopy(task)
    survivors, dropped = [], []
    for criterion in kept["verifier_metadata"]["criteria"]:
        verdict = verdicts[criterion["index"]]
        resolved = verdict.get("evidence_pages")
        if verdict["verdict"] == "ambiguous" and criterion.get("kind") == "implicit":
            # Supported by the pages but not required by the request. Kept as optional: never a
            # requirement and never part of a reward.
            criterion["optional"] = True
            criterion["optional_reason"] = verdict.get("reason")
            survivors.append(criterion)
            continue
        if (
            verdict["verdict"] != "correct"
            or not resolved
            or any(type(n) is not int or not 1 <= n <= document["pages"] for n in resolved)
        ):
            dropped.append(
                {
                    "index": criterion["index"],
                    "criterion": criterion["criterion"],
                    "verdict": verdict["verdict"],
                    "reason": verdict.get("reason"),
                }
            )
            continue
        criterion["authored_evidence_pages"] = criterion["evidence_pages"]
        criterion["evidence_pages"] = sorted(set(resolved))
        survivors.append(criterion)
    optional = [criterion for criterion in survivors if criterion.get("optional")]
    survivors = [criterion for criterion in survivors if not criterion.get("optional")]
    if len(survivors) < minimum:
        return None
    for index, criterion in enumerate(survivors, 1):
        criterion["authored_index"] = criterion["index"]
        criterion["index"] = index
    # Only required criteria are graded. Optional ones are kept in `source`.
    kept["verifier_metadata"]["criteria"] = survivors
    kept["source"].update(
        source_verified=True,
        source_review=str(saved),
        dropped_criteria=dropped,
        optional_criteria=optional,
    )
    return kept


def source_batches(criteria, page_count):
    """Criteria grouped so that each group's cited pages number at most 50: [(criteria, sorted pages), ...]."""
    batches, subset, numbers = [], [], set()
    for criterion in criteria:
        evidence = set(criterion["evidence_pages"])
        if not evidence or len(evidence) > 50 or not all(1 <= n <= page_count for n in evidence):
            raise ValueError("Criterion evidence cannot fit a complete source-check request")
        if subset and len(numbers | evidence) > 50:
            batches.append((subset, sorted(numbers)))
            subset, numbers = [], set()
        subset.append(criterion)
        numbers.update(evidence)
    if subset:
        batches.append((subset, sorted(numbers)))
    return batches
