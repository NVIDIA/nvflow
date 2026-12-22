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
"""Self-contained English comparison report. Model output is always rendered as text."""

from __future__ import annotations

from html import escape

_STYLE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trace comparison</title><style>
body{font:16px/1.5 system-ui;max-width:960px;margin:3rem auto;padding:0 1rem;color:#1a3033}
h1,h2{letter-spacing:-.03em} h2{border-top:2px solid #13766b;padding-top:.65rem;margin-top:2rem}
p{max-width:84ch}a,summary{color:#006558}summary{cursor:pointer}
article{border-left:3px solid #adcfc7;padding-left:1em;margin:1.3em 0}
section{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.5rem;border-bottom:1px solid #dae4e1;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#edf5f3}
small{color:#486066}details{padding:.55em 0;border-bottom:1px solid #dae4e1}
:target{background:#fffae5}p,code,summary{overflow-wrap:anywhere}
</style><body><h1>Trace comparison</h1>"""

_LABELS = {
    "models": ("Reference", "Learner"),
    "checkpoints": ("Earlier", "Later"),
    "repeats": ("First attempt", "Second attempt"),
}


def _table(columns: list[str], rows: list[list]) -> str:
    header = "".join(f"<th>{escape(label)}</th>" for label in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows
    )
    return (
        f"<section><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></section>"
    )


def _example(row: dict, labels: tuple[str, str]) -> str:
    a, b = row["left"], row["right"]
    reference = escape(str(row["id"]))
    lines = [
        f"{label} L{escape(str(side['line']))} {escape(str(side['outcome']))}"
        + (f" ({side['reward']:.3f})" if side.get("reward") is not None else "")
        for label, side in zip(labels, (a, b), strict=True)
    ]
    text = [
        f'<details id="{reference}"><summary><b>{reference}</b> · {lines[0]} · {lines[1]}</summary>'
    ]
    if row["candidate_success_line"] is not None:
        text.append(
            f"<p>Successful candidate attempt on this task · line {escape(str(row['candidate_success_line']))}</p>"
        )
    for name, review in row["reviews"].items():
        title = escape(name.replace("_", " ").title())
        if review["status"] != "complete":
            text.append(f"<p>{title} · {escape(review['status'].replace('_', ' '))}</p>")
            continue
        preference = {
            "left": labels[0],
            "right": labels[1],
            "tie": "Tie",
            "unranked": "No ranking",
        }[review["preference"]]
        text.append(f"<h4>{title} · {preference}</h4>")
        if review.get("excerpted"):
            text.append("<p>Long tool results were excerpted. Check the original observations.</p>")
        for key, label in (
            ("divergence", "Key difference"),
            ("behavior", "Behavior"),
            ("test", "Test"),
        ):
            text.append(f"<p><b>{label}</b>　{escape(review[key])}</p>")
        text.append(
            f"<small>ATIF steps · {labels[0]} {escape(str(review['left_steps']))} · "
            f"{labels[1]} {escape(str(review['right_steps']))}</small>"
        )
        if "aspects" in review:
            text.append(
                _table(
                    ["Aspect", "Observation", "A steps", "B steps"],
                    [
                        [
                            key.replace("_", " "),
                            note["observation"],
                            note["left_steps"],
                            note["right_steps"],
                        ]
                        for key, note in review["aspects"].items()
                    ],
                )
            )
    return "".join(text) + "</details>"


def render(summary: dict, rows: list[dict]) -> str:
    stats = summary["stats"]
    labels = _LABELS[stats["mode"]]
    a, b = labels
    out = [
        _STYLE,
        f"<p>A = {a} · B = {b} · {stats['matched']} pairs across {stats['tasks']} tasks</p>",
    ]
    if stats["mode"] == "repeats":
        out.append(
            "<p>These are paired attempts from one run. Contrasting outcomes are sampled first. "
            "Side preferences do not rank models.</p>"
        )
    if stats["mode"] == "models":
        out.append(
            "<p>Reference use · "
            + (
                "analysis only"
                if stats["reference_use"] == "analysis_only"
                else "eligible for distillation review"
            )
            + "</p>"
        )
    for name, dim in stats["dimensions"].items():
        if not dim["sampled"]:
            continue
        completed = dim["status"].get("complete", 0)
        mix = ", ".join(f"{key} × {n}" for key, n in sorted(dim["completed_outcomes"].items()))
        out.append(
            f"<p><b>{escape(name.replace('_', ' ').title())} · {completed}/{dim['sampled']} "
            f"sampled pairs reviewed</b> · {escape(mix) or 'no completed outcomes'}.</p>"
        )
        skipped = dim["status"].get("input_too_large", 0)
        if skipped:
            out.append(
                f"<p>{skipped} pairs exceeded the input budget. Preferences apply only to "
                "the reviewed subset. Longer trajectories may show different behavior.</p>"
            )
        if dim["excerpted"]:
            out.append(
                f"<p>{dim['excerpted']} completed reviews used excerpts of long tool results.</p>"
            )
    review = summary.get("synthesis")
    selected = set()
    if review:
        out.append("<h2>What could the learner acquire?</h2>")
        if review["status"] != "complete":
            out.append(f"<p>AI synthesis · {escape(review['status'].replace('_', ' '))}</p>")
        else:
            out.append(f"<p>{escape(review['overview'])}</p>")
            out.append(
                f"<small>Based on aggregate counts and {len(review['example_keys'])} "
                f"pair reviews across {review['example_tasks']} distinct tasks.</small>"
            )
            for item in review["findings"]:
                out.append(
                    f"<article><b>{escape(item['observation'])}</b>"
                    f"<p>Alternative explanation · {escape(item['alternative'])}</p>"
                    f"<p>Experiment · {escape(item['experiment'])}</p>"
                )
                for ref in item["evidence"]:
                    pair = ref.split(".")[0]
                    selected.add(pair)
                    out.append(f'<a href="#{escape(pair)}">{escape(ref)}</a> ')
                out.append("</article>")
    out.append(
        f"<p>Tasks with a paired candidate failure · {stats['tasks_with_candidate_failure']}. "
        f"Of these, tasks with a successful candidate attempt · {stats['also_passed']}. "
        "Inspect those attempts before considering self-distillation. A passing score alone cannot identify the strategy.</p>"
    )
    out.append(
        "<h2>Process quality</h2><p>Preferences must agree after swapping sides. Observations come from the first order. "
        "A process preference can differ from the task result.</p>"
    )
    counts = []
    for name, values in stats["dimensions"].items():
        pref = values["preferences"]
        counts.append(
            [
                name.replace("_", " "),
                *(pref.get(k, 0) for k in ("left", "right", "tie", "unranked")),
                values["status"].get("complete", 0),
                stats["matched"],
            ]
        )
    out.append(_table(["Dimension", a, b, "Tie", "Unranked", "Reviewed", "Pairs"], counts))
    for name, values in stats["dimensions"].items():
        if values["aspect_coverage"]:
            out.append(
                "<p>Pairs with cited observations · "
                + escape(
                    " · ".join(
                        f"{k.replace('_', ' ')} {v}" for k, v in values["aspect_coverage"].items()
                    )
                )
                + "</p>"
            )
        if values["sampling"] != "random":
            out.append(
                f"<p>Selection prioritized {escape(values['sampling'].replace('_', ' '))}. "
                "Sampled preferences may differ from the full collection.</p>"
            )
        other = [
            f"{k.replace('_', ' ')} {v}" for k, v in values["status"].items() if k != "complete"
        ]
        if other:
            out.append(f"<p>{escape(name)} · {escape(' · '.join(other))}</p>")
    out.append("<h2>Task outcomes</h2>")
    outcomes = stats["outcomes"]
    categories = ("pass", "partial", "fail", "unknown")
    rewards = stats["rewards"]
    if rewards["reported"]:
        out.append(
            f"<p>Mean reward across {rewards['reported']} pairs with both scores · "
            f"{a} {rewards['left_mean']:.3f} · {b} {rewards['right_mean']:.3f} · "
            f"{b} minus {a} {rewards['mean_delta']:+.3f}.</p>"
        )
    out.append(
        _table(
            [a + " / " + b, *(key.title() for key in categories)],
            [
                [key.title(), *(outcomes.get(f"{key}/{k}", 0) for k in categories)]
                for key in categories
            ],
        )
    )
    out.append(f"<h3>{b} minus {a}</h3>")
    out.append(
        _table(
            ["Metric", "Mean change", "Reported pairs"],
            [
                [
                    k.removeprefix("obs_").replace("_", " "),
                    "—" if v["mean"] is None else f"{v['mean']:+.2f}",
                    v["reported"],
                ]
                for k, v in stats["deltas"].items()
            ],
        )
    )
    out.append(
        _table(
            ["Collection", "Eligible", "Masked", "Unpaired"],
            [
                [k, v["eligible"], v["masked"], v["unpaired"]]
                for k, v in summary["study"]["collections"].items()
            ],
        )
    )
    out.append(
        "<h2>Pair evidence</h2><p>Line numbers refer to each collection’s rollouts.jsonl. "
        'Step numbers refer to its Gym ATIF export. Expand a pair to see the evidence. See <a href="pairs.jsonl">pairs.jsonl</a> for all pairs.</p>'
    )
    shown = 0
    for row in rows:
        if row["id"] in selected or (
            shown < 100 and any(r["status"] != "not_sampled" for r in row["reviews"].values())
        ):
            out.append(_example(row, labels))
            shown += 1
    out.append(
        f"<small>Showing {shown} pairs, including all synthesis citations. "
        "Check the source events before treating a hypothesis as a training target.</small></body></html>"
    )
    return "\n".join(out)
