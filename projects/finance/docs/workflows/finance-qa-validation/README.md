# Cross-model validation of the finance QA verifier

The revised verifier awarded more full-credit answers to all five models held out during development. Across their 159 saved answers, 22 gained full credit in pass A and 24 in pass B. Every gain matched the numeric key and had failed the number-only format check. Every answer that earned full credit under the original recipe kept it.

## Full-credit answers

A and B are independent calls to GPT-5.2 at high reasoning effort, using the same saved policy answers in both recipe versions. The numeric column applies the numeric scorer's 0.2% relative tolerance to the extracted answer. The format column counts responses that followed the adapter's number-only instruction.

| Model | Answers | Original A / B | Revised A / B | Numeric key | Format compliant |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nemotron 3.5 Super VL | 32 | 25 / 25 | 27 / 27 | 28 | 30 |
| GPT-6.2 Astra | 32 | 23 / 23 | 27 / 27 | 28 | 28 |
| Claude Opus 5.5 | 32 | 23 / 21 | 27 / 27 | 28 | 14 |
| Kimi K3.1 Pro | 32 | 23 / 23 | 28 / 28 | 29 | 27 |
| Amazon Ergo | 31 | 21 / 21 | 28 / 28 | 28 | 24 |
| **Five held-out models** | **159** | **115 / 113** | **137 / 137** | **141** | **123** |
| Qwen4-35B-A3B (development) | 32 | 19 / 19 | 25 / 26 | 25 | 0 |

The five held-out models produced 60 distinct question-and-answer pairs. Identical pairs shared one judgment per condition. Both revised passes made the same full-credit decision for every held-out answer. Two ratings on one fee-calculation question varied between partial and incorrect. Both earned zero under the default reward policy.

## What changed

- **Formatting.** For example, four models answered `3.80%` on `test-2004`, where the key was `3.8`. Both original passes awarded partial credit. Both revised passes awarded full credit and recorded a format failure. Removing only the adapter footer while keeping the original rubric reproduced all 159 revised full-credit decisions. One footer-only judge reply was truncated and earned zero.
- **Remaining mismatch.** The revised verifier agreed with the numeric check on 155 of 159 held-out answers, up from 133 and 131 in the original passes. All four disagreements were on the Keltner Channel question, `test-2236`. Four models returned 143.49 against 143.66, a 0.118% difference. The numeric evaluator accepted it. Both revised judge passes gave partial credit because the question asks for two decimal places. Ergo exhausted its output limit on that question and had no final answer to grade.
- **Controls on other questions.** On 12 additional Hard questions, the original and revised verifiers accepted all 12 exact numbers. The original accepted 6 of 12 correct numbers wrapped in prose and Markdown. The revised verifier accepted all 12 in both passes. All three control passes withheld full credit from all 24 wrong answers, including 12 that mentioned the correct number before explicitly choosing its sign-flipped value. [Control results](format-controls.tsv)

## How to read the records

The comparison used 32 fixed questions from FinanceReasoning Hard. The question IDs were shared across models. Qwen4 was used to develop the change and is reported separately. The native Gym v0.7 worker ran both frozen finance recipes. Requests contained only the rubric, question, reference and candidate answer. The numeric comparison extracts a standalone scalar from the first or last answer line and then applies the reference tolerance. On Qwen4 it misses a correct amount given only in prose. [Original recipe](https://github.com/NVIDIA/nvflow/blob/6e38a5893830774bc10ee48ac3ba6f78fe093260/projects/finance/workflows/eval/base.yaml), [revised recipe](https://github.com/NVIDIA/nvflow/blob/6821513b6270d0d08add407451a04871c8f9b17c/projects/finance/workflows/eval/base.yaml), [dataset and license](https://huggingface.co/datasets/BUPT-Reasoning-Lab/FinanceReasoning), [benchmark paper](https://aclanthology.org/2025.acl-long.766/).

Each row records one model's answer to one question. Within a question, equal `answer_group` values mean identical candidate text. The original and footer-only columns record full credit as 1 or 0. Revised ratings use 2 for correct, 1 for partial and 0 for incorrect. Filtering the revised rating to 2 reproduces the full-credit counts above. [Per-answer verdicts](model-verdicts.tsv)
