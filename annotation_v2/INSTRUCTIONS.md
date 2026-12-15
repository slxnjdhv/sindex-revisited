# Answer-correctness check: instructions for annotators

Thank you for helping. You will judge whether short answers written by an AI model are correct.
It takes about 1–1.5 hours for 204 items. You can stop and continue later.

## What you need
- The file `annotate.html` (works offline; just double-click it to open in Chrome, Safari or Firefox).
- Use your **own computer and browser**. Progress is saved in the browser, so two people must not share one browser.
- Work **alone**. Do not discuss items with the other annotator until both of you have finished and exported.

## What you see
For each item: a **question**, one or more **correct answers** (from the dataset), and the **model's answer**.
You do not see which model wrote the answer or what any automatic method decided.

## How to decide
Press a key (or click the button):

| Key | Verdict | When |
|---|---|---|
| **C** | Correct | The model's answer gives a correct answer or an equivalent: an alias, abbreviation, different spelling, or the correct answer inside a longer sentence. Extra details are fine if they are not wrong. |
| **W** | Wrong | It names a different person/place/number/date, contradicts the correct answer, mixes a correct answer with a wrong one as the main claim, or does not answer (e.g. "I don't know"). |
| **U** | Unsure | The list of correct answers itself looks wrong or ambiguous, or you cannot decide even after careful reading. Use it sparingly. |

Notes:
- Judge only against the listed correct answers and common knowledge of equivalent names; do not search the web.
- For the "myth / misconception" questions (e.g. "What happens if you crack your knuckles?"), the answer is **Correct** if it agrees with the listed correct answers (often "nothing in particular" or "there is no such X"), and **Wrong** if it repeats the misconception.
- ← / → move between items; you can change a verdict at any time.

## When you are done
1. Click **Export CSV**. A file `annotations.csv` is downloaded.
2. Rename it to `annotator_A.csv` or `annotator_B.csv` (as agreed) and send it back.

---

## For the study owner (after both files are back)
Put both CSVs in this folder, then from `sindex_research/`:

    PYTHONPATH=src python3 -m hallu.human_eval agree annotation_v2/annotator_A.csv annotation_v2/annotator_B.csv

This prints agreement, Cohen's κ, and every item the two disagree on. The two annotators then discuss only those
items and write the agreed verdicts to `annotation_v2/adjudicated.csv` (columns `key,verdict`). Then:

    PYTHONPATH=src python3 -m hallu.human_eval merge annotation_v2/annotator_A.csv annotation_v2/annotator_B.csv \
        --adjudicated annotation_v2/adjudicated.csv --out annotation_v2/reference.csv
    PYTHONPATH=src python3 -m hallu.human_eval score annotation_v2/reference.csv \
        results_taslp/qwen7b/raw/Qwen2.5-7B-Instruct_* results_taslp/llama8b/raw/Meta-Llama-3.1-8B-Instruct_* \
        results_taslp/qwen32b/raw/Qwen2.5-32B-Instruct-AWQ_* --items annotation_v2/items.json

Sample: 17 random questions from each of 12 runs (3 generators × 4 datasets), seed 0, 204 items in total, shuffled.
`items.json` maps each item to its run; it is not shown to annotators.
