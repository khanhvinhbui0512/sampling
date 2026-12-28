"""Pinned training pool and problem-level AIME exclusions."""

import csv
from dataclasses import dataclass
import hashlib
import re
import warnings

from ..aime_screen import RCD_AIME25, load_rcd_aime25
from ..math_base_benchmark import BENCHMARKS, _BOX, _box_end, load_benchmark, numeric_answer


AIME_HUB = "di-zhang-fdu/AIME_1983_2024"
AIME_REVISION = "3e2cc86390666c5c756622afc0eeb9e6194496bc"
AIME_FILE = "AIME_Dataset_1983_2024.csv"
MATH_HUB = "EleutherAI/hendrycks_math"
MATH_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
MATH_CONFIGS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
)
HELD_OUT_YEARS = (2024, 2025)
_LATEX_FORMAT = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|qquad|quad|enspace|thinspace|medspace|"
    r"thickspace|negthinspace)(?![a-z])|\\hspace\*?\s*\{[^{}]*\}|\\[,!;: >()\[\]]"
)
_AIME_YEAR = re.compile(r"\b(?:(202[45])\s+AIME|AIME\s+(202[45]))\b", re.IGNORECASE)


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    answer: str
    grader: str
    year: int | None = None

    @property
    def split(self):
        return problem_split(self.id)


def normalize_question(question):
    text = _LATEX_FORMAT.sub("", question.lower())
    return re.sub(r"[\s$~]", "", text)


def problem_split(problem_id):
    bucket = int(hashlib.sha256(problem_id.encode()).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    return "val" if bucket < 90 else "test"


def boxed_answer(solution):
    match = next(iter(reversed(list(_BOX.finditer(solution)))), None)
    if match is None:
        return None
    end = _box_end(solution, match.end())
    return (solution[match.end():end].strip() or None) if end is not None else None


def _answer_key(answer):
    numeric = numeric_answer(answer, allow_degrees=True)
    return numeric if numeric is not None else normalize_question(answer)


def deduplicate(candidates, holdouts):
    """Apply the held-out keys before assigning any split, preferring historical AIME copies."""
    held_out_texts = {normalize_question(row.question) for row in holdouts}
    held_out_answers = {(row.year, _answer_key(row.answer)) for row in holdouts}
    seen = set(held_out_texts)
    kept = []
    for row in sorted(candidates, key=lambda row: row.id):
        text = normalize_question(row.question)
        if (row.year in HELD_OUT_YEARS or _AIME_YEAR.search(row.question)
                or (row.year, _answer_key(row.answer)) in held_out_answers or text in seen):
            continue
        seen.add(text)
        kept.append(row)
    if len({row.id for row in kept}) != len(kept):
        raise ValueError("Duplicate problem ID in the filtered SDAR value pool")
    return kept


def source_revisions():
    return {
        AIME_HUB: AIME_REVISION,
        MATH_HUB: MATH_REVISION,
        **{BENCHMARKS[name].hub: BENCHMARKS[name].revision for name in ("aime24", "aime25")},
        RCD_AIME25[0]: RCD_AIME25[1],
    }


def load_problem_pool():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    holdouts = []
    for year in HELD_OUT_YEARS:
        name = f"aime{year % 100}"
        holdouts.extend(Problem(row["id"], row["question"], str(row["answer"]), name, year)
                        for row in load_benchmark(name, BENCHMARKS[name].count))
    holdouts.extend(Problem(row["id"], row["question"], str(row["answer"]), "aime25", 2025)
                    for row in load_rcd_aime25())

    candidates = []
    csv_path = hf_hub_download(AIME_HUB, AIME_FILE, repo_type="dataset", revision=AIME_REVISION)
    skipped_aime = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            year = int(row["Year"])
            question = row["Question"].strip()
            raw_answer = row["Answer"].strip()
            if year in HELD_OUT_YEARS:
                holdouts.append(Problem(row["ID"], question, raw_answer, "aime_pool", year))
            elif 1983 <= year <= 2023:
                answer = numeric_answer(raw_answer, allow_degrees=True)
                if answer is None or not question:
                    skipped_aime += 1
                    continue
                candidates.append(Problem(f"aime-{row['ID']}", question, str(answer), "aime_pool", year))

    skipped_math = 0
    for subject in MATH_CONFIGS:
        rows = load_dataset(MATH_HUB, subject, split="train", revision=MATH_REVISION)
        for index, row in enumerate(rows):
            if row["level"] != "Level 5":
                continue
            answer = boxed_answer(row["solution"])
            if answer is None:
                skipped_math += 1
                continue
            candidates.append(Problem(f"math-{subject}-{index}", row["problem"], answer, "math"))
    if skipped_aime or skipped_math:
        warnings.warn(f"Skipped {skipped_aime} unusable AIME rows and {skipped_math} MATH rows without a final box")
    return deduplicate(candidates, holdouts)
