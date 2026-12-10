"""Rank registered hypotheses from task semantics and a label-free data profile."""

from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from .archive import search
from .recipes import compatible

EVIDENCE = Path(__file__).with_name("evidence.json")


def plan(task, x, profile, slots, index=None, exclude=(), include_diverse=False, profile_scope="base",
         include_paired=False):
    if slots < 1:
        raise ValueError("The screening budget must be positive")
    bank = compatible(task, x)
    control, *rest = bank
    priorities = {
        "hist_ordinal": 6, "hist_frequency": 2, "extra_trees_ordinal": 4,
        "linear_onehot": 3, "linear_rare": 3, "hist_calendar": 9, "linear_calendar": 7,
        "hist_titanic": 7, "linear_titanic": 8, "text_char": 8,
        "text_word_char": 7, "text_stem": 6, "text_word_only": 3,
        "hist_spaceship": 8, "linear_spaceship": 7,
    }
    reasons = {}
    if task.multi_target:
        priorities["extra_trees_ordinal"] = 10
        reasons["multi-target-partitions"] = "Compare shared and target-specific tree partitions on the same splits."
    if task.calendar:
        reasons["calendar"] = "Known calendar fields can express cycles and work-hour regimes."
    if task.titanic:
        reasons["domain-features"] = "Names and declared household counts are available row-locally."
    if task.spaceship:
        reasons["domain-features"] = "Cabin structure and expense totals use only the current row."
    if task.text:
        reasons["text-representation"] = "Short messages may contain misspellings, morphology and formatting."
    cardinality = ("base_categorical_max_cardinality" if profile_scope == "base"
                   else "categorical_max_cardinality")
    if profile[cardinality] >= 32 and not task.text:
        priorities["hist_frequency"] = 9
        priorities["linear_rare"] = 7
        reasons["category-encoding"] = "A categorical column has at least 32 development levels."
    ordered = [control, *sorted(rest, key=lambda recipe: -priorities[recipe.name])]
    screen = {"neutral": [r.name for r in bank[:slots]], "guided": [r.name for r in ordered[:slots]]}
    if include_diverse:
        anchors = [control]
        if not task.text:
            anchors.extend(next(r for r in bank if r.model == model and r.engineering == "none")
                           for model in ("extra_trees", "hist"))
        diverse = [*anchors, *(recipe for recipe in ordered if recipe not in anchors)]
        screen["diverse"] = [r.name for r in diverse[:slots]]
    evidence = json.loads(EVIDENCE.read_text())
    topics = {topic for recipe in bank for topic in recipe.evidence}
    citations = [row for row in evidence if row["topic"] in topics and row.get("competition") not in exclude]
    archive_hits = []
    if index is not None:
        if not Path(index).is_file():
            raise FileNotFoundError(index)
        with sqlite3.connect(index) as db:
            modality = "text" if task.text else "tabular"
            for stage in ("preprocessing", "feature-engineering", "validation", "modeling", "ensemble"):
                archive_hits.extend(search(db, modality, None, stage, None, exclude, 5))
    available = compatible(task, x, include_paired=True) if include_paired else bank
    return {
        "baseline": control.name,
        "screen": screen,
        "recipes": {r.name: asdict(r) for r in available},
        "priority_profile_scope": profile_scope, "reasons": reasons, "evidence_cards": citations, "archive_leads": archive_hits,
        "archive_leads_role": "review only; unverified archive tags do not change executable priorities",
    }
