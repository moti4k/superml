"""Match a task profile to sourced, falsifiable ML mechanisms."""

import argparse
import json
from pathlib import Path
import sqlite3

from .assessment import promote
from .techniques import search
from ml_system.archive import search as archive_search

# Historical observations identify candidates for testing. They carry no performance estimate.
CARDS = (
    ("grouped-cv", "validation", ("repeated-entities",),
     "Hold out whole entities and quantify the gap against row-wise validation.",
     "An entity can be recovered before using targets or validation errors."),
    ("time-series-cv", "validation", ("time-order",),
     "Compare adjacent forward windows with an explicit gap where labels arrive late.",
     "The time field represents event availability and order."),
    ("missing-value-imputation", "preprocessing", ("missing-fields",),
     "Compare a fit-only imputer with the same imputer plus missingness indicators.",
     "Missing values arise in the intended prediction population."),
    ("target-encoding", "preprocessing", ("repeated-categories", "target-labels"),
     "Compare the same learner with and without inner-fold smoothed encodings.",
     "Repeated levels occur in training; held targets and duplicate entities stay out of fit."),
    ("as-of-join", "features", ("time-order", "linked-tables"),
     "Compare the base model with a strictly backward timestamp join, tracking join coverage.",
     "Both timestamps describe observable events; the right key has known cardinality."),
    ("rolling-window", "features", ("time-order", "sequential-observations"),
     "Test causal rolling summaries at one fixed horizon with a no-history control.",
     "The full window precedes the prediction cutoff and respects entity boundaries."),
    ("tfidf", "features", ("text-input",),
     "Hold the classifier fixed and compare word, mixed subword and character features.",
     "Text normalization and duplicate grouping are determined before looking at held scores."),
    ("lightgbm", "model", ("tabular-input",),
     "Compare native categorical GBDT against an additive control under equal evaluation splits.",
     "The held schema and categorical cold starts are specified."),
    ("temporal-convolution", "architecture", ("sequential-observations",),
     "Compare a fixed-budget causal temporal convolution with an existing memory baseline.",
     "The receptive field uses available history and passes prefix and reset tests."),
    ("gradient-clipping", "training", ("gradient-instability",),
     "Compare fixed clipping and the same optimizer with clipping disabled.",
     "Logged gradient spikes explain failed or unstable updates in the reference run."),
    ("probability-calibration", "postprocessing", ("calibration-required",),
     "Fit calibration on out-of-fold predictions and compare calibration error and ranking.",
     "Calibration has declared business value and a distinct held sample."),
    ("rank-transform", "postprocessing", ("auc-ranking-metric", "paired-component-predictions"),
     "Compare equal score blending with equal percentile blending on the exact same component predictions.",
     "Calibrate percentile maps inside fit, then use a held population scored by ROC AUC."),
    ("calibration-blend-weights", "ensemble", ("auc-ranking-metric", "paired-component-predictions"),
     "Compare a fixed blend with a small weight grid selected on a separate calibration fold.",
     "Ensure both component predictions and all calibration labels are disjoint from the held rows."),
    ("adaptive-search-budget", "model", ("budgeted-search", "tabular-input"),
     "Compare uniform screening with staged racing at the same completed iteration budget.",
     "Fix candidate coverage, final refits, held rows and seeds. Check that the early screen preserves useful slow learners."),
    ("stacking", "ensemble", ("paired-component-predictions",),
     "Compare equal weights against a constrained OOF fit with matching fold membership.",
     "Components add stable signal on the same held units and satisfy serving cost."),
)


def recommend(traits, provider, contest, code_index=None, archive_index=None, transfer_reports=()):
    """Return mechanism cards and historical evidence, excluding the destination task."""
    profiles = set(traits)
    case = f"{provider}/{contest}"
    result = []
    code = sqlite3.connect(code_index) if code_index else None
    archive = sqlite3.connect(archive_index) if archive_index else None
    try:
        for mechanism, stage, required, test, prerequisite in CARDS:
            if not set(required) <= profiles:
                continue
            holds = search(code, technique=mechanism, exclude=(case,), limit=4) if code else []
            leads = archive_search(archive, None, None, None, mechanism,
                                   (contest,) if provider == "kaggle" else (), 4) if archive else []
            outcomes = [{
                "scope": report["recipe_scope"], "registration_sha256": report["registration_sha256"],
                "decision": promote(report["policy"], report["trials"]),
            } for report in transfer_reports if report["technique"] == mechanism]
            prior_failure = bool(outcomes) and all(
                item["decision"]["checks"]["complete"] and not item["decision"]["promote"] for item in outcomes
            )
            result.append({"technique": mechanism, "stage": stage, "required_traits": required,
                           "prerequisite": prerequisite, "matched_test": test,
                           "observed_code": holds, "archive_leads": leads,
                           "measured_recipe_outcomes": outcomes,
                           "status": "prior_recipes_failed_transfer" if prior_failure else "prospective_hypothesis"})
    finally:
        if code:
            code.close()
        if archive:
            archive.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--code-index", type=Path)
    parser.add_argument("--archive-index", type=Path)
    parser.add_argument("--transfer-report", type=Path, action="append", default=[])
    args = parser.parse_args()
    for path in (args.code_index, args.archive_index):
        if path is not None and not path.is_file():
            parser.error(f"Index is missing: {path}")
    profile = json.loads(args.profile.read_text())
    output = recommend(profile["traits"], profile["provider"], profile["contest"],
                       args.code_index, args.archive_index,
                       [json.loads(path.read_text()) for path in args.transfer_report])
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
