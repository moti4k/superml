"""Compare the public and final competition boards by stable team IDs."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def audit(public_path, final_path, source):
    with ZipFile(public_path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members) != 1 or archive.getinfo(members[0]).file_size > 64 * 1024 * 1024:
            raise ValueError("Expected a single leaderboard CSV within the analysis size limit")
        with archive.open(members[0]) as stream:
            public = pd.read_csv(stream, usecols=["TeamId", "Rank", "Score"]).rename(
                columns={"TeamId": "team_id", "Score": "public_score", "Rank": "public_rank"})
    final = pd.read_json(final_path)[["teamId", "score"]].rename(
        columns={"teamId": "team_id", "score": "final_score"})
    public["public_score"] = pd.to_numeric(public["public_score"], errors="raise")
    final["final_score"] = pd.to_numeric(final["final_score"], errors="raise")
    final["final_rank"] = range(1, len(final) + 1)
    if len(final) < 10:
        raise ValueError("The final scoreboard must contain at least ten teams")
    matched = public.merge(final, on="team_id", validate="one_to_one")
    if len(matched) < 10:
        raise ValueError("Fewer than ten team IDs match across leaderboards")
    scores = matched[["public_score", "final_score"]]
    result = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "source": source, "retrieval": "official Kaggle CLI public download and paginated --show final results",
        "public_rows": len(public), "final_rows": len(final), "matched_teams": len(matched),
        "public_unmatched": len(public) - len(matched), "final_unmatched": len(final) - len(matched),
        "spearman_scores": float(scores["public_score"].corr(scores["final_score"], method="spearman")),
        "pearson_scores": float(scores["public_score"].corr(scores["final_score"])),
        "spearman_team_ranks": float(matched["public_rank"].corr(matched["final_rank"], method="spearman")),
        "top10_overlap": int(((matched["public_rank"] <= 10) & (matched["final_rank"] <= 10)).sum()),
        "top100_overlap": int(((matched["public_rank"] <= 100) & (matched["final_rank"] <= 100)).sum()),
        "official_final_top10_threshold": float(final["final_score"].iat[9]),
        "scope": "Cross-board team association. A team can appear with different selected submissions on the two boards.",
    }
    for key, path in (("public", public_path), ("final", final_path)):
        with Path(path).open("rb") as stream:
            result[f"{key}_sha256"] = file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_zip", type=Path)
    parser.add_argument("final_json", type=Path)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.public_zip, args.final_json, args.source), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
