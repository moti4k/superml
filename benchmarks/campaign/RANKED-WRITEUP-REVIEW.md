# Verify ranked writeups before reviewing their pipelines

C51 linked **2,497 final top-ten teams to organizer-linked writeups in 540 Kaggle contests**. It joined the competition, team and forum tables from the same pinned Meta Kaggle export. A team needs a final private rank, an organizer-verified final leaderboard, and a direct `WriteUpForumTopicId`. The forum must match the competition. The original post must match both the topic's first-message ID and its topic ID. Benchmark teams are excluded. [Frozen table digests](meta-kaggle-writeups-c51.json) · [Measured coverage](reports/ranked-writeups-c51.json)

There are **2,495 recovered originals** and two unresolved first posts. **1,353** of the recovered posts link to at least one GitHub repository or Kaggle code page, including links to dependencies or baselines. **1,231** have recognized method mentions. The text pass found **three candidate transitions** marked by explicit connectors. Document sections and numbered outlines are useful review context. Promotion requires a reviewer to establish what ran in the final submission, which output fed the next step, and whether an implementation anchor is available.

The join independently matched team names at all 16 positions that overlap the pinned final boards and matched the exact discussion topic for 2,165 existing archive entries. It found 332 direct team-to-topic links absent from the archive. Replaying text ingestion from the frozen topic database recreated the catalogue bytes exactly. [Cross-check receipt](reports/ranked-writeups-c51.json)

The March 2026 export cannot establish results for later competitions. The importer records final rank and team identity. Teams tied at a place stay separate. The source database stays local because it contains full posts. The bundled snapshot retains source links, exact hashes and coordinate-level review data for 2,480 placements. The portable import excludes 17 placements through the existing restricted-contest filter. It carries two unresolved originals as explicit data gaps. [Portable audit](reports/portable-writeup-review-c59.json)

## Reproduce the local catalogue

Download the four CSVs from the `mirror` and `revision` in the manifest, using `/resolve/<revision>/metakaggle/<table>.csv`. Save them in one directory as plain CSV or gzip-compressed CSV. Verification hashes the decompressed bytes. The two-stage command lets a completed rank and topic join be reused when the messages export is still downloading.

```bash
bundle=benchmarks/campaign/meta-kaggle-writeups-c51.json
python -m ml_system.campaign.ranked_sources build "$bundle" /path/to/meta-kaggle \
  /path/to/rank-topics.sqlite3 --topics-only
python -m ml_system.campaign.ranked_sources build "$bundle" /path/to/meta-kaggle \
  /path/to/primary-writeups.sqlite3 --rank-topics /path/to/rank-topics.sqlite3

python -m ml_system.campaign.research_index --db /path/to/research-index.sqlite3 \
  graph-backlog --primary-writeups /path/to/primary-writeups.sqlite3 --batch 1 --size 50
python -m ml_system.campaign.ranked_sources inspect /path/to/primary-writeups.sqlite3 \
  eedi-mining-misconceptions-in-mathematics 6 --include-text
```

The batch output pins both database hashes. Use contest, rank, team ID and topic as the durable review key. Candidates with recovered primary posts sort ahead of archive-only leads. Ties are marked for resolution. The optional text view gives a normalized line space. The draft records the body digest, normalized text digest, sections, ordered outlines, method spans and links. Review any negative or speculative language and open cited code before adding method guides and pipeline dependencies. Keep a draft outside ranked results until the sources establish its attribution and use. [Ranked graph schema and evidence rules](RESEARCH-INDEX.md)

## Review from a bundled snapshot

The portable command works without downloading the post archive. It returns sections and numbered steps, recognized method mentions with exact offsets, and candidate textual connectors. It attaches pinned partial source graphs only for exact citation matches. Candidate connectors keep their unreviewed status. Use the original writeup to verify whether a step ran, what it consumed, and how its result reached the final submission.

```bash
python -m ml_system.campaign.research_index graph-backlog --batch 1 --size 50
python -m ml_system.campaign.research_index review-graph physionet-ecg-image-digitization 2
```

Use `--team-id` to select one team when a rank is tied. Keep the optional `--primary-writeups` argument to query an older snapshot against a separately downloaded primary source index. Build a new joined snapshot with `build --primary-writeups /path/to/primary-writeups.sqlite3`. Both versions use the same team, topic and post digest to join code citations. [Schema, coverage and reproduction](RESEARCH-INDEX.md)

## Eedi top ten

Four newly reviewed graphs complete this contest's final top ten in the index. The official rank table and linked primary topics agree at every position. The eighth-place archived training code now has file hashes and separate inference steps from the author's report. [Final leaderboard](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/leaderboard) · [Indexed graph records](fast-audit-references-20261210.json)

| Place | Distinct tracked mechanism |
| --- | --- |
| 6 | Equal weighting of seen and unseen labels in validation, resampled candidate distillation, then two-order rescoring of the top two |
| 7 | Listwise and pointwise branches, a small reranker on earlier predictions, then reciprocal-rank voting |
| 8 | Hard-negative extraction in the published training code, four-retriever fusion and a single pointwise scorer |
| 9 | Labeled synthetic questions, filtering of examples for seen misconceptions, short rationales and Yes-token reranking |
| 10 | Synthetic-to-original adapter training, fold adapter fusion and restricted multiple-choice scoring |

The sixth-place claim about averaging both orders motivates a controlled test of position sensitivity using the same scorer and candidate set. The test should include candidate-ID alignment, report seen and unseen outcomes, and charge the extra inference pass. No individual gain is inferred from the final standings. [Sixth-place author report](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551565) · [Registered experiment idea](idea-cards.json)
