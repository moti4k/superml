"""Load attributed paper analyses and discover bibliographic leads."""

import argparse
import json
import re
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from .method_graph import IDENTIFIER


DOI = re.compile(r"10\.\d{4,9}/[^\s]+")
SHA256 = re.compile(r"[a-f0-9]{64}")
CROSSREF = "https://api.crossref.org/v1/works"
WORK_TYPES = {"journal-article", "proceedings-article"}
REQUIRED_TEXT = (
    "title", "authors", "venue", "version", "locator", "comparison",
    "reported_finding", "limitations",
)


def load_papers(path):
    document = json.loads(path.read_bytes())
    if document["version"] != 1 or not isinstance(document["papers"], list):
        raise ValueError("Unsupported paper analysis catalogue")
    papers = {}
    for paper in document["papers"]:
        key = paper["id"]
        url = urlsplit(paper["url"])
        snapshot = urlsplit(paper.get("snapshot_url", ""))
        pinned = "source_sha256" in paper or "snapshot_url" in paper
        if (not IDENTIFIER.fullmatch(key) or key in papers or url.scheme != "https" or not url.hostname
                or type(paper["year"]) is not int or paper["year"] < 1900
                or any(not isinstance(paper.get(name), str) or not paper[name].strip() for name in REQUIRED_TEXT)
                or ("doi" in paper and not DOI.fullmatch(paper["doi"]))
                or (pinned and (snapshot.scheme != "https" or not snapshot.hostname
                                or not SHA256.fullmatch(paper.get("source_sha256", ""))))):
            raise ValueError(f"Incomplete or invalid analysis for paper {key}")
        papers[key] = {**paper, "kind": "paper_analysis"}
    return papers


def discover(query, limit):
    if not 3 <= len(query.strip()) <= 300 or not 1 <= limit <= 20:
        raise ValueError("Supply 3–300 characters of search terms and a limit between 1 and 20")
    parameters = {
        "query.bibliographic": query,
        "filter": ",".join(f"type:{kind}" for kind in sorted(WORK_TYPES)),
        "rows": limit,
        "select": "DOI,title,type,published,container-title,update-to",
    }
    request = Request(f"{CROSSREF}?{urlencode(parameters)}", headers={
        "Accept": "application/json",
        "User-Agent": "SuperML literature lookup (https://github.com/moti4k/superml)",
    })
    with urlopen(request, timeout=15) as response:
        payload = json.loads(response.read(2_000_000))
    results = {}
    for work in payload["message"]["items"]:
        doi = work.get("DOI", "").casefold()
        titles = work.get("title", [])
        if not DOI.fullmatch(doi) or not titles or not titles[0].strip() or work.get("type") not in WORK_TYPES:
            continue
        year = next((parts[0] for parts in work.get("published", {}).get("date-parts", []) if parts), None)
        results.setdefault(doi, {
            "doi": doi, "title": titles[0], "year": year,
            "venue": next(iter(work.get("container-title", [])), None), "publication_type": work["type"],
            "url": f"https://doi.org/{quote(doi, safe='/')}", "has_update_metadata": bool(work.get("update-to")),
        })
    return {"scope": "bibliographic_leads_require_full_text_review", "provider": "crossref",
            "query": query, "results": list(results.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Public search terms sent to Crossref")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(discover(args.query, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
