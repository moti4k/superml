"""SuperML · ML and AI engineering harness for Codex and Claude Code."""
import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import runpy
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "benchmarks/campaign"
COMMANDS = {
    "demo": ("benchmarks.system.workflow_demo", "Train and verify an offline example"),
    "run": ("ml_system.workflow", "Evaluate a CSV, retrieval or image contract"),
    "fit": ("ml_system", "Fit a trusted local predictor from a CSV"),
    "predict": ("ml_system", "Predict with a trusted local joblib model"),
    "forecast": ("ml_system.forecast", "Forecast a daily series or backtest a horizon"),
    "submission": ("ml_system.submission", "Refit and replay a local competition CSV"),
    "index": ("ml_system.campaign.research_index", "Search methods and ranked pipelines"),
    "evidence": ("ml_system.campaign.trial_lookup", "Find transfer tests, outcomes and papers"),
    "audit": ("ml_system.selection_audit", "Replay development selection for a CSV run"),
    "benchmarks": ("benchmarks.release.compare", "Rebuild comparisons from saved results"),
}


def link_skills(base, remove=False):
    """Refuse collisions before creating any links. Unlink only this checkout."""
    target = base.expanduser().resolve(strict=True) / ".agents" / "skills"
    links = []
    for path in sorted((ROOT / "skills").glob("*/SKILL.md")):
        src = path.parent
        dest = target / src.name
        if dest.is_symlink() and dest.resolve() == src:
            if remove:
                links.append((src, dest))
        elif not remove:
            if dest.is_symlink() or dest.exists():
                raise ValueError(f"Existing skill at {dest}. Choose another project or resolve the conflict.")
            links.append((src, dest))
    if not remove:
        target.mkdir(parents=True, exist_ok=True)
    for src, dest in links:
        if remove:
            dest.unlink()
        else:
            dest.symlink_to(src, target_is_directory=True)
    print(f"{'Removed' if remove else 'Added'} {len(links)} links in {target}")


def doctor():
    """Check the checkout and packages without loading estimators or accessing the network."""
    coverage = json.loads((RESEARCH / "research-index-coverage-20261210.json").read_bytes())["portable"]
    bundle = coverage["bundle"]
    skills = list((ROOT / "skills").glob("*/SKILL.md"))
    checks = [
        ("Python 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0]),
        ("Skill files", len(skills) == 8, len(skills)),
        ("Research index", sha256((RESEARCH / bundle["file"]).read_bytes()).hexdigest() == bundle["sha256"],
         f"{coverage['method_guides']} method guides"),
    ]
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
        checks.append(("SQLite FTS5", True, sqlite3.sqlite_version))
    except sqlite3.OperationalError as e:
        checks.append(("SQLite FTS5", False, str(e)))
    finally:
        db.close()
    for line in (ROOT / "ml_system/requirements.txt").read_text().splitlines():
        package, wanted = line.split("==")
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "missing"
        checks.append((f"{package} {wanted}", actual == wanted, actual))
    for label, good, detail in checks:
        print(f"{'OK' if good else 'CHECK':5} {label:<26} {detail}")
    if not all(good for _, good, _ in checks):
        print("Use Python 3.12 and run python -m pip install -r ml_system/requirements.txt.")
        return 1
    print("Core dependencies ready. The demo checks the selected isolation backend.")
    return 0


def brief(args):
    """Give the agent a short experiment plan with prerequisites and source links."""
    from ml_system.campaign import ideas
    if not args.text.strip() or args.limit < 1:
        raise ValueError("Provide a nonempty brief and a positive limit")
    cards, checksum = ideas.load_catalog(ideas.CATALOG)
    result = ideas.search(cards, args.text, args.available, args.unavailable,
                          source=args.source, limit=args.limit)
    if args.json:
        print(json.dumps({"catalog_sha256": checksum, **result}, indent=2, ensure_ascii=False))
        return
    print(f"# {args.text.strip()}")
    if not any(result.values()):
        print("\nNo matching cards. Try a broader mechanism or a different source.")
    for key, title in (("ready", "Ready to test"), ("needs_data", "Check availability"),
                       ("incompatible", "Blocked by the brief")):
        if not result[key]:
            continue
        print(f"\n## {title}")
        for card in result[key]:
            print(f"\n- {card['title']} ({card['id']})")
            if card["blocking_capabilities"]:
                print("  Blocked by " + ", ".join(card["blocking_capabilities"]))
            if card["unverified_capabilities"]:
                print("  Verify " + ", ".join(card["unverified_capabilities"]))
            print("  " + card["experiment"])
            print("  " + card["scope"])
            for item in card["evidence"][:2]:
                if "competition" in item:
                    print(f"  [{item['competition']} · #{item['rank']}]({item['node']['evidence']})")
                else:
                    print(f"  [{item['title']}]({item['url']})")


def main():
    parser = argparse.ArgumentParser(prog="python -m superml", description=__doc__,
                                     epilog="Use COMMAND --help for the native arguments of each runner.")
    cli = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    cli.add_parser("doctor", help="Check the core environment and bundled index")
    install = cli.add_parser("codex", help="Link skills into a project or your home directory")
    location = install.add_mutually_exclusive_group(required=True)
    location.add_argument("--project", type=Path, help="Existing project directory")
    location.add_argument("--user", action="store_true", help="Apply to all your projects")
    install.add_argument("--remove", action="store_true", help="Remove this checkout's links")
    plan = cli.add_parser("brief", help="Find testable ideas and missing data from a task description")
    plan.add_argument("text")
    plan.add_argument("--available", action="append", default=[])
    plan.add_argument("--unavailable", action="append", default=[])
    plan.add_argument("--source", choices=("all", "paper", "competition"), default="all")
    plan.add_argument("--limit", type=int, default=2, help="Results per category")
    plan.add_argument("--json", action="store_true", help="Return all evidence fields")
    for command, (_, description) in COMMANDS.items():
        cli.add_parser(command, help=description, add_help=False)
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        command = sys.argv[1]
        if command not in ("fit", "predict"):
            sys.argv.pop(1)
        try:
            runpy.run_module(COMMANDS[command][0], run_name="__main__", alter_sys=True)
        except ModuleNotFoundError as e:
            parser.error(f"{e}. Run python -m superml doctor and check optional dependencies.")
        return
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "codex":
            return link_skills(Path.home() if args.user else args.project, args.remove)
        return brief(args)
    except (OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
