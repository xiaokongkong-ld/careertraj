"""Download the three raw data sources for the CareerTraj benchmark.

Sources and licenses (see README.md for the full table):
  tennis  Jeff Sackmann's ATP/WTA match CSVs, CC BY-NC-SA 4.0.
          Retrieved as git clones of the upstream GitHub mirrors into
          data/raw/sackmann/{atp,wta}/.
  chess   Lichess Elite Database 2021 (CC0 1.0), monthly PGN zips
          lichess_elite_2021-MM.zip placed into domains/chess/.
          The upstream page (https://database.nikonoel.fr/) hosts the
          zips behind a link list that changes layout occasionally; the
          script prints the exact files to fetch and verifies them.
  go      A.E. Brouwer's professional Go game collection (public domain),
          games.7z from https://homepages.cwi.nl/~aeb/go/games/,
          extracted into domains/go/games/.

Usage:
    python scripts/download_data.py --domain tennis
    python scripts/download_data.py --domain chess
    python scripts/download_data.py --domain go
    python scripts/download_data.py --verify          # check everything
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TENNIS_REPOS = {
    "atp": "https://github.com/JeffSackmann/tennis_atp.git",
    "wta": "https://github.com/JeffSackmann/tennis_wta.git",
}
TENNIS_REQUIRED = {
    "atp": ["atp_matches_{y}.csv", "atp_matches_qual_chall_{y}.csv", "atp_players.csv"],
    "wta": ["wta_matches_{y}.csv", "wta_matches_qual_itf_{y}.csv", "wta_players.csv"],
}
YEARS = range(2000, 2027)  # benchmark window: coverage through 2026

CHESS_ZIPS = [f"lichess_elite_2021-{m:02d}.zip" for m in range(1, 13)]
CHESS_PAGE = "https://database.nikonoel.fr/"

GO_URL = "https://homepages.cwi.nl/~aeb/go/games/games.7z"


def _clone(name: str, url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[tennis] {name}: {dest} exists, pulling latest")
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only"], check=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[tennis] cloning {url} -> {dest}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def download_tennis() -> None:
    base = ROOT / "data" / "raw" / "sackmann"
    for name, url in TENNIS_REPOS.items():
        _clone(name, url, base / name)
    missing = verify_tennis(verbose=False)
    if missing:
        print(f"[tennis] WARNING: {len(missing)} expected CSVs missing, e.g. {missing[:3]}")
    else:
        print("[tennis] OK: expected match CSVs present")


def verify_tennis(verbose: bool = True) -> list[str]:
    base = ROOT / "data" / "raw" / "sackmann"
    missing = []
    for name, patterns in TENNIS_REQUIRED.items():
        for pat in patterns:
            if "{y}" in pat:
                for y in YEARS:
                    if not (base / name / pat.format(y=y)).exists():
                        missing.append(f"{name}/{pat.format(y=y)}")
            elif not (base / name / pat).exists():
                missing.append(f"{name}/{pat}")
    if verbose:
        print("[tennis] missing:" if missing else "[tennis] OK", *missing[:10], sep="\n  ")
    return missing


def download_chess() -> None:
    dest = ROOT / "domains" / "chess"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[chess] fetch the 12 monthly zips for 2021 from {CHESS_PAGE}")
    print("[chess] save them as:")
    for z in CHESS_ZIPS:
        print(f"          {dest / z}")
    print("[chess] the page lists one zip per month (January 2021 ... December 2021).")
    verify_chess()


def verify_chess() -> None:
    dest = ROOT / "domains" / "chess"
    missing = [z for z in CHESS_ZIPS if not (dest / z).exists()]
    print("[chess] missing:" if missing else "[chess] OK", *missing, sep="\n  ")


def download_go() -> None:
    dest = ROOT / "domains" / "go"
    games = dest / "games"
    if games.exists():
        print(f"[go] {games} exists, skipping download")
        return
    dest.mkdir(parents=True, exist_ok=True)
    archive_path = dest / "games.7z"
    if not archive_path.exists():
        print(f"[go] downloading {GO_URL}")
        urllib.request.urlretrieve(GO_URL, archive_path)
    print(f"[go] extracting -> {games}")
    try:
        import py7zr
    except ImportError:
        sys.exit("[go] py7zr is required to unpack games.7z: pip install py7zr")
    with py7zr.SevenZipFile(archive_path) as zf:
        # the archive contains a few symlink aliases (tournament directory
        # shortcuts); creating symlinks needs elevated privileges on
        # Windows, and the aliased games are duplicates the pipeline
        # deduplicates anyway, so extract regular members only
        syms = {i.filename for i in zf.list() if getattr(i, "is_symlink", False)}
        targets = [n for n in zf.getnames() if n not in syms]
        try:
            zf.extract(dest, targets=targets)
        except Exception:
            shutil.rmtree(games, ignore_errors=True)
            raise
    print("[go] OK")


def verify_go() -> None:
    games = ROOT / "domains" / "go" / "games"
    n = sum(1 for _ in games.rglob("*.sgf")) if games.exists() else 0
    print(f"[go] {'OK' if n > 50000 else 'INCOMPLETE'}: {n} SGF files under {games}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=["tennis", "chess", "go"])
    ap.add_argument("--verify", action="store_true", help="verify all three domains")
    args = ap.parse_args()

    if args.verify:
        verify_tennis()
        verify_chess()
        verify_go()
        return
    if args.domain == "tennis":
        download_tennis()
    elif args.domain == "chess":
        download_chess()
    elif args.domain == "go":
        download_go()
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
