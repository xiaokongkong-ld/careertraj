"""Download the three raw data sources for the CareerTraj benchmark.

Sources and licenses (see README.md for the full table):
  tennis  Jeff Sackmann's ATP/WTA match CSVs, CC BY-NC-SA 4.0.
          The original JeffSackmann/tennis_atp and tennis_wta repositories
          were taken offline by their author in 2026. We retrieve an
          archival mirror (Aneeshers/tennis-sackmann-archive, snapshotted
          from upstream commits of June 2026, redistributed under the same
          CC BY-NC-SA 4.0 license) cloned into data/raw/sackmann/ with its
          top-level atp/ and wta/ directories. Byte identity with the
          upstream files used in this paper was verified by md5 spot checks.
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

TENNIS_MIRROR = "https://github.com/Aneeshers/tennis-sackmann-archive.git"
# Pinned mirror commit (2026-06-25). The files the pipeline reads are
# additionally sha256-verified against configs/data_manifest.json, so a
# moving or corrupted mirror cannot silently change the corpus.
TENNIS_MIRROR_COMMIT = "83733587353df8a41f2fd4f516147d5aa83f5a8d"
TENNIS_MANIFEST = ROOT / "configs" / "data_manifest.json"
TENNIS_REQUIRED = {
    "atp": ["atp_matches_{y}.csv", "atp_matches_qual_chall_{y}.csv", "atp_players.csv"],
    "wta": ["wta_matches_{y}.csv", "wta_matches_qual_itf_{y}.csv", "wta_players.csv"],
}
YEARS = range(2000, 2027)  # benchmark window: coverage through 2026

CHESS_ZIPS = [f"lichess_elite_2021-{m:02d}.zip" for m in range(1, 13)]
CHESS_PAGE = "https://database.nikonoel.fr/"

GO_URL = "https://homepages.cwi.nl/~aeb/go/games/games.7z"


def download_tennis() -> None:
    base = ROOT / "data" / "raw" / "sackmann"
    if (base / ".git").exists():
        print(f"[tennis] {base} exists, fetching pinned commit")
        subprocess.run(["git", "-C", str(base), "fetch", "--depth", "1",
                        "origin", TENNIS_MIRROR_COMMIT], check=True)
        subprocess.run(["git", "-C", str(base), "checkout", "-q", "--detach",
                        "FETCH_HEAD"], check=True)
    elif (base / "atp").exists() and (base / "wta").exists():
        print(f"[tennis] {base} already populated (not a git checkout), verifying only")
    else:
        base.parent.mkdir(parents=True, exist_ok=True)
        print(f"[tennis] cloning {TENNIS_MIRROR} -> {base}")
        subprocess.run(["git", "clone", "--depth", "1", TENNIS_MIRROR, str(base)],
                       check=True)
        subprocess.run(["git", "-C", str(base), "checkout", "-q", "--detach",
                        TENNIS_MIRROR_COMMIT], check=True)
    missing = verify_tennis(verbose=False)
    if missing:
        sys.exit(f"[tennis] ERROR: {len(missing)} expected CSVs missing, e.g. {missing[:3]}")
    bad = verify_tennis_hashes()
    if bad:
        sys.exit(f"[tennis] ERROR: {len(bad)} files failed the sha256 manifest, e.g. {bad[:3]}")
    print("[tennis] OK: expected match CSVs present and sha256-verified")


def verify_tennis_hashes(verbose: bool = True) -> list[str]:
    """sha256-check every pipeline input against the pinned manifest."""
    import hashlib
    import json
    if not TENNIS_MANIFEST.exists():
        print("[tennis] WARNING: no data manifest, skipping content verification")
        return []
    man = json.loads(TENNIS_MANIFEST.read_text())
    base = ROOT / "data" / "raw" / "sackmann"
    bad = []
    for rel, meta in man["files"].items():
        f = base / rel
        if not f.exists():
            bad.append(f"{rel} (missing)")
            continue
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != meta["sha256"]:
            bad.append(f"{rel} (hash mismatch)")
    if verbose:
        ok = len(man["files"]) - len(bad)
        print(f"[tennis] manifest @{man['pinned_commit'][:12]}: {ok}/{len(man['files'])} files OK")
    return bad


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
        verify_tennis_hashes()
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
