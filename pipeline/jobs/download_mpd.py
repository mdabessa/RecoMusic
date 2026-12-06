"""download_mpd — host helper to download Spotify MPD JSON slices via Kaggle CLI.

Downloads slices `0..max_slices-1` (`data/mpd.slice.{i*1000}-{i*1000+999}.json`)
from Kaggle dataset `himanshuwagh/spotify-million` into `<DATA_DIR>/raw/mpd/`.

Requires Kaggle CLI credentials on the host (`~/.kaggle/access_token` or
`~/.kaggle/kaggle.json`). Runs outside Docker so credentials stay on the host.

Run standalone:
  ./venv/bin/python pipeline/jobs/download_mpd.py --max-slices 50
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KAGGLE_DATASET = "himanshuwagh/spotify-million"
SLICE_SIZE = 1000
MAX_MPD_SLICES = 1000
RETRIES = 3


def _find_kaggle_bin() -> str:
    """Locate the kaggle CLI executable (preferring sibling of current Python)."""
    sibling = Path(sys.executable).resolve().parent / "kaggle"
    if sibling.is_file():
        return str(sibling)
    repo_venv = Path("venv/bin/kaggle")
    if repo_venv.is_file():
        return str(repo_venv)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError(
        "kaggle CLI not found in venv/bin/kaggle or PATH. "
        "Install it in ./venv via `./venv/bin/pip install kaggle`."
    )


def _slice_filename(slice_idx: int) -> str:
    start = slice_idx * SLICE_SIZE
    end = start + SLICE_SIZE - 1
    return f"mpd.slice.{start}-{end}.json"


def _unwrap_existing(out_dir: Path, filename: str, dest_json: Path) -> bool:
    """Extract/move an existing nested JSON or .zip slice into `dest_json`."""
    nested_json = out_dir / "data" / filename
    if nested_json.is_file() and nested_json.stat().st_size > 0:
        nested_json.rename(dest_json)
        return True

    for candidate_zip in (out_dir / f"{filename}.zip", out_dir / "data" / f"{filename}.zip"):
        if candidate_zip.is_file() and candidate_zip.stat().st_size > 0:
            try:
                with zipfile.ZipFile(candidate_zip, "r") as zf:
                    members = [m for m in zf.namelist() if m.endswith(".json")]
                    if not members:
                        raise RuntimeError(f"no .json entry inside {candidate_zip}")
                    tmp_out = out_dir / f"{filename}.part"
                    with zf.open(members[0]) as src, tmp_out.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    tmp_out.rename(dest_json)
                candidate_zip.unlink(missing_ok=True)
                return True
            except zipfile.BadZipFile:
                candidate_zip.unlink(missing_ok=True)
                (out_dir / f"{filename}.part").unlink(missing_ok=True)
    return False


def _download_one_slice(
    kaggle_bin: str,
    slice_idx: int,
    out_dir: Path,
    force: bool = False,
) -> tuple[int, str, int]:
    """Download and unwrap a single MPD JSON slice if missing."""
    filename = _slice_filename(slice_idx)
    dest_json = out_dir / filename

    if not force:
        if dest_json.is_file() and dest_json.stat().st_size > 0:
            return slice_idx, "cached", dest_json.stat().st_size
        if _unwrap_existing(out_dir, filename, dest_json) and dest_json.stat().st_size > 0:
            return slice_idx, "cached", dest_json.stat().st_size

    remote_path = f"data/{filename}"
    zip_candidates = (out_dir / f"{filename}.zip", out_dir / "data" / f"{filename}.zip")

    for attempt in range(1, RETRIES + 1):
        try:
            if force:
                dest_json.unlink(missing_ok=True)
            for zp in zip_candidates:
                zp.unlink(missing_ok=True)

            cmd = [
                kaggle_bin,
                "datasets",
                "download",
                "-d",
                KAGGLE_DATASET,
                "-f",
                remote_path,
                "-p",
                str(out_dir),
                "--quiet",
            ]
            if force:
                cmd.append("--force")

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"kaggle exit {proc.returncode}: {stderr}")

            if not dest_json.is_file():
                _unwrap_existing(out_dir, filename, dest_json)

            if not dest_json.is_file() or dest_json.stat().st_size == 0:
                raise RuntimeError(f"expected output {dest_json} missing or empty")

            return slice_idx, "downloaded", dest_json.stat().st_size
        except Exception as exc:  # noqa: BLE001
            for zp in zip_candidates:
                zp.unlink(missing_ok=True)
            (out_dir / f"{filename}.part").unlink(missing_ok=True)
            if attempt == RETRIES:
                raise RuntimeError(f"slice {filename} failed after {RETRIES} attempts: {exc}") from exc
            time.sleep(2 ** attempt)

    raise RuntimeError(f"unreachable error for {filename}")


def download_mpd(
    max_slices: int = 50,
    workers: int = 4,
    force: bool = False,
) -> dict:
    """Download `max_slices` Spotify MPD JSON files into <DATA_DIR>/raw/mpd/."""
    if max_slices < 1 or max_slices > MAX_MPD_SLICES:
        raise ValueError(f"max_slices must be between 1 and {MAX_MPD_SLICES}, got {max_slices}")

    data_dir = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    out_dir = data_dir / "raw" / "mpd"
    out_dir.mkdir(parents=True, exist_ok=True)

    kaggle_bin = _find_kaggle_bin()
    t0 = time.monotonic()
    print(
        f"[download_mpd] target={out_dir} slices=0..{max_slices - 1} ({max_slices} files) workers={workers}",
        flush=True,
    )

    cached = 0
    downloaded = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_download_one_slice, kaggle_bin, i, out_dir, force): i
            for i in range(max_slices)
        }
        completed = 0
        for fut in as_completed(futures):
            idx, status, size = fut.result()
            completed += 1
            total_bytes += size
            if status == "cached":
                cached += 1
            else:
                downloaded += 1
            if completed % 10 == 0 or completed == max_slices:
                print(
                    f"[download_mpd] {completed}/{max_slices} ready "
                    f"(downloaded={downloaded}, cached={cached}, {total_bytes / 1e9:.2f} GB)",
                    flush=True,
                )

    nested_dir = out_dir / "data"
    if nested_dir.is_dir():
        try:
            nested_dir.rmdir()
        except OSError:
            pass

    present = sorted(out_dir.glob("mpd.slice.*.json"))
    if len(present) < max_slices:
        raise RuntimeError(f"expected at least {max_slices} slices in {out_dir}, found {len(present)}")

    elapsed = round(time.monotonic() - t0, 1)
    print(f"[download_mpd] done in {elapsed}s — {len(present)} slices present in {out_dir}", flush=True)
    return {
        "max_slices": max_slices,
        "downloaded": downloaded,
        "cached": cached,
        "total_bytes": total_bytes,
        "elapsed_sec": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-slices", type=int, default=50, help="number of slices 0..N-1 (default: 50)")
    parser.add_argument("--workers", type=int, default=4, help="parallel download workers (default: 4)")
    parser.add_argument("--force", action="store_true", help="re-download slices even if present")
    args = parser.parse_args()
    try:
        download_mpd(max_slices=args.max_slices, workers=args.workers, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"DOWNLOAD_MPD FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
