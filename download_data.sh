#!/usr/bin/env bash
# =============================================================================
# download_data.sh — fetch the two public acted-speech datasets used by this
# project, from their OFFICIAL sources only. No credentials are used or stored.
#
#   RAVDESS  : Zenodo record 1188976 (Ryerson / Toronto Metropolitan Univ.),
#              CC BY-NC-SA 4.0, open access. Only the audio-speech archive is
#              needed here: Audio_Speech_Actors_01-24.zip (1,440 wav files).
#              The MD5 below is the checksum published in the Zenodo record.
#   CREMA-D  : official repository github.com/CheyneyComputerScience/CREMA-D
#              (maintained by a dataset author), ODbL 1.0 + DbCL 1.0.
#              Files are stored with Git LFS; a sparse checkout fetches only
#              AudioWAV/ (7,442 wav clips) + VideoDemographics.csv.
#              The dataset page asks users to fill a short form so the authors
#              can keep a record of the user community — please do that; the
#              form is a record-keeping request, not a paywall/credential.
#
# This script NEVER substitutes another dataset, never overwrites existing
# extracted data silently, and fails loudly when tools/files are missing.
#
# Usage:
#   bash download_data.sh             # both datasets (skips ones present)
#   bash download_data.sh ravdess     # RAVDESS only
#   bash download_data.sh cremad      # CREMA-D only
#   bash download_data.sh --check     # verify local layout/counts only, download nothing
#
# After downloading:  python scripts/data_prep/build_metadata.py
#                     python scripts/data_prep/extract_wavlm.py   (see README §6)
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"
MODE="${1:-all}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required tool '$1' not found on PATH. Install it first ($2)." >&2; exit 1; }; }

check_layout() {
  local ok=1
  if [ -f data/metadata.csv ]; then echo "OK  data/metadata.csv present"; else echo "MISSING data/metadata.csv (run scripts/data_prep/build_metadata.py after downloading audio)"; ok=0; fi
  local rav=0 cre=0
  [ -d data/ravdess ] && rav=$(find data/ravdess -name '*.wav' -type f | wc -l)
  [ -d data/cremad/AudioWAV ] && cre=$(find data/cremad/AudioWAV -name '*.wav' -type f | wc -l)
  echo "RAVDESS wav files: $rav (expected 1440)"
  echo "CREMA-D AudioWAV files: $cre (expected 7442)"
  [ "$rav" -eq 1440 ] || ok=0
  [ "$cre" -eq 7442 ] || ok=0
  [ -f data/cremad/VideoDemographics.csv ] && echo "OK  data/cremad/VideoDemographics.csv present" || { echo "MISSING data/cremad/VideoDemographics.csv (needed only by scripts/evaluation/fairness.py)"; ok=0; }
  return $((1-ok))
}

if [ "$MODE" = "--check" ]; then
  if check_layout; then echo "Dataset layout verified."; exit 0; else echo "Dataset layout INCOMPLETE (see above)." >&2; exit 1; fi
fi

# ----------------------------- RAVDESS (Zenodo) -----------------------------
if [ "$MODE" = "all" ] || [ "$MODE" = "ravdess" ]; then
  if [ -d data/ravdess ] && [ "$(find data/ravdess -name '*.wav' -type f | wc -l)" -eq 1440 ]; then
    echo "RAVDESS already present (1440 wav files) — skipping."
  else
    need curl "curl is required for the Zenodo download"
    need unzip "unzip is required to unpack the RAVDESS archive"
    URL="https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
    MD5="bc696df654c87fed845eb13823edef8a"
    mkdir -p data/downloads data/ravdess
    echo "Downloading RAVDESS audio-speech archive from Zenodo (official)... "
    curl -L --fail --show-error -o data/downloads/Audio_Speech_Actors_01-24.zip "$URL"
    if command -v md5sum >/dev/null 2>&1; then
      echo "$MD5  data/downloads/Audio_Speech_Actors_01-24.zip" | md5sum -c -
    elif command -v md5 >/dev/null 2>&1; then
      [ "$(md5 -q data/downloads/Audio_Speech_Actors_01-24.zip)" = "$MD5" ] || { echo "ERROR: RAVDESS archive MD5 mismatch — refusing to unpack." >&2; exit 1; }
    else
      echo "WARNING: no md5sum/md5 available — archive checksum NOT verified." >&2
    fi
    unzip -q -o data/downloads/Audio_Speech_Actors_01-24.zip -d data/ravdess
    echo "RAVDESS unpacked -> data/ravdess (expect Actor_01../Actor_24/ with 60 wav each)"
  fi
fi

# --------------------------- CREMA-D (GitHub+LFS) ---------------------------
if [ "$MODE" = "all" ] || [ "$MODE" = "cremad" ]; then
  if [ -d data/cremad/AudioWAV ] && [ "$(find data/cremad/AudioWAV -name '*.wav' -type f | wc -l)" -eq 7442 ]; then
    echo "CREMA-D already present (7442 AudioWAV files) — skipping."
  else
    need git "git is required to fetch CREMA-D"
    if ! git lfs version >/dev/null 2>&1; then
      echo "ERROR: git-lfs is required for CREMA-D (files are stored via Git LFS)." >&2
      echo "Install: https://git-lfs.github.com/  then re-run: bash download_data.sh cremad" >&2
      echo "Manual alternative: clone https://github.com/CheyneyComputerScience/CREMA-D" >&2
      echo "with LFS enabled, then copy AudioWAV/ and VideoDemographics.csv into data/cremad/." >&2
      exit 1
    fi
    echo "CREMA-D: please also fill the authors' short user form linked from"
    echo "https://cheyneycomputerscience.github.io/CREMA-D/ (record-keeping request)."
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    git clone --filter=blob:none --sparse https://github.com/CheyneyComputerScience/CREMA-D.git "$TMP/cremad"
    git -C "$TMP/cremad" sparse-checkout set AudioWAV VideoDemographics.csv
    git -C "$TMP/cremad" lfs pull --include="AudioWAV/*,VideoDemographics.csv" --exclude=""
    mkdir -p data/cremad
    rm -rf data/cremad/AudioWAV
    cp -r "$TMP/cremad/AudioWAV" data/cremad/AudioWAV
    cp "$TMP/cremad/VideoDemographics.csv" data/cremad/VideoDemographics.csv
    echo "CREMA-D copied -> data/cremad/AudioWAV + VideoDemographics.csv"
  fi
fi

echo
if check_layout; then
  echo "Dataset layout verified. Next steps:"
  echo "  python scripts/data_prep/build_metadata.py   # writes data/metadata.csv"
  echo "  python scripts/data_prep/extract_wavlm.py    # writes data/feat_wavlm.npy (see README warning)"
else
  echo "Dataset layout INCOMPLETE — see messages above. Fix the missing pieces, then re-run." >&2
  exit 1
fi
