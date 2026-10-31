#!/usr/bin/env bash
# Download the three datasets. Run this yourself - on your laptop, or in Colab
# with DEST pointing into Drive (recommended: the 6 GB never touches your disk).
#
#   bash scripts/fetch_data.sh metadata          # ~60 MB  - labels/patients only, no images
#   bash scripts/fetch_data.sh images            # ~5.9 GB - the image archives
#   bash scripts/fetch_data.sh all
#
#   DEST=/kaggle/working/data/raw PRUNE_ARCHIVES=1 bash scripts/fetch_data.sh all
#
# Env:
#   DEST            where data/raw goes (default: <repo>/data/raw)
#   PRUNE_ARCHIVES  1 = delete each zip right after it extracts. Use this on
#                   Kaggle: /kaggle/working is capped at 20 GB, and keeping the
#                   archives alongside the extracted images peaks near 12 GB.
#                   Costs a re-download if you later need an archive again.
#
# All three records are public: no login, no data-use agreement. URLs and file
# IDs were verified against the Dataverse and Mendeley public APIs on 2026-10-31.
# Licences: dermacon CC BY-NC-SA 4.0, skindiseasebd CC BY-NC 4.0, skindisnet
# per its Mendeley page. Non-commercial research only; never redistribute.
set -euo pipefail

DEST="${DEST:-$(cd "$(dirname "$0")/.." && pwd)/data/raw}"
WHAT="${1:-metadata}"
PRUNE_ARCHIVES="${PRUNE_ARCHIVES:-0}"

DV="https://dataverse.harvard.edu/api/access/datafile"
MD="https://data.mendeley.com/public-files/datasets"

say()  { printf '\n==> %s\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "missing required tool: $1" >&2; exit 1; }; }
need curl; need unzip

get() {  # get <url> <output-path>
  local url="$1" out="$2"
  if [[ -s "$out" ]]; then echo "    exists, skipping: $(basename "$out")"; return; fi
  mkdir -p "$(dirname "$out")"
  echo "    -> $(basename "$out")"
  curl -fL --retry 3 --retry-delay 2 -C - -o "$out" "$url"
}

unzip_into() {  # unzip_into <zip> <dir>
  local zip="$1" dir="$2"
  [[ -s "$zip" ]] || return 0
  mkdir -p "$dir"
  unzip -q -o "$zip" -d "$dir"
  echo "    unzipped $(basename "$zip") -> ${dir#"$DEST"/}"
  if [[ "$PRUNE_ARCHIVES" == "1" ]]; then
    # Record the checksum before deleting - data/README.md asks for it, and
    # after this the archive is gone.
    sha256sum "$zip" >> "$DEST/_archives.sha256"
    rm -f "$zip"
    echo "    pruned $(basename "$zip")  (sha256 kept in _archives.sha256)"
  fi
}

free_gb() { df -Pk "$DEST" | awk 'NR==2{printf "%.1f", $4/1048576}'; }

mkdir -p "$DEST"
say "destination: $DEST  (free: $(free_gb) GB)"

if [[ "$WHAT" == "metadata" || "$WHAT" == "all" ]]; then
  say "DermaCon-IN metadata (Harvard Dataverse, doi:10.7910/DVN/W7OUZM)"
  # .tab files are served as TSV by the access API; format=original keeps the upload as-is.
  get "$DV/13321639?format=original" "$DEST/dermacon/Skin_Metadata.tab"
  get "$DV/11362259"                 "$DEST/dermacon/Metadata_schema.md"
  get "$DV/11394641"                 "$DEST/dermacon/README.md"
  get "$DV/13321637?format=original" "$DEST/dermacon/train_split.tab"
  get "$DV/13321638?format=original" "$DEST/dermacon/test_split.tab"

  say "SkinDiseaseBD 512x512 set, 54 MB (Mendeley, doi:10.17632/9ggd3shdr7.3)"
  get "$MD/9ggd3shdr7/files/272a1c38-0f34-4327-8014-ea011ed2b6e9/file_downloaded" \
      "$DEST/_archives/skindiseasebd_Images_512x512_v2.zip"
  unzip_into "$DEST/_archives/skindiseasebd_Images_512x512_v2.zip" "$DEST/skindiseasebd/images_512"
fi

if [[ "$WHAT" == "images" || "$WHAT" == "all" ]]; then
  say "SkinDiseaseBD raw images, 965 MB - settles the 197-vs-250 conflict"
  get "$MD/9ggd3shdr7/files/74a5952a-a325-48bc-90e5-b61de0fc6e5e/file_downloaded" \
      "$DEST/_archives/skindiseasebd_Raw_Images.zip"
  unzip_into "$DEST/_archives/skindiseasebd_Raw_Images.zip" "$DEST/skindiseasebd/raw"

  say "SkinDisNet, 1.4 GB (Mendeley, doi:10.17632/yj3md44hxg.2)"
  get "$MD/yj3md44hxg/files/2e67c136-67c5-41c0-ae7b-298d601c447d/file_downloaded" \
      "$DEST/_archives/skindisnet_SkinDisNet_2.zip"
  unzip_into "$DEST/_archives/skindisnet_SkinDisNet_2.zip" "$DEST/skindisnet"

  say "DermaCon-IN images, 3.6 GB (2 archives)"
  get "$DV/11377389" "$DEST/_archives/dermacon_DATASET_0.zip"
  get "$DV/11377566" "$DEST/_archives/dermacon_DATASET_1.zip"
  unzip_into "$DEST/_archives/dermacon_DATASET_0.zip" "$DEST/dermacon/images"
  unzip_into "$DEST/_archives/dermacon_DATASET_1.zip" "$DEST/dermacon/images"
fi

say "checksums (record these in data/README.md)"
if compgen -G "$DEST/_archives/*.zip" >/dev/null; then
  ( cd "$DEST/_archives" && sha256sum ./*.zip )
fi
[[ -s "$DEST/_archives.sha256" ]] && cat "$DEST/_archives.sha256" || true

say "done. free: $(free_gb) GB"
cat <<'NOTE'

If you did not set PRUNE_ARCHIVES=1, the zips in _archives/ can be deleted now
that they are extracted. Keep the sha256 lines above - data/README.md asks for
them, and they are the only proof of which archive version you measured.

Next:
    python scripts/00_audit_datasets.py
    python scripts/01_build_metadata.py --propose-label-map
NOTE
