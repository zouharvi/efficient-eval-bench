#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh

# set ATLAS_COMMIT to pin; the commit actually used is recorded in orig.commit
# data/data.zip and the selected_items.zip files are regular git blobs (no LFS)
clone_pinned https://github.com/Peiyu-Georgia-Li/ATLAS orig "${ATLAS_COMMIT:-c0bc19b33aaa11703b8258377abb367533b8a824}"

# the original is R (mirt, catR); its Python side pins nothing, so the transcription only needs numpy
make_orig_venv numpy
require_modules numpy scipy efficient_eval_bench
