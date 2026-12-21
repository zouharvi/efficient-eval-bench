#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../lib.sh
PY="${PYTHON:-python}"

clone_pinned https://github.com/facebookresearch/ResponsibleNLP orig "${SMART_COMMIT:-0ec714eb084217f44cd9ac466d9e988c795302f9}"

# released model outputs, data-contamination runs and sbert kNN files are git-lfs zips (~340 MB).
# fetched into the lfs store and copied by oid: no `git lfs install`, which can fail on existing hooks
mkdir -p data
for ds in ai2_arc commonsense_qa mmlu; do
  ptr="orig/SMART-Filtering/results/$ds.zip"
  if [ ! -d "data/results/$ds" ]; then
    oid=$(grep '^oid sha256:' "$ptr" | cut -d: -f2 || true)
    if [ -z "$oid" ]; then
      cp "$ptr" "data/$ds.zip"
    else
      git -C orig lfs fetch -I "SMART-Filtering/results/$ds.zip"
      cp "orig/.git/lfs/objects/${oid:0:2}/${oid:2:2}/$oid" "data/$ds.zip"
    fi
    "$PY" -I -c "
import hashlib, sys, zipfile
from pathlib import Path
zp, oid, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]).resolve()
if oid and hashlib.sha256(zp.read_bytes()).hexdigest() != oid:
    sys.exit(f'{zp}: sha256 mismatch')
with zipfile.ZipFile(zp) as z:
    for n in z.namelist():
        if not (out / n).resolve().is_relative_to(out):
            sys.exit(f'unsafe path in {zp}: {n}')
    z.extractall(out)
" "data/$ds.zip" "$oid" data/results
    rm "data/$ds.zip"
  fi
done

# the original pins nothing needed for filtering (requirements.txt is the model-running stack); python 3.10.14 in its README
make_orig_venv numpy==1.26.4 scipy==1.13.1 h5py==3.11.0 matplotlib==3.9.2 scikit-learn==1.5.2
require_modules numpy scipy sklearn h5py matplotlib efficient_eval_bench
