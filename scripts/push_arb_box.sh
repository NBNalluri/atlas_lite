#!/usr/bin/env bash
# Copy the Arb paper books (Nubra box / conversion and NSE-BSE stock-pair loggers, when run on the laptop) to the OCI server's data/ so its app
# shows it: data/paper_arb_box.jsonl (ledger) + data/nubra/boxpaper/box-*.jsonl (signals, minute health).
# Copies only these files (no rsync --delete), owned by the container user (1000).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KEY="${ATLAS_OCI_KEY:-/Users/babunalluri/MyWork/OCI/atlas-oci.key.key}"
HOST="${ATLAS_OCI_HOST:-opc@137.23.61.107}"
REMOTE_DIR="${ATLAS_LITE_OCI_DIR:-~/atlas_lite}"
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=30 "$HOST")
SCP=(scp -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=30)

cd "$ROOT"
[[ -f data/paper_arb_box.jsonl ]] || { echo "no data/paper_arb_box.jsonl yet"; exit 0; }
STAGE=/tmp/arb_box_push
"${SSH[@]}" "rm -rf $STAGE && mkdir -p $STAGE/boxpaper"
"${SCP[@]}" data/paper_arb_box.jsonl "${HOST}:$STAGE/"
[[ -f data/paper_arb_eq.jsonl ]] && "${SCP[@]}" data/paper_arb_eq.jsonl "${HOST}:$STAGE/"
"${SCP[@]}" data/nubra/boxpaper/*.jsonl "${HOST}:$STAGE/boxpaper/"
"${SSH[@]}" "sudo mkdir -p ${REMOTE_DIR}/data/nubra/boxpaper \
  && sudo install -o 1000 -g 1000 -m 644 $STAGE/paper_arb_*.jsonl ${REMOTE_DIR}/data/ \
  && sudo install -o 1000 -g 1000 -m 644 $STAGE/boxpaper/* ${REMOTE_DIR}/data/nubra/boxpaper/ \
  && sudo chown 1000:1000 ${REMOTE_DIR}/data/nubra ${REMOTE_DIR}/data/nubra/boxpaper \
  && rm -rf $STAGE && ls -l ${REMOTE_DIR}/data/paper_arb_box.jsonl ${REMOTE_DIR}/data/nubra/boxpaper/"
echo "pushed Arb paper book to ${HOST}:${REMOTE_DIR}/data"
