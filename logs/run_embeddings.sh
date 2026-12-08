#!/bin/bash
cd /run/media/arham/Dump/CVPR
V=/home/arham/.venvs/skinxpop/bin/python
for VAR in h0 h1 h2 h3; do
  echo "===== embeddings $VAR  $(date -Is) ====="
  $V scripts/04_extract_embeddings.py --variant $VAR --num-workers 6
done
echo "ALL EMBEDDINGS DONE $(date -Is)"
