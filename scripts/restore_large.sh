#!/usr/bin/env bash
# Restore large data files that exceed GitHub's 100 MB limit (stored as split .tgz parts in large/).
# Run from the repo root:  bash scripts/restore_large.sh
set -euo pipefail
for a in atlas_batches external memory stages; do
  ls large/$a.tgz.part-* >/dev/null 2>&1 || continue
  echo "restoring $a ..."
  cat large/$a.tgz.part-* | tar -xzf -
done
echo "done. Also create .env with OPENAI_API_KEY and OPENROUTER_API_KEY (never committed)."
