#!/usr/bin/env bash
# Run from the upstream checkout that setup.sh prepared.
#   ./run.sh gate    G0: does the paper's headline effect reproduce in 4-bit?
#   ./run.sh pilot   matched control, 9 concepts, 1 noise seed, primary condition
#   ./run.sh main    matched control, 30 concepts, 3 noise seeds, 6 conditions
set -euo pipefail
PY=.venv/bin/python
QUANT="${QUANT:-4bit}"
COMMON=(--quant "$QUANT" --model-device cuda:0 --no-em)

case "${1:-}" in
  gate)
    $PY matched.py "${COMMON[@]}" -e introspection_yes_shift -e noise_yes_shift \
      --only-intervention inject --only-info info-none --only-info info-introspect
    $PY analyze.py --gate outputs/
    ;;
  pilot)
    $PY matched.py "${COMMON[@]}" -e impact_matched_yes_shift --noise-seeds 1 \
      --only-intervention inject --only-info info-introspect
    $PY analyze.py outputs/
    ;;
  main)
    $PY matched.py "${COMMON[@]}" -e impact_matched_yes_shift --noise-seeds 3 --extra-concepts 21 \
      --only-intervention inject --only-intervention salient \
      --only-info info-none --only-info info-introspect --only-info info-lorem-ipsum
    $PY analyze.py outputs/
    ;;
  *)
    echo "usage: ./run.sh gate|pilot|main"; exit 1 ;;
esac
