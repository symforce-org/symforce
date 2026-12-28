#!/bin/bash
# Caspar code generation tests, CUDA tests, and one small BAL problem. Prints each result.
set -u
fail=0
check() {
  local name=$1
  shift
  if "$@"; then echo "[demo] $name: PASS"; else echo "[demo] $name: FAIL"; fail=1; fi
}
here=$(cd "$(dirname "$0")" && pwd)
check "code generation tests" env -C /opt/symforce python3 test/symforce_caspar_codegen_test.py
for t in /opt/caspar_tests/caspar_*_cuda_test; do
  check "$(basename "$t")" "$t"
done
check "bundle adjustment" python3 "$here/run_bal.py" "${@:-trafalgar-257}"
if [ "$fail" = 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$fail"
