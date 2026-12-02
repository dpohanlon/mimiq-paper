#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=${MIMIQ_SOURCE_DIR:-"$root/mimiq-source"}
python_bin=${PYTHON_BIN:-${PYTHON:-python3}}
build_dir=${MIMIQ_BUILD_DIR:-"$root/mimiq-build"}
module_root=$build_dir/python

if [[ ! -f "$source_dir/CMakeLists.txt" || ! -f "$source_dir/extern/FastNB/CMakeLists.txt" ]]; then
  printf 'The pinned source and its submodules are required at %s\n' "$source_dir" >&2
  exit 1
fi
mkdir -p -- "$module_root/mimiq"
cp -- "$source_dir/mimiq/__init__.py" "$module_root/mimiq/"
cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v "$python_bin")" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$module_root/mimiq"
cmake --build "$build_dir" --target mimiq --parallel "${MIMIQ_BUILD_THREADS:-2}"
PYTHONPATH="$module_root${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -c \
  'import mimiq; assert hasattr(mimiq, "mi_empirical_crossfit_trace"); assert hasattr(mimiq, "mi_empirical_crossfit_null"); print(mimiq.__file__)'
printf 'Set PYTHONPATH to include %s\n' "$module_root"
