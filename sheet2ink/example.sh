#!/usr/bin/env bash
# example.sh: an ink map of a public segment of PHerc. 841, straight from the scan.
#
#   bash example.sh            the whole segment, both faces: about a minute on a graphics card with 24 GB
#   SMALL=1 bash example.sh    a piece of 9 x 9 mm: a minute or a few without one (add --batch 1 to save memory)
#
# Needs git, curl and the requirements. Fetches the reader (0.14 GB), the code it was trained with, and the pieces of
# the scan that the sheet touches (1 GB, or 0.07 GB for the small piece). Everything lands in example/.
set -euo pipefail
cd "$(dirname "$0")"
DATA=https://vesuvius-challenge-open-data.s3.amazonaws.com
NAME=20260221022814-on-20250821151531-9.366um.tifxyz
MESH=PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/$NAME
SCAN=PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr

mkdir -p "example/$NAME"
for f in x.tif y.tif z.tif meta.json; do curl -sSf --retry 3 -o "example/$NAME/$f" "$DATA/$MESH/$f"; done

# Reader V3 (MIT), and the version of the organisers' code (MIT) it was trained with
if [ ! -s example/reader-v3.pth ]; then
    echo 'fetching Reader V3, 0.14 GB'
    curl -sSLf --retry 3 -o example/part https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth
    mv example/part example/reader-v3.pth
fi
if [ ! -d example/villa ]; then
    echo "fetching the organisers' code"
    rm -rf example/villa.part
    git clone -q --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa example/villa.part
    git -C example/villa.part sparse-checkout set ink-detection vesuvius
    git -C example/villa.part checkout -q 47a9c37
    mv example/villa.part example/villa
fi

if [ -n "${SMALL:-}" ]; then        # 51 x 51 nodes of the mesh, 1,020 x 1,020 pixels, with letters on them
    python - "example/$NAME" example/small-piece <<'PY'
import pathlib
import shutil
import sys

import tifffile

whole, piece = map(pathlib.Path, sys.argv[1:])
piece.mkdir(exist_ok=True)
for name in ('x.tif', 'y.tif', 'z.tif'):
    tifffile.imwrite(piece / name, tifffile.imread(whole / name)[48:99, 85:136])
shutil.copy(whole / 'meta.json', piece)
PY
    NAME=small-piece
fi

python -m sheet2ink --scan "$SCAN" --mesh "example/$NAME" --weights example/reader-v3.pth --villa example/villa \
    --out example/maps --face both "$@"
