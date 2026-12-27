#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw reports logs
if [[ ! -x .venv312/bin/python ]]; then uv venv --python 3.12 .venv312; fi
source .venv312/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu126 'torch==2.14.1+cu126' 'torchvision==0.29.1+cu126'
uv pip install -r requirements.lock
uv pip check
if [[ ! -d data/raw/BanglaTLit/.git ]]; then
  git clone https://github.com/farhanishmam/BanglaTLit.git data/raw/BanglaTLit
  git -C data/raw/BanglaTLit checkout --detach f780fcdd5176ddfe6364ffe7948acb6a1c2ea58e
fi
python scripts/fetch.py
sha256sum -c reports/checksums.sha256
python scripts/pairs.py
python scripts/audit.py
python scripts/profile_answers.py
python scripts/check.py
if [[ "${1:-}" == --optional && ! -f data/raw/BanglaDual.zip ]]; then
  curl -fsSL --retry 3 https://data.mendeley.com/public-api/zip/pxw2bb4wyt/download/1 -o data/raw/BanglaDual.zip.part
  unzip -tq data/raw/BanglaDual.zip.part
  mv data/raw/BanglaDual.zip.part data/raw/BanglaDual.zip
fi
