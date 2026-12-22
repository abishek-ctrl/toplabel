#!/bin/sh
# Downloads the benchmark data (about 50 MB) into benchmarks/data.
set -e
cd "$(dirname "$0")" && mkdir -p data && cd data
H=https://huggingface.co/datasets
curl -sfL -o bank_test.parquet $H/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet
curl -sfL -o bank_readme.md $H/PolyAI/banking77/raw/main/README.md
curl -sfL -o clinc_test.parquet $H/clinc/clinc_oos/resolve/main/plus/test-00000-of-00001.parquet
curl -sfL -o clinc_readme.md $H/clinc/clinc_oos/raw/main/README.md
curl -sfL -o dbp_test.csv $H/DeveloperOats/DBPedia_Classes/resolve/main/DBPEDIA_test.csv
curl -sfL -o esco_occ.jsonl $H/danieldux/ESCO/resolve/main/esco_occupations.jsonl
