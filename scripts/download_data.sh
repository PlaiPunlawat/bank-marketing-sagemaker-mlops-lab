#!/bin/sh
# Download UCI Bank Marketing (CC BY 4.0) into data/raw/
set -e
cd "$(dirname "$0")/.."   # always run from the repo root
mkdir -p data/raw && cd data/raw
curl -fL -o bank-marketing.zip "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
unzip -o bank-marketing.zip bank-additional.zip
unzip -o -j bank-additional.zip 'bank-additional/*.csv' 'bank-additional/*.txt'
rm bank-marketing.zip bank-additional.zip
wc -l bank-additional-full.csv   # expect 41189 (header + 41,188 rows)
