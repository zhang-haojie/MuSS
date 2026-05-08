#!/usr/bin/env zsh

set -e

SCRIPT_DIR="${0:A:h}"

for y in 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2020+; do
  python3 "${SCRIPT_DIR}/download.py" "${y}.csv"
done
