#!/bin/bash
# Fetch the authors' trial_1 (291 MB, public Google Drive link of the README) into data/.
set -e
cd "$(dirname "$0")/../data"
[ -d trial_1 ] && { echo "data/trial_1 is already there"; exit 0; }
gdown 1y4d0RvnKc38f38RAYJab-f4aJhPYTPFn -O trial_1.zip
echo "095c1e81954babc7d7e43bafa73562880798f1c546625e3ef533964e9e7e0501  trial_1.zip" | sha256sum -c
python -m zipfile -e trial_1.zip unpack
mv unpack/trial_1 trial_1
rm -r unpack trial_1.zip
echo "data/trial_1 is ready"
