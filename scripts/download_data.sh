#!/usr/bin/env bash
# CIFAR-100 (torchvision) and the train/test folders released with APER, into data/
# Usage: bash scripts/download_data.sh [cifar100 imagenet-a imagenet-r cub vtab omnibenchmark]
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data/aper
declare -A ids=([imagenet-a]=19l52ua_vvTtttgVRziCZJjal0TPE9f2p [imagenet-r]=1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR
                [cub]=1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb [vtab]=1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_ [omnibenchmark]=1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u)
names=("$@"); [ ${#names[@]} -gt 0 ] || names=(cifar100 imagenet-a imagenet-r cub)
for n in "${names[@]}"; do
  if [ "$n" = cifar100 ]; then python -c "from torchvision.datasets import CIFAR100; CIFAR100('data', download=True)"; continue; fi
  [ -d "data/aper/$n/train" ] && { echo "$n: present"; continue; }
  tmp=$(mktemp -d -p data/aper)
  gdown "${ids[$n]}" -O "$tmp/a.zip" && unzip -q "$tmp/a.zip" -d "$tmp/x"
  train=$(find "$tmp/x" -type d -name train | head -1)
  [ -n "$train" ] || { echo "$n: no train/ folder in the archive, see $tmp"; exit 1; }
  mkdir -p "data/aper/$n"; mv "$(dirname "$train")"/{train,test} "data/aper/$n/"; rm -r "$tmp"
done
