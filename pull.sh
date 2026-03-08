#!/bin/bash

# Variables
outfile="ASL_Dataset.zip"
download_link="https://datasetdownloadslinks.s3.us-east-1.amazonaws.com/Download%20Datasets/American%20Sign%20Language%20Dataset.zip"

# Download via direct download -- which is available on their project page
curl \
    $download_link \
    -o $outfile

## 7z => 7zip
### x => eXtract
7z x $outfile

## Remove .zip file, but not *.zip
rm -f $outfile

## remove duplicate dataset nested within the dataset
rm -rf asl_dataset/asl_dataset