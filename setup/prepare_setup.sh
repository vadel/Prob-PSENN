#!/bin/bash

RESULTS_DIR="results/"
DATASET_DIR="datasets/"
LOGS_DIR="logs/"

mkdir -p $RESULTS_DIR
mkdir -p $DATASET_DIR
mkdir -p $LOGS_DIR #for dev purposes only


# DOWNLOAD SVHN DATASET
TRAIN_URL="http://ufldl.stanford.edu/housenumbers/train_32x32.mat"
TEST_URL="http://ufldl.stanford.edu/housenumbers/test_32x32.mat"

# Target directory
SVHN_DIR="$DATASET_DIR/svhn/"
mkdir -p $SVHN_DIR

# Download
echo "Downloading data..."
wget -nc -P "$SVHN_DIR" "$TRAIN_URL"
wget -nc -P "$SVHN_DIR" "$TEST_URL"
echo "Download complete!"



# DOWNLOAD EMNIST DATASET
EMNIST_URL="https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

# Target directory
EMNIST_DIR="$DATASET_DIR/emnist_balanced/"
mkdir -p $EMNIST_DIR

# Download
wget -nc -P "$EMNIST_DIR" "$EMNIST_URL"

# Unzip the directory and copy the required files
unzip "$EMNIST_DIR/gzip.zip" -d "$EMNIST_DIR"
cp $EMNIST_DIR/gzip/emnist-balanced-* $EMNIST_DIR
mv $EMNIST_DIR/emnist-balanced-test-labels-idx1-ubyte.gz $EMNIST_DIR/t10k-labels-idx1-ubyte.gz
mv $EMNIST_DIR/emnist-balanced-test-images-idx3-ubyte.gz $EMNIST_DIR/t10k-images-idx3-ubyte.gz
mv $EMNIST_DIR/emnist-balanced-train-labels-idx1-ubyte.gz $EMNIST_DIR/train-labels-idx1-ubyte.gz
mv $EMNIST_DIR/emnist-balanced-train-images-idx3-ubyte.gz $EMNIST_DIR/train-images-idx3-ubyte.gz


# Remove unnecesary files
rm "$EMNIST_DIR/gzip.zip" 
rm -r "$EMNIST_DIR/gzip" 