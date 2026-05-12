#!/usr/bin/env python
"""Download and cache UCI Household Electric Power Consumption dataset."""

import os
import zipfile
import urllib.request
import pandas as pd
from tqdm import tqdm

# Direct download URL for UCI dataset
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
CACHE_DIR = "data_cache"
CACHE_FILE = os.path.join(CACHE_DIR, "uci_household_power.pkl")
ZIP_FILE = os.path.join(CACHE_DIR, "household_power_consumption.zip")
TXT_FILE = os.path.join(CACHE_DIR, "household_power_consumption.txt")


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_with_progress(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="Downloading") as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    if os.path.exists(CACHE_FILE):
        print(f"Cache already exists at {CACHE_FILE}")
        df = pd.read_pickle(CACHE_FILE)
        print(f"Loaded {len(df)} samples")
        return
    
    # Download zip file
    print(f"Downloading from {URL}...")
    download_with_progress(URL, ZIP_FILE)
    
    # Extract
    print("Extracting...")
    with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
        zip_ref.extractall(CACHE_DIR)
    
    # Parse the text file
    print("Parsing data...")
    df = pd.read_csv(TXT_FILE, sep=';', low_memory=False)
    
    # Parse datetime
    df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.drop(columns=['Date', 'Time'])
    df = df.set_index('datetime')
    
    # Convert to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Save as pickle
    print(f"Saving to {CACHE_FILE}...")
    df.to_pickle(CACHE_FILE)
    
    # Cleanup
    os.remove(ZIP_FILE)
    os.remove(TXT_FILE)
    
    print(f"Done! Cached {len(df)} samples")
    print("You can now run evaluate.py")


if __name__ == "__main__":
    main()
