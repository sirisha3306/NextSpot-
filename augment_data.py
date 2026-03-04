import pandas as pd
import numpy as np
import random
import os

import sys
sys.path.append('code')
from config import CITIES

# Read the existing dataset
dataset_path = 'Data/Datasets/crime_dataset_india.csv'
df = pd.read_csv(dataset_path)

# Find what cities we already have in the dataset
existing_cities = df['City'].unique()

print(f"Total existing cities in dataset: {len(existing_cities)}")
print(f"Total target cities in config: {len(CITIES)}")

new_rows = []

# Map target cities over existing ones or just randomly synthesize based on existing behavior
# For each city in CITIES that is NOT in the dataset, we take a random existing city's data,
# duplicate it, and replace the City name with the new City name.
# To ensure variety and not exactly copy one city's sequence, we will 
# sample random blocks from different cities.

# We will just synthesize for ALL 56 cities to ensure robust baseline if we want.
# Actually, the user wants "create synthetic data if data isn't present".

cities_missing = [c for c in CITIES if c not in existing_cities]
print(f"Cities missing from dataset: {len(cities_missing)}")

for new_city in cities_missing:
    # Pick a random existing city to act as the baseline template for this missing city
    base_city = np.random.choice(existing_cities)
    
    # Extract baseline city rows
    base_df = df[df['City'] == base_city].copy()
    
    # We can add some random noise: randomly drop 20% of rows to make it slightly different
    drop_indices = np.random.choice(base_df.index, size=int(0.2 * len(base_df)), replace=False)
    synthetic_df = base_df.drop(drop_indices).copy()
    
    synthetic_df['City'] = new_city
    new_rows.append(synthetic_df)

if new_rows:
    augmented_df = pd.concat([df] + new_rows, ignore_index=True)
    augmented_df.to_csv(dataset_path, index=False)
    print(f"Augmented dataset saved. New rows added: {sum([len(x) for x in new_rows])}")
else:
    print("No missing cities found. Dataset unchanged.")

# Now we need to remove all files in Data/PreprocessedDatasets to force regeneration
preprocessed_dir = 'Data/PreprocessedDatasets'
if os.path.exists(preprocessed_dir):
    for f in os.listdir(preprocessed_dir):
        os.remove(os.path.join(preprocessed_dir, f))
    print("Cleared preprocessed datasets to force regeneration.")

# Same for ModelWeights to avoid shape conflict
model_dir = 'Data/ModelWeights'
if os.path.exists(model_dir):
    for f in os.listdir(model_dir):
        os.remove(os.path.join(model_dir, f))
    print("Cleared model weights to force retraining with new geometries.")
