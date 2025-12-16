import glob
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from shapely.geometry import Point, mapping
import json

DATA_DIR = '/Users/jacobmodel/Desktop/ships/ais_data_test'
MMSIS = [477308200, 636021387]
PATTERN = os.path.join(DATA_DIR, 'AIS_2024_01_0*.csv')
OUT_DIR = '/Users/jacobmodel/Desktop/ships/diagnostics'
os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(glob.glob(PATTERN))
print('Files to read:', files)

dfs = []
for fp in files:
    print('Reading', fp)
    df = pd.read_csv(fp, usecols=lambda c: c.strip() in ['MMSI','BaseDateTime','LAT','LON','SOG','VesselType','Status','Length','Width'])
    dfs.append(df)

if not dfs:
    print('No files found')
    raise SystemExit(1)

all_df = pd.concat(dfs, ignore_index=True, sort=False)
all_df['MMSI'] = all_df['MMSI'].astype(int)
all_df['LAT'] = pd.to_numeric(all_df['LAT'], errors='coerce')
all_df['LON'] = pd.to_numeric(all_df['LON'], errors='coerce')
all_df['BaseDateTime'] = pd.to_datetime(all_df['BaseDateTime'], errors='coerce')

for m in MMSIS:
    print('\n== MMSI', m, '==')
    dfm = all_df[all_df['MMSI'] == m].dropna(subset=['LAT','LON']).copy()
    if dfm.empty:
        print('No records for', m)
        continue
    coords = np.vstack([dfm['LON'].values, dfm['LAT'].values]).T
    print('Total pings:', len(coords))

    # Fit IsolationForest in lon/lat space (works as heuristic here)
    contamination = 0.05
    clf = IsolationForest(contamination=contamination, random_state=42)
    clf.fit(coords)
    preds = clf.predict(coords)  # 1 inlier, -1 outlier
    inliers = (preds == 1)
    n_in = inliers.sum()
    n_out = (~inliers).sum()
    print(f'IsolationForest contamination={contamination}: inliers={n_in}, outliers={n_out}')

    feats = []
    for (idx, row), pred in zip(dfm.iterrows(), preds):
        prop = {
            'MMSI': int(row['MMSI']),
            'time': str(row['BaseDateTime']),
            'SOG': float(row['SOG']) if not pd.isna(row.get('SOG')) else None,
            'is_inlier': bool(pred == 1)
        }
        geom = mapping(Point(float(row['LON']), float(row['LAT'])))
        feats.append({'type':'Feature','properties':prop,'geometry':geom})

    out_fp = os.path.join(OUT_DIR, f'diag_mmsi_{m}_isolation.geojson')
    with open(out_fp, 'w') as fh:
        json.dump({'type':'FeatureCollection','features':feats}, fh)
    print('Wrote IsolationForest debug geojson to', out_fp)

print('\nIsolation diagnostics done.')
