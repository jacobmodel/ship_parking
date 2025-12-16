import glob
import os
import pandas as pd
import numpy as np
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
    dfm = all_df[all_df['MMSI'] == m].copy()
    if dfm.empty:
        print('No records for', m)
        continue
    print('Total pings:', len(dfm))
    print('Time range:', dfm['BaseDateTime'].min(), '->', dfm['BaseDateTime'].max())

    # median center
    med_lon = np.median(dfm['LON'].dropna())
    med_lat = np.median(dfm['LAT'].dropna())
    mean_lat = np.nanmean(dfm['LAT'])
    m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(mean_lat)) + 1.175 * np.cos(4 * np.radians(mean_lat))
    m_per_deg_lon = 111412.84 * np.cos(np.radians(mean_lat)) - 93.5 * np.cos(3 * np.radians(mean_lat))

    dx = (dfm['LON'] - med_lon) * m_per_deg_lon
    dy = (dfm['LAT'] - med_lat) * m_per_deg_lat
    dists = np.sqrt(dx*dx + dy*dy)
    thresh = 500.0
    keep = dists <= thresh
    print('Kept pings (<=500m):', keep.sum(), 'Removed:', (~keep).sum())

    # create geojson of points, mark kept/removed
    feats = []
    for idx, row in dfm.iterrows():
        prop = {
            'MMSI': int(row['MMSI']),
            'time': str(row['BaseDateTime']),
            'SOG': float(row['SOG']) if not pd.isna(row.get('SOG')) else None,
            'kept': bool( ( ( (row['LON'] - med_lon) * m_per_deg_lon)**2 + ((row['LAT'] - med_lat) * m_per_deg_lat)**2 )**0.5 <= thresh )
        }
        if pd.isna(row['LON']) or pd.isna(row['LAT']):
            continue
        geom = mapping(Point(float(row['LON']), float(row['LAT'])))
        feats.append({'type':'Feature','properties':prop,'geometry':geom})

    out_fp = os.path.join(OUT_DIR, f'diag_mmsi_{m}.geojson')
    with open(out_fp, 'w') as fh:
        json.dump({'type':'FeatureCollection','features':feats}, fh)
    print('Wrote debug geojson to', out_fp)

print('\nDiagnostics done.')
