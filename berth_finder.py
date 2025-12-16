import os
import glob
import pandas as pd
from shapely.geometry import Point, mapping
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN
import numpy as np
import argparse
import json

# --- CONFIGURATION ---
SF_BBOX = [-122.60, 37.40, -122.10, 38.10]
PROJECTION_CRS = "EPSG:32610" # UTM Zone 10N (Meters)
GEO_CRS = "EPSG:4326"         # Lat/Lon


def load_and_normalize_csvs(input_dir, pattern=None):
    """Load multiple CSVs from a directory. Detects raw AIS files (AIS_YYYY_MM_DD.csv)
    and per-day summary files (parked_ships_*.csv) produced by `berth_data_download.py`.
    Returns a concatenated pandas DataFrame with standardized columns.
    """
    files = []
    if pattern:
        files = glob.glob(os.path.join(input_dir, pattern))
    else:
        files = glob.glob(os.path.join(input_dir, "*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in {input_dir} with pattern {pattern}")

    normalized_frames = []

    for fp in sorted(files):
        try:
            df = pd.read_csv(fp)
        except Exception:
            print(f"Skipping unreadable file: {fp}")
            continue

        # Determine file type by columns
        cols = set(df.columns.str.upper())

        # Normalize column names to expected lowercase
        df.columns = [c.strip() for c in df.columns]

        if {'LAT', 'LON', 'MMSI'}.issubset(set(df.columns)):
            # It's either raw AIS or per-day summary
            # Ensure required cols exist
            if 'BaseDateTime' in df.columns:
                # Raw AIS file -> keep many columns
                use = ['MMSI', 'BaseDateTime', 'LAT', 'LON']
                for c in ['SOG', 'VesselType', 'Status', 'Length', 'Width']:
                    if c in df.columns:
                        use.append(c)
                    else:
                        df[c] = np.nan

                sub = df[use].copy()
                sub['source_file'] = os.path.basename(fp)

            else:
                # Summary per-day file from berth_data_download (MMSI,LAT,LON,PingCount)
                # Map to the expected columns with defaults
                sub = pd.DataFrame()
                sub['MMSI'] = df['MMSI']
                sub['LAT'] = df['LAT']
                sub['LON'] = df['LON']
                sub['BaseDateTime'] = pd.NaT
                sub['SOG'] = np.nan
                sub['VesselType'] = np.nan
                sub['Status'] = np.nan
                sub['Length'] = np.nan
                sub['Width'] = np.nan
                sub['source_file'] = os.path.basename(fp)

            normalized_frames.append(sub)
        else:
            print(f"Skipping file (missing required cols): {fp}")

    if not normalized_frames:
        raise ValueError("No valid AIS or summary CSVs found to process.")

    combined = pd.concat(normalized_frames, ignore_index=True, sort=False)

    # Ensure dtype corrections
    if 'BaseDateTime' in combined.columns:
        combined['BaseDateTime'] = pd.to_datetime(combined['BaseDateTime'], errors='coerce')

    return combined


def find_berths_final(input_dir, pattern=None, min_points_per_ship=5, time_gap_hours=6):
    """Main entry: load CSVs from `input_dir`, merge multi-day points by MMSI,
    then run clustering per ship to detect berth/anchorage polygons.
    """
    print(f"Loading CSVs from {input_dir}...")
    df = load_and_normalize_csvs(input_dir, pattern=pattern)

    # pick up outlier params from global args if available
    global outlier_method, max_distance_m, isolation_contamination
    try:
        outlier_method
    except NameError:
        outlier_method = 'buffer'
    try:
        max_distance_m
    except NameError:
        max_distance_m = 500.0
    try:
        isolation_contamination
    except NameError:
        isolation_contamination = 0.05

    # 2. Spatial Filter (SF Bay)
    df = df[
        (df['LON'] >= SF_BBOX[0]) & (df['LON'] <= SF_BBOX[2]) &
        (df['LAT'] >= SF_BBOX[1]) & (df['LAT'] <= SF_BBOX[3])
    ].copy()

    if df.empty:
        print("No points inside the SF bounding box.")
        return

    # 3. Filter: Cargo Ships (if VesselType present). If missing, keep all and assume cargo later.
    cargo_codes = {70,71,72,73,74,75,76,77,78,79,1004}
    if 'VesselType' in df.columns and df['VesselType'].notna().any():
        df = df[df['VesselType'].isin(cargo_codes) | df['VesselType'].isna()]

    print(f"Total points after filtering: {len(df)}")

    # Load antenna metadata if provided via global var (set from args)
    antenna_map = {}
    try:
        antenna_csv
    except NameError:
        antenna_csv = None
    try:
        antenna_forward_frac
    except NameError:
        antenna_forward_frac = 0.2
    try:
        antenna_lateral_frac
    except NameError:
        antenna_lateral_frac = 0.0

    if antenna_csv and os.path.exists(antenna_csv):
        try:
            ant_df = pd.read_csv(antenna_csv)
            # expect columns: MMSI, antenna_forward_m, antenna_lateral_m
            for _, r in ant_df.iterrows():
                try:
                    m = int(r['MMSI'])
                    antenna_map[m] = {
                        'forward_m': float(r.get('antenna_forward_m', np.nan)),
                        'lateral_m': float(r.get('antenna_lateral_m', np.nan))
                    }
                except Exception:
                    continue
        except Exception:
            print('Warning: failed to read antenna CSV, using defaults')

    # 4. Parking detection: if Status/SOG are present, filter to parked-like points
    if 'Status' in df.columns or 'SOG' in df.columns:
        status_present = 'Status' in df.columns
        sog_present = 'SOG' in df.columns

        mask = pd.Series(False, index=df.index)
        if status_present:
            mask |= df['Status'].isin([1, 5])
        if sog_present:
            mask |= (df['SOG'] < 0.5)

        # If either column existed and any parked-like points were found, keep them
        if mask.any():
            df = df[mask].copy()

    if df.empty:
        print("No parked-like points after SOG/Status filtering.")
        return

    # 5. Clustering per MMSI with time-segmentation to avoid linking separate moorings
    results = []
    # collect kept/inlier points after outlier-filtering for latest-location footprints
    inliers_list = []

    for mmsi, ship_data in df.groupby('MMSI'):
        if len(ship_data) < 2:
            continue

        ship_data = ship_data.sort_values('BaseDateTime') if 'BaseDateTime' in ship_data else ship_data

        # Get ship dimensions or defaults
        ship_width = ship_data['Width'].max() if 'Width' in ship_data else np.nan
        ship_length = ship_data['Length'].max() if 'Length' in ship_data else np.nan
        if pd.isna(ship_width) or ship_width < 5:
            ship_width = 30
        if pd.isna(ship_length) or ship_length < 20:
            ship_length = 200

        # Split into time segments to avoid linking separate moorings
        segments = [ship_data]
        if 'BaseDateTime' in ship_data and ship_data['BaseDateTime'].notna().any():
            gap_s = float(time_gap_hours) * 3600.0
            try:
                time_diffs = pd.to_datetime(ship_data['BaseDateTime']).astype('int64') // 10**9
                diffs = np.diff(time_diffs)
                split_idx = np.where(diffs > gap_s)[0]
                if len(split_idx) > 0:
                    segments = []
                    start = 0
                    for idx in split_idx:
                        segments.append(ship_data.iloc[start:idx+1])
                        start = idx+1
                    segments.append(ship_data.iloc[start:])
            except Exception:
                segments = [ship_data]

        for seg in segments:
            if len(seg) < min_points_per_ship:
                continue

            # Convert lon/lat to local meters for DBSCAN
            lons = seg['LON'].to_numpy(dtype=float)
            lats = seg['LAT'].to_numpy(dtype=float)
            mean_lat = np.nanmean(lats)
            mean_lon = np.nanmean(lons)
            m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(mean_lat)) + 1.175 * np.cos(4 * np.radians(mean_lat))
            m_per_deg_lon = 111412.84 * np.cos(np.radians(mean_lat)) - 93.5 * np.cos(3 * np.radians(mean_lat))

            xs = (lons - mean_lon) * m_per_deg_lon
            ys = (lats - mean_lat) * m_per_deg_lat

            # Identify valid coordinate indices (finite values)
            xs = np.array(xs)
            ys = np.array(ys)
            valid_idx = np.where(np.isfinite(xs) & np.isfinite(ys))[0]
            if valid_idx.size == 0:
                continue

            coords_all = np.vstack((xs[valid_idx], ys[valid_idx])).T

            # OPTIONAL: outlier filtering before clustering (operate on coords_all)
            if outlier_method == 'buffer':
                med_lon = np.median(lons[valid_idx])
                med_lat = np.median(lats[valid_idx])
                dx = (lons[valid_idx] - med_lon) * m_per_deg_lon
                dy = (lats[valid_idx] - med_lat) * m_per_deg_lat
                dists = np.sqrt(dx * dx + dy * dy)
                keep_rel = dists <= float(max_distance_m)
                if keep_rel.sum() < min_points_per_ship:
                    continue
                coords_kept = coords_all[keep_rel]
                kept_idx = valid_idx[keep_rel]
                # record kept points for footprint layer
                try:
                    kept_rows = seg.iloc[kept_idx][['MMSI','BaseDateTime','LON','LAT','Length','Width','SOG']]
                    inliers_list.append(kept_rows)
                except Exception:
                    pass
            elif outlier_method == 'isolation':
                try:
                    from sklearn.ensemble import IsolationForest
                    iso = IsolationForest(contamination=float(isolation_contamination), random_state=0)
                    preds = iso.fit_predict(coords_all)
                    keep_rel = preds == 1
                    if keep_rel.sum() < min_points_per_ship:
                        continue
                    coords_kept = coords_all[keep_rel]
                    kept_idx = valid_idx[keep_rel]
                    # record kept points for footprint layer
                    try:
                        kept_rows = seg.iloc[kept_idx][['MMSI','BaseDateTime','LON','LAT','Length','Width','SOG']]
                        inliers_list.append(kept_rows)
                    except Exception:
                        pass
                except Exception:
                    coords_kept = coords_all
                    kept_idx = valid_idx
            else:
                coords_kept = coords_all
                kept_idx = valid_idx

            eps_m = max(300.0, ship_length * 1.5)

            db = DBSCAN(eps=eps_m, min_samples=min_points_per_ship).fit(coords_kept)
            segc = seg.copy()
            # create full-length labels array initialized to -1 and fill kept positions
            labels_all = np.full(len(segc), -1, dtype=int)
            labels_all[kept_idx] = db.labels_
            segc['cluster'] = labels_all

            for cluster_id, cluster_points in segc[segc['cluster'] != -1].groupby('cluster'):
                final_status = 0
                if 'Status' in cluster_points and cluster_points['Status'].notna().any():
                    mode_status = cluster_points['Status'].mode()
                    final_status = int(mode_status.iloc[0]) if not mode_status.empty else 0

                width_deg = ship_width / 111000.0

                cluster_pts_geom = [Point(xy) for xy in zip(cluster_points['LON'].to_numpy(dtype=float), cluster_points['LAT'].to_numpy(dtype=float))]
                union_geom = unary_union(cluster_pts_geom)
                base_geom = union_geom.convex_hull

                # Expand the cluster polygon by ship width and antenna offset
                # convert antenna offset to degrees using mean latitude of cluster
                try:
                    mean_lat_cluster = cluster_points['LAT'].astype(float).mean()
                    m_per_deg_cluster = 111000.0
                    # prefer more accurate estimate
                    m_per_deg_cluster = 111132.92 - 559.82 * np.cos(2 * np.radians(mean_lat_cluster)) + 1.175 * np.cos(4 * np.radians(mean_lat_cluster))
                    # determine antenna offset for this MMSI
                    ant = antenna_map.get(int(mmsi), None)
                    if ant and not np.isnan(ant.get('forward_m', np.nan)):
                        ant_forward_m = ant['forward_m']
                    else:
                        ant_forward_m = antenna_forward_frac * ship_length
                    ant_buffer_deg = float(abs(ant_forward_m)) / m_per_deg_cluster
                except Exception:
                    ant_buffer_deg = 0.0

                if final_status == 1:
                    location_type = "Anchorage"
                    poly_geom = base_geom.buffer(width_deg + ant_buffer_deg)
                elif final_status == 5:
                    location_type = "Berth"
                    poly_geom = base_geom.buffer((width_deg / 2) + ant_buffer_deg)
                else:
                    location_type = "Implied Berth"
                    poly_geom = base_geom.buffer((width_deg / 2) + ant_buffer_deg)

                results.append({
                    'MMSI': mmsi,
                    'Type': location_type,
                    'Status': final_status,
                    'ShipLength': ship_length,
                    'ShipWidth': ship_width,
                    'Pings': len(cluster_points),
                    'geometry': poly_geom
                })

    # Build GeoJSON FeatureCollection without GeoPandas
    features = []
    for r in results:
        geom = r.pop('geometry')
        # mark berth polygon features explicitly
        r['feature_type'] = 'berth_polygon'
        feat = {'type': 'Feature', 'properties': r, 'geometry': mapping(geom)}
        features.append(feat)

    fc = {'type': 'FeatureCollection', 'features': features}
    output_filename = os.path.join(input_dir, "sf_bay_parked_multi.geojson")
    with open(output_filename, 'w') as fh:
        json.dump(fc, fh)

    print(f"\nSUCCESS: Generated {len(features)} polygons.")
    print(f"Saved to {output_filename}")
    print("\nNext: open the GeoJSON in geojson.io or a GIS app to inspect.")

    # --- Latest-location footprints layer ---
    if inliers_list:
        try:
            inliers_df = pd.concat(inliers_list, ignore_index=True, sort=False)
            # normalize types
            inliers_df['MMSI'] = inliers_df['MMSI'].astype(int)
            inliers_df['BaseDateTime'] = pd.to_datetime(inliers_df['BaseDateTime'], errors='coerce')

            latest = inliers_df.sort_values('BaseDateTime').groupby('MMSI').tail(1)
            fp_features = []
            import math
            for _, row in latest.iterrows():
                lon = float(row['LON'])
                lat = float(row['LAT'])
                length = float(row['Length']) if not pd.isna(row.get('Length')) else 200.0
                width = float(row['Width']) if not pd.isna(row.get('Width')) else 30.0

                # local meters/degree approximations at this latitude
                m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(lat)) + 1.175 * np.cos(4 * np.radians(lat))
                m_per_deg_lon = 111412.84 * np.cos(np.radians(lat)) - 93.5 * np.cos(3 * np.radians(lat))

                # Get last two inlier points for heading estimation (if available)
                try:
                    last_two = inliers_df[inliers_df['MMSI'] == int(row['MMSI'])].sort_values('BaseDateTime').tail(2)
                except Exception:
                    last_two = pd.DataFrame()

                if len(last_two) >= 2 and pd.notna(last_two.iloc[0]['LON']) and pd.notna(last_two.iloc[1]['LON']):
                    lon0 = float(last_two.iloc[-2]['LON'])
                    lat0 = float(last_two.iloc[-2]['LAT'])
                    lon1 = float(last_two.iloc[-1]['LON'])
                    lat1 = float(last_two.iloc[-1]['LAT'])
                    dx = (lon1 - lon0) * m_per_deg_lon
                    dy = (lat1 - lat0) * m_per_deg_lat
                    # heading angle in radians where 0 points to north (y+)
                    heading = math.atan2(dx, dy)
                else:
                    heading = 0.0

                # build ship-shaped polygon in meters centered at (0,0), with bow toward +y
                L = max(10.0, length)
                W = max(5.0, width)
                stern_y = -L / 2.0
                mid_y = L * 0.25
                bow_y = L / 2.0
                pts_m = [
                    (-W/2.0, stern_y),
                    ( W/2.0, stern_y),
                    ( W/2.0, mid_y),
                    ( W/4.0, mid_y),
                    ( 0.0,    bow_y),
                    (-W/4.0, mid_y),
                    (-W/2.0, mid_y)
                ]

                # rotate and convert back to lon/lat
                cos_a = math.cos(heading)
                sin_a = math.sin(heading)
                poly_coords = []
                for xm, ym in pts_m:
                    xr = cos_a * xm - sin_a * ym
                    yr = sin_a * xm + cos_a * ym
                    dlon = xr / m_per_deg_lon
                    dlat = yr / m_per_deg_lat
                    poly_coords.append((lon + dlon, lat + dlat))

                from shapely.geometry import Polygon
                poly = Polygon(poly_coords)

                props = {
                    'MMSI': int(row['MMSI']),
                    'time': str(row['BaseDateTime']),
                    'Length_m': length,
                    'Width_m': width,
                    'heading_rad': heading,
                    'feature_type': 'latest_footprint'
                }
                fp_features.append({'type': 'Feature', 'properties': props, 'geometry': mapping(poly)})

            fp_fc = {'type': 'FeatureCollection', 'features': fp_features}
            fp_out = os.path.join(input_dir, 'sf_bay_latest_footprints.geojson')
            with open(fp_out, 'w') as fh2:
                json.dump(fp_fc, fh2)
            print(f"Wrote latest-location footprints to {fp_out}")
        except Exception as e:
            print('Failed to write latest-location footprints:', e)


def parse_args():
    p = argparse.ArgumentParser(description="Find berths from multiple AIS or per-day summary CSVs.")
    p.add_argument("--input-dir", required=True, help="Directory containing CSVs (AIS_*.csv or parked_ships_*.csv)")
    p.add_argument("--pattern", default=None, help="Optional glob pattern to select files, e.g. 'AIS_2024_*.csv'")
    p.add_argument("--min-pings", type=int, default=5, help="Minimum points per MMSI to attempt clustering")
    p.add_argument("--time-gap-hours", type=float, default=6.0, help="Time gap (hours) to split ship tracks into segments")
    p.add_argument("--outlier-method", choices=['none','buffer','isolation'], default='buffer', help="Outlier filtering method to apply per segment")
    p.add_argument("--max-distance-m", type=float, default=500.0, help="Radius in meters for median-buffer outlier filtering")
    p.add_argument("--isolation-contamination", type=float, default=0.05, help="Contamination for IsolationForest outlier detection")
    p.add_argument("--antenna-csv", default=None, help="Optional CSV with MMSI,antenna_forward_m,antenna_lateral_m to map antenna offsets")
    p.add_argument("--antenna-forward-frac", type=float, default=0.2, help="Default antenna forward fraction of ship length when metadata absent")
    p.add_argument("--antenna-lateral-frac", type=float, default=0.0, help="Default lateral offset fraction of ship width (positive starboard)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # set global antenna params for find_berths_final
    global antenna_csv, antenna_forward_frac, antenna_lateral_frac, outlier_method, max_distance_m, isolation_contamination
    antenna_csv = args.antenna_csv
    antenna_forward_frac = args.antenna_forward_frac
    antenna_lateral_frac = args.antenna_lateral_frac
    outlier_method = args.outlier_method
    max_distance_m = args.max_distance_m
    isolation_contamination = args.isolation_contamination
    find_berths_final(args.input_dir, pattern=args.pattern, min_points_per_ship=args.min_pings, time_gap_hours=args.time_gap_hours)