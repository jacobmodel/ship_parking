import os
import argparse
import requests
import zipfile
import io
import pandas as pd
import datetime
from shapely.geometry import box

# --- CONFIGURATION ---
DEFAULT_DATA_DIR = "./ais_data"
# San Francisco Bay Bounding Box [min_lon, min_lat, max_lon, max_lat]
# Covers SF, Oakland, Richmond, Alameda, Redwood City
SF_BBOX = [-122.55, 37.45, -122.25, 37.95]

def download_daily_ais(year, month, day, data_dir=DEFAULT_DATA_DIR):
    """
    Downloads and unzips daily AIS data from NOAA Marine Cadastre.
    Returns the path to the extracted CSV file.
    """
    # Create data directory if it doesn't exist
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    # Construct the filename and URL
    # NOAA Pattern: https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_01_01.zip
    date_str = f"{year}_{month:02d}_{day:02d}"
    filename = f"AIS_{date_str}.csv"
    zip_filename = f"AIS_{date_str}.zip"
    file_path = os.path.join(data_dir, filename)
    
    # Check if we already have the CSV
    if os.path.exists(file_path):
        print(f"Data for {date_str} already exists. Skipping download.")
        return file_path

    url = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{year}/{zip_filename}"
    print(f"Downloading {zip_filename} from NOAA... (This may take a minute)")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Unzip the content in memory to avoid saving the zip file
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            # The zip usually contains the CSV with the same name
            z.extractall(data_dir)
            
        print(f"Successfully downloaded and extracted to {file_path}")
        return file_path
        
    except Exception as e:
        print(f"Failed to download data: {e}")
        return None

def analyze_parking(csv_path):
    """
    Ingests AIS CSV, filters for SF Bay Cargo ships, and identifies stationary vessels.
    """
    print("Processing data... (Reading CSV)")
    
    # Define columns to load (optimization)
    use_cols = ['MMSI', 'BaseDateTime', 'LAT', 'LON', 'SOG', 'VesselType']
    
    # Read CSV
    # optimization: engine='c' is faster for standard CSVs
    df = pd.read_csv(csv_path, usecols=use_cols, parse_dates=['BaseDateTime'])
    
    # 1. Spatial Filter (SF Bay Box)
    # Using simple boolean indexing for speed
    df_bay = df[
        (df['LON'] >= SF_BBOX[0]) & 
        (df['LON'] <= SF_BBOX[2]) & 
        (df['LAT'] >= SF_BBOX[1]) & 
        (df['LAT'] <= SF_BBOX[3])
    ].copy()
    
    if df_bay.empty:
        return None

    # 2. Filter for Cargo Ships
    # Common Cargo Type Codes: 70-79, 1004
    cargo_codes = [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 1004]
    df_cargo = df_bay[df_bay['VesselType'].isin(cargo_codes)]

    # 3. Detect "Parking" (Stationary)
    # SOG (Speed Over Ground) < 0.5 knots
    df_parked = df_cargo[df_cargo['SOG'] < 0.5].copy()
    
    return df_parked

def parse_args():
    p = argparse.ArgumentParser(description="Download and analyze daily AIS data for parked cargo ships in SF Bay.")
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", help="End date (YYYY-MM-DD). If omitted, only the start date is processed.")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory to store downloaded AIS files")
    p.add_argument("--output-dir", default="./results", help="Directory to store output summaries")
    return p.parse_args()


def daterange(start_date, end_date):
    cur = start_date
    while cur <= end_date:
        yield cur
        cur += datetime.timedelta(days=1)


def main():
    args = parse_args()

    # Parse dates
    try:
        start = datetime.datetime.strptime(args.start, "%Y-%m-%d").date()
        end = datetime.datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else start
    except Exception as e:
        print(f"Invalid date format: {e}")
        return

    # Ensure output dirs
    if not os.path.exists(args.data_dir):
        os.makedirs(args.data_dir)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    cumulative_mmsi = set()

    for dt in daterange(start, end):
        year, month, day = dt.year, dt.month, dt.day
        print(f"--- Processing {dt.isoformat()} ---")

        csv_path = download_daily_ais(year, month, day, data_dir=args.data_dir)
        if not csv_path:
            print(f"Skipping {dt.isoformat()}: download failed.")
            continue

        parked_data = analyze_parking(csv_path)
        if parked_data is None or parked_data.empty:
            print(f"No parked cargo ships found in SF Bay for {dt.isoformat()}.")
            continue

        unique_ships = parked_data['MMSI'].unique()
        print(f"Found {len(unique_ships)} unique parked cargo ships for {dt.isoformat()}.")

        summary = parked_data.groupby('MMSI').agg({
            'LAT': 'mean',
            'LON': 'mean',
            'BaseDateTime': 'count'
        }).rename(columns={'BaseDateTime': 'PingCount'})

        output_file = os.path.join(args.output_dir, f"parked_ships_{year}_{month:02d}_{day:02d}.csv")
        summary.to_csv(output_file)
        print(f"Saved summary to {output_file}")

        cumulative_mmsi.update(unique_ships)

    # Save cumulative list
    if cumulative_mmsi:
        cum_df = pd.DataFrame({'MMSI': list(cumulative_mmsi)})
        cum_file = os.path.join(args.output_dir, f"parked_ships_{start.isoformat()}_to_{end.isoformat()}.csv")
        cum_df.to_csv(cum_file, index=False)
        print(f"\nSaved cumulative MMSI list to {cum_file}")
    else:
        print("\nNo parked ships found in the requested date range.")

if __name__ == "__main__":
    main()