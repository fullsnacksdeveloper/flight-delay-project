
import io
import zipfile
import requests
import pandas as pd
import random

YEAR = 2022
TARGET_ROWS = 500_000
SEED = 42

FIELDS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "ArrDel15",
    "ArrDelay",
    "Cancelled",
    "Diverted",
]

rng = random.Random(SEED)
reservoir = []
rows_seen = 0

session = requests.Session()

for month in range(1, 13):
    url = (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_"
        f"1987_present_{YEAR}_{month}.zip"
    )

    print(f"Processing {YEAR}-{month:02d}...")

    response = session.get(url, timeout=180)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_name = next(
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        )

        # Read only the columns we need.
        with archive.open(csv_name) as csv_file:
            for chunk in pd.read_csv(
                csv_file,
                usecols=FIELDS,
                chunksize=50_000,
                low_memory=False,
            ):
                # Reservoir sampling: every row has an equal
                # probability of being selected.
                records = chunk.to_dict("records")

                for record in records:
                    rows_seen += 1

                    if len(reservoir) < TARGET_ROWS:
                        reservoir.append(record)
                    else:
                        j = rng.randrange(rows_seen)
                        if j < TARGET_ROWS:
                            reservoir[j] = record

                print(
                    f"  Rows processed: {rows_seen:,}; "
                    f"sample size: {len(reservoir):,}",
                    end="\r",
                )

    print(f"\nFinished month {month}.")

result = pd.DataFrame(reservoir)
result.to_csv("flights_2022_sample.csv", index=False)

print(f"\nTotal source records processed: {rows_seen:,}")
print(f"Sample saved: {len(result):,} rows")
print("Monthly representation:")
print(
    pd.to_datetime(result["FlightDate"])
    .dt.month.value_counts()
    .sort_index()
)
