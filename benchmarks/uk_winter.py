"""Reproduce the UK winter benchmark with one forecast day per request window."""

import csv
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from powercast.data import read_csv
from powercast.walkforward import walk_forward

PRICE_ID = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
DAY = timedelta(days=1)
OUTPUT = Path("out/uk-winter")


def fetch(url: str) -> dict:
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def forecast(dataset: str, day: date, field: str) -> dict[datetime, float]:
    issue = day - DAY
    cutoff = datetime.combine(issue, time(9, 45), UTC)
    query = urlencode(
        {"publishDateTimeFrom": f"{issue}T00:00Z", "publishDateTimeTo": cutoff.isoformat()}
    )
    rows = fetch(f"https://data.elexon.co.uk/bmrs/api/v1/datasets/{dataset}?{query}")["data"]
    latest: dict[datetime, tuple[datetime, float]] = {}
    for row in rows:
        target = datetime.fromisoformat(row["startTime"])
        published = datetime.fromisoformat(row["publishTime"])
        if target.date() != day or published > cutoff:
            continue
        if target not in latest or published > latest[target][0]:
            latest[target] = published, float(row[field])
    return {target: item[1] for target, item in latest.items()}


def market_day(day: date) -> list[tuple[float, float, float]]:
    query = urlencode(
        {"resource_id": PRICE_ID, "filters": json.dumps({"Date": str(day)}), "limit": 100}
    )
    records = fetch(f"https://api.neso.energy/api/3/action/datastore_search?{query}")["result"][
        "records"
    ]
    prices = {int(r["Delivery Period"][:2]): float(r["Price"]) for r in records}
    if len(records) != 24 or set(prices) != set(range(24)):
        raise ValueError(f"Incomplete or duplicate prices on {day}")
    load = forecast("NDF", day, "demand")
    wind = forecast("WINDFOR", day, "generation")
    values = []
    for hour in range(24):
        start = datetime.combine(day, time(hour), UTC)
        demand = (load[start] + load[start + timedelta(minutes=30)]) / 2
        values.append((prices[hour], demand, wind[start]))
    return values


def run(start: date) -> None:
    path = OUTPUT / f"{start}.csv"
    if not path.exists():
        rows = []
        for offset in range(28):
            day = start + offset * DAY
            cache = OUTPUT / f"{day}.json"
            if not cache.exists():
                cache.write_text(json.dumps(market_day(day)), encoding="utf-8")
            rows.extend(json.loads(cache.read_text(encoding="utf-8")))
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("price", "load_forecast", "wind_forecast"))
            writer.writerows(rows)
    market = read_csv(path)
    full = walk_forward(market, ("ridge", "persistence-168"), test_start_day=21)
    reduced = walk_forward(market, ("ridge",), ("calendar", "price_lags"), test_start_day=21)
    arrays = [
        full.daily_loss("persistence-168"),
        full.daily_loss("ridge"),
        reduced.daily_loss("ridge"),
    ]
    print("delivery_date,weekly_mae,ridge_mae,ridge_without_forecasts_mae")
    for i, losses in enumerate(zip(*arrays, strict=True)):
        print(start + (21 + i) * DAY, *(f"{x:.3f}" for x in losses), sep=",")
    print("Mean", *(f"{a.mean():.3f}" for a in arrays), sep=",")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for monday in (date(2024, 1, 8), date(2025, 1, 6)):
        run(monday)
