# ml-water

Daily 7-day forecasts of water level and discharge for river and lake gauges in Ontario, Canada.

Once a day the service

1. reads the newest measurements of the Water Survey of Canada,
2. reads past weather from NASA POWER and the ECMWF forecast from Open-Meteo,
3. runs one small neural network per gauge (a GRU with 60 days of history),
4. inserts or updates the forecasts in a MySQL database, and stores the measured values next to earlier forecasts, so
   their accuracy can be checked.

It is a single Rust program without PyTorch: it reads the PyTorch checkpoints itself.

> **Not for flood warning.** These are research models. Forecasts can be wrong, most of all during floods, ice and
> after a gap in the data. Use the official services for decisions about safety.

## Requirements

- Docker
- A MySQL 8 database `envdata` with the table `water_forecast` and its procedures (see [Database](#database))
- The trained models and basin files, which are not part of this repository:

```
models/CAN/ON/<station>/active.json
models/CAN/ON/<station>/v1/{model.json, checkpoint.pt, validation/}
basin/<station>/<station>_basin.json
```

## Start

```
cp .env.example .env        # then fill in the database account and the two folders
docker compose up -d --build
docker compose logs -f
```

The first run starts at once and downloads the last 75 days of readings and the weather since August. After that the
service runs every day at 11:30 UTC. A missed run is made up at the next start; a failed run is repeated every hour.

Run only one instance against a database.

### Health

`GET http://127.0.0.1:8096/health`

```json
{"status":"UP","version":"1.0.0","uptime":3600,"lastRun":{"stations":560,"stations_forecast":482,"failed":0},"lastRunFailed":false}
```

`lastRun` holds the summary of the last successful run (shortened here).

### Other commands

```
docker compose run --rm ml-water smoke-test                          # every model against its stored predictions
docker compose run --rm ml-water run-once --station=02GA003          # one gauge, now
docker compose run --rm ml-water run-once --dry-run                  # everything, without the database
```

## Settings

| Variable | Default | |
|---|---|---|
| `MYSQL_URL` | | `mysql://host:3306/envdata?sslMode=REQUIRED` |
| `MYSQL_USERNAME`, `MYSQL_PASSWORD` | | |
| `MODELS_HOST_DIR`, `BASIN_HOST_DIR` | | host folders, mounted read-only |
| `RUN_AT_UTC` | `11:30` | time of the daily run |
| `WEATHER_POINTS_PER_CELL` | `4` | 1, 4 or 9 forecast points averaged per weather cell |
| `RUST_LOG` | `info` | log level |

## Database

The service calls three procedures and reads one view; it needs no other rights:

```sql
GRANT EXECUTE ON PROCEDURE envdata.sp_water_forecast_save      TO 'mlwater'@'%';
GRANT EXECUTE ON PROCEDURE envdata.sp_water_forecast_observe   TO 'mlwater'@'%';
GRANT EXECUTE ON PROCEDURE envdata.sp_clean_old_water_forecast TO 'mlwater'@'%';
GRANT SELECT  ON envdata.v_station_info                        TO 'mlwater'@'%';
```

To read the newest forecast of a gauge:

```sql
SELECT dt, param, value, lo, hi, skill
  FROM v_water_forecast_day
 WHERE sid = ? AND dt >= UTC_DATE()
 ORDER BY param, dt;
```

Discharge is in m3/s and level in m, both daily means of local standard days. `lo` and `hi` are a 90% interval. `skill`
compares the model with "nothing changes": at 0 or below, the forecast is no better than the last measurement.
Forecasts are kept for 90 days.

## Development

```
cargo test
cargo build --release
```

| File | Content |
|---|---|
| `src/main.rs` | commands, schedule, health endpoint |
| `src/service.rs` | one daily run |
| `src/water.rs`, `src/weather.rs` | data sources |
| `src/features.rs` | model inputs |
| `src/checkpoint.rs`, `src/model.rs` | checkpoint reader and network |
| `src/db.rs` | database calls |

## Data sources

- Water Survey of Canada, Environment and Climate Change Canada: real-time hydrometric data (provisional)
- NASA POWER Project, NASA Langley Research Center
- ECMWF IFS forecasts through [Open-Meteo](https://open-meteo.com) (CC BY 4.0; the free service is for non-commercial use)

## License

[GPL-3.0](LICENSE)
