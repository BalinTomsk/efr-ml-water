//! One daily run: stations, readings, weather, forecasts, database.

use crate::config::Config;
use crate::db::{Db, Forecast, ForecastRow, ObservedRow};
use crate::features::{self, Axis, Basin};
use crate::http::{self, Feed};
use crate::model::{self, StationModel, HISTORY, HORIZON};
use crate::water::{self, Water, FLOW, LEVEL};
use crate::weather::{self, Cell, Power};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, NaiveDate, Utc};
use futures::{stream, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use tracing::{info, warn};

/// How many days the last complete observation may lie behind yesterday.
const MAX_AGE_DAYS: i64 = 2;
/// Observed days sent to the database every run (readings are revised for a while).
const OBSERVED_DAYS: i64 = 10;

#[derive(Default, Clone)]
pub struct Options {
    pub station: Option<String>,
    pub dry_run: bool,
    /// Writes each station's model inputs and forecasts as CSV files here.
    pub dump: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Summary {
    pub started: DateTime<Utc>,
    pub finished: DateTime<Utc>,
    pub stations: usize,
    pub stations_forecast: usize,
    pub discharge_forecasts: usize,
    pub level_forecasts: usize,
    pub stations_without_recent_data: usize,
    pub failed: usize,
    pub weather_observed_until: Option<NaiveDate>,
}

struct Station {
    model: StationModel,
    basin: Basin,
}

pub async fn run(cfg: &Config, opt: &Options) -> Result<Summary> {
    let started = Utc::now();
    std::fs::create_dir_all(&cfg.state).with_context(|| cfg.state.display().to_string())?;
    let db = if opt.dry_run { None } else { Some(Db::new(cfg.mysql_opts()?)) };
    let result = run_with(cfg, opt, db.as_ref(), started).await;
    if let Some(db) = db {
        db.close().await;
    }
    result
}

async fn run_with(cfg: &Config, opt: &Options, db: Option<&Db>, started: DateTime<Utc>) -> Result<Summary> {
    let mut sum = Summary { started, ..Default::default() };
    let client = http::client()?;

    // Stations: a trained model and a row in envdata.
    let mut names = model::stations(&cfg.models)?;
    let trained = names.len();
    if let Some(db) = db {
        let known: BTreeSet<String> = db.ontario_stations().await.context("reading the station list")?.into_iter().collect();
        names.retain(|s| known.contains(s));
    }
    if let Some(s) = &opt.station {
        names.retain(|n| n == s);
    }
    if names.is_empty() {
        bail!("no station to process");
    }
    info!(trained, selected = names.len(), "stations selected");
    let mut stations: BTreeMap<String, Station> = BTreeMap::new();
    for s in names {
        match model::load(&cfg.models, &s).and_then(|m| Ok(Station { model: m, basin: Basin::load(&cfg.basins, &s)? })) {
            Ok(x) => {
                stations.insert(s, x);
            }
            Err(e) => {
                sum.failed += 1;
                warn!(station = s, error = format!("{e:#}"), "model not loaded");
            }
        }
    }
    sum.stations = stations.len();

    // Readings. Upstream gauges feed some models, so they are read too.
    let water_file = cfg.state.join("water_daily.csv");
    let mut water = Water::load(&water_file)?;
    let today_utc = started.date_naive();
    let keep_from = today_utc - Duration::days(HISTORY as i64 + 15);
    let gauges: BTreeSet<String> =
        stations.iter().flat_map(|(s, x)| x.basin.upstream().map(str::to_owned).chain([s.clone()])).collect();
    let feed = Feed::new("water office", client.clone());
    let results: Vec<_> = stream::iter(gauges.iter().map(|s| {
        let from = water.resume(s, keep_from);
        let yesterday = local_today(started, water::station_offset(s)) - Duration::days(1);
        let feed = &feed;
        async move { (s.clone(), water::fetch(feed, s, from, yesterday).await) }
    }))
    .buffer_unordered(4)
    .collect()
    .await;
    let mut unread: BTreeSet<String> = BTreeSet::new();
    for (s, r) in results {
        match r {
            Ok(days) => water.0.entry(s).or_default().extend(days),
            Err(e) => {
                warn!(station = s, error = format!("{e:#}"), "readings not downloaded");
                unread.insert(s);
            }
        }
    }
    if unread.len() == gauges.len() {
        bail!("no readings could be downloaded");
    }
    water.save(&water_file, keep_from)?;
    info!(gauges = gauges.len(), failed = unread.len(), "readings updated");

    // Stations whose newest complete day is recent enough for a forecast.
    let newest = |s: &str| local_today(started, water::station_offset(s)) - Duration::days(1);
    let live: BTreeSet<String> = stations
        .keys()
        .filter(|s| {
            let last = water.0.get(*s).and_then(|d| d.iter().rev().find(|(_, v)| v.iter().any(|x| x.is_some())).map(|(d, _)| *d));
            last.is_some_and(|d| d >= newest(s) - Duration::days(MAX_AGE_DAYS))
        })
        .cloned()
        .collect();
    sum.stations_without_recent_data = stations.len() - live.len();
    if live.is_empty() {
        bail!("no station has recent readings");
    }

    // Weather.
    let cells: BTreeSet<Cell> = live.iter().flat_map(|s| stations[s].basin.cells()).collect();
    let from = weather::window_start(today_utc);
    let power_file = cfg.state.join("weather_power.csv");
    let mut power = Power::load(&power_file)?;
    power.update(&Feed::new("NASA POWER", client.clone()), &cells, from, today_utc).await?;
    power.save(&power_file, from)?;
    let last = power.last_complete(&cells).context("NASA POWER has no complete day")?;
    let gap = (today_utc - last).num_days();
    if gap > 10 {
        bail!("NASA POWER ends on {last}, too long ago");
    }
    sum.weather_observed_until = Some(last);
    let fc = weather::ecmwf(&Feed::new("Open-Meteo", client), &cells, cfg.weather_points, gap + 1).await?;
    let axis = Axis { from, len: (today_utc - from).num_days() as usize + HORIZON };
    let to = axis.date(axis.len - 1);
    let none = BTreeMap::new();
    let series: HashMap<Cell, weather::CellSeries> = cells
        .iter()
        .map(|c| (c.clone(), weather::series(&power.0[c], fc.get(c).unwrap_or(&none), from, last, to)))
        .collect();
    info!(cells = cells.len(), nasa_until = %last, "weather updated");

    if let Some(d) = &opt.dump {
        std::fs::create_dir_all(d)?;
    }
    let mut refused = 0;
    for s in &live {
        match station(s, &stations[s], &water, &series, &axis, newest(s), opt, db).await {
            Ok(done) => {
                sum.discharge_forecasts += done.contains(&"discharge") as usize;
                sum.level_forecasts += done.contains(&"level") as usize;
                sum.stations_forecast += !done.is_empty() as usize;
            }
            Err(e) => {
                sum.failed += 1;
                refused += 1;
                warn!(station = s, error = format!("{e:#}"), "forecast failed");
                if refused >= 10 && sum.stations_forecast == 0 {
                    bail!("the first {refused} stations failed: {e:#}");
                }
            }
        }
    }
    if sum.stations_forecast == 0 {
        bail!("no forecast could be made");
    }
    if let Some(db) = db {
        db.clean().await.context("deleting old forecasts")?;
    }
    sum.finished = Utc::now();
    info!(summary = serde_json::to_string(&sum)?, "run finished");
    Ok(sum)
}

fn local_today(now: DateTime<Utc>, offset: i64) -> NaiveDate {
    (now - Duration::hours(offset)).date_naive()
}

#[allow(clippy::too_many_arguments)]
async fn station(
    s: &str, st: &Station, water: &Water, cells: &HashMap<Cell, weather::CellSeries>, axis: &Axis, newest: NaiveDate, opt: &Options,
    db: Option<&Db>,
) -> Result<Vec<&'static str>> {
    let frame = features::frame(s, &st.basin, &water.0, cells, axis)?;
    let mut done = Vec::new();
    for t in &st.model.targets {
        let (param, k) = if t.name == "discharge_m3s" { ("discharge", FLOW) } else { ("level", LEVEL) };
        if let Some(db) = db {
            let rows: Vec<ObservedRow> = water.0[s]
                .range(newest - Duration::days(OBSERVED_DAYS)..)
                .filter_map(|(d, v)| Some(ObservedRow { d: *d, v: v[k]? }))
                .collect();
            if !rows.is_empty() {
                db.save_observed(s, param, &rows).await?;
            }
        }
        // The newest day that has all 60 days of history and all 7 days of weather.
        let mut found = None;
        for back in 0..=MAX_AGE_DAYS {
            let issue = newest - Duration::days(back);
            let Some(i) = axis.index(issue).filter(|i| *i + 1 >= HISTORY && i + HORIZON < axis.len + 1) else { continue };
            let x = frame.rows(&t.net.columns, i + 1 - HISTORY, HISTORY)?;
            let f = frame.rows(&t.net.future, i + 1, HORIZON)?;
            if x.iter().chain(&f).flatten().all(|v| v.is_finite()) {
                found = Some((issue, x, f));
                break;
            }
        }
        let Some((issue, x, f)) = found else {
            info!(station = s, param, "no forecast: gaps in the last 60 days");
            continue;
        };
        let p = t.net.predict(&x, &f)?;
        let rows: Vec<ForecastRow> = p
            .iter()
            .enumerate()
            .map(|(h, v)| {
                let (v, w) = (*v as f64, t.half_width.as_ref().map(|w| w[h]));
                let lo = w.map(|w| if k == FLOW { (v - w).max(0.0) } else { v - w });
                ForecastRow { d: issue + Duration::days(h as i64 + 1), v, lo, hi: w.map(|w| v + w) }
            })
            .collect();
        if let Some(dir) = &opt.dump {
            dump(dir, s, param, issue, t, &x, &f, &rows)?;
        }
        if let Some(db) = db {
            db.save_forecast(&Forecast { station: s, param, issue, version: &st.model.version, skill: t.skill, rows }).await?;
        }
        done.push(param);
    }
    Ok(done)
}

#[allow(clippy::too_many_arguments)]
fn dump(
    dir: &std::path::Path, s: &str, param: &str, issue: NaiveDate, t: &model::Target, x: &[Vec<f32>], f: &[Vec<f32>], rows: &[ForecastRow],
) -> Result<()> {
    let table = |kind: &str, columns: &[String], first: NaiveDate, v: &[Vec<f32>]| -> Result<()> {
        let mut w = csv::Writer::from_path(dir.join(format!("{s}_{param}_{kind}.csv")))?;
        w.write_record(["anchor", "date"].into_iter().chain(columns.iter().map(String::as_str)))?;
        for (i, r) in v.iter().enumerate() {
            let day = first + Duration::days(i as i64);
            w.write_record([issue.to_string(), day.to_string()].into_iter().chain(r.iter().map(|x| x.to_string())))?;
        }
        Ok(w.flush()?)
    };
    table("history", &t.net.columns, issue - Duration::days(HISTORY as i64 - 1), x)?;
    table("weather", &t.net.future, issue + Duration::days(1), f)?;
    let mut w = csv::Writer::from_path(dir.join(format!("{s}_{param}_forecast.csv")))?;
    w.write_record(["issue", "date", "value", "lo", "hi"])?;
    let o = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
    for r in rows {
        w.write_record([issue.to_string(), r.d.to_string(), r.v.to_string(), o(r.lo), o(r.hi)])?;
    }
    Ok(w.flush()?)
}
