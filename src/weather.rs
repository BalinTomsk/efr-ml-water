//! Daily weather per MERRA-2 grid cell: NASA POWER (what the models were trained on), then ECMWF for the days NASA
//! has not published yet and for the forecast days.

use crate::http::Feed;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{Datelike, Duration, NaiveDate, NaiveDateTime, Timelike};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

pub const PARAMS: [&str; 9] = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "PS", "SLP", "GWETTOP", "GWETROOT", "SNODP"];
pub const T: usize = 0;
pub const TMAX: usize = 1;
pub const TMIN: usize = 2;
pub const RAIN: usize = 3;
pub const PS: usize = 4;
pub const SLP: usize = 5;
pub const TOP: usize = 6;
pub const ROOT: usize = 7;
pub const SNOW: usize = 8;

pub type Day = [f64; 9];

/// A grid cell, named like the folders of the training data: `N43.50_W080.625`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Cell(pub String);

impl Cell {
    pub fn centre(&self) -> Result<(f64, f64)> {
        let parse = || -> Option<(f64, f64)> {
            let (la, lo) = self.0.split_once('_')?;
            Some((la.strip_prefix('N')?.parse().ok()?, -lo.strip_prefix('W')?.parse::<f64>().ok()?))
        };
        parse().ok_or_else(|| anyhow!("bad cell name {}", self.0))
    }
    fn at(lat: f64, lon: f64) -> Self {
        Cell(format!("N{lat:05.2}_W{:07.3}", -lon))
    }
}

/// Local standard time: Central west of 90 W, Eastern elsewhere.
pub fn utc_offset(lon: f64) -> i64 {
    if lon < -90.0 { 6 } else { 5 }
}

/// NASA POWER days per cell, kept on disk so that a run only downloads the last weeks.
#[derive(Default)]
pub struct Power(pub BTreeMap<Cell, BTreeMap<NaiveDate, Day>>);

impl Power {
    pub fn load(path: &Path) -> Result<Self> {
        let mut p = Power::default();
        if path.exists() {
            for r in csv::Reader::from_path(path)?.records() {
                let r = r?;
                let mut day = [f64::NAN; 9];
                for (i, v) in day.iter_mut().enumerate() {
                    let s = r.get(i + 2).ok_or_else(|| anyhow!("short row in {}", path.display()))?;
                    if !s.is_empty() {
                        *v = s.parse()?;
                    }
                }
                p.0.entry(Cell(r[0].to_owned())).or_default().insert(r[1].parse()?, day);
            }
        }
        Ok(p)
    }

    pub fn save(&self, path: &Path, from: NaiveDate) -> Result<()> {
        let tmp = path.with_extension("part");
        let mut w = csv::Writer::from_path(&tmp)?;
        w.write_record(["cell", "date"].iter().chain(PARAMS.iter()))?;
        for (c, days) in &self.0 {
            for (d, v) in days.range(from..) {
                let values = v.iter().map(|x| if x.is_finite() { x.to_string() } else { String::new() });
                w.write_record([c.0.clone(), d.to_string()].into_iter().chain(values))?;
            }
        }
        w.flush()?;
        drop(w);
        Ok(std::fs::rename(tmp, path)?)
    }

    /// Downloads what is missing from `from` on, and refreshes the last 20 days, for the given cells.
    pub async fn update(&mut self, feed: &Feed, cells: &BTreeSet<Cell>, from: NaiveDate, today: NaiveDate) -> Result<()> {
        let complete = |c: &Cell| {
            self.0.get(c).is_some_and(|d| {
                from.iter_days().take_while(|x| *x < today - Duration::days(20)).all(|x| d.contains_key(&x))
            })
        };
        let start = if cells.iter().all(complete) { today - Duration::days(20) } else { from };
        // Regional requests hold one parameter, at most 10 x 10 degrees and one year.
        let mut tiles: BTreeMap<(i64, i64), (f64, f64, f64, f64)> = BTreeMap::new();
        for c in cells {
            let (la, lo) = c.centre()?;
            let t = tiles.entry(((la / 9.0).floor() as i64, (lo / 9.0).floor() as i64)).or_insert((la, la, lo, lo));
            *t = (t.0.min(la), t.1.max(la), t.2.min(lo), t.3.max(lo));
        }
        for (la0, la1, lo0, lo1) in tiles.into_values() {
            // A box must be at least 2 degrees on each side.
            let (la1, lo1) = (la1.max(la0 + 2.0), lo1.max(lo0 + 2.0));
            let mut a = start;
            while a < today {
                let b = (a + Duration::days(360)).min(today - Duration::days(1));
                for (k, name) in PARAMS.iter().enumerate() {
                    let q = [
                        ("parameters", name.to_string()),
                        ("community", "AG".into()),
                        ("latitude-min", la0.to_string()),
                        ("latitude-max", la1.to_string()),
                        ("longitude-min", lo0.to_string()),
                        ("longitude-max", lo1.to_string()),
                        ("start", a.format("%Y%m%d").to_string()),
                        ("end", b.format("%Y%m%d").to_string()),
                        ("format", "CSV".into()),
                        ("time-standard", "LST".into()),
                    ];
                    let text = feed.get("https://power.larc.nasa.gov/api/temporal/daily/regional", &q).await?;
                    self.merge(&text, k, cells).with_context(|| format!("NASA POWER {name}"))?;
                }
                a = b + Duration::days(1);
            }
        }
        Ok(())
    }

    fn merge(&mut self, text: &str, k: usize, cells: &BTreeSet<Cell>) -> Result<()> {
        let at = text.find("LAT,LON,YEAR,DOY").ok_or_else(|| anyhow!("no data table in the answer"))?;
        for r in csv::Reader::from_reader(&text.as_bytes()[at..]).records() {
            let r = r?;
            let cell = Cell::at(r[0].parse()?, r[1].parse()?);
            if !cells.contains(&cell) {
                continue;
            }
            let date = NaiveDate::from_yo_opt(r[2].parse()?, r[3].parse()?).ok_or_else(|| anyhow!("bad date"))?;
            let v: f64 = r[4].parse()?;
            if v > -900.0 {
                self.0.entry(cell).or_default().entry(date).or_insert([f64::NAN; 9])[k] = v;
            }
        }
        Ok(())
    }

    /// The last day on which every cell has every value it normally has. Cells over a Great Lake have no root zone
    /// and no snow depth, so a parameter counts for a cell only when it is there on at least half of the days.
    pub fn last_complete(&self, cells: &BTreeSet<Cell>) -> Option<NaiveDate> {
        let last = |c: &Cell| {
            let days = self.0.get(c)?;
            let usual: Vec<usize> =
                (0..PARAMS.len()).filter(|k| 2 * days.values().filter(|v| v[*k].is_finite()).count() >= days.len()).collect();
            days.iter().rev().find(|(_, v)| !usual.is_empty() && usual.iter().all(|k| v[*k].is_finite())).map(|(d, _)| *d)
        };
        cells.iter().map(last).collect::<Option<Vec<_>>>()?.into_iter().min()
    }
}

/// ECMWF daily values of one cell and local standard day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Forecast {
    pub mean: f64,
    pub max: f64,
    pub min: f64,
    pub rain: f64,
    pub slp: f64,
}

#[derive(Deserialize)]
struct Series {
    hourly: Hourly,
}

#[derive(Deserialize)]
struct Hourly {
    time: Vec<String>,
    temperature_2m: Vec<Option<f64>>,
    precipitation: Vec<Option<f64>>,
    pressure_msl: Vec<Option<f64>>,
}

/// Points inside a 0.5 x 0.625 degree cell. The models were trained on cell means, so several points are averaged.
fn points(cell: &Cell, n: usize) -> Result<Vec<(f64, f64)>> {
    let (la, lo) = cell.centre()?;
    let side = (n as f64).sqrt() as usize;
    let at = |i: usize| (i as f64 + 0.5) / side as f64 - 0.5;
    Ok((0..side).flat_map(|i| (0..side).map(move |j| (la + 0.5 * at(i), lo + 0.625 * at(j)))).collect())
}

pub type Forecasts = HashMap<Cell, BTreeMap<NaiveDate, Forecast>>;

/// Latest ECMWF IFS run through Open-Meteo, from `past_days` ago to 8 days ahead, as local standard day values.
pub async fn ecmwf(feed: &Feed, cells: &BTreeSet<Cell>, per_cell: usize, past_days: i64) -> Result<Forecasts> {
    let all: Vec<(Cell, f64, f64)> = cells
        .iter()
        .map(|c| Ok(points(c, per_cell)?.into_iter().map(|(a, b)| (c.clone(), a, b)).collect::<Vec<_>>()))
        .collect::<Result<Vec<_>>>()?
        .concat();
    let mut days: HashMap<Cell, BTreeMap<NaiveDate, Vec<Forecast>>> = HashMap::new();
    for (n, chunk) in all.chunks(100).enumerate() {
        if n > 0 {
            // Each point counts as one call; the free service allows 600 a minute, shared with other programs here.
            tokio::time::sleep(std::time::Duration::from_secs(12)).await;
        }
        let join = |f: fn(&(Cell, f64, f64)) -> f64| chunk.iter().map(|p| format!("{:.4}", f(p))).collect::<Vec<_>>().join(",");
        let q = [
            ("latitude", join(|p| p.1)),
            ("longitude", join(|p| p.2)),
            ("models", "ecmwf_ifs".into()),
            ("hourly", "precipitation,temperature_2m,pressure_msl".into()),
            ("timezone", "GMT".into()),
            ("past_days", past_days.to_string()),
            ("forecast_days", "9".into()),
            ("cell_selection", "nearest".into()),
        ];
        let text = feed.get("https://api.open-meteo.com/v1/forecast", &q).await?;
        let series: Vec<Series> = if text.trim_start().starts_with('[') { serde_json::from_str(&text)? } else { vec![serde_json::from_str(&text)?] };
        if series.len() != chunk.len() {
            bail!("Open-Meteo returned {} of {} points", series.len(), chunk.len());
        }
        for ((cell, _, _), s) in chunk.iter().zip(series) {
            // The offset belongs to the cell, so all its points cover the same day.
            for (d, f) in daily(&s.hourly, utc_offset(cell.centre()?.1))? {
                days.entry(cell.clone()).or_default().entry(d).or_default().push(f);
            }
        }
    }
    let mean = |v: &[Forecast], f: fn(&Forecast) -> f64| v.iter().map(f).sum::<f64>() / v.len() as f64;
    Ok(days
        .into_iter()
        .map(|(c, d)| {
            let d = d.into_iter().filter(|(_, v)| v.len() == per_cell).map(|(d, v)| {
                (d, Forecast { mean: mean(&v, |x| x.mean), max: mean(&v, |x| x.max), min: mean(&v, |x| x.min), rain: mean(&v, |x| x.rain), slp: mean(&v, |x| x.slp) })
            });
            (c, d.collect())
        })
        .collect())
}

/// Hourly UTC values to local standard days; only days with all 24 hours of every variable.
fn daily(h: &Hourly, offset: i64) -> Result<BTreeMap<NaiveDate, Forecast>> {
    let mut t: BTreeMap<NaiveDate, Vec<f64>> = BTreeMap::new();
    let (mut p, mut r) = (t.clone(), t.clone());
    for (i, s) in h.time.iter().enumerate() {
        let local = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M")? - Duration::hours(offset);
        debug_assert_eq!(local.minute(), 0);
        let put = |m: &mut BTreeMap<NaiveDate, Vec<f64>>, at: NaiveDateTime, v: Option<&Option<f64>>| {
            if let Some(Some(v)) = v {
                m.entry(at.date()).or_default().push(*v);
            }
        };
        put(&mut t, local, h.temperature_2m.get(i));
        put(&mut p, local, h.pressure_msl.get(i));
        // Precipitation is the sum of the preceding hour.
        put(&mut r, local - Duration::hours(1), h.precipitation.get(i));
    }
    Ok(t.into_iter()
        .filter_map(|(d, t)| {
            let (p, r) = (p.get(&d)?, r.get(&d)?);
            (t.len() == 24 && p.len() == 24 && r.len() == 24).then(|| {
                let f = Forecast {
                    mean: t.iter().sum::<f64>() / 24.0,
                    max: t.iter().copied().fold(f64::MIN, f64::max),
                    min: t.iter().copied().fold(f64::MAX, f64::min),
                    rain: r.iter().sum(),
                    slp: p.iter().sum::<f64>() / 24.0,
                };
                (d, f)
            })
        })
        .collect())
}

/// One cell on a continuous daily axis. `liquid` = rain + melt, `swe` = snow pack, both from the degree-day account.
pub struct CellSeries {
    pub days: Vec<Day>,
    pub swe: Vec<f64>,
    pub liquid: Vec<f64>,
}

/// NASA values through `last`, then ECMWF. Soil wetness and snow depth have no forecast and are carried forward.
pub fn series(power: &BTreeMap<NaiveDate, Day>, fc: &BTreeMap<NaiveDate, Forecast>, from: NaiveDate, last: NaiveDate, to: NaiveDate) -> CellSeries {
    let mut days: Vec<Day> = Vec::new();
    for d in from.iter_days().take_while(|d| *d <= to) {
        let day = if d <= last {
            power.get(&d).copied().unwrap_or([f64::NAN; 9])
        } else {
            let mut v = [f64::NAN; 9];
            if let (Some(f), Some(p)) = (fc.get(&d), days.last()) {
                v[T] = f.mean;
                v[TMAX] = f.max;
                v[TMIN] = f.min;
                v[RAIN] = f.rain;
                v[SLP] = f.slp / 10.0; // kPa, as in NASA POWER
                v[PS] = v[SLP] * p[PS] / p[SLP];
                v[TOP] = p[TOP];
                v[ROOT] = p[ROOT];
                v[SNOW] = p[SNOW];
            }
            v
        };
        days.push(day);
    }
    let (swe, liquid) = snow(&days);
    CellSeries { days, swe, liquid }
}

/// Degree-day snow account of the training data: snow below -1 C, rain above +2 C, linear between; melt is 3 mm per
/// degree above 0 C. A missing day keeps the pack and gives a missing output.
fn snow(days: &[Day]) -> (Vec<f64>, Vec<f64>) {
    let mut pack = 0.0;
    days.iter()
        .map(|d| {
            let (t, p) = (d[T], d[RAIN]);
            if !t.is_finite() || !p.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            let frozen = ((2.0 - t) / 3.0).clamp(0.0, 1.0);
            let total = pack + p * frozen;
            let melt = total.min(3.0 * t.max(0.0));
            pack = total - melt;
            (pack, p * (1.0 - frozen) + melt)
        })
        .unzip()
}

/// First day of the weather window: an August 1 (no snow anywhere in Ontario) at least 120 days before `today`, so
/// the snow account starts from zero and every 30-day sum is complete.
pub fn window_start(today: NaiveDate) -> NaiveDate {
    let latest = today - Duration::days(120);
    let aug = |y| NaiveDate::from_ymd_opt(y, 8, 1).expect("valid date");
    if aug(latest.year()) <= latest { aug(latest.year()) } else { aug(latest.year() - 1) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn cell_names_round_trip() {
        let c = Cell("N43.50_W080.625".into());
        assert_eq!(c.centre().unwrap(), (43.5, -80.625));
        assert_eq!(Cell::at(43.5, -80.625), c);
        assert_eq!(points(&c, 1).unwrap(), vec![(43.5, -80.625)]);
        assert_eq!(points(&c, 4).unwrap()[0], (43.375, -80.78125));
    }

    #[test]
    fn window_starts_in_august_with_enough_history() {
        assert_eq!(window_start(d("2026-12-28")), d("2026-08-01"));
        assert_eq!(window_start(d("2026-11-28")), d("2025-08-01"));
        assert_eq!(window_start(d("2027-04-01")), d("2026-08-01"));
    }

    #[test]
    fn snow_account() {
        let day = |t: f64, p: f64| {
            let mut v = [0.0; 9];
            v[T] = t;
            v[RAIN] = p;
            v
        };
        let (swe, liquid) = snow(&[day(-5.0, 10.0), day(0.5, 4.0), day(f64::NAN, 1.0), day(4.0, 2.0)]);
        assert_eq!((swe[0], liquid[0]), (10.0, 0.0));
        assert!((swe[1] - 10.5).abs() < 1e-12 && (liquid[1] - 3.5).abs() < 1e-12);
        assert!(swe[2].is_nan() && liquid[2].is_nan());
        assert!((swe[3] - 0.0).abs() < 1e-12 && (liquid[3] - 12.5).abs() < 1e-12);
    }

    #[test]
    fn hourly_values_become_local_days() {
        let start = NaiveDateTime::parse_from_str("2026-12-01T00:00", "%Y-%m-%dT%H:%M").unwrap();
        let n = 72;
        let h = Hourly {
            time: (0..n).map(|i| (start + Duration::hours(i)).format("%Y-%m-%dT%H:%M").to_string()).collect(),
            temperature_2m: (0..n).map(|i| Some(i as f64)).collect(),
            precipitation: (0..n).map(|i| Some(if i == 29 { 5.0 } else if i == 30 { 1.0 } else { 0.0 })).collect(),
            pressure_msl: vec![Some(1000.0); n as usize],
        };
        let r = daily(&h, 5).unwrap();
        assert_eq!(r.keys().copied().collect::<Vec<_>>(), vec![d("2026-12-01"), d("2026-12-02")]);
        // Dec 1 local = 05..28 UTC; the hour ending 05 UTC on Dec 2 (index 29) still belongs to Dec 1.
        assert_eq!((r[&d("2026-12-01")].min, r[&d("2026-12-01")].max, r[&d("2026-12-01")].rain), (5.0, 28.0, 5.0));
        assert_eq!(r[&d("2026-12-02")].rain, 1.0);
    }

    #[test]
    fn water_cells_without_soil_do_not_hide_the_last_day() {
        let (land, lake) = (Cell("N43.50_W080.625".into()), Cell("N44.50_W082.500".into()));
        let mut p = Power::default();
        for i in 1..=4 {
            let day = d("2026-12-01") + Duration::days(i);
            let mut v = [1.0; 9];
            if i == 4 {
                v[SNOW] = f64::NAN; // not published yet
            }
            p.0.entry(land.clone()).or_default().insert(day, v);
            v[ROOT] = f64::NAN;
            v[SNOW] = f64::NAN;
            p.0.entry(lake.clone()).or_default().insert(day, v);
        }
        assert_eq!(p.last_complete(&BTreeSet::from([land, lake])), Some(d("2026-12-04")));
    }

    #[test]
    fn gap_days_use_the_forecast_and_carry_the_soil() {
        let mut p = BTreeMap::new();
        p.insert(d("2026-12-01"), [1.0, 2.0, 0.0, 3.0, 95.0, 100.0, 0.5, 0.6, 7.0]);
        let f = Forecast { mean: 5.0, max: 6.0, min: 4.0, rain: 1.0, slp: 1010.0 };
        let s = series(&p, &BTreeMap::from([(d("2026-12-02"), f)]), d("2026-12-01"), d("2026-12-01"), d("2026-12-03"));
        assert_eq!(s.days[1][SLP], 101.0);
        assert!((s.days[1][PS] - 95.95).abs() < 1e-9);
        assert_eq!((s.days[1][TOP], s.days[1][ROOT], s.days[1][SNOW]), (0.5, 0.6, 7.0));
        assert!(s.days[2][T].is_nan());
    }
}
