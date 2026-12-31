//! Model inputs of one station on a continuous daily axis. A port of `station_core.frame` and `prepare_weather.py`
//! (V:\ML\runtime\v2): the models only work with exactly these definitions.

use crate::water::{median, Daily, FLOW, LEVEL};
use crate::weather::{Cell, CellSeries, PS, RAIN, ROOT, SLP, SNOW, T, TMAX, TMIN, TOP};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{Datelike, Duration, NaiveDate};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Deserialize)]
pub struct Basin {
    pub lat: f64,
    local_cell: String,
    cells: BTreeMap<String, f64>,
    #[serde(default)]
    upstream: Vec<Upstream>,
}

#[derive(Deserialize)]
struct Upstream {
    station: String,
}

impl Basin {
    pub fn load(dir: &Path, station: &str) -> Result<Self> {
        let path = dir.join(station).join(format!("{station}_basin.json"));
        let b: Basin = serde_json::from_slice(&std::fs::read(&path).with_context(|| path.display().to_string())?)?;
        let sum: f64 = b.cells.values().sum();
        if (sum - 1.0).abs() > 1e-6 {
            bail!("{station}: basin weights sum to {sum}");
        }
        Ok(b)
    }
    pub fn cells(&self) -> impl Iterator<Item = Cell> + '_ {
        self.cells.keys().chain([&self.local_cell]).map(|c| Cell(c.clone()))
    }
    pub fn upstream(&self) -> impl Iterator<Item = &str> {
        self.upstream.iter().map(|u| u.station.as_str())
    }
}

pub struct Axis {
    pub from: NaiveDate,
    pub len: usize,
}

impl Axis {
    pub fn index(&self, d: NaiveDate) -> Option<usize> {
        usize::try_from((d - self.from).num_days()).ok().filter(|i| *i < self.len)
    }
    pub fn date(&self, i: usize) -> NaiveDate {
        self.from + Duration::days(i as i64)
    }
}

pub struct Frame(HashMap<String, Vec<f64>>);

impl Frame {
    pub fn column(&self, name: &str) -> Result<&[f64]> {
        self.0.get(name).map(Vec::as_slice).ok_or_else(|| anyhow!("unknown feature {name}"))
    }
    /// Rows `from..from+n` of the named columns.
    pub fn rows(&self, columns: &[String], from: usize, n: usize) -> Result<Vec<Vec<f32>>> {
        let c = columns.iter().map(|k| self.column(k)).collect::<Result<Vec<_>>>()?;
        Ok((from..from + n).map(|i| c.iter().map(|v| v.get(i).map_or(f32::NAN, |x| *x as f32)).collect()).collect())
    }
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round_ties_even() / 1e4
}

fn diff(v: &[f64], k: usize) -> Vec<f64> {
    (0..v.len()).map(|i| if i < k { f64::NAN } else { v[i] - v[i - k] }).collect()
}

fn rolling_sum(v: &[f64], k: usize) -> Vec<f64> {
    (0..v.len()).map(|i| if i + 1 < k { f64::NAN } else { v[i + 1 - k..=i].iter().sum() }).collect()
}

fn shift(v: &[f64]) -> Vec<f64> {
    std::iter::once(f64::NAN).chain(v.iter().copied()).take(v.len()).collect()
}

/// Observed values on the axis; level steps from a datum change are removed.
pub fn observed(daily: Option<&Daily>, axis: &Axis, k: usize) -> Vec<f64> {
    let mut v = vec![f64::NAN; axis.len];
    for (d, x) in daily.into_iter().flatten() {
        if let (Some(i), Some(x)) = (axis.index(*d), x[k]) {
            v[i] = x;
        }
    }
    if k == LEVEL {
        fix_datum(&mut v);
    }
    v
}

fn std(v: &[f64]) -> f64 {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() as f64 - 1.0)).sqrt() // NaN for one value, as pandas
}

/// Moves the level before a lasting step of more than 3 m onto the latest datum (`station_core.fix_datum`).
fn fix_datum(x: &mut [f64]) {
    let (at, v): (Vec<usize>, Vec<f64>) = x.iter().copied().enumerate().filter(|(_, v)| v.is_finite()).unzip();
    for i in (1..v.len()).rev().filter(|i| (v[*i] - v[i - 1]).abs() > 3.0) {
        let (left, right) = (&v[i.saturating_sub(30)..i], &v[i..(i + 30).min(v.len())]);
        let (before, after) = (median(left.to_vec()), median(right.to_vec()));
        let gap = at[i] - at[i - 1];
        let lasting = if gap <= 3 {
            std(left) < 0.5 && std(right) < 0.5
        } else {
            let (a, b) = (std(&v[..i]), std(&v[i..]));
            a.is_finite() && b.is_finite() && (after - before).abs() > 8.0 * a.max(b)
        };
        if (after - before).abs() > 3.0 && lasting {
            let step = if gap <= 3 { v[i] - v[i - 1] } else { after - before };
            x[..at[i]].iter_mut().for_each(|z| *z += step);
        }
    }
}

fn hargreaves(day: &[f64; 9], doy: f64, lat: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let phi = lat.to_radians();
    let dr = 1.0 + 0.033 * (tau * doy / 365.0).cos();
    let dec = 0.409 * (tau * doy / 365.0 - 1.39).sin();
    let ws = (-phi.tan() * dec.tan()).clamp(-1.0, 1.0).acos();
    let ra = 37.586 * dr * (ws * phi.sin() * dec.sin() + phi.cos() * dec.cos() * ws.sin()); // MJ/m2/day
    let e = 0.0023 * 0.408 * ra * (day[T] + 17.8) * (day[TMAX] - day[TMIN]).max(0.0).sqrt();
    if e.is_nan() || !day[TMAX].is_finite() || !day[TMIN].is_finite() { f64::NAN } else { e.max(0.0) }
}

pub fn frame(station: &str, basin: &Basin, water: &BTreeMap<String, Daily>, cells: &HashMap<Cell, CellSeries>, axis: &Axis) -> Result<Frame> {
    let cell = |c: &str| cells.get(&Cell(c.to_owned())).ok_or_else(|| anyhow!("no weather for cell {c}"));
    let mut f: HashMap<String, Vec<f64>> = HashMap::new();

    let local = &cell(&basin.local_cell)?.days;
    let own = |k: usize, scale: f64| -> Vec<f64> { local.iter().map(|d| round4(d[k] * scale)).collect() };
    let rain = own(RAIN, 1.0);
    let et0: Vec<f64> = local.iter().enumerate().map(|(i, d)| round4(hargreaves(d, axis.date(i).ordinal() as f64, basin.lat))).collect();
    f.insert("rain_minus_et0".into(), rain.iter().zip(&et0).map(|(a, b)| a - b).collect());
    for k in [3, 7, 14, 30] {
        f.insert(format!("rain_{k}d"), rolling_sum(&rain, k));
    }
    f.insert("rain_mm".into(), rain);
    f.insert("et0_mm".into(), et0);
    f.insert("temperature_c".into(), own(T, 1.0));
    f.insert("surface_pressure_hpa".into(), own(PS, 10.0));
    f.insert("pressure_msl_hpa".into(), own(SLP, 10.0));
    f.insert("soil_wetness".into(), own(TOP, 1.0));
    f.insert("root_wetness".into(), own(ROOT, 1.0));
    f.insert("snow_depth_cm".into(), own(SNOW, 1.0));

    let mut basin_sum = |name: &str, get: &dyn Fn(&CellSeries, usize) -> f64| -> Result<()> {
        let mut v = vec![0.0; axis.len];
        for (c, w) in &basin.cells {
            let s = cell(c)?;
            v.iter_mut().enumerate().for_each(|(i, x)| *x += w * get(s, i));
        }
        f.insert(name.into(), v.into_iter().map(round4).collect());
        Ok(())
    };
    basin_sum("basin_rain", &|s, i| s.days[i][RAIN])?;
    basin_sum("basin_temp_c", &|s, i| s.days[i][T])?;
    basin_sum("basin_swe_mm", &|s, i| s.swe[i])?;
    basin_sum("basin_liquid_mm", &|s, i| s.liquid[i])?;
    for k in [7, 30] {
        let v = rolling_sum(&f["basin_liquid_mm"], k);
        f.insert(format!("basin_liquid_{k}d"), v);
    }
    let angle = |i: usize| std::f64::consts::TAU * axis.date(i).ordinal() as f64 / 365.25;
    f.insert("season_sin".into(), (0..axis.len).map(|i| angle(i).sin()).collect());
    f.insert("season_cos".into(), (0..axis.len).map(|i| angle(i).cos()).collect());

    for (k, name) in [(LEVEL, "water_level_m"), (FLOW, "discharge_m3s")] {
        let v = observed(water.get(station), axis, k);
        for n in [1, 3, 7] {
            f.insert(format!("{name}_delta_{n}d"), diff(&v, n));
        }
        if k == FLOW {
            f.insert("discharge_log".into(), v.iter().map(|x| x.ln_1p()).collect());
        }
        f.insert(name.into(), v);
    }

    // Upstream gauges, one day late as in training, with availability masks. Only here is a gap written as zero.
    for (n, u) in basin.upstream().enumerate() {
        let q: Vec<f64> = shift(&observed(water.get(u), axis, FLOW).iter().map(|x| x.ln_1p()).collect::<Vec<_>>());
        let z = shift(&observed(water.get(u), axis, LEVEL));
        let parts = [("q_delta1", diff(&q, 1)), ("q_delta3", diff(&q, 3)), ("level_delta1", diff(&z, 1)), ("level_delta3", diff(&z, 3)), ("q_value", q)];
        for (key, v) in parts {
            f.insert(format!("up{}_{key}_available", n + 1), v.iter().map(|x| x.is_finite() as u8 as f64).collect());
            f.insert(format!("up{}_{key}", n + 1), v.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect());
        }
    }
    Ok(Frame(f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_and_diff_need_every_value() {
        let v = [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0];
        let r = rolling_sum(&v, 3);
        assert!(r[..5].iter().all(|x| x.is_nan()) && r[5] == 15.0);
        let d = diff(&v, 1);
        assert!(d[0].is_nan() && d[1] == 1.0 && d[2].is_nan() && d[3].is_nan() && d[4] == 1.0);
        assert_eq!(shift(&[1.0, 2.0])[1], 1.0);
    }

    #[test]
    fn datum_step_is_removed_but_a_flood_is_not() {
        let mut step: Vec<f64> = (0..80).map(|i| if i < 40 { 100.0 } else { 2.0 }).collect();
        fix_datum(&mut step);
        assert!(step.iter().all(|x| *x == 2.0));
        let flood: Vec<f64> = (0..80).map(|i| if i < 40 { 1.0 } else { 6.0 - 0.1 * (i - 40) as f64 }).collect();
        let mut kept = flood.clone();
        fix_datum(&mut kept);
        assert_eq!(kept, flood);
    }
}
