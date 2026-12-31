//! Water Survey of Canada real-time readings as local-standard-day means, kept on disk between runs.

use crate::http::Feed;
use anyhow::{anyhow, Result};
use chrono::{Duration, NaiveDate, NaiveDateTime, Timelike};
use std::collections::BTreeMap;
use std::path::Path;

pub const LEVEL: usize = 0;
pub const FLOW: usize = 1;
/// A day needs readings in at least this many distinct hours, as in the training data.
const HOURS: usize = 18;

pub type Daily = BTreeMap<NaiveDate, [Option<f64>; 2]>;

#[derive(Default)]
pub struct Water(pub BTreeMap<String, Daily>);

/// Local standard time of a station: districts 05 lie in the Central zone, the rest in the Eastern zone.
pub fn station_offset(station: &str) -> i64 {
    if station.starts_with("05") { 6 } else { 5 }
}

impl Water {
    pub fn load(path: &Path) -> Result<Self> {
        let mut w = Water::default();
        if path.exists() {
            for r in csv::Reader::from_path(path)?.records() {
                let r = r?;
                let v = |i: usize| -> Result<Option<f64>> { Ok(if r[i].is_empty() { None } else { Some(r[i].parse()?) }) };
                w.0.entry(r[0].to_owned()).or_default().insert(r[1].parse()?, [v(2)?, v(3)?]);
            }
        }
        Ok(w)
    }

    pub fn save(&self, path: &Path, from: NaiveDate) -> Result<()> {
        let tmp = path.with_extension("part");
        let mut w = csv::Writer::from_path(&tmp)?;
        w.write_record(["station", "date", "water_level_m", "discharge_m3s"])?;
        let s = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
        for (k, days) in &self.0 {
            for (d, v) in days.range(from..) {
                w.write_record([k.clone(), d.to_string(), s(v[LEVEL]), s(v[FLOW])])?;
            }
        }
        w.flush()?;
        drop(w);
        Ok(std::fs::rename(tmp, path)?)
    }

    /// First local day to download: a week before the newest stored day (readings are revised), or `from`.
    pub fn resume(&self, station: &str, from: NaiveDate) -> NaiveDate {
        match self.0.get(station).and_then(|d| d.keys().next_back()) {
            Some(last) => from.max(*last - Duration::days(7)),
            None => from,
        }
    }
}

/// Readings of one station for local days `from..=to`.
pub async fn fetch(feed: &Feed, station: &str, from: NaiveDate, to: NaiveDate) -> Result<Daily> {
    let off = station_offset(station);
    let at = |d: NaiveDate| (d.and_hms_opt(0, 0, 0).expect("midnight") + Duration::hours(off)).format("%Y-%m-%d %H:%M:%S").to_string();
    let q = [
        ("stations[]", station.to_owned()),
        ("parameters[]", "46".into()),
        ("parameters[]", "47".into()),
        ("start_date", at(from)),
        ("end_date", at(to + Duration::days(1))),
    ];
    let text = feed.get("https://wateroffice.ec.gc.ca/services/real_time_data/csv/inline", &q).await?;
    let mut d = parse(&text, station, off)?;
    d.retain(|k, _| (from..=to).contains(k));
    Ok(d)
}

/// `ID, Date (UTC), Parameter (46 level, 47 discharge), Value, ...`
fn parse(text: &str, station: &str, offset: i64) -> Result<Daily> {
    let text = text.trim_start_matches('\u{feff}');
    if !text.trim_start().starts_with("ID,") {
        return Err(anyhow!("unexpected answer from the water office"));
    }
    let mut raw: BTreeMap<(NaiveDate, usize), Vec<(u32, f64)>> = BTreeMap::new();
    for r in csv::ReaderBuilder::new().flexible(true).from_reader(text.as_bytes()).records() {
        let r = r?;
        let (Some(id), Some(time), Some(code), Some(value)) = (r.get(0), r.get(1), r.get(2), r.get(3)) else { continue };
        let k = match code.trim() {
            "46" => LEVEL,
            "47" => FLOW,
            _ => continue,
        };
        let Ok(v) = value.trim().parse::<f64>() else { continue };
        let Ok(t) = NaiveDateTime::parse_from_str(time.trim(), "%Y-%m-%dT%H:%M:%SZ") else { continue };
        // Impossible values: -999 marks, negative flow, levels outside anything on Earth's rivers.
        if id.trim() != station || !v.is_finite() || (k == FLOW && v < 0.0) || (k == LEVEL && !(-100.0..3000.0).contains(&v)) {
            continue;
        }
        let t = t - Duration::hours(offset);
        raw.entry((t.date(), k)).or_default().push((t.hour(), v));
    }
    let mut out = Daily::new();
    for ((d, k), mut v) in raw {
        if k == LEVEL {
            // Single level readings more than 20 m from the day's median are sensor errors (02GA014 had 3,868,803 m).
            let mid = median(v.iter().map(|x| x.1).collect());
            v.retain(|x| (x.1 - mid).abs() <= 20.0);
        }
        let mut hours = [false; 24];
        v.iter().for_each(|x| hours[x.0 as usize] = true);
        if hours.iter().filter(|h| **h).count() >= HOURS {
            out.entry(d).or_default()[k] = Some(v.iter().map(|x| x.1).sum::<f64>() / v.len() as f64);
        }
    }
    Ok(out)
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_become_local_days() {
        let mut s = String::from("\u{feff} ID,Date,Parameter/Paramètre,Value/Valeur,Qualifier\n").replace(" ID", "ID");
        for h in 0..48 {
            let t = chrono::DateTime::from_timestamp(1_796_083_200 + h * 3600, 0).unwrap(); // 2026-12-01T00:00Z
            let level = if h == 10 { 3868803.0 } else { 1.0 + (h / 29) as f64 };
            s += &format!("02GA003,{},46,{level},,\n", t.format("%Y-%m-%dT%H:%M:%SZ"));
            s += &format!("02GA003,{},47,{},,\n", t.format("%Y-%m-%dT%H:%M:%SZ"), if h % 3 == 0 { "" } else { "7" });
        }
        let d = parse(&s, "02GA003", 5).unwrap();
        // Dec 1 local = 05..28 UTC: complete, the spike dropped. Flow has 16 hours only. Nov 30 and Dec 2 are partial.
        assert_eq!(d.len(), 2);
        let first = d["2026-12-01".parse::<NaiveDate>().as_ref().unwrap()];
        assert_eq!(first[LEVEL], Some(1.0));
        assert_eq!(first[FLOW], None);
        assert!(parse("<html>", "02GA003", 5).is_err());
    }

    #[test]
    fn medians() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}
