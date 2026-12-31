//! Station models: registry files, the ResidualGRU network, and the smoke test against each model's own fixtures.

use crate::checkpoint::{self, Tensor, Value};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

pub const HISTORY: usize = 60;
pub const HORIZON: usize = 7;
const HIDDEN: usize = 32;

#[derive(Deserialize)]
struct Active {
    station_id: String,
    active_version: String,
    country: String,
    state: String,
}

#[derive(Deserialize)]
struct ModelFile {
    station_id: String,
    model_version: String,
    checkpoint_sha256: String,
    runtime: String,
    history_days: usize,
    forecast_days: usize,
    models: BTreeMap<String, TargetFile>,
    validation: serde_json::Value,
}

#[derive(Deserialize)]
struct TargetFile {
    candidate: String,
    interval90_half_width: Option<Vec<f64>>,
}

pub struct Network {
    pub columns: Vec<String>,
    pub future: Vec<String>,
    discharge: bool,
    x_mean: Vec<f32>,
    x_std: Vec<f32>,
    f_mean: Vec<f32>,
    f_std: Vec<f32>,
    d_std: Vec<f32>,
    blend: Option<Vec<f32>>,
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
    heads: Vec<[Tensor; 4]>,
}

pub struct Target {
    pub name: String,
    pub candidate: String,
    pub half_width: Option<Vec<f64>>,
    pub skill: Option<f64>,
    pub net: Network,
}

pub struct StationModel {
    pub version: String,
    pub targets: Vec<Target>,
}

/// Folder of the active version, after checking that `active.json` names this station.
fn active_folder(region: &Path, station: &str) -> Result<std::path::PathBuf> {
    let folder = region.join(station);
    let a: Active = serde_json::from_slice(&std::fs::read(folder.join("active.json"))?)?;
    if a.station_id != station || a.country != "CAN" || a.state != "ON" {
        bail!("active.json names another station");
    }
    if a.active_version.is_empty() || !a.active_version.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        bail!("invalid version in active.json");
    }
    Ok(folder.join(a.active_version))
}

pub fn load(region: &Path, station: &str) -> Result<StationModel> {
    let folder = active_folder(region, station)?;
    let cfg: ModelFile = serde_json::from_slice(&std::fs::read(folder.join("model.json"))?).context("model.json")?;
    if cfg.station_id != station || (cfg.runtime.as_str(), cfg.history_days, cfg.forecast_days) != ("v2", HISTORY, HORIZON) {
        bail!("unsupported model");
    }
    let raw = std::fs::read(folder.join("checkpoint.pt"))?;
    let hash: String = Sha256::digest(&raw).iter().map(|b| format!("{b:02x}")).collect();
    if hash != cfg.checkpoint_sha256 {
        bail!("checkpoint hash mismatch");
    }
    let ck = checkpoint::read(&raw)?;
    let mut targets = Vec::new();
    for (name, t) in cfg.models {
        if name != "discharge_m3s" && name != "water_level_m" {
            bail!("unknown target {name}");
        }
        if t.half_width_len_is_wrong() {
            bail!("{name}: interval needs {HORIZON} values");
        }
        let entry = ck.get(&name)?.get("entries")?.get(&t.candidate)?;
        let net = Network::new(entry, &name).with_context(|| format!("{name} {}", t.candidate))?;
        let skill = cfg.validation.pointer(&format!("/targets/{name}/day7_skill")).and_then(|v| v.as_f64());
        targets.push(Target { name, candidate: t.candidate, half_width: t.interval90_half_width, skill, net });
    }
    Ok(StationModel { version: cfg.model_version, targets })
}

impl TargetFile {
    fn half_width_len_is_wrong(&self) -> bool {
        self.interval90_half_width.as_ref().is_some_and(|w| w.len() != HORIZON)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// out = W x + b
fn linear(w: &Tensor, b: &Tensor, x: &[f32]) -> Vec<f32> {
    w.data.chunks_exact(x.len()).zip(&b.data).map(|(row, b)| row.iter().zip(x).map(|(a, x)| a * x).sum::<f32>() + b).collect()
}

impl Network {
    fn new(e: &Value, target: &str) -> Result<Self> {
        if e.get("kind")?.str()? != "gru" || e.get("target")?.str()? != target {
            bail!("unexpected network kind or target");
        }
        let (columns, future) = (e.get("columns")?.strings()?, e.get("future")?.strings()?);
        let (n, k) = (columns.len(), future.len());
        if columns.first().map(String::as_str) != Some(target) {
            bail!("the first history column must be the target");
        }
        let scale = e.get("scale")?.seq()?;
        if scale.len() != 5 {
            bail!("scale needs five tensors");
        }
        let vector = |v: &Value, len: usize| -> Result<Vec<f32>> {
            let t = v.tensor()?;
            if t.data.len() != len {
                bail!("vector of {} values, expected {len}", t.data.len());
            }
            Ok(t.data.clone())
        };
        let state = e.get("state")?;
        let part = |key: &str, shape: &[usize]| -> Result<Tensor> {
            let t = state.get(key)?.tensor()?;
            if t.shape != shape {
                bail!("{key} has shape {:?}, expected {shape:?}", t.shape);
            }
            Ok(t.clone())
        };
        let heads = (0..HORIZON)
            .map(|h| {
                Ok([
                    part(&format!("heads.{h}.0.weight"), &[32, HIDDEN + (h + 1) * k])?,
                    part(&format!("heads.{h}.0.bias"), &[32])?,
                    part(&format!("heads.{h}.2.weight"), &[1, 32])?,
                    part(&format!("heads.{h}.2.bias"), &[1])?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Network {
            discharge: target == "discharge_m3s",
            x_mean: vector(&scale[0], n)?,
            x_std: vector(&scale[1], n)?,
            f_mean: vector(&scale[2], k)?,
            f_std: vector(&scale[3], k)?,
            d_std: vector(&scale[4], HORIZON)?,
            blend: e.find("weight").map(|w| vector(w, HORIZON)).transpose()?,
            w_ih: part("gru.weight_ih_l0", &[3 * HIDDEN, n])?,
            w_hh: part("gru.weight_hh_l0", &[3 * HIDDEN, HIDDEN])?,
            b_ih: part("gru.bias_ih_l0", &[3 * HIDDEN])?,
            b_hh: part("gru.bias_hh_l0", &[3 * HIDDEN])?,
            heads,
            columns,
            future,
        })
    }

    /// `x`: 60 rows of history columns, `f`: 7 rows of future columns, both in physical units.
    pub fn predict(&self, x: &[Vec<f32>], f: &[Vec<f32>]) -> Result<Vec<f32>> {
        if x.len() != HISTORY || f.len() != HORIZON || x.iter().chain(f).flatten().any(|v| !v.is_finite()) {
            bail!("incomplete input");
        }
        let scaled = |row: &[f32], mean: &[f32], std: &[f32]| -> Vec<f32> {
            row.iter().zip(mean).zip(std).map(|((v, m), s)| (v - m) / s).collect()
        };
        let mut h = vec![0f32; HIDDEN];
        for row in x {
            let i = linear(&self.w_ih, &self.b_ih, &scaled(row, &self.x_mean, &self.x_std));
            let g = linear(&self.w_hh, &self.b_hh, &h);
            for u in 0..HIDDEN {
                let reset = sigmoid(i[u] + g[u]);
                let update = sigmoid(i[HIDDEN + u] + g[HIDDEN + u]);
                let new = (i[2 * HIDDEN + u] + reset * g[2 * HIDDEN + u]).tanh();
                h[u] = (1.0 - update) * new + update * h[u];
            }
        }
        let base = x[HISTORY - 1][0];
        let mut input = h;
        let mut out = Vec::with_capacity(HORIZON);
        for (lead, head) in self.heads.iter().enumerate() {
            input.extend(scaled(&f[lead], &self.f_mean, &self.f_std));
            let mid: Vec<f32> = linear(&head[0], &head[1], &input).into_iter().map(|v| v.max(0.0)).collect();
            let mut p = base + linear(&head[2], &head[3], &mid)[0] * self.d_std[lead];
            if self.discharge {
                p = p.max(0.0);
            }
            if let Some(w) = &self.blend {
                p = base + (p - base) * w[lead];
            }
            if !p.is_finite() {
                bail!("nonfinite forecast");
            }
            out.push(p);
        }
        Ok(out)
    }
}

/// Stations with a model under `<models>/CAN/ON`.
pub fn stations(region: &Path) -> Result<Vec<String>> {
    let mut s: Vec<String> = std::fs::read_dir(region)
        .with_context(|| format!("models folder {}", region.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("active.json").is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
        .collect();
    s.sort();
    Ok(s)
}

/// Reproduces `validation/expected_predictions.csv` (relative 1e-5 + absolute 1e-5). Returns the number of values.
pub fn smoke_test(region: &Path, station: &str) -> Result<usize> {
    let m = load(region, station)?;
    let dir = active_folder(region, station)?.join("validation");
    let table = |name: &str| -> Result<Vec<BTreeMap<String, String>>> {
        Ok(csv::Reader::from_path(dir.join(name))?.deserialize().collect::<Result<_, _>>()?)
    };
    let (history, weather, expected) =
        (table("history_features.csv")?, table("archive_weather.csv")?, table("expected_predictions.csv")?);
    let rows = |t: &[BTreeMap<String, String>], anchor: &str, columns: &[String]| -> Result<Vec<Vec<f32>>> {
        let mut r: Vec<_> = t.iter().filter(|r| r["anchor"] == anchor).collect();
        r.sort_by(|a, b| a["date"].cmp(&b["date"]));
        r.iter()
            .map(|r| {
                columns
                    .iter()
                    .map(|c| {
                        let v = r.get(c).ok_or_else(|| anyhow!("column {c} is missing"))?;
                        Ok(if v.is_empty() { f32::NAN } else { v.parse::<f64>()? as f32 })
                    })
                    .collect()
            })
            .collect()
    };
    let mut n = 0;
    for t in &m.targets {
        let mut cache: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for e in expected.iter().filter(|e| e["target"] == t.name) {
            if e["model"] != t.candidate {
                bail!("expected_predictions.csv is for candidate {}", e["model"]);
            }
            let anchor = &e["anchor"];
            if !cache.contains_key(anchor) {
                let p = t.net.predict(&rows(&history, anchor, &t.net.columns)?, &rows(&weather, anchor, &t.net.future)?)?;
                cache.insert(anchor.clone(), p);
            }
            let got = cache[anchor][e["day"].parse::<usize>()? - 1] as f64;
            let want: f64 = e["prediction"].parse()?;
            if (got - want).abs() > 1e-5 + 1e-5 * want.abs() {
                bail!("{} {anchor} day {}: {got} instead of {want}", t.name, e["day"]);
            }
            n += 1;
        }
    }
    if n != expected.len() || n == 0 {
        bail!("smoke test covers {n} of {} rows", expected.len());
    }
    Ok(n)
}
