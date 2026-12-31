//! ml-water: daily 7-day water level and discharge forecasts for Ontario gauges.

mod checkpoint;
mod config;
mod db;
mod features;
mod http;
mod model;
mod service;
mod water;
mod weather;

use anyhow::{bail, Context, Result};
use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use chrono::{DateTime, Duration, NaiveTime, Utc};
use config::Config;
use service::{Options, Summary};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::{error, info};

const USAGE: &str = "ml-water [serve | run-once | smoke-test | healthcheck] [--station=02GA003] [--dry-run] [--dump=DIR]

serve        (default) run every day at RUN_AT_UTC and answer GET /health
run-once     one run, then exit
smoke-test   check every model against its stored predictions
healthcheck  exit 0 when the running service answers
--dry-run    run-once without the database: every trained station, nothing is stored
--dump=DIR   also write the model inputs and forecasts as CSV files";

/// Shown by GET /health. The answer is 200 while the process works; `lastRun` tells whether the data are fresh.
struct App {
    started: Instant,
    last: Mutex<LastRun>,
}

#[derive(Default)]
struct LastRun {
    success: Option<Summary>,
    error: Option<String>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    if let Err(e) = start().await {
        error!(error = format!("{e:#}"), "ml-water stopped");
        std::process::exit(1);
    }
}

async fn start() -> Result<()> {
    let (mut command, mut opt) = (None, Options::default());
    for a in std::env::args().skip(1) {
        if let Some(s) = a.strip_prefix("--station=") {
            opt.station = Some(s.to_ascii_uppercase());
        } else if let Some(d) = a.strip_prefix("--dump=") {
            opt.dump = Some(d.into());
        } else if a == "--dry-run" {
            opt.dry_run = true;
        } else if a == "--help" {
            println!("{USAGE}");
            return Ok(());
        } else if a.starts_with('-') || command.is_some() {
            bail!("unknown argument {a}\n{USAGE}");
        } else {
            command = Some(a);
        }
    }
    let command = command.unwrap_or_else(|| "serve".into());
    let cfg = Config::load()?;
    let filtered = opt.station.is_some() || opt.dry_run || opt.dump.is_some();
    match command.as_str() {
        "serve" if filtered => bail!("--station, --dry-run and --dump need run-once"),
        "serve" => serve(cfg).await,
        "run-once" => service::run(&cfg, &opt).await.map(|_| ()),
        "smoke-test" => smoke_test(&cfg, opt.station),
        "healthcheck" => {
            let r = reqwest::get(format!("http://127.0.0.1:{}/health", cfg.port)).await?;
            if !r.status().is_success() {
                bail!("HTTP {}", r.status());
            }
            Ok(())
        }
        _ => bail!("unknown command {command}\n{USAGE}"),
    }
}

fn smoke_test(cfg: &Config, station: Option<String>) -> Result<()> {
    let all = match station {
        Some(s) => vec![s],
        None => model::stations(&cfg.models)?,
    };
    // Four readers: most of the time goes to small files on a mounted drive.
    let results: Vec<Result<usize>> = std::thread::scope(|scope| {
        let work: Vec<_> = all
            .chunks(all.len().div_ceil(4).max(1))
            .map(|part| scope.spawn(|| part.iter().map(|s| model::smoke_test(&cfg.models, s).with_context(|| s.clone())).collect::<Vec<_>>()))
            .collect();
        work.into_iter().flat_map(|w| w.join().expect("smoke test thread")).collect()
    });
    let values: usize = results.iter().flatten().sum();
    let failures: Vec<String> = results.iter().filter_map(|r| r.as_ref().err()).map(|e| format!("{e:#}")).collect();
    failures.iter().for_each(|e| error!(error = e, "smoke test failed"));
    let failed = failures.len();
    info!(models = all.len(), values, failed, "smoke test finished");
    if failed > 0 || values == 0 {
        bail!("{failed} of {} models failed", all.len());
    }
    Ok(())
}

async fn serve(cfg: Config) -> Result<()> {
    cfg.mysql_opts()?; // a missing setting must stop the start, not the first run
    let file = cfg.state.join("last_run.json");
    let success: Option<Summary> = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok());
    let app = Arc::new(App { started: Instant::now(), last: Mutex::new(LastRun { success, error: None }) });

    let web = Router::new().route("/health", get(health)).fallback(|| async { StatusCode::NOT_FOUND }).with_state(app.clone());
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", cfg.port)).await?;
    info!(version = env!("CARGO_PKG_VERSION"), port = cfg.port, run_at_utc = %cfg.run_at, "ml-water started");
    tokio::select! {
        r = async { axum::serve(listener, web).await } => r?,
        _ = schedule(&cfg, &app, &file) => {}
        _ = stop_signal() => info!("stop requested"),
    }
    Ok(())
}

async fn schedule(cfg: &Config, app: &App, file: &std::path::Path) {
    let mut retry_at = None;
    loop {
        let last = app.last.lock().expect("lock").success.as_ref().map(|s| s.started);
        let due = retry_at.take().unwrap_or_else(|| next_run(last, Utc::now(), cfg.run_at));
        info!(next_run = %due.format("%Y-%m-%dT%H:%M:%SZ"), "waiting");
        // Short sleeps, so that a clock change or a sleeping computer does not move the run.
        while Utc::now() < due {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        }
        match service::run(cfg, &Options::default()).await {
            Ok(s) => {
                let saved = serde_json::to_vec_pretty(&s).map_err(anyhow::Error::from).and_then(|b| Ok(std::fs::write(file, b)?));
                if let Err(e) = saved {
                    error!(error = format!("{e:#}"), "last_run.json not written");
                }
                *app.last.lock().expect("lock") = LastRun { success: Some(s), error: None };
            }
            Err(e) => {
                error!(error = format!("{e:#}"), "run failed, next try in one hour");
                app.last.lock().expect("lock").error = Some(format!("{e:#}"));
                retry_at = Some(Utc::now() + Duration::hours(1));
            }
        }
    }
}

/// Today's run time, or now when it has passed without a successful run, or tomorrow's.
fn next_run(last: Option<DateTime<Utc>>, now: DateTime<Utc>, at: NaiveTime) -> DateTime<Utc> {
    let today = now.date_naive().and_time(at).and_utc();
    let latest = if today <= now { today } else { today - Duration::days(1) };
    if last.is_none_or(|l| l < latest) { now } else { latest + Duration::days(1) }
}

async fn health(State(app): State<Arc<App>>) -> Json<serde_json::Value> {
    let last = app.last.lock().expect("lock");
    Json(serde_json::json!({
        "status": "UP",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime": app.started.elapsed().as_secs(),
        "lastRun": last.success,
        "lastRunFailed": last.error.is_some(),
    }))
}

async fn stop_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => tokio::select! { _ = ctrl_c => {}, _ = term.recv() => {} },
            Err(_) => ctrl_c.await,
        }
    }
    #[cfg(not(unix))]
    ctrl_c.await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missed_run_is_made_up_and_a_done_one_waits() {
        let t = |s: &str| s.parse::<DateTime<Utc>>().unwrap();
        let at = NaiveTime::from_hms_opt(11, 30, 0).unwrap();
        let now = t("2026-12-28T15:00:00Z");
        assert_eq!(next_run(None, now, at), now);
        assert_eq!(next_run(Some(t("2026-12-27T11:30:00Z")), now, at), now);
        assert_eq!(next_run(Some(t("2026-12-28T11:30:00Z")), now, at), t("2026-12-29T11:30:00Z"));
        assert_eq!(next_run(Some(t("2026-12-27T11:30:05Z")), t("2026-12-28T08:00:00Z"), at), t("2026-12-28T11:30:00Z"));
    }
}
