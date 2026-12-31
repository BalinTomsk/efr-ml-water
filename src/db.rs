//! envdata access. Only views and stored procedures, never a table.

use anyhow::{Context, Result};
use chrono::NaiveDate;
use mysql_async::{params, prelude::*, Opts, Pool};
use serde::Serialize;
use std::time::Duration;

pub struct Db {
    pool: Pool,
}

#[derive(Serialize)]
pub struct ForecastRow {
    pub d: NaiveDate,
    pub v: f64,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
}

#[derive(Serialize)]
pub struct ObservedRow {
    pub d: NaiveDate,
    pub v: f64,
}

pub struct Forecast<'a> {
    pub station: &'a str,
    /// `discharge` or `level`
    pub param: &'a str,
    pub issue: NaiveDate,
    pub version: &'a str,
    pub skill: Option<f64>,
    pub rows: Vec<ForecastRow>,
}

impl Db {
    pub fn new(opts: Opts) -> Self {
        Db { pool: Pool::new(opts) }
    }

    /// Runs one statement with a 60 s limit; connection and server errors are retried, a procedure's own refusal
    /// (SQLSTATE 45000) is not.
    async fn call(&self, sql: &str, p: mysql_async::Params) -> Result<()> {
        for attempt in 0.. {
            let work = async {
                let mut c = self.pool.get_conn().await?;
                (&mut c).exec_drop(sql, p.clone()).await
            };
            let error = match tokio::time::timeout(Duration::from_secs(60), work).await {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(mysql_async::Error::Server(e))) if e.state == "45000" => return Err(e.into()),
                Ok(Err(e)) => anyhow::Error::from(e),
                Err(_) => anyhow::anyhow!("database call timed out"),
            };
            if attempt == 2 {
                return Err(error);
            }
            tokio::time::sleep(Duration::from_secs(2 << attempt)).await;
        }
        unreachable!()
    }

    /// Ontario stations known to envdata. Forecasts can only be stored for these.
    pub async fn ontario_stations(&self) -> Result<Vec<String>> {
        let work = async {
            let mut c = self.pool.get_conn().await?;
            c.query("SELECT mli FROM v_station_info WHERE country = 'CA' AND state = 'ON' ORDER BY mli").await
        };
        Ok(tokio::time::timeout(Duration::from_secs(60), work).await.context("database call timed out")??)
    }

    pub async fn save_forecast(&self, f: &Forecast<'_>) -> Result<()> {
        let p = params! {
            "mli" => f.station, "param" => f.param, "issue" => f.issue.to_string(), "version" => f.version, "skill" => f.skill,
            "rows" => serde_json::to_string(&f.rows)?,
        };
        self.call("CALL sp_water_forecast_save(:mli, :param, :issue, :version, :skill, :rows, @out_count)", p).await
    }

    pub async fn save_observed(&self, station: &str, param: &str, rows: &[ObservedRow]) -> Result<()> {
        let p = params! { "mli" => station, "param" => param, "rows" => serde_json::to_string(rows)? };
        self.call("CALL sp_water_forecast_observe(:mli, :param, :rows, @out_count)", p).await
    }

    pub async fn clean(&self) -> Result<()> {
        self.call("CALL sp_clean_old_water_forecast(NULL)", mysql_async::Params::Empty).await
    }

    pub async fn close(self) {
        let _ = self.pool.disconnect().await;
    }
}
