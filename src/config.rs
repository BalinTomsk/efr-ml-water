//! Configuration from environment variables. Secrets are never logged.

use anyhow::{anyhow, bail, Context, Result};
use std::path::PathBuf;

#[derive(Clone)]
pub struct Config {
    pub mysql_url: String,
    pub mysql_user: String,
    pub mysql_password: String,
    pub models: PathBuf,
    pub basins: PathBuf,
    pub state: PathBuf,
    pub run_at: chrono::NaiveTime,
    pub weather_points: usize,
    pub port: u16,
}

pub fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = |k: &str, d: &str| PathBuf::from(var(k).unwrap_or_else(|| d.into()));
        let points: usize = var("WEATHER_POINTS_PER_CELL").unwrap_or_else(|| "4".into()).parse()?;
        if ![1, 4, 9].contains(&points) {
            bail!("WEATHER_POINTS_PER_CELL must be 1, 4 or 9");
        }
        let run_at = var("RUN_AT_UTC").unwrap_or_else(|| "11:30".into());
        Ok(Config {
            mysql_url: var("MYSQL_URL").unwrap_or_default(),
            mysql_user: var("MYSQL_USERNAME").unwrap_or_default(),
            mysql_password: var("MYSQL_PASSWORD").unwrap_or_default(),
            models: path("MODELS_DIR", "/data/models").join("CAN").join("ON"),
            basins: path("BASIN_DIR", "/data/basin"),
            state: path("STATE_DIR", "/app/state"),
            run_at: chrono::NaiveTime::parse_from_str(&run_at, "%H:%M").context("RUN_AT_UTC must be HH:MM")?,
            weather_points: points,
            port: var("PORT").unwrap_or_else(|| "8080".into()).parse()?,
        })
    }

    /// `mysql://host:port/database?sslMode=...`, with or without a leading `jdbc:` (the sister services use JDBC URLs).
    pub fn mysql_opts(&self) -> Result<mysql_async::Opts> {
        let (host, port, db, tls) = parse_mysql_url(&self.mysql_url)?;
        if self.mysql_user.is_empty() || self.mysql_password.is_empty() {
            bail!("MYSQL_USERNAME and MYSQL_PASSWORD are required");
        }
        let mut b = mysql_async::OptsBuilder::default()
            .ip_or_hostname(host)
            .tcp_port(port)
            .db_name(Some(db))
            .user(Some(self.mysql_user.clone()))
            .pass(Some(self.mysql_password.clone()))
            .init(vec!["SET time_zone = '+00:00'", "SET NAMES utf8mb4"]);
        if tls {
            // Same meaning as sslMode=REQUIRED: encrypted, the server's self-signed certificate is not verified.
            b = b.ssl_opts(Some(
                mysql_async::SslOpts::default().with_danger_accept_invalid_certs(true).with_danger_skip_domain_validation(true),
            ));
        }
        Ok(b.into())
    }
}

fn parse_mysql_url(url: &str) -> Result<(String, u16, String, bool)> {
    let bad = || anyhow!("MYSQL_URL must look like mysql://host:3306/envdata?sslMode=REQUIRED");
    let rest = url.strip_prefix("jdbc:").unwrap_or(url).strip_prefix("mysql://").ok_or_else(bad)?;
    let (address, tail) = rest.split_once('/').ok_or_else(bad)?;
    let (db, query) = tail.split_once('?').unwrap_or((tail, ""));
    let (host, port) = match address.rsplit_once(':') {
        Some((h, p)) => (h, p.parse().map_err(|_| bad())?),
        None => (address, 3306),
    };
    if host.is_empty() || host.contains('@') || db.is_empty() {
        return Err(bad());
    }
    let mode = query.split('&').filter_map(|p| p.split_once('=')).find(|(k, _)| k.eq_ignore_ascii_case("sslMode")).map(|(_, v)| v);
    let tls = match mode.unwrap_or("REQUIRED").to_ascii_uppercase().as_str() {
        "REQUIRED" => true,
        "DISABLED" => false,
        _ => bail!("sslMode must be REQUIRED or DISABLED"),
    };
    Ok((host.into(), port, db.into(), tls))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mysql_urls() {
        let want = |tls| ("db".to_owned(), 3307, "envdata".to_owned(), tls);
        assert_eq!(parse_mysql_url("mysql://db:3307/envdata").unwrap(), want(true));
        assert_eq!(parse_mysql_url("jdbc:mysql://db:3307/envdata?sslMode=DISABLED").unwrap(), want(false));
        for bad in ["", "db/envdata", "mysql://db", "mysql://user:pw@db/envdata", "mysql://db/envdata?sslMode=maybe"] {
            assert!(parse_mysql_url(bad).is_err(), "{bad}");
        }
    }
}
