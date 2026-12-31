//! Shared HTTP client: timeouts, retries with exponential backoff, and one circuit breaker per feed and run.

use anyhow::{bail, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const ATTEMPTS: u32 = 4;
const BREAKER_LIMIT: usize = 8;

pub fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(concat!("ml-water/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(120))
        .build()?)
}

/// One data source. After 8 requests in a row have failed (each with its retries), the rest fail at once.
pub struct Feed {
    name: &'static str,
    client: reqwest::Client,
    failures: AtomicUsize,
}

impl Feed {
    pub fn new(name: &'static str, client: reqwest::Client) -> Self {
        Feed { name, client, failures: AtomicUsize::new(0) }
    }

    pub async fn get(&self, url: &str, query: &[(&str, String)]) -> Result<String> {
        if self.failures.load(Ordering::Relaxed) >= BREAKER_LIMIT {
            bail!("{}: circuit open after {BREAKER_LIMIT} failures in a row", self.name);
        }
        let r = self.attempts(url, query).await;
        match &r {
            Ok(_) => self.failures.store(0, Ordering::Relaxed),
            Err(_) => {
                self.failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        r
    }

    async fn attempts(&self, url: &str, query: &[(&str, String)]) -> Result<String> {
        let mut error = String::new();
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                let base = if error.contains("429") { 30 } else { 2 };
                tokio::time::sleep(Duration::from_secs(base << (attempt - 1))).await;
            }
            match self.client.get(url).query(query).send().await {
                Ok(r) if r.status().is_success() => match r.text().await {
                    Ok(t) => return Ok(t),
                    Err(e) => error = e.without_url().to_string(),
                },
                Ok(r) => {
                    let status = r.status();
                    let body: String = r.text().await.unwrap_or_default().chars().take(200).collect();
                    error = format!("HTTP {} {body}", status.as_u16());
                    if status.is_client_error() && status.as_u16() != 429 {
                        break;
                    }
                }
                Err(e) => error = e.without_url().to_string(),
            }
        }
        bail!("{}: {error}", self.name)
    }
}
