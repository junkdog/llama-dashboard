//! Blocking HTTP client for one llama-server dispatcher.
//!
//! Every per-model request goes through [`ServerClient::get_model`], which is the single place
//! `autoload=false` is attached. That matters more than it looks: a bare
//! `GET /metrics?model=<unloaded-id>` *loads* that model — a multi-second stall, gigabytes into
//! GTT, and on a `--models-max 1` dispatcher it evicts whatever was serving. There is
//! deliberately no way to build a per-model request that omits the flag.

use anyhow::{Context, Result, bail};
use reqwest::blocking::{Client, Response};
use reqwest::StatusCode;

use crate::config::ServerConfig;
use crate::models::{ModelEntry, ModelsResponse, Props, SYNTHETIC_DEFAULT_ID, Slot};

/// Outcome of a per-model scrape.
///
/// `NotLoaded` is the *success* path for a monitor: HTTP 400 `"model is not loaded"` means the id
/// went away between the inventory call and this one, which is a skip signal, not an error worth
/// showing the user.
pub enum Scraped<T> {
    Ok(T),
    NotLoaded,
    /// The dispatcher accepted the request but did not answer within `timeout_ms`. That is what a
    /// model load looks like from here — the server is single-threaded across the load — so it is
    /// a transient state to decorate, not a failure to report.
    TimedOut,
}

pub struct ServerClient {
    base: String,
    http: Client,
}

impl ServerClient {
    pub fn new(cfg: &ServerConfig) -> Result<Self> {
        let http = Client::builder()
            .timeout(std::time::Duration::from_millis(cfg.timeout_ms))
            .build()
            .context("building HTTP client")?;
        Ok(ServerClient { base: cfg.base().to_string(), http })
    }

    /// Router liveness. Distinguishes "dispatcher down" from "dispatcher up, nothing loaded".
    pub fn health(&self) -> Result<()> {
        let url = format!("{}/health", self.base);
        let resp = self
            .http
            .get(&url)
            .send()
            .with_context(|| format!("GET {url} — is the dispatcher running?"))?;
        let status = resp.status();
        if !status.is_success() {
            bail!("{url} returned {status}");
        }
        Ok(())
    }

    /// Router inventory, with the synthetic `DEFAULT` entry filtered out — it is materialised from
    /// the `[DEFAULT]` ini section and is never loadable.
    pub fn models(&self) -> Result<Vec<ModelEntry>> {
        let url = format!("{}/v1/models", self.base);
        let resp = self.http.get(&url).send().with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body = resp.text().with_context(|| format!("reading body of {url}"))?;
        if !status.is_success() {
            bail!("{url} returned {status}: {body}");
        }
        let parsed: ModelsResponse =
            serde_json::from_str(&body).with_context(|| format!("decoding {url}"))?;
        Ok(parsed
            .data
            .into_iter()
            .filter(|m| m.id != SYNTHETIC_DEFAULT_ID)
            .collect())
    }

    /// Prometheus exposition text for one model.
    pub fn metrics(&self, id: &str) -> Result<Scraped<String>> {
        self.get_model("metrics", id)
    }

    pub fn slots(&self, id: &str) -> Result<Scraped<Vec<Slot>>> {
        match self.get_model("slots", id)? {
            Scraped::NotLoaded => Ok(Scraped::NotLoaded),
            Scraped::TimedOut => Ok(Scraped::TimedOut),
            Scraped::Ok(body) => Ok(Scraped::Ok(
                serde_json::from_str(&body).context("decoding /slots")?,
            )),
        }
    }

    pub fn props(&self, id: &str) -> Result<Scraped<Props>> {
        match self.get_model("props", id)? {
            Scraped::NotLoaded => Ok(Scraped::NotLoaded),
            Scraped::TimedOut => Ok(Scraped::TimedOut),
            Scraped::Ok(body) => Ok(Scraped::Ok(
                serde_json::from_str(&body).context("decoding /props")?,
            )),
        }
    }

    /// The one place a per-model URL is built. `query` percent-encodes the id, and
    /// `autoload=false` is not optional.
    fn get_model(&self, endpoint: &str, id: &str) -> Result<Scraped<String>> {
        let url = format!("{}/{endpoint}", self.base);
        let resp = self
            .http
            .get(&url)
            .query(&[("model", id), ("autoload", "false")])
            .send();
        let resp = match resp {
            Ok(resp) => resp,
            // A stalled read is the dispatcher busy loading, not a broken endpoint.
            Err(e) if e.is_timeout() => return Ok(Scraped::TimedOut),
            Err(e) => return Err(e).with_context(|| format!("GET {url}?model={id}")),
        };
        Self::body_or_skip(&url, id, resp)
    }

    /// Decode the body *before* inspecting the status, so the router's error JSON reaches the
    /// message instead of being thrown away.
    fn body_or_skip(url: &str, id: &str, resp: Response) -> Result<Scraped<String>> {
        let status = resp.status();
        let body = resp.text().with_context(|| format!("reading body of {url}"))?;
        if status.is_success() {
            return Ok(Scraped::Ok(body));
        }
        if status == StatusCode::BAD_REQUEST && is_not_loaded(&body) {
            return Ok(Scraped::NotLoaded);
        }
        bail!("{url}?model={id} returned {status}: {}", body.trim());
    }
}

/// The router's "skip this id" signal, as it appears in the error envelope:
/// `{"error":{"code":400,"message":"model is not loaded",...}}`.
fn is_not_loaded(body: &str) -> bool {
    body.contains("model is not loaded")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_the_not_loaded_signal() {
        let body = r#"{"error":{"code":400,"message":"model is not loaded","type":"invalid_request_error"}}"#;
        assert!(is_not_loaded(body));
    }

    #[test]
    fn other_400s_are_real_errors() {
        // A genuinely unknown id, and a missing ?model=, are bugs in the monitor — surface them.
        assert!(!is_not_loaded(
            r#"{"error":{"code":400,"message":"model 'nope' not found"}}"#
        ));
        assert!(!is_not_loaded(
            r#"{"error":{"code":400,"message":"model name is missing from the request"}}"#
        ));
    }
}
