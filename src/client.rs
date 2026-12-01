//! Blocking HTTP client for one dispatcher: a llama-server router or a loom-serve process.
//!
//! Loom has no per-model URLs at all — its reads are server-scoped and label their series — so
//! everything below about per-model requests and `autoload` is llama-server's alone.
//!
//! Every per-model *read* goes through [`ServerClient::get_model`], which is the single place
//! `autoload=false` is attached. That matters more than it looks: a bare
//! `GET /metrics?model=<unloaded-id>` *loads* that model — a multi-second stall, gigabytes into
//! GTT, and on a `--models-max 1` dispatcher it evicts whatever was serving. There is
//! deliberately no way to build a per-model request that omits the flag.
//!
//! [`ServerClient::unload`] is the one method that writes, and the asymmetry is the point: the
//! flag guards against *loading* a model by accident, and unloading can only ever free memory.
//! There is no `load`, and there should not be.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::blocking::{Client, Response};
use reqwest::StatusCode;

use crate::config::ServerConfig;
use crate::models::{
    LoomModelEntry, LoomModelsResponse, LoomStatus, ModelEntry, ModelsResponse, Props,
    SYNTHETIC_DEFAULT_ID,
    Slot,
};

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

/// Outcome of an unload. Mirrors [`Scraped`] on purpose: neither non-`Done` arm is a failure.
#[derive(Debug)]
pub enum Unloaded {
    /// `{"success": true}`.
    Done,
    /// The router says the id isn't loaded. Someone got there first — that is the end state the
    /// user asked for, so it is not an error.
    NotLoaded,
    /// No answer within [`UNLOAD_TIMEOUT`]. llama-server serialises the unload behind whatever the
    /// model is doing, so this is "still going", not "rejected".
    TimedOut,
}

/// `POST /models/unload` body. The one payload this crate serialises rather than parses.
#[derive(serde::Serialize)]
struct UnloadRequest<'a> {
    model: &'a str,
}

/// An unload can wait out a whole in-flight generation, so it gets its own deadline rather than
/// the scrape timeout — which is sized for one physical batch, not one request. Too short a
/// deadline would manufacture "unload failed" for an unload that is in fact succeeding.
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(120);

pub struct ServerClient {
    base: String,
    health_path: &'static str,
    http: Client,
}

impl ServerClient {
    pub fn new(cfg: &ServerConfig) -> Result<Self> {
        let mut builder = Client::builder().timeout(Duration::from_millis(cfg.timeout_ms));
        if let Some(socket) = cfg.unix_socket()? {
            builder = builder.unix_socket(socket);
        }
        let http = builder.build().context("building HTTP client")?;
        Ok(ServerClient {
            base: cfg.base().to_string(),
            health_path: cfg.kind.health_path(),
            http,
        })
    }

    /// Server liveness. Distinguishes "dispatcher down" from "dispatcher up, nothing loaded" —
    /// which is why loom is asked at `/healthz` rather than its `/health`.
    pub fn health(&self) -> Result<()> {
        let url = format!("{}{}", self.base, self.health_path);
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
        let parsed: ModelsResponse = self.get_json("/v1/models")?;
        Ok(parsed
            .data
            .into_iter()
            .filter(|m| m.id != SYNTHETIC_DEFAULT_ID)
            .collect())
    }

    /// loom-serve's inventory: prepared deployments, ready or not. There is no synthetic entry to
    /// drop, and no autoload to guard against — loom reads never activate weights.
    pub fn loom_models(&self) -> Result<Vec<LoomModelEntry>> {
        Ok(self.get_json::<LoomModelsResponse>("/v1/models")?.data)
    }

    /// loom-serve's `/v1/status`: per-model lifecycle plus the server's memory pools. ~3 KB and
    /// sub-millisecond, and like every loom read it never activates weights.
    pub fn loom_status(&self) -> Result<LoomStatus> {
        self.get_json("/v1/status")
    }

    /// loom-serve's `/metrics`: one body for every model, told apart by label rather than by URL.
    /// A timeout is a busy server, as on the router, not a broken endpoint.
    pub fn loom_metrics(&self) -> Result<Scraped<String>> {
        let url = format!("{}/metrics", self.base);
        let resp = match self.http.get(&url).send() {
            Ok(resp) => resp,
            Err(e) if e.is_timeout() => return Ok(Scraped::TimedOut),
            Err(e) => return Err(e).with_context(|| format!("GET {url}")),
        };
        let status = resp.status();
        let body = resp.text().with_context(|| format!("reading body of {url}"))?;
        if !status.is_success() {
            bail!("{url} returned {status}: {}", body.trim());
        }
        Ok(Scraped::Ok(body))
    }

    /// A server-scoped JSON read; the body is decoded before the status is judged so an error
    /// envelope reaches the message.
    fn get_json<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = format!("{}{path}", self.base);
        let resp = self.http.get(&url).send().with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body = resp.text().with_context(|| format!("reading body of {url}"))?;
        if !status.is_success() {
            bail!("{url} returned {status}: {body}");
        }
        serde_json::from_str(&body).with_context(|| format!("decoding {url}"))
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

    /// Ask the router to evict one model. The only non-GET in this crate.
    ///
    /// `autoload=false` has nothing to say here; the asymmetry is the point, since unloading can
    /// only ever free memory. What matters instead is that `id` is taken verbatim from the
    /// inventory — this must never be reachable with an id the dashboard has not seen reporting
    /// `status.value == "loaded"`.
    pub fn unload(&self, id: &str) -> Result<Unloaded> {
        let url = format!("{}/models/unload", self.base);
        let resp = self
            .http
            .post(&url)
            .timeout(UNLOAD_TIMEOUT)
            .json(&UnloadRequest { model: id })
            .send();
        let resp = match resp {
            Ok(resp) => resp,
            Err(e) if e.is_timeout() => return Ok(Unloaded::TimedOut),
            Err(e) => return Err(e).with_context(|| format!("POST {url} model={id}")),
        };
        // Reuses `body_or_skip` so the "decode the body before the status" rule and the
        // not-loaded classifier live in exactly one place, read path and write path alike.
        Ok(match Self::body_or_skip(&url, id, resp)? {
            Scraped::Ok(_) => Unloaded::Done,
            Scraped::NotLoaded => Unloaded::NotLoaded,
            // `body_or_skip` never returns this; it only classifies a response that arrived.
            Scraped::TimedOut => Unloaded::TimedOut,
        })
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
        bail!("{url} (model={id}) returned {status}: {}", body.trim());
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
        // `is_not_loaded` is shared by the read and the write path now: the unload failure
        // envelope is undocumented upstream, so if a not-loaded unload ever answers with a
        // different message it will surface as a (self-clearing) error rather than a no-op.
        assert!(!is_not_loaded(
            r#"{"error":{"code":400,"message":"model 'nope' not found"}}"#
        ));
        assert!(!is_not_loaded(
            r#"{"error":{"code":400,"message":"model name is missing from the request"}}"#
        ));
    }

    // -----------------------------------------------------------------------------------------
    // The write path. Every other test in this crate is network-free, but getting the unload wire
    // format wrong evicts someone's model — so this one talks to a real socket.
    // -----------------------------------------------------------------------------------------

    #[test]
    fn the_unload_body_is_the_documented_envelope() {
        // `llama-server-metrics-api.md` §4.6: {"model":"<id>"}. Ids can contain anything the
        // dispatcher's ini allows, so the serialiser has to do the quoting.
        let json = serde_json::to_string(&UnloadRequest { model: "a \"b\"/c" }).unwrap();
        assert_eq!(json, r#"{"model":"a \"b\"/c"}"#);
    }

    /// A one-shot HTTP server: accepts exactly one connection, hands back what it was sent, and
    /// replies with `status` + `body`. Bound to port 0, so it cannot collide with a real
    /// dispatcher — and cannot hang, because it never accepts twice.
    fn one_shot(status: &str, body: &'static str) -> (ServerClient, std::thread::JoinHandle<String>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("binding loopback");
        let port = listener.local_addr().unwrap().port();
        let status = status.to_string();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accepting one connection");
            let mut reader = BufReader::new(stream);
            let mut request = String::new();
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = n.trim().parse().unwrap_or(0);
                }
                request.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let mut payload = vec![0u8; len];
            reader.read_exact(&mut payload).expect("reading the body");
            request.push_str(&String::from_utf8_lossy(&payload));
            let mut stream = reader.into_inner();
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.flush();
            request
        });

        let cfg = ServerConfig {
            name: "test".to_string(),
            url: format!("http://127.0.0.1:{port}"),
            timeout_ms: 5_000,
            kind: crate::config::Backend::Llama,
        };
        (ServerClient::new(&cfg).expect("building the client"), handle)
    }

    #[test]
    fn unload_posts_the_documented_request_and_reads_success() {
        let (client, server) = one_shot("200 OK", r#"{"success": true}"#);
        let outcome = client.unload("qwen3.5-2B").expect("unload");
        assert!(matches!(outcome, Unloaded::Done));

        let sent = server.join().expect("the server thread");
        assert!(sent.starts_with("POST /models/unload HTTP/1.1"), "{sent}");
        assert!(sent.to_ascii_lowercase().contains("content-type: application/json"), "{sent}");
        assert!(sent.ends_with(r#"{"model":"qwen3.5-2B"}"#), "{sent}");
        // The write path must not smuggle in the read path's query flag.
        assert!(!sent.contains("autoload"), "{sent}");
    }

    #[test]
    fn unload_of_an_unloaded_id_is_not_an_error() {
        // Racing another client to the same unload leaves the user where they wanted to be.
        let (client, server) = one_shot(
            "400 Bad Request",
            r#"{"error":{"code":400,"message":"model is not loaded"}}"#,
        );
        let outcome = client.unload("gone").expect("a 400 not-loaded is a success path");
        assert!(matches!(outcome, Unloaded::NotLoaded));
        server.join().expect("the server thread");
    }

    #[test]
    fn a_real_unload_failure_surfaces() {
        let (client, server) = one_shot("500 Internal Server Error", "boom");
        let err = client.unload("m").expect_err("a 500 is a real failure");
        assert!(format!("{err:#}").contains("500"), "{err:#}");
        server.join().expect("the server thread");
    }
}
