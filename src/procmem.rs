//! What one llama-server child actually holds on the GPU, read from `/proc`: read-only, no new
//! dependencies.
//!
//! The router's `/v1/models` carries `meta.size`, the weights alone, and nothing about the KV
//! cache or compute buffers that come on top of them. The kernel knows the whole of it: amdgpu
//! (like every DRM driver since 6.x) lists each client's buffer objects in
//! `/proc/<pid>/fdinfo/<fd>` as `drm-resident-<region>`. On a UMA part with a 512 MiB carve-out
//! the models live in GTT, so the figure is GTT plus VRAM.
//!
//! The child is found by its argv. The router spawns every child with `--alias <id>` and
//! `--port <n>`, and reports those same args as `status.args` in its inventory, so the two can be
//! matched without asking the router for a PID it doesn't expose. Rootless toolbox/podman
//! containers share the host's PID namespace and uid, so their children are visible here too.
//!
//! Only meaningful for a dispatcher on this machine; `scrape` doesn't construct a finder for any
//! other, since a same-named model running locally would otherwise be reported as the remote one.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const PROC_ROOT: &str = "/proc";

/// The least time between two full `/proc` scans. A model whose child can't be found — a remote
/// box behind a loopback tunnel, a process under another uid — would otherwise trigger a scan of
/// every process on every tick.
const RESCAN: Duration = Duration::from_secs(5);

/// How a child is recognized: the `--alias` and `--port` its router launched it with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildKey {
    alias: String,
    port: Option<String>,
}

impl ChildKey {
    /// From an inventory entry's `status.args`. `None` without an `--alias`: a child the router
    /// didn't name can't be told apart from its siblings.
    pub fn from_args(args: &[String]) -> Option<Self> {
        Some(ChildKey {
            alias: flag(args, "--alias")?.to_string(),
            port: flag(args, "--port").map(str::to_string),
        })
    }

    fn is_alias_of(&self, argv: &[String]) -> bool {
        flag(argv, "--alias") == Some(self.alias.as_str())
    }

    fn is_port_of(&self, argv: &[String]) -> bool {
        self.port.is_some() && flag(argv, "--port") == self.port.as_deref()
    }
}

/// The value after `name` in an argv.
fn flag<'a>(argv: &'a [String], name: &str) -> Option<&'a str> {
    argv.windows(2).find(|w| w[0] == name).map(|w| w[1].as_str())
}

/// Remembers which PID serves which model, so a steady state costs one `cmdline` read per model
/// per tick rather than a walk over every process.
pub struct ChildFinder {
    root: PathBuf,
    known: Vec<(String, ChildKey, u32)>,
    last_scan: Option<Instant>,
}

impl ChildFinder {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        ChildFinder { root: root.into(), known: Vec::new(), last_scan: None }
    }

    /// The PID serving each `(id, key)`, in order. A remembered PID is kept while its argv still
    /// names the alias; a reload is a new process, which the next scan picks up.
    pub fn find(&mut self, wanted: &[(&str, ChildKey)], now: Instant) -> Vec<Option<u32>> {
        let root = &self.root;
        self.known.retain(|(id, key, pid)| {
            wanted.iter().any(|(w, k)| w == id && k == key)
                && read_argv(root, *pid).is_some_and(|argv| key.is_alias_of(&argv))
        });

        let missing =
            |known: &[(String, ChildKey, u32)], id: &str| !known.iter().any(|k| k.0 == id);
        let due = self.last_scan.is_none_or(|t| now.duration_since(t) >= RESCAN);
        if due && wanted.iter().any(|(id, _)| missing(&self.known, id)) {
            self.last_scan = Some(now);
            let procs = all_argvs(&self.root);
            for (id, key) in wanted {
                if missing(&self.known, id)
                    && let Some(pid) = pick(key, &procs)
                {
                    self.known.push(((*id).to_string(), key.clone(), pid));
                }
            }
        }

        wanted
            .iter()
            .map(|(id, _)| self.known.iter().find(|k| k.0 == *id).map(|k| k.2))
            .collect()
    }

    /// GPU-resident bytes of `pid`; see [`gpu_resident`].
    pub fn gpu_resident(&self, pid: u32) -> Option<u64> {
        gpu_resident(&self.root, pid)
    }
}

/// The one process carrying the key's alias. Two dispatchers can load the same id, so when the
/// alias alone is ambiguous the port decides, and when even that is ambiguous nothing is claimed:
/// no reading beats another child's.
fn pick(key: &ChildKey, procs: &[(u32, Vec<String>)]) -> Option<u32> {
    let named: Vec<&(u32, Vec<String>)> =
        procs.iter().filter(|(_, argv)| key.is_alias_of(argv)).collect();
    match named.as_slice() {
        [(pid, _)] => Some(*pid),
        [] => None,
        _ => {
            let mut on_port = named.iter().filter(|(_, argv)| key.is_port_of(argv));
            match (on_port.next(), on_port.next()) {
                (Some((pid, _)), None) => Some(*pid),
                _ => None,
            }
        }
    }
}

fn all_argvs(root: &Path) -> Vec<(u32, Vec<String>)> {
    let Ok(dir) = fs::read_dir(root) else {
        return Vec::new();
    };
    dir.filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .filter_map(|pid| Some((pid, read_argv(root, pid)?)))
        .collect()
}

/// `/proc/<pid>/cmdline`, NUL-separated. `None` for a process that has gone, or a kernel thread.
fn read_argv(root: &Path, pid: u32) -> Option<Vec<String>> {
    let raw = fs::read(root.join(pid.to_string()).join("cmdline")).ok()?;
    if raw.is_empty() {
        return None;
    }
    Some(
        raw.split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
    )
}

/// GTT + VRAM resident across the process's DRM clients, or `None` when it has no DRM file open
/// (or its fds aren't readable). Only fds linking into `/dev/dri/` are read, and a client opened
/// on several fds is counted once, by `drm-client-id`.
pub fn gpu_resident(root: &Path, pid: u32) -> Option<u64> {
    let proc = root.join(pid.to_string());
    let mut seen = HashSet::new();
    let mut total = None;
    for entry in fs::read_dir(proc.join("fd")).ok()?.filter_map(Result::ok) {
        let is_drm = fs::read_link(entry.path()).is_ok_and(|t| t.starts_with("/dev/dri/"));
        if !is_drm {
            continue;
        }
        let Ok(text) = fs::read_to_string(proc.join("fdinfo").join(entry.file_name())) else {
            continue;
        };
        if let Some((client, bytes)) = parse_fdinfo(&text)
            && seen.insert(client)
        {
            *total.get_or_insert(0) += bytes;
        }
    }
    total
}

/// `(drm-client-id, resident GTT + VRAM bytes)` from one fdinfo file. Prefers the
/// `drm-resident-*` keys; kernels older than 6.11 only have amdgpu's `drm-memory-*`, which mean
/// the same thing.
fn parse_fdinfo(text: &str) -> Option<(u64, u64)> {
    let mut client = None;
    let (mut resident, mut legacy) = (None::<u64>, None::<u64>);
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "drm-client-id" => client = value.parse().ok(),
            "drm-resident-gtt" | "drm-resident-vram" => {
                *resident.get_or_insert(0) += parse_size(value)?;
            }
            "drm-memory-gtt" | "drm-memory-vram" => {
                *legacy.get_or_insert(0) += parse_size(value)?;
            }
            _ => {}
        }
    }
    Some((client?, resident.or(legacy)?))
}

/// `6180 KiB`, `16 MiB`, or a bare byte count.
fn parse_size(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let n: u64 = parts.next()?.parse().ok()?;
    let scale = match parts.next() {
        None => 1,
        Some("KiB") => 1 << 10,
        Some("MiB") => 1 << 20,
        Some("GiB") => 1 << 30,
        Some(_) => return None,
    };
    Some(n * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    /// A throwaway `/proc` under the system temp dir, removed on drop.
    struct FakeProc(PathBuf);

    impl FakeProc {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("llama-dashboard-proc-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            FakeProc(dir)
        }

        fn process(&self, pid: u32, argv: &[&str]) {
            let dir = self.0.join(pid.to_string());
            fs::create_dir_all(dir.join("fd")).unwrap();
            fs::create_dir_all(dir.join("fdinfo")).unwrap();
            let mut raw = argv.join("\0").into_bytes();
            raw.push(0);
            fs::write(dir.join("cmdline"), raw).unwrap();
        }

        fn fd(&self, pid: u32, fd: u32, target: &str, info: &str) {
            let dir = self.0.join(pid.to_string());
            symlink(target, dir.join("fd").join(fd.to_string())).unwrap();
            fs::write(dir.join("fdinfo").join(fd.to_string()), info).unwrap();
        }

        fn exit(&self, pid: u32) {
            fs::remove_dir_all(self.0.join(pid.to_string())).unwrap();
        }
    }

    impl Drop for FakeProc {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn args(alias: &str, port: &str) -> Vec<String> {
        ["/usr/bin/llama-server", "--port", port, "--alias", alias, "--n-gpu-layers", "99"]
            .map(str::to_string)
            .to_vec()
    }

    fn child(p: &FakeProc, pid: u32, alias: &str, port: &str) {
        let argv = args(alias, port);
        p.process(pid, &argv.iter().map(String::as_str).collect::<Vec<_>>());
    }

    fn key(alias: &str, port: &str) -> ChildKey {
        ChildKey::from_args(&args(alias, port)).unwrap()
    }

    /// Captured from loom-serve's render-node fd on this box, 2026-12-01 (trimmed to the keys
    /// that matter and a few that don't).
    const FDINFO: &str = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t977\n\
        drm-pdev:\t0000:c3:00.0\ndrm-total-cpu:\t16 MiB\ndrm-resident-cpu:\t0\n\
        drm-total-gtt:\t32075000 KiB\ndrm-resident-gtt:\t32075000 KiB\n\
        drm-total-vram:\t808 KiB\ndrm-resident-vram:\t808 KiB\n\
        drm-memory-vram:\t808 KiB\ndrm-memory-gtt: \t32075000 KiB\n";

    #[test]
    fn fdinfo_sums_resident_gtt_and_vram() {
        assert_eq!(parse_fdinfo(FDINFO), Some((977, (32_075_000 + 808) * 1024)));
    }

    #[test]
    fn fdinfo_falls_back_to_the_legacy_keys() {
        let old = "drm-driver:\tamdgpu\ndrm-client-id:\t5\ndrm-memory-vram:\t2 MiB\n\
                   drm-memory-gtt: \t1024 KiB\ndrm-memory-cpu: \t0 KiB\n";
        assert_eq!(parse_fdinfo(old), Some((5, 3 << 20)));
        // No client id, or no memory keys at all: not a DRM client worth counting.
        assert_eq!(parse_fdinfo("drm-resident-gtt:\t1 KiB\n"), None);
        assert_eq!(parse_fdinfo("drm-client-id:\t5\n"), None);
    }

    #[test]
    fn sizes_take_every_unit_the_kernel_prints() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("44 KiB"), Some(44 << 10));
        assert_eq!(parse_size("16 MiB"), Some(16 << 20));
        assert_eq!(parse_size("2 GiB"), Some(2 << 30));
        assert_eq!(parse_size("3 TiB"), None);
    }

    #[test]
    fn resident_counts_each_client_once_and_ignores_other_files() {
        let p = FakeProc::new("resident");
        child(&p, 40, "m", "50519");
        p.fd(40, 3, "/dev/dri/renderD128", FDINFO);
        // The same client dup'd onto a second fd.
        p.fd(40, 4, "/dev/dri/renderD128", FDINFO);
        p.fd(40, 5, "/dev/dri/card1", "drm-client-id:\t978\ndrm-resident-gtt:\t1 MiB\n");
        // A regular file whose fdinfo happens to parse is still not GPU memory.
        p.fd(40, 6, "/home/u/model.gguf", "drm-client-id:\t1\ndrm-resident-gtt:\t9 GiB\n");
        let want = (32_075_000 + 808) * 1024 + (1 << 20);
        assert_eq!(gpu_resident(&p.0, 40), Some(want));

        child(&p, 41, "cpu-only", "50520");
        p.fd(41, 3, "/home/u/model.gguf", "");
        assert_eq!(gpu_resident(&p.0, 41), None);
        assert_eq!(gpu_resident(&p.0, 99), None, "gone");
    }

    #[test]
    fn a_child_is_found_by_alias_and_kept_across_ticks() {
        let p = FakeProc::new("find");
        // The router itself: same binary, no --alias.
        p.process(10, &["llama-server", "--port", "11437", "--models-max", "4"]);
        child(&p, 20, "a", "50001");
        child(&p, 21, "b", "50002");
        let mut f = ChildFinder::new(&p.0);
        let t0 = Instant::now();
        let wanted = [("a", key("a", "50001")), ("b", key("b", "50002")), ("c", key("c", "1"))];
        assert_eq!(f.find(&wanted, t0), vec![Some(20), Some(21), None]);

        // `c` arrives, but a rescan isn't due yet; `a` and `b` are still served from memory.
        child(&p, 22, "c", "1");
        assert_eq!(f.find(&wanted, t0 + Duration::from_secs(1)), vec![Some(20), Some(21), None]);
        assert_eq!(f.find(&wanted, t0 + RESCAN), vec![Some(20), Some(21), Some(22)]);
    }

    #[test]
    fn a_reloaded_child_is_found_again_and_a_gone_one_is_forgotten() {
        let p = FakeProc::new("reload");
        child(&p, 20, "a", "50001");
        let mut f = ChildFinder::new(&p.0);
        let t0 = Instant::now();
        let wanted = [("a", key("a", "50001"))];
        assert_eq!(f.find(&wanted, t0), vec![Some(20)]);

        p.exit(20);
        child(&p, 30, "a", "50007");
        let later = t0 + RESCAN;
        assert_eq!(f.find(&[("a", key("a", "50007"))], later), vec![Some(30)]);

        p.exit(30);
        assert_eq!(f.find(&[("a", key("a", "50007"))], later + RESCAN), vec![None]);
        assert!(f.known.is_empty());
    }

    #[test]
    fn a_shared_alias_is_settled_by_port_or_not_at_all() {
        let p = FakeProc::new("shared");
        child(&p, 20, "m", "50001");
        child(&p, 21, "m", "50002");
        let procs = all_argvs(&p.0);
        assert_eq!(pick(&key("m", "50002"), &procs), Some(21));
        // The router moved it to a port neither child is on: claim nothing rather than guess.
        assert_eq!(pick(&key("m", "50009"), &procs), None);
        // A lone alias needs no port at all.
        assert_eq!(pick(&key("m", "50009"), &procs[..1]), Some(procs[0].0));
    }

    #[test]
    fn a_child_launched_without_an_alias_has_no_key() {
        let argv = ["llama-server", "--port", "1"].map(str::to_string);
        assert_eq!(ChildKey::from_args(&argv), None);
        assert_eq!(ChildKey::from_args(&[]), None);
    }
}
