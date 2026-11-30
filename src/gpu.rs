//! GPU telemetry from amdgpu's sysfs files: plain file reads, read-only, no new dependencies.
//!
//! Neither llama-server nor loom-serve exposes anything about the GPU they share, and on this box
//! all of them share one (`card1`, gfx1151). The numbers that matter are busy %, SCLK, power and
//! GTT headroom: on a UMA part with a 512 MiB carve-out, GTT is where the models actually live, so
//! it decides whether another dispatcher's models still fit alongside.
//!
//! One sampler thread on the scrape cadence, feeding the UI over its own channel. Every field is
//! optional: a file that is missing or unreadable drops that field, not the strip.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Duration, Instant};

use crate::scrape::Control;

/// Where DRM cards are listed.
pub const DRM_ROOT: &str = "/sys/class/drm";

/// Config value that turns the sampler off.
pub const DISABLED: &str = "off";

/// One read of every file. `at` is when it was taken, for the alarm's hold time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuSample {
    pub card: String,
    /// `gpu_busy_percent`.
    pub busy: Option<u8>,
    /// Current shader clock: hwmon `freq1_input` (Hz), else the `*` level of `pp_dpm_sclk`.
    pub sclk_mhz: Option<u32>,
    /// hwmon `power1_average` (µW), else `power1_input`.
    pub power_w: Option<f64>,
    /// hwmon `temp1_input` (m°C), the edge sensor.
    pub temp_c: Option<f64>,
    /// `(used, total)` bytes.
    pub gtt: Option<(u64, u64)>,
    pub vram: Option<(u64, u64)>,
}

impl GpuSample {
    /// Nothing at all could be read: the strip is hidden rather than drawn as a row of dashes.
    pub fn is_empty(&self) -> bool {
        self.busy.is_none()
            && self.sclk_mhz.is_none()
            && self.power_w.is_none()
            && self.temp_c.is_none()
            && self.gtt.is_none()
            && self.vram.is_none()
    }
}

/// The resolved files of one card. Built once; the hwmon index isn't stable across boots, so it
/// is globbed here rather than written into config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    card: String,
    device: PathBuf,
    hwmon: Option<PathBuf>,
}

impl Gpu {
    /// `card` names one card (`"card1"`); `None` takes the first card, by number, that has a
    /// `gpu_busy_percent`. `None` back means there is nothing to sample.
    pub fn discover(root: &Path, card: Option<&str>) -> Option<Gpu> {
        let card = match card {
            Some(c) => c.to_string(),
            None => first_card(root)?,
        };
        let device = root.join(&card).join("device");
        if !device.join("gpu_busy_percent").is_file() {
            return None;
        }
        let hwmon = find_hwmon(&device.join("hwmon"));
        Some(Gpu { card, device, hwmon })
    }

    pub fn read(&self) -> GpuSample {
        let dev = |f: &str| read_u64(&self.device.join(f));
        let hw = |f: &str| self.hwmon.as_ref().and_then(|h| read_u64(&h.join(f)));
        let pair = |used: &str, total: &str| dev(used).zip(dev(total));
        GpuSample {
            card: self.card.clone(),
            busy: dev("gpu_busy_percent").and_then(|v| u8::try_from(v).ok()),
            sclk_mhz: hw("freq1_input")
                .map(|hz| u32::try_from(hz / 1_000_000).unwrap_or(u32::MAX))
                .or_else(|| {
                    fs::read_to_string(self.device.join("pp_dpm_sclk"))
                        .ok()
                        .and_then(|s| current_dpm_mhz(&s))
                }),
            power_w: hw("power1_average").or_else(|| hw("power1_input")).map(|uw| uw as f64 / 1e6),
            temp_c: hw("temp1_input").map(|mc| mc as f64 / 1e3),
            gtt: pair("mem_info_gtt_used", "mem_info_gtt_total"),
            vram: pair("mem_info_vram_used", "mem_info_vram_total"),
        }
    }
}

/// `card0`, `card1`, … in numeric order, skipping connectors (`card1-DP-1`) and render nodes.
fn first_card(root: &Path) -> Option<String> {
    let mut cards: Vec<(u32, String)> = fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let n = name.strip_prefix("card")?.parse().ok()?;
            Some((n, name))
        })
        .collect();
    cards.sort();
    cards
        .into_iter()
        .map(|(_, name)| name)
        .find(|name| root.join(name).join("device/gpu_busy_percent").is_file())
}

/// The amdgpu hwmon directory under `device/hwmon/`, whatever its index. Prefers one whose `name`
/// says amdgpu, and falls back to the first one there is.
fn find_hwmon(dir: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("hwmon")))
        .collect();
    dirs.sort();
    let amdgpu = dirs.iter().find(|p| {
        fs::read_to_string(p.join("name")).is_ok_and(|n| n.trim() == "amdgpu")
    });
    amdgpu.cloned().or_else(|| dirs.into_iter().next())
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The level marked `*` in `pp_dpm_sclk`:
///
/// ```text
/// 0: 600Mhz
/// 1: 915Mhz *
/// 2: 2900Mhz
/// ```
fn current_dpm_mhz(text: &str) -> Option<u32> {
    let line = text.lines().find(|l| l.trim_end().ends_with('*'))?;
    let (_, rest) = line.split_once(':')?;
    let mhz = rest.trim().trim_end_matches('*').trim();
    mhz.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().ok()
}

/// Start the sampler, or return `None` when config turns it off or no card can be found. Follows
/// the scrapers' pause, refresh and quit, so a paused dashboard is frozen as a whole.
pub fn spawn(
    card: Option<&str>,
    control: &Arc<Control>,
    interval: Duration,
    tx: Sender<GpuSample>,
) -> Option<thread::JoinHandle<()>> {
    if card == Some(DISABLED) {
        return None;
    }
    let gpu = Gpu::discover(Path::new(DRM_ROOT), card)?;
    let control = Arc::clone(control);
    let handle = thread::Builder::new()
        .name("gpu".to_string())
        .spawn(move || {
            while !control.is_quit() {
                let deadline = Instant::now() + interval;
                if !control.is_paused() && tx.send(gpu.read()).is_err() {
                    return; // UI is gone.
                }
                control.sleep_until(deadline);
            }
        })
        .expect("spawning gpu sampler thread");
    Some(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A throwaway sysfs tree under the system temp dir, removed on drop.
    struct FakeSysfs(PathBuf);

    impl FakeSysfs {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("llama-dashboard-gpu-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            FakeSysfs(dir)
        }

        fn put(&self, rel: &str, body: &str) {
            let p = self.0.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, body).unwrap();
        }
    }

    impl Drop for FakeSysfs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The files and values read off `card1` on 2026-11-30 (gfx1151, idle), hwmon at index 2.
    fn this_box(tag: &str) -> FakeSysfs {
        let fs = FakeSysfs::new(tag);
        // card0 is a display-only device: no busy file, so auto-detection must pass over it.
        fs.put("card0/device/vendor", "0x1234\n");
        fs.put("card1-DP-1/status", "connected\n");
        let d = "card1/device";
        fs.put(&format!("{d}/gpu_busy_percent"), "2\n");
        fs.put(&format!("{d}/mem_info_gtt_used"), "38652542976\n");
        fs.put(&format!("{d}/mem_info_gtt_total"), "133143986176\n");
        fs.put(&format!("{d}/mem_info_vram_used"), "460558336\n");
        fs.put(&format!("{d}/mem_info_vram_total"), "536870912\n");
        fs.put(&format!("{d}/pp_dpm_sclk"), "0: 600Mhz \n1: 915Mhz *\n2: 2900Mhz \n");
        fs.put(&format!("{d}/hwmon/hwmon2/name"), "amdgpu\n");
        fs.put(&format!("{d}/hwmon/hwmon2/freq1_input"), "914000000\n");
        fs.put(&format!("{d}/hwmon/hwmon2/power1_average"), "12719000\n");
        fs.put(&format!("{d}/hwmon/hwmon2/temp1_input"), "26000\n");
        fs
    }

    #[test]
    fn auto_detection_takes_the_first_card_with_a_busy_file() {
        let fs = this_box("auto");
        let gpu = Gpu::discover(&fs.0, None).unwrap();
        assert_eq!(gpu.card, "card1");
        assert!(gpu.hwmon.as_ref().unwrap().ends_with("hwmon2"));
    }

    #[test]
    fn reads_every_field_in_display_units() {
        let fs = this_box("read");
        let s = Gpu::discover(&fs.0, Some("card1")).unwrap().read();
        assert_eq!(s.card, "card1");
        assert_eq!(s.busy, Some(2));
        assert_eq!(s.sclk_mhz, Some(914));
        assert_eq!(s.power_w, Some(12.719));
        assert_eq!(s.temp_c, Some(26.0));
        assert_eq!(s.gtt, Some((38_652_542_976, 133_143_986_176)));
        assert_eq!(s.vram, Some((460_558_336, 536_870_912)));
        assert!(!s.is_empty());
    }

    #[test]
    fn a_card_without_a_busy_file_is_not_a_gpu_to_sample() {
        let fs = this_box("none");
        assert_eq!(Gpu::discover(&fs.0, Some("card0")), None);
        assert_eq!(Gpu::discover(&fs.0, Some("card9")), None);
        let empty = FakeSysfs::new("empty");
        assert_eq!(Gpu::discover(&empty.0, None), None);
    }

    #[test]
    fn missing_hwmon_falls_back_to_the_dpm_table_and_drops_the_rest() {
        let fs = FakeSysfs::new("nohwmon");
        fs.put("card0/device/gpu_busy_percent", "100\n");
        fs.put("card0/device/pp_dpm_sclk", "0: 600Mhz \n1: 915Mhz \n2: 2900Mhz *\n");
        let s = Gpu::discover(&fs.0, None).unwrap().read();
        assert_eq!(s.busy, Some(100));
        assert_eq!(s.sclk_mhz, Some(2900));
        assert_eq!((s.power_w, s.temp_c, s.gtt), (None, None, None));
    }

    #[test]
    fn power_falls_back_to_the_instantaneous_reading() {
        let fs = FakeSysfs::new("power");
        fs.put("card0/device/gpu_busy_percent", "5\n");
        fs.put("card0/device/hwmon/hwmon7/power1_input", "64000000\n");
        let s = Gpu::discover(&fs.0, None).unwrap().read();
        assert_eq!(s.power_w, Some(64.0));
    }

    #[test]
    fn dpm_parsing_finds_the_starred_level() {
        assert_eq!(current_dpm_mhz("0: 600Mhz \n1: 915Mhz *\n2: 2900Mhz \n"), Some(915));
        assert_eq!(current_dpm_mhz("0: 600Mhz\n"), None);
        assert_eq!(current_dpm_mhz(""), None);
    }

    #[test]
    fn a_sample_with_nothing_read_is_empty() {
        assert!(GpuSample { card: "card1".into(), ..Default::default() }.is_empty());
    }
}
