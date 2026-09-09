//! Fixed-resolution wall-clock buckets for the live throughput traces.
//!
//! A scrape tick is not a unit of time. llama-server only answers `/slots` between physical
//! batches, so a dispatcher chewing on a prefill ticks every several seconds while an idle one
//! keeps to the poll interval. A sparkline indexed by *tick* therefore gives every dispatcher its
//! own drifting x-axis, and two panes on the same screen can't be read against each other.
//!
//! So the traces are bucketed instead: every measured interval's tokens are spread across the
//! buckets its wall-clock span covers, and one cell is always one bucket-width of real time. All
//! traces share a single epoch, so a column means the same instant in every pane.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Grid parameters, shared by every trace in the app so their columns line up.
#[derive(Debug, Clone, Copy)]
pub struct Grid {
    pub epoch: Instant,
    pub width: Duration,
    pub cap: usize,
}

impl Grid {
    pub fn new(epoch: Instant, width: Duration, cap: usize) -> Self {
        Grid { epoch, width, cap }
    }

    fn index(&self, t: Instant) -> u64 {
        (t.saturating_duration_since(self.epoch).as_secs_f64() / self.width.as_secs_f64()) as u64
    }

    fn start_of(&self, index: u64) -> Instant {
        self.epoch + self.width.mul_f64(index as f64)
    }
}

/// Tokens accumulated into the bucket currently open.
///
/// The two series carry their own coverage flag because they are not always measurable together:
/// a read can land inside a physical prefill batch, moving neither counter, and still be a
/// perfectly good measurement of decode — see [`crate::app`].
#[derive(Debug, Default, Clone, Copy)]
struct Open {
    decode: f64,
    prefill: f64,
    /// Whether any measured interval overlapped this bucket. An uncovered bucket is a scrape we
    /// never got, not a quiet moment.
    decode_covered: bool,
    prefill_covered: bool,
}

#[derive(Debug)]
pub struct Trace {
    grid: Grid,
    /// Index of the bucket accumulating now; `None` until the first measured interval lands.
    open_index: Option<u64>,
    open: Open,
    decode: VecDeque<Option<f64>>,
    prefill: VecDeque<Option<f64>>,
}

impl Trace {
    pub fn new(grid: Grid) -> Self {
        Trace {
            grid,
            open_index: None,
            open: Open::default(),
            decode: VecDeque::new(),
            prefill: VecDeque::new(),
        }
    }

    pub fn decode(&self) -> &VecDeque<Option<f64>> {
        &self.decode
    }

    pub fn prefill(&self) -> &VecDeque<Option<f64>> {
        &self.prefill
    }

    /// Spread one measured interval over the buckets it covers.
    ///
    /// `decoded`/`prefilled` are token counts for the whole of `from..to`; each bucket takes the
    /// share of them proportional to its overlap with that span. A read that covers eight seconds
    /// therefore fills four 2 s cells at the same height rather than one tall spike.
    ///
    /// `None` for a series means this interval measured nothing for it — not that it measured
    /// zero. The buckets it covers stay uncovered for that series and repeat the last known value,
    /// exactly as a scrape that never came back does.
    pub fn add(&mut self, from: Instant, to: Instant, decoded: Option<f64>, prefilled: Option<f64>) {
        if to <= from {
            return;
        }
        let span = to.duration_since(from).as_secs_f64();
        let open = *self.open_index.get_or_insert_with(|| self.grid.index(from));

        // Closed buckets can't be backfilled. In practice `from` is the previous read, so it is
        // never older than the open bucket; the clamp is a guard, not a code path.
        let mut cursor = from.max(self.grid.start_of(open));

        // A dispatcher that was gone for longer than the whole window (pause, a long restart)
        // would otherwise be walked one bucket at a time through the silence.
        if self.grid.index(cursor).saturating_sub(open) > self.grid.cap as u64 {
            self.decode.clear();
            self.prefill.clear();
            self.open = Open::default();
            self.open_index = Some(self.grid.index(cursor));
        }

        while cursor < to {
            let end = self.grid.start_of(self.open_index.expect("set above") + 1);
            if end <= cursor {
                self.close();
                continue;
            }
            let segment = to.min(end);
            let share = segment.duration_since(cursor).as_secs_f64() / span;
            if let Some(decoded) = decoded {
                self.open.decode += decoded * share;
                self.open.decode_covered = true;
            }
            if let Some(prefilled) = prefilled {
                self.open.prefill += prefilled * share;
                self.open.prefill_covered = true;
            }
            cursor = segment;
        }

        // Publish every bucket that has ended, so the trace is current as of this read.
        while self
            .open_index
            .is_some_and(|i| self.grid.start_of(i + 1) <= to)
        {
            self.close();
        }
    }

    /// Publish the open bucket and move to the next.
    ///
    /// An uncovered bucket repeats the last value rather than punching a gap: it means the scrape
    /// hadn't come back yet, and the throughput almost certainly carried on at whatever it was
    /// last measured at. A gap is reserved for having no measurement at all to repeat.
    fn close(&mut self) {
        let open = std::mem::take(&mut self.open);
        let secs = self.grid.width.as_secs_f64();
        let decode = if open.decode_covered {
            Some(open.decode / secs)
        } else {
            last(&self.decode)
        };
        let prefill = if open.prefill_covered {
            Some(open.prefill / secs)
        } else {
            last(&self.prefill)
        };
        push_capped(&mut self.decode, decode, self.grid.cap);
        push_capped(&mut self.prefill, prefill, self.grid.cap);
        self.open_index = self.open_index.map(|i| i + 1);
    }
}

fn last(buf: &VecDeque<Option<f64>>) -> Option<f64> {
    buf.back().copied().flatten()
}

fn push_capped(buf: &mut VecDeque<Option<f64>>, v: Option<f64>, cap: usize) {
    while buf.len() >= cap {
        buf.pop_front();
    }
    buf.push_back(v);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> (Instant, Grid) {
        let epoch = Instant::now();
        (epoch, Grid::new(epoch, Duration::from_secs(2), 8))
    }

    fn at(epoch: Instant, secs: f64) -> Instant {
        epoch + Duration::from_secs_f64(secs)
    }

    #[test]
    fn one_cell_is_one_bucket_of_wall_clock_however_the_reads_land() {
        // The point of the whole module: a dispatcher that answers every 8 s and one that answers
        // every second produce traces on the same x-axis.
        let (epoch, g) = grid();
        let (mut slow, mut fast) = (Trace::new(g), Trace::new(g));

        slow.add(at(epoch, 0.0), at(epoch, 8.0), Some(800.0), Some(0.0));
        for i in 0..8 {
            fast.add(at(epoch, i as f64), at(epoch, i as f64 + 1.0), Some(100.0), Some(0.0));
        }

        assert_eq!(slow.decode().len(), 4, "8 s of wall-clock is four 2 s cells");
        assert_eq!(fast.decode().len(), 4);
        // Both saw 800 tokens in 8 s, so both read 100 tok/s in every cell.
        assert_eq!(slow.decode(), fast.decode());
        assert!(slow.decode().iter().all(|v| *v == Some(100.0)));
    }

    #[test]
    fn a_long_read_is_spread_not_spiked() {
        let (epoch, g) = grid();
        let mut t = Trace::new(g);
        t.add(at(epoch, 0.0), at(epoch, 6.0), Some(600.0), Some(300.0));
        assert_eq!(t.decode(), &vec![Some(100.0); 3]);
        assert_eq!(t.prefill(), &vec![Some(50.0); 3]);
    }

    #[test]
    fn a_partial_bucket_stays_open_until_it_ends() {
        let (epoch, g) = grid();
        let mut t = Trace::new(g);
        t.add(at(epoch, 0.0), at(epoch, 1.0), Some(100.0), Some(0.0));
        assert!(t.decode().is_empty(), "the bucket is only half elapsed");
        t.add(at(epoch, 1.0), at(epoch, 2.0), Some(300.0), Some(0.0));
        assert_eq!(t.decode(), &vec![Some(200.0)], "400 tokens over the 2 s bucket");
    }

    #[test]
    fn a_missing_scrape_repeats_the_last_known_value() {
        let (epoch, g) = grid();
        let mut t = Trace::new(g);
        t.add(at(epoch, 0.0), at(epoch, 2.0), Some(200.0), Some(0.0));
        // Nothing measured between 2 s and 8 s — the endpoint never answered. The next read
        // resumes at 8 s, leaving three buckets nobody covered.
        t.add(at(epoch, 8.0), at(epoch, 10.0), Some(400.0), Some(0.0));
        assert_eq!(
            t.decode(),
            &vec![Some(100.0), Some(100.0), Some(100.0), Some(100.0), Some(200.0)]
        );
    }

    #[test]
    fn a_gap_before_any_measurement_has_nothing_to_repeat() {
        let (epoch, g) = grid();
        let mut t = Trace::new(g);
        // First read lands at 6 s; there is no earlier value to carry into buckets 0..2, but the
        // trace must not invent one either.
        t.add(at(epoch, 4.0), at(epoch, 6.0), Some(200.0), Some(0.0));
        assert_eq!(t.decode(), &vec![Some(100.0)]);
    }

    #[test]
    fn the_window_is_capped_and_a_long_silence_does_not_walk_it() {
        let (epoch, g) = grid();
        let mut t = Trace::new(g);
        t.add(at(epoch, 0.0), at(epoch, 2.0), Some(200.0), Some(0.0));
        // An hour later. Repeating a value from an hour ago would be a lie, so the window resets.
        t.add(at(epoch, 3600.0), at(epoch, 3602.0), Some(400.0), Some(0.0));
        assert_eq!(t.decode(), &vec![Some(200.0)]);
        for i in 0..20 {
            let s = 3602.0 + f64::from(i) * 2.0;
            t.add(at(epoch, s), at(epoch, s + 2.0), Some(0.0), Some(0.0));
        }
        assert_eq!(t.decode().len(), g.cap);
    }
}
