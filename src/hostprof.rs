//! Host-side phase timing for decode steps (CARBON_HOSTPROF=1): microseconds per named phase,
//! logged per step every 100 speculative steps. Off, each timing point costs a clock read.
use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

thread_local! {
    static ACC: RefCell<Vec<(&'static str, f64, u64)>> = const { RefCell::new(Vec::new()) };
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CARBON_HOSTPROF").is_ok_and(|v| v != "0"))
}

pub fn add(name: &'static str, t0: Instant) {
    if !on() {
        return;
    }
    let us = t0.elapsed().as_secs_f64() * 1e6;
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        match a.iter_mut().find(|e| e.0 == name) {
            Some(e) => {
                e.1 += us;
                e.2 += 1;
            }
            None => a.push((name, us, 1)),
        }
    });
}

/// Per phase: total / `per` (e.g. steps) in µs, and calls per step; then reset.
pub fn dump(per: u64) -> String {
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        let s = a
            .iter()
            .map(|(n, us, c)| format!("{n} {:.0}us x{:.2}", us / per as f64, *c as f64 / per as f64))
            .collect::<Vec<_>>()
            .join(" | ");
        a.clear();
        s
    })
}
