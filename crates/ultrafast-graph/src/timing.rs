//! Node timing: visibility windows and local time.
//!
//! Any node may carry a `timing` object. Its window (`in`, `out`) is in the
//! time of the graph the node lives in. Outside it the node is inactive:
//! composites pass their background through, effects their source, and
//! generators go transparent (layer semantics).
//! Its params (keyframes, video playheads) are evaluated in *local* time:
//! `(t - offset) * speed`, wrapped by `loop` if set.
//!
//! Components (precomps) apply their instance's timing to every node inside
//! them, so a node's effective timing is a chain from the outermost instance
//! to the node itself.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    /// Visible from this time (inclusive). None: from the start.
    #[serde(rename = "in", default, skip_serializing_if = "Option::is_none")]
    pub in_point: Option<f64>,
    /// Visible until this time (exclusive). None: to the end.
    #[serde(rename = "out", default, skip_serializing_if = "Option::is_none")]
    pub out_point: Option<f64>,
    /// Local time zero, in parent time.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset: f64,
    /// Local seconds per parent second (negative plays backwards).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub speed: f64,
    /// Local time wraps at this duration.
    #[serde(rename = "loop", default, skip_serializing_if = "Option::is_none")]
    pub loop_duration: Option<f64>,
    /// The time it is on, in parent time, that a motion-blurred frame in it
    /// reads its samples from (a sample outside it reads its edge): a shot's
    /// time on its sequence's clock, so the first frame after a cut never
    /// shows what the shot was before the cut (a state keyed at the cut is
    /// all there on it), nor its last what it is after. Worked out by the
    /// sequence; never written.
    #[serde(skip)]
    pub span: Option<(f64, f64)>,
}

fn one() -> f64 {
    1.0
}
fn is_one(v: &f64) -> bool {
    *v == 1.0
}
fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            in_point: None,
            out_point: None,
            offset: 0.0,
            speed: 1.0,
            loop_duration: None,
            span: None,
        }
    }
}

impl Timing {
    pub fn has_window(&self) -> bool {
        self.in_point.is_some() || self.out_point.is_some()
    }

    pub fn contains(&self, t: f64) -> bool {
        self.in_point.is_none_or(|i| t >= i) && self.out_point.is_none_or(|o| t < o)
    }

    pub fn local(&self, t: f64) -> f64 {
        let l = (t - self.offset) * self.speed;
        match self.loop_duration {
            Some(d) if d > 0.0 => l.rem_euclid(d),
            _ => l,
        }
    }
}

/// Evaluates a timing chain (outermost first) at parent time `t`. Returns
/// the node's local time, or None if any level's window excludes it.
pub fn resolve_chain(chain: &[Timing], t: f64) -> Option<f64> {
    resolve_chain_at(chain, t, t)
}

/// Like [`resolve_chain`], with the windows judged at another time,
/// `frame`: the samples of a motion-blurred frame read params at their own
/// times and share the frame's windows, so a cut never blends two shots;
/// within a shot's [`Timing::span`], they read inside it.
pub fn resolve_chain_at(chain: &[Timing], t: f64, frame: f64) -> Option<f64> {
    let (mut tau, mut shown) = (t, frame);
    for timing in chain {
        if !timing.contains(shown) {
            return None;
        }
        // (A frame's time, worked out through several clocks, may be just
        // short of a cut it is on.)
        if let Some((a, b)) = timing.span
            && (a - INSIDE..b - INSIDE).contains(&shown)
        {
            tau = tau.clamp(a, (b - INSIDE).max(a));
        }
        tau = timing.local(tau);
        shown = timing.local(shown);
    }
    Some(tau)
}

/// How far inside a span's end a sample past it is read (the end itself
/// is the next shot's), and how far short of its start a frame is in it.
const INSIDE: f64 = 1e-6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_composes_windows_and_offsets() {
        let outer = Timing {
            in_point: Some(2.0),
            out_point: Some(6.0),
            offset: 2.0,
            ..Default::default()
        };
        let inner = Timing {
            in_point: Some(1.0),
            speed: 2.0,
            ..Default::default()
        };
        assert_eq!(resolve_chain(&[outer, inner], 1.0), None); // before outer in
        assert_eq!(resolve_chain(&[outer, inner], 2.5), None); // outer local 0.5 < inner in
        assert_eq!(resolve_chain(&[outer, inner], 4.0), Some(4.0)); // local 2.0 * 2
        assert_eq!(resolve_chain(&[outer, inner], 6.0), None); // outer out
    }

    #[test]
    fn windows_are_judged_at_the_frame() {
        let outer = Timing {
            in_point: Some(2.0),
            offset: 2.0,
            ..Default::default()
        };
        let inner = Timing {
            out_point: Some(1.0),
            speed: 2.0,
            ..Default::default()
        };
        let chain = [outer, inner];
        // A sample before the window opens, in a frame that shows it.
        assert_eq!(resolve_chain_at(&chain, 1.75, 2.0), Some(-0.5));
        // A sample after the window opens, in a frame that does not.
        assert_eq!(resolve_chain_at(&chain, 2.25, 1.99), None);
        // The inner window, in the outer's local time.
        assert_eq!(resolve_chain_at(&chain, 3.25, 2.75), Some(2.5));
        assert_eq!(resolve_chain_at(&chain, 2.75, 3.0), None);
    }

    #[test]
    fn a_shots_samples_are_read_inside_its_span() {
        let shot = Timing {
            offset: 2.0,
            span: Some((2.0, 3.0)),
            ..Default::default()
        };
        let inner = Timing {
            speed: 2.0,
            ..Default::default()
        };
        let chain = [shot, inner];
        // Its first frame: a sample before the cut reads the cut.
        assert_eq!(resolve_chain_at(&chain, 1.99, 2.0), Some(0.0));
        assert!((resolve_chain_at(&chain, 2.01, 2.0).unwrap() - 0.02).abs() < 1e-12);
        // Its last: a sample after the next cut reads just before it.
        let last = resolve_chain_at(&chain, 3.01, 2.99).unwrap();
        assert!(last < 2.0 && last > 2.0 - 1e-5, "{last}");
        // A frame outside its span (the sequence shows another shot then)
        // reads its samples as they are.
        assert!((resolve_chain_at(&chain, 3.25, 3.25).unwrap() - 2.5).abs() < 1e-12);
    }

    #[test]
    fn loop_wraps() {
        let t = Timing {
            loop_duration: Some(2.0),
            ..Default::default()
        };
        assert!((t.local(5.5) - 1.5).abs() < 1e-12);
    }
}
