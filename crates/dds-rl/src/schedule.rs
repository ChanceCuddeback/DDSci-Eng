//! Annealing schedules.

/// Interpolates linearly from `start` to `end` over `steps` steps, then holds `end`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearSchedule {
    /// Value at step 0.
    pub start: f64,
    /// Value from step `steps` on.
    pub end: f64,
    /// Length of the ramp.
    pub steps: usize,
}

impl LinearSchedule {
    /// Value at step `t`.
    pub fn value(&self, t: usize) -> f64 {
        if t >= self.steps {
            return self.end;
        }
        let frac = t as f64 / self.steps as f64;
        self.start + frac * (self.end - self.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramps_then_holds() {
        let s = LinearSchedule {
            start: 1.0,
            end: 0.1,
            steps: 10,
        };
        assert!((s.value(0) - 1.0).abs() < 1e-12);
        assert!((s.value(5) - 0.55).abs() < 1e-12);
        assert!((s.value(10) - 0.1).abs() < 1e-12);
        assert!((s.value(1000) - 0.1).abs() < 1e-12);
    }
}
