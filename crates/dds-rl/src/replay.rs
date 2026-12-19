//! Experience replay.

use rand::{Rng, RngExt};

/// One stored transition `(s, a, r, s', terminal)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition<A> {
    /// State before the action.
    pub observation: Vec<f64>,
    /// Action taken.
    pub action: A,
    /// Reward received.
    pub reward: f64,
    /// State after the action.
    pub next_observation: Vec<f64>,
    /// Whether `next_observation` is terminal (no bootstrapping). Time-limit
    /// truncation is **not** terminal.
    pub terminal: bool,
}

/// A fixed-capacity ring buffer of transitions; the oldest is overwritten when full.
#[derive(Clone, Debug)]
pub struct ReplayBuffer<A> {
    items: Vec<Transition<A>>,
    capacity: usize,
    next: usize,
}

impl<A> ReplayBuffer<A> {
    /// An empty buffer holding at most `capacity` transitions.
    ///
    /// # Panics
    ///
    /// If `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "replay buffer capacity must be positive");
        Self {
            items: Vec::with_capacity(capacity),
            capacity,
            next: 0,
        }
    }

    /// Number of stored transitions.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Store a transition, evicting the oldest if full.
    pub fn push(&mut self, t: Transition<A>) {
        if self.items.len() < self.capacity {
            self.items.push(t);
        } else {
            self.items[self.next] = t;
        }
        self.next = (self.next + 1) % self.capacity;
    }

    /// `batch` transitions drawn uniformly with replacement.
    ///
    /// # Panics
    ///
    /// If the buffer is empty.
    pub fn sample<'a, R: Rng + ?Sized>(
        &'a self,
        batch: usize,
        rng: &mut R,
    ) -> Vec<&'a Transition<A>> {
        assert!(
            !self.items.is_empty(),
            "cannot sample an empty replay buffer"
        );
        (0..batch)
            .map(|_| &self.items[rng.random_range(0..self.items.len())])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn t(a: usize) -> Transition<usize> {
        Transition {
            observation: vec![],
            action: a,
            reward: 0.0,
            next_observation: vec![],
            terminal: false,
        }
    }

    #[test]
    fn evicts_oldest_when_full() {
        let mut buf = ReplayBuffer::new(3);
        for a in 0..5 {
            buf.push(t(a));
        }
        assert_eq!(buf.len(), 3);
        let mut actions: Vec<usize> = buf.items.iter().map(|x| x.action).collect();
        actions.sort_unstable();
        assert_eq!(actions, vec![2, 3, 4]);
    }

    #[test]
    fn samples_only_stored_items() {
        let mut buf = ReplayBuffer::new(10);
        buf.push(t(7));
        buf.push(t(8));
        let mut rng = StdRng::seed_from_u64(0);
        let batch = buf.sample(50, &mut rng);
        assert_eq!(batch.len(), 50);
        assert!(batch.iter().all(|x| x.action == 7 || x.action == 8));
    }
}
