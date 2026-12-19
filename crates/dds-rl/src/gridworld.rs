//! Grid worlds: the standard testbed for tabular RL.
//!
//! The agent moves up, right, down or left on a grid. Moves into walls or off the
//! grid leave it in place. With `slip > 0`, the intended move happens with
//! probability `1 − slip` and each perpendicular move with probability `slip / 2`.
//!
//! The same world is both a [`FiniteMdp`] (via [`GridWorld::to_mdp`], for dynamic
//! programming) and a sampled [`Environment`] (for model-free learning), so the
//! two families of methods can be compared on identical problems.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::mdp::{FiniteMdp, Outcome};

/// What occupies a grid cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    /// Open floor.
    Free,
    /// Impassable.
    Wall,
    /// Ends the episode; entering it adds `reward` to the step reward.
    Terminal(f64),
    /// Entering it gives `reward` (instead of the step reward) and sends the agent
    /// back to the start, without ending the episode.
    Cliff(f64),
}

/// Action indices.
pub const UP: usize = 0;
/// Action indices.
pub const RIGHT: usize = 1;
/// Action indices.
pub const DOWN: usize = 2;
/// Action indices.
pub const LEFT: usize = 3;
/// Arrow for each action, for printing policies.
pub const ARROWS: [char; 4] = ['↑', '→', '↓', '←'];

/// A rectangular grid world. Row 0 is the top row; state `s = row · cols + col`.
#[derive(Clone, Debug)]
pub struct GridWorld {
    rows: usize,
    cols: usize,
    cells: Vec<Cell>,
    start: usize,
    /// Reward for every move that does not enter a cliff.
    pub step_reward: f64,
    /// Probability of slipping to a perpendicular direction (split evenly).
    pub slip: f64,
    /// Episodes are truncated after this many steps.
    pub max_steps: usize,
    rng: Xoshiro256PlusPlus,
    state: usize,
    steps: usize,
    done: bool,
}

impl GridWorld {
    /// An open `rows × cols` grid starting at `start = (row, col)`.
    ///
    /// # Panics
    ///
    /// If the grid is empty or `start` is outside it.
    pub fn new(rows: usize, cols: usize, start: (usize, usize)) -> Self {
        assert!(rows > 0 && cols > 0, "grid must be non-empty");
        assert!(start.0 < rows && start.1 < cols, "start outside the grid");
        let s = start.0 * cols + start.1;
        Self {
            rows,
            cols,
            cells: vec![Cell::Free; rows * cols],
            start: s,
            step_reward: 0.0,
            slip: 0.0,
            max_steps: 1000,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: s,
            steps: 0,
            done: true,
        }
    }

    /// The classic 4 × 3 world of Russell & Norvig (*AIMA*, Ch. 17): a wall at
    /// (1, 1), +1 at (0, 3), −1 at (1, 3), start at (2, 0), step reward −0.04 and
    /// 20 % slip. With `γ = 1` its optimal values are well known, e.g.
    /// `V*(start) ≈ 0.705`.
    pub fn russell_norvig() -> Self {
        let mut g = Self::new(3, 4, (2, 0));
        g.set(1, 1, Cell::Wall);
        g.set(0, 3, Cell::Terminal(1.0));
        g.set(1, 3, Cell::Terminal(-1.0));
        g.step_reward = -0.04;
        g.slip = 0.2;
        g
    }

    /// Sutton & Barto's 6 × 9 maze (Fig. 8.2): start at (2, 0), goal at (0, 8),
    /// and three wall segments. The only reward is +1 on reaching the goal, so
    /// learning depends on propagating that single signal back along the path
    /// (use `γ < 1` to prefer short paths). The shortest path is 14 steps. The
    /// step cap is 10 000, since the first, exploring episodes are long.
    pub fn dyna_maze() -> Self {
        let mut g = Self::new(6, 9, (2, 0));
        g.max_steps = 10_000;
        for (r, c) in [(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)] {
            g.set(r, c, Cell::Wall);
        }
        g.set(0, 8, Cell::Terminal(1.0));
        g
    }

    /// Sutton & Barto's cliff walk (Example 6.6): a 4 × 12 grid, start at the
    /// bottom-left, goal at the bottom-right, and a cliff (−100, back to start)
    /// between them. Every other move costs −1; moves are deterministic.
    pub fn cliff_walking() -> Self {
        let mut g = Self::new(4, 12, (3, 0));
        for c in 1..11 {
            g.set(3, c, Cell::Cliff(-100.0));
        }
        g.set(3, 11, Cell::Terminal(0.0));
        g.step_reward = -1.0;
        g
    }

    /// Set the cell at `(row, col)`.
    ///
    /// # Panics
    ///
    /// If `(row, col)` is outside the grid or is the start cell.
    pub fn set(&mut self, row: usize, col: usize, cell: Cell) {
        assert!(row < self.rows && col < self.cols, "cell outside the grid");
        let s = row * self.cols + col;
        assert!(
            s != self.start || cell == Cell::Free,
            "start cell must be free"
        );
        self.cells[s] = cell;
    }

    /// Grid height.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Grid width.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The cell in state `s`.
    pub fn cell(&self, s: usize) -> Cell {
        self.cells[s]
    }

    /// The start state.
    pub fn start(&self) -> usize {
        self.start
    }

    /// `(row, col)` of state `s`.
    pub fn coords(&self, s: usize) -> (usize, usize) {
        (s / self.cols, s % self.cols)
    }

    /// Where moving in direction `dir` from `s` lands, before cliff handling.
    fn neighbor(&self, s: usize, dir: usize) -> usize {
        let (r, c) = self.coords(s);
        let (r2, c2) = match dir {
            UP => (r.checked_sub(1), Some(c)),
            RIGHT => (Some(r), (c + 1 < self.cols).then_some(c + 1)),
            DOWN => ((r + 1 < self.rows).then_some(r + 1), Some(c)),
            LEFT => (Some(r), c.checked_sub(1)),
            _ => panic!("grid action must be 0..4, got {dir}"),
        };
        match (r2, c2) {
            (Some(r2), Some(c2)) if self.cells[r2 * self.cols + c2] != Cell::Wall => {
                r2 * self.cols + c2
            }
            _ => s,
        }
    }

    /// Resolve landing on `target`: the state the agent ends up in and the reward.
    fn land(&self, target: usize) -> (usize, f64) {
        match self.cells[target] {
            Cell::Cliff(r) => (self.start, r),
            Cell::Terminal(r) => (target, self.step_reward + r),
            Cell::Free | Cell::Wall => (target, self.step_reward),
        }
    }

    /// Directions and their probabilities when trying to move in `dir`.
    fn move_distribution(&self, dir: usize) -> [(usize, f64); 3] {
        let side = self.slip / 2.0;
        [
            (dir, 1.0 - self.slip),
            ((dir + 1) % 4, side),
            ((dir + 3) % 4, side),
        ]
    }

    /// The exact transition model. Walls and terminal cells are terminal states
    /// (walls are unreachable, so their value stays 0).
    pub fn to_mdp(&self) -> FiniteMdp {
        let n = self.rows * self.cols;
        let mut mdp = FiniteMdp::new(n, 4);
        for s in 0..n {
            if matches!(self.cells[s], Cell::Wall | Cell::Terminal(_)) {
                mdp.set_terminal(s);
                continue;
            }
            for a in 0..4 {
                let outcomes = self
                    .move_distribution(a)
                    .into_iter()
                    .filter(|&(_, p)| p > 0.0)
                    .map(|(dir, prob)| {
                        let (next, reward) = self.land(self.neighbor(s, dir));
                        Outcome { prob, next, reward }
                    })
                    .collect();
                mdp.set(s, a, outcomes);
            }
        }
        mdp
    }

    /// Render one character per cell: `fill(s)` for free cells, and `#` walls,
    /// `+`/`-` terminals (by reward sign; `G` for zero), `C` cliffs.
    pub fn render(&self, mut fill: impl FnMut(usize) -> char) -> String {
        let mut out = String::new();
        for r in 0..self.rows {
            for c in 0..self.cols {
                let s = r * self.cols + c;
                out.push(match self.cells[s] {
                    Cell::Wall => '#',
                    Cell::Cliff(_) => 'C',
                    Cell::Terminal(x) if x > 0.0 => '+',
                    Cell::Terminal(x) if x < 0.0 => '-',
                    Cell::Terminal(_) => 'G',
                    Cell::Free => fill(s),
                });
                out.push(' ');
            }
            out.pop();
            out.push('\n');
        }
        out
    }
}

impl Environment for GridWorld {
    type Action = usize;

    /// `[row, col]`.
    fn observation_dim(&self) -> usize {
        2
    }

    /// Starts at the start cell and reseeds the world's own slip RNG from `rng`.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = self.start;
        self.steps = 0;
        self.done = false;
        let (r, c) = self.coords(self.state);
        vec![r as f64, c as f64]
    }

    /// # Panics
    ///
    /// If `action` is not in `0..4` or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let u: f64 = self.rng.random();
        let mut acc = 0.0;
        let mut dir = action;
        for (d, p) in self.move_distribution(action) {
            acc += p;
            if u < acc {
                dir = d;
                break;
            }
        }
        let (next, reward) = self.land(self.neighbor(self.state, dir));
        self.state = next;
        self.steps += 1;
        let terminated = matches!(self.cells[next], Cell::Terminal(_));
        let truncated = !terminated && self.steps >= self.max_steps;
        self.done = terminated || truncated;
        let (r, c) = self.coords(next);
        Step {
            observation: vec![r as f64, c as f64],
            reward,
            terminated,
            truncated,
        }
    }
}

impl DiscreteActions for GridWorld {
    fn num_actions(&self) -> usize {
        4
    }
}

impl DiscreteStates for GridWorld {
    fn num_states(&self) -> usize {
        self.rows * self.cols
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::mdp::{policy_iteration, value_iteration};

    #[test]
    fn russell_norvig_values_match_aima() {
        // AIMA Fig. 17.3: utilities with R = −0.04, γ = 1.
        let g = GridWorld::russell_norvig();
        let sol = value_iteration(&g.to_mdp(), 1.0, 1e-10, 10_000);
        let expected = [
            ((0, 0), 0.812),
            ((0, 1), 0.868),
            ((0, 2), 0.918),
            ((1, 0), 0.762),
            ((1, 2), 0.660),
            ((2, 0), 0.705),
            ((2, 1), 0.655),
            ((2, 2), 0.611),
            ((2, 3), 0.388),
        ];
        for ((r, c), v) in expected {
            let got = sol.values[r * 4 + c];
            assert!((got - v).abs() < 1e-3, "V({r}, {c}) = {got}, expected {v}");
        }
        // The famous detour: from (1, 2) go up and around rather than toward −1.
        assert_eq!(sol.policy[4 + 2], UP);
        assert_eq!(sol.policy[2 * 4 + 3], LEFT);
    }

    #[test]
    fn policy_iteration_agrees_with_value_iteration() {
        let mdp = GridWorld::russell_norvig().to_mdp();
        let vi = value_iteration(&mdp, 0.99, 1e-12, 10_000);
        let pi = policy_iteration(&mdp, 0.99, 1e-12, 10_000);
        assert_eq!(vi.policy, pi.policy);
        for (a, b) in vi.values.iter().zip(&pi.values) {
            assert!((a - b).abs() < 1e-8);
        }
    }

    #[test]
    fn dyna_maze_shortest_path_is_14_steps() {
        let mut g = GridWorld::dyna_maze();
        let sol = value_iteration(&g.to_mdp(), 0.95, 1e-12, 10_000);
        let mut rng = StdRng::seed_from_u64(0);
        let (path, ret) = crate::tabular::rollout(&mut g, &sol.policy, &mut rng);
        assert_eq!(path.len() - 1, 14);
        assert!((ret - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cliff_sends_agent_back_to_start() {
        let mut g = GridWorld::cliff_walking();
        let mut rng = StdRng::seed_from_u64(0);
        g.reset(&mut rng);
        let s = g.step(RIGHT);
        assert!((s.reward + 100.0).abs() < 1e-12);
        assert!(!s.done());
        assert_eq!(g.state(), g.start());
    }

    #[test]
    fn walls_and_edges_block_moves() {
        let g = GridWorld::russell_norvig();
        assert_eq!(g.neighbor(4, RIGHT), 4); // (1, 0) → wall at (1, 1)
        assert_eq!(g.neighbor(0, UP), 0);
        assert_eq!(g.neighbor(0, LEFT), 0);
    }

    #[test]
    fn sampled_slip_frequencies_match_model() {
        let mut g = GridWorld::russell_norvig();
        let mut rng = StdRng::seed_from_u64(3);
        let (mut up, n) = (0usize, 20_000usize);
        for _ in 0..n {
            g.reset(&mut rng);
            g.step(UP); // from (2, 0): up → (1, 0); slips → (2, 1) or stay
            up += usize::from(g.state() == 4);
        }
        let frac = up as f64 / n as f64;
        assert!((frac - 0.8).abs() < 0.01, "fraction moving up = {frac}");
    }
}
