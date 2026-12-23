//! Binary-coded genetic algorithm (Sec. 10.2, Figs. 10.6–10.7).
//!
//! Each individual encodes every parameter as a fixed-width binary number
//! scaled to the parameter's bounds (`00…0` is the lower bound, `11…1` the
//! upper), concatenated into one bit string. Each generation is ranked by cost;
//! the next is built from
//!
//! * **elitism**: the best few individuals pass on unchanged;
//! * **replication**: a selected individual passes on unchanged;
//! * **crossover**: two selected individuals swap the tails of their bit strings
//!   after a random cut, giving two children;
//! * **mutation**: a selected individual has bits flipped at random.
//!
//! Selection is by rank: the individual ranked `i` of `N` (best first) is picked
//! with probability proportional to `N − i`, so failures with infinite or NaN
//! cost never break the weighting. Costs of unchanged individuals are carried
//! over, not recomputed, so the cost function is called only for new ones.

use rand::{Rng, RngExt};
use skeg_lab_core::{Error, Result};

/// Genetic algorithm settings.
#[derive(Clone, Debug, PartialEq)]
pub struct GaOptions {
    /// Individuals per generation.
    pub population: usize,
    /// Generations evolved after the random initial one.
    pub generations: usize,
    /// Bits per parameter (at most 32).
    pub bits: u32,
    /// Best individuals copied unchanged into the next generation.
    pub elites: usize,
    /// Relative rate of replication.
    pub p_replication: f64,
    /// Relative rate of crossover.
    pub p_crossover: f64,
    /// Relative rate of mutation.
    pub p_mutation: f64,
    /// Probability that each bit flips when an individual is mutated.
    pub bit_flip: f64,
    /// Read each parameter's bits as a reflected Gray code, so neighboring
    /// values differ in one bit and small steps stay one mutation away (plain
    /// binary needs every bit to change between `011…1` and `100…0`).
    pub gray: bool,
}

impl Default for GaOptions {
    /// 25 individuals over 10 generations, as in the book's PID example
    /// (Code 10.2), with the operation rates of Fig. 10.9: replication 10%,
    /// crossover 70%, mutation 20%.
    fn default() -> Self {
        Self {
            population: 25,
            generations: 10,
            bits: 16,
            elites: 1,
            p_replication: 0.1,
            p_crossover: 0.7,
            p_mutation: 0.2,
            bit_flip: 0.1,
            gray: true,
        }
    }
}

/// One generation, sorted by cost (best first).
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    /// Decoded parameters of each individual.
    pub params: Vec<Vec<f64>>,
    /// Cost of each individual; failures are `+∞`.
    pub costs: Vec<f64>,
}

impl Generation {
    /// Best (lowest-cost) parameters and their cost.
    pub fn best(&self) -> (&[f64], f64) {
        (&self.params[0], self.costs[0])
    }
}

/// Every generation of a [`genetic_algorithm`] run, the initial one first.
#[derive(Clone, Debug, PartialEq)]
pub struct GaResult {
    /// `generations + 1` populations.
    pub generations: Vec<Generation>,
    /// Number of cost-function calls.
    pub evaluations: usize,
}

impl GaResult {
    /// Best parameters and cost over the whole run (elitism keeps it in the
    /// last generation when `elites ≥ 1`).
    pub fn best(&self) -> (&[f64], f64) {
        self.generations
            .iter()
            .map(Generation::best)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((&[], f64::INFINITY))
    }
}

#[derive(Clone)]
struct Individual {
    genes: Vec<bool>,
    cost: f64,
}

/// Minimize `cost` over the box `bounds` (one `(low, high)` per parameter).
///
/// # Errors
///
/// [`Error::InvalidArgument`] for an empty population or bounds, `bits` outside
/// `1..=32`, more elites than individuals, a bound with `low > high`, or
/// operation rates that are negative or all zero.
pub fn genetic_algorithm<F, R>(
    mut cost: F,
    bounds: &[(f64, f64)],
    opts: &GaOptions,
    rng: &mut R,
) -> Result<GaResult>
where
    F: FnMut(&[f64]) -> f64,
    R: Rng + ?Sized,
{
    validate(bounds, opts)?;
    let n_bits = bounds.len() * opts.bits as usize;
    let mut evaluations = 0;
    let mut evaluate = |genes: Vec<bool>| {
        evaluations += 1;
        let c = cost(&decode(&genes, bounds, opts.bits, opts.gray));
        Individual {
            genes,
            cost: if c.is_nan() { f64::INFINITY } else { c },
        }
    };

    let mut pop: Vec<Individual> = (0..opts.population)
        .map(|_| evaluate((0..n_bits).map(|_| rng.random_bool(0.5)).collect()))
        .collect();
    sort(&mut pop);
    let mut history = vec![snapshot(&pop, bounds, opts)];

    let weights = rank_weights(opts.population);
    let total_rate = opts.p_replication + opts.p_crossover + opts.p_mutation;
    for _ in 0..opts.generations {
        let mut next: Vec<Individual> = pop[..opts.elites].to_vec();
        while next.len() < opts.population {
            let op = rng.random::<f64>() * total_rate;
            if op < opts.p_replication {
                next.push(pop[select(&weights, rng)].clone());
            } else if op < opts.p_replication + opts.p_crossover {
                let (a, b) = (select(&weights, rng), select(&weights, rng));
                // Cut strictly inside the string (a 1-bit string swaps nothing).
                let cut = rng.random_range(1..n_bits.max(2)).min(n_bits);
                let mut child_a = pop[a].genes.clone();
                let mut child_b = pop[b].genes.clone();
                child_a[cut..].copy_from_slice(&pop[b].genes[cut..]);
                child_b[cut..].copy_from_slice(&pop[a].genes[cut..]);
                next.push(evaluate(child_a));
                if next.len() < opts.population {
                    next.push(evaluate(child_b));
                }
            } else {
                let mut genes = pop[select(&weights, rng)].genes.clone();
                for g in &mut genes {
                    if rng.random_bool(opts.bit_flip) {
                        *g = !*g;
                    }
                }
                next.push(evaluate(genes));
            }
        }
        sort(&mut next);
        pop = next;
        history.push(snapshot(&pop, bounds, opts));
    }
    Ok(GaResult {
        generations: history,
        evaluations,
    })
}

fn validate(bounds: &[(f64, f64)], opts: &GaOptions) -> Result<()> {
    let rates = [opts.p_replication, opts.p_crossover, opts.p_mutation];
    let problem = if bounds.is_empty() || opts.population == 0 {
        Some("need at least one parameter and one individual".to_owned())
    } else if !(1..=32).contains(&opts.bits) {
        Some(format!("bits must be in 1..=32, got {}", opts.bits))
    } else if opts.elites > opts.population {
        Some(format!(
            "{} elites exceed the population of {}",
            opts.elites, opts.population
        ))
    } else if bounds
        .iter()
        .any(|(lo, hi)| lo.partial_cmp(hi).is_none_or(std::cmp::Ordering::is_gt))
    {
        Some("each bound needs low ≤ high".to_owned())
    } else if rates.iter().any(|&p| p.is_nan() || p < 0.0) || rates.iter().sum::<f64>() <= 0.0 {
        Some("operation rates must be nonnegative and not all zero".to_owned())
    } else if !(0.0..=1.0).contains(&opts.bit_flip) {
        Some(format!(
            "bit_flip must be a probability, got {}",
            opts.bit_flip
        ))
    } else {
        None
    };
    problem.map_or(Ok(()), |p| {
        Err(Error::InvalidArgument(format!("genetic_algorithm: {p}")))
    })
}

/// Decode a bit string (most significant bit first per parameter) to values,
/// reading each parameter as a Gray code when `gray` is set.
fn decode(genes: &[bool], bounds: &[(f64, f64)], bits: u32, gray: bool) -> Vec<f64> {
    let max = f64::from(u32::MAX >> (32 - bits));
    genes
        .chunks(bits as usize)
        .zip(bounds)
        .map(|(chunk, &(lo, hi))| {
            let mut v = chunk
                .iter()
                .fold(0_u32, |acc, &b| (acc << 1) | u32::from(b));
            if gray {
                let mut shift = v >> 1;
                while shift != 0 {
                    v ^= shift;
                    shift >>= 1;
                }
            }
            lo + (hi - lo) * f64::from(v) / max
        })
        .collect()
}

fn sort(pop: &mut [Individual]) {
    pop.sort_by(|a, b| a.cost.total_cmp(&b.cost));
}

fn snapshot(pop: &[Individual], bounds: &[(f64, f64)], opts: &GaOptions) -> Generation {
    Generation {
        params: pop
            .iter()
            .map(|i| decode(&i.genes, bounds, opts.bits, opts.gray))
            .collect(),
        costs: pop.iter().map(|i| i.cost).collect(),
    }
}

/// Cumulative rank weights `N, N−1, …, 1`.
fn rank_weights(n: usize) -> Vec<f64> {
    #[expect(clippy::cast_precision_loss, reason = "populations are small")]
    (0..n)
        .scan(0.0, |acc, i| {
            *acc += (n - i) as f64;
            Some(*acc)
        })
        .collect()
}

/// Index drawn with probability proportional to its rank weight.
fn select<R: Rng + ?Sized>(cumulative: &[f64], rng: &mut R) -> usize {
    let total = cumulative.last().copied().unwrap_or(0.0);
    let r = rng.random::<f64>() * total;
    cumulative
        .partition_point(|&c| c <= r)
        .min(cumulative.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn decodes_bounds_at_all_zeros_and_all_ones() {
        let bounds = [(-1.0, 3.0), (10.0, 20.0)];
        let mut genes = vec![false; 8];
        genes[4..].fill(true);
        let v = decode(&genes, &bounds, 4, false);
        assert!((v[0] + 1.0).abs() < 1e-15 && (v[1] - 20.0).abs() < 1e-15);
        let genes = [false, true, false, true];
        let v = decode(&genes, &[(0.0, 15.0)], 4, false);
        assert!((v[0] - 5.0).abs() < 1e-15);
    }

    #[test]
    fn decodes_gray_code() {
        // 5 = 0101 in binary is 0111 in reflected Gray code; neighbors 4 (0110)
        // and 6 (0101) are one bit away.
        for (genes, want) in [
            ([false, true, true, true], 5.0),
            ([false, true, true, false], 4.0),
            ([false, true, false, true], 6.0),
        ] {
            let v = decode(&genes, &[(0.0, 15.0)], 4, true);
            assert!((v[0] - want).abs() < 1e-15, "{genes:?} -> {}", v[0]);
        }
    }

    #[test]
    fn rank_selection_favors_the_best() {
        let w = rank_weights(4); // weights 4, 3, 2, 1
        let mut rng = StdRng::seed_from_u64(1);
        let mut counts = [0_u32; 4];
        for _ in 0..100_000 {
            counts[select(&w, &mut rng)] += 1;
        }
        for (i, &c) in counts.iter().enumerate() {
            let want = f64::from(4 - u32::try_from(i).unwrap()) / 10.0;
            assert!((f64::from(c) / 1e5 - want).abs() < 0.01, "rank {i}: {c}");
        }
    }

    #[test]
    fn minimizes_a_shifted_sphere() {
        let bounds = [(-5.0, 5.0); 3];
        let target = [1.0, -2.0, 0.5];
        let opts = GaOptions {
            population: 40,
            generations: 60,
            ..GaOptions::default()
        };
        let mut rng = StdRng::seed_from_u64(7);
        let res = genetic_algorithm(
            |x| x.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum(),
            &bounds,
            &opts,
            &mut rng,
        )
        .unwrap();
        let (best, cost) = res.best();
        assert!(cost < 0.05, "cost {cost} at {best:?}");
        assert_eq!(res.generations.len(), 61);
        // Elitism: the best cost never gets worse.
        let bests: Vec<f64> = res.generations.iter().map(|g| g.costs[0]).collect();
        assert!(bests.windows(2).all(|w| w[1] <= w[0]));
    }

    #[test]
    fn failed_evaluations_rank_last() {
        let opts = GaOptions {
            population: 10,
            generations: 3,
            ..GaOptions::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        let res = genetic_algorithm(
            |x| if x[0] > 0.5 { f64::NAN } else { x[0] },
            &[(0.0, 1.0)],
            &opts,
            &mut rng,
        )
        .unwrap();
        for g in &res.generations {
            assert!(g.costs.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()));
            assert!(g.costs[0] <= 0.5);
        }
    }

    #[test]
    fn rejects_bad_options() {
        let mut rng = StdRng::seed_from_u64(0);
        let bad = GaOptions {
            bits: 0,
            ..GaOptions::default()
        };
        assert!(genetic_algorithm(|_| 0.0, &[(0.0, 1.0)], &bad, &mut rng).is_err());
        assert!(
            genetic_algorithm(|_| 0.0, &[(1.0, 0.0)], &GaOptions::default(), &mut rng).is_err()
        );
    }
}
