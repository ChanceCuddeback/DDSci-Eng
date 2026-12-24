use nalgebra::{SMatrix, SVector};

use super::{
    Task,
    number::{jacobian, varying},
    sets::Set,
};
use crate::{
    Policy,
    real::{Real, all_finite, real, symmetric},
};

/// Where a plan leads, and how to get back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub(super) struct Track<S, const N: usize, const M: usize, const H: usize> {
    /// The inputs of all steps.
    pub inputs: SMatrix<S, M, H>,
    /// The state before each step, and the one after the last.
    pub states: SMatrix<S, N, H>,
    pub end: SVector<S, N>,
    /// How much to add to each input for each unit that the state is off.
    pub gains: SVector<SMatrix<S, M, N>, H>,
}

impl<S: Real, const N: usize, const M: usize, const H: usize> Track<S, N, M, H> {
    pub fn blank() -> Self {
        Self {
            inputs: SMatrix::zeros(),
            states: SMatrix::zeros(),
            end: SVector::zeros(),
            gains: SVector::repeat(SMatrix::zeros()),
        }
    }

    /// The states that some inputs lead to. There are no gains yet.
    pub fn new<P: Task<S, N, M, C>, const C: usize>(
        task: &P,
        from: &SVector<S, N>,
        inputs: SMatrix<S, M, H>,
    ) -> Self {
        let mut track = Self {
            inputs,
            end: *from,
            ..Self::blank()
        };
        for k in 0..H {
            track.states.set_column(k, &track.end);
            track.end = task.next(&track.end, &inputs.column(k).into_owned());
        }
        track
    }

    /// Finds the gains that are best if errors count as much as `weights` says for the state and for the
    /// input. (This is known as a time-varying LQR.)
    ///
    /// It takes the last step to go on for as long as the whole plan. Otherwise there would be almost no
    /// gain at the end, since nothing seems to come after it. But if the next plan is late, that is just
    /// where it is needed.
    pub fn stabilize<P: Task<S, N, M, C>, const C: usize>(
        &mut self,
        task: &P,
        (state, input): &(SVector<S, N>, SVector<S, M>),
    ) {
        let (q, r) = (
            SMatrix::from_diagonal(state),
            SMatrix::<S, M, M>::from_diagonal(input),
        );
        let mut later = q;
        for k in (0..H).rev() {
            let (x, u) = (
                self.states.column(k).into_owned(),
                self.inputs.column(k).into_owned(),
            );
            let a = jacobian(&task.next(&varying(&x), &u.map(Into::into)));
            let b = jacobian(&task.next(&x.map(Into::into), &varying(&u)));
            for _ in 0..if k + 1 == H { H + 1 } else { 1 } {
                let push = b.transpose() * later;
                let gain = (r + push * b)
                    .cholesky()
                    .map(|root| -root.solve(&(push * a)))
                    .filter(all_finite)
                    // Without one, it is just the plan.
                    .unwrap_or_else(SMatrix::zeros);
                self.gains[k] = gain;
                let closed = a + b * gain;
                later = q
                    + gain.transpose() * r * gain
                    + symmetric(closed.transpose() * later * closed);
            }
        }
    }

    /// What to do in a state during step `k`, when `part` of that step is over. It may be more than is
    /// allowed. `None` after the end.
    pub fn command(&self, state: &SVector<S, N>, k: usize, part: S) -> Option<SVector<S, M>> {
        if k >= H {
            return None;
        }
        let here = self.states.column(k).into_owned();
        let next = if k + 1 < H {
            self.states.column(k + 1).into_owned()
        } else {
            self.end
        };
        let planned = here + (next - here) * part;
        Some(self.inputs.column(k) + self.gains[k] * (state - planned))
    }
}

/// A plan that a fast loop can follow while the next one is still in the making.
///
/// It says more than what to do in each step: it also corrects the input for how far the state is from
/// where the plan expected it. Something unstable needs that. With the planned inputs alone, a pendulum
/// that is off by 1° falls over within a second.
///
/// Get one from [`Mpc::plan`](crate::optimize::Mpc::plan). Each [`command`](Policy::command) is
/// [allowed](Task::allowed), but [other limits](Task::excess) are up to the plan.
///
/// `age` counts from the moment that the plan starts, which is when the state was measured. It takes
/// some time until a plan is ready, so its first steps are often never used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<S, P, const N: usize, const M: usize, const H: usize, const C: usize = 0> {
    pub(super) task: P,
    /// How long a step is, in seconds.
    pub(super) step: S,
    pub(super) track: Track<S, N, M, H>,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Plan<S, P, N, M, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    /// The planned inputs, one column for each step.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.track.inputs
    }

    /// The state that it expects before each step, one column for each.
    pub const fn states(&self) -> &SMatrix<S, N, H> {
        &self.track.states
    }

    /// How long it is good for, in seconds from its start.
    pub fn seconds(&self) -> S {
        self.step * real(H as f64)
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Policy
    for Plan<S, P, N, M, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    type Scalar = S;
    type State = SVector<S, N>;
    type Command = SVector<S, M>;

    fn command(&self, state: &SVector<S, N>, age: S) -> Option<SVector<S, M>> {
        if !(all_finite(state) && age >= S::zero()) {
            return None;
        }
        let steps = age / self.step;
        let k = steps.to_usize()?;
        let mut command = self.track.command(state, k, steps - real(k as f64))?;
        // A limit would turn NaN into some number.
        if !all_finite(&command) {
            return None;
        }
        self.task.allowed().project(&mut command);
        Some(command)
    }
}
