/// One of two things, such as a reading from one of two sensors.
///
/// Nest it for more than two. A pair of sensor models takes readings in
/// this form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "postcard-schema", derive(postcard_schema::Schema))]
pub enum Either<A, B> {
    /// From the first one.
    First(A),
    /// From the second one.
    Second(B),
}
