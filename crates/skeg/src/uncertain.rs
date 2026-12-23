/// A value and how uncertain it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "postcard-schema", derive(postcard_schema::Schema))]
pub struct Uncertain<T> {
    /// The most likely value.
    pub value: T,
    /// Its standard deviation, in the same unit.
    pub sigma: T,
}
