use crate::{LimitError, PlannedTest, TestId};
use std::fmt;

/// One scalar in a shader result or expectation.
/// Float equality is numeric: positive and negative zero are equal; NaN never is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarValue {
    /// A WGSL `bool`.
    Bool(bool),
    /// A WGSL `i32`.
    I32(i32),
    /// A WGSL `u32`.
    U32(u32),
    /// A WGSL `f32`, preserving the returned floating-point bits.
    F32(f32),
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}i"),
            Self::U32(v) => write!(f, "{v}u"),
            Self::F32(v) => write!(f, "{v:?}f"),
        }
    }
}

/// Dimensions of a returned or expected value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueShape {
    /// A single component.
    Scalar,
    /// A vector with the given number of components (2–4).
    Vector(usize),
    /// A matrix with 2–4 columns and 2–4 rows.
    Matrix {
        /// Number of column vectors.
        columns: usize,
        /// Number of components in each column.
        rows: usize,
    },
    /// A fixed-size array of scalars with the given length (at least 1).
    Array(usize),
}

impl ValueShape {
    /// Converts a zero-based index in [`Value::components`] to a position
    /// within a value of this shape: the scalar itself, a vector or array index,
    /// or a matrix column and row. Matrix components are counted one column at a time.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not less than the shape's number of components.
    ///
    /// ```
    /// use niffer::{Component, ValueShape};
    ///
    /// let shape = ValueShape::Matrix { columns: 2, rows: 3 };
    /// assert_eq!(shape.component(4), Component::Matrix { column: 1, row: 1 });
    /// ```
    pub fn component(&self, index: usize) -> Component {
        assert!(
            index < crate::expectation::component_count(self),
            "component index {index} is out of range for {self:?}"
        );
        match *self {
            Self::Scalar => Component::Scalar,
            Self::Vector(_) => Component::Vector(index),
            Self::Matrix { rows, .. } => Component::Matrix {
                column: index / rows,
                row: index % rows,
            },
            Self::Array(_) => Component::Array(index),
        }
    }
}

/// A complete shader result or expectation.
///
/// ```
/// use niffer::{ScalarValue, Value, ValueShape};
///
/// let expected = Value {
///     shape: ValueShape::Vector(2),
///     components: vec![ScalarValue::U32(4), ScalarValue::U32(3)],
/// };
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// Scalar, vector, matrix, or array dimensions.
    pub shape: ValueShape,
    /// Scalars in vector or array order, or matrix column-major order.
    /// The count must match `shape`, and all components must have the same type.
    pub components: Vec<ScalarValue>,
}

/// Position of a mismatch within a returned value. All indices start at zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Component {
    /// The entire scalar result.
    Scalar,
    /// A vector component at the given index.
    Vector(usize),
    /// A matrix element at the given column and row.
    Matrix {
        /// Column index.
        column: usize,
        /// Row index within the column.
        row: usize,
    },
    /// An array element at the given index.
    Array(usize),
}

/// One component that did not match the expectation on one lane.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    /// Workgroup coordinates in the test dispatch, in X, Y, Z order.
    pub workgroup: [u32; 3],
    /// Zero-based local invocation index.
    pub lane: u32,
    /// Zero-based index of the mismatched value in [`Value::components`].
    /// Matrix elements are counted one column at a time. Pass this index to
    /// [`ValueShape::component`] on the expected value's shape to get its position.
    pub index: usize,
    /// Value returned by the shader.
    pub actual: ScalarValue,
    /// Value required by `@expects`.
    pub expected: ScalarValue,
}

/// Why a test was skipped without counting as a failure or error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// The test was excluded by the selection passed to the runner.
    Filtered,
    /// An optional test configuration needs more GPU resources than the device
    /// supports. The enclosed error describes the limit that was exceeded.
    DeviceLimit(LimitError),
    /// A required GPU feature is not enabled on the device. The string names
    /// the feature, such as `SUBGROUP`.
    MissingFeature(String),
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Filtered => f.write_str("filtered out"),
            Self::DeviceLimit(error) => error.fmt(f),
            Self::MissingFeature(feature) => {
                write!(f, "device does not support {feature}")
            }
        }
    }
}

/// Whether a test passed, failed, errored, or was skipped at one configuration.
/// A lane is one GPU invocation of the test function.
#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    /// Every component on every lane matched the expectation.
    Passed {
        /// Returned values in workgroup and lane order.
        actual: Vec<Value>,
    },
    /// The test ran and at least one component differed from the expectation.
    Failed {
        /// Returned values in workgroup and lane order, including successful lanes.
        actual: Vec<Value>,
        /// Every mismatched component, ordered by workgroup, lane and component.
        failures: Vec<Failure>,
    },
    /// The test could not be completed or its results could not be read.
    Errored {
        /// Explanation of the setup, execution, or result-reading error.
        diagnostic: String,
    },
    /// The test was not run, and this is not an error.
    Skipped(SkipReason),
}

/// The result of one test function with one execution configuration.
#[derive(Clone, Debug)]
pub struct TestOutcome {
    /// Workgroup counts along X, Y and Z for the test dispatch.
    pub dispatch: [u32; 3],
    /// Source function and execution configuration.
    pub id: TestId,
    /// Expected return value, shared by all lanes.
    pub expected: Value,
    /// Whether the test passed, failed, errored, or was skipped.
    pub status: Status,
}
impl TestOutcome {
    /// Whether the test ran and every component on every lane matched.
    pub fn passed(&self) -> bool {
        matches!(self.status, Status::Passed { .. })
    }
    /// Returned values in workgroup order (X varies fastest, then Y, then Z),
    /// with consecutive local lanes within each workgroup.
    /// Returns `None` for an errored or skipped test.
    pub fn actual(&self) -> Option<&[Value]> {
        match &self.status {
            Status::Passed { actual } | Status::Failed { actual, .. } => Some(actual),
            Status::Errored { .. } | Status::Skipped(_) => None,
        }
    }
    /// Mismatched components, ordered by workgroup, lane and component. Empty
    /// unless the status is [`Status::Failed`].
    pub fn failures(&self) -> &[Failure] {
        match &self.status {
            Status::Failed { failures, .. } => failures,
            _ => &[],
        }
    }
}

/// One outcome for every test in a plan, in plan order.
///
/// A function tested with several configurations has a separate outcome for
/// each. Counts refer to these outcomes.
/// See [`crate::Runner::run`] for an example of handling failures.
#[derive(Clone, Debug, Default)]
pub struct TestReport {
    /// Outcomes in plan order.
    pub outcomes: Vec<TestOutcome>,
}
impl TestReport {
    /// Number of test/configuration pairs that ran with no mismatches.
    pub fn passed(&self) -> usize {
        self.count(|status| matches!(status, Status::Passed { .. }))
    }
    /// Number of test/configuration pairs with at least one mismatch.
    pub fn failed(&self) -> usize {
        self.count(|status| matches!(status, Status::Failed { .. }))
    }
    /// Number of test/configuration pairs with setup, execution, or result-reading errors.
    pub fn errored(&self) -> usize {
        self.count(|status| matches!(status, Status::Errored { .. }))
    }
    /// Number of test/configuration pairs that were skipped for any reason.
    pub fn skipped(&self) -> usize {
        self.count(|status| matches!(status, Status::Skipped(_)))
    }
    /// Whether every outcome is passed or skipped. This is also true for an
    /// empty report.
    pub fn is_success(&self) -> bool {
        self.failed() == 0 && self.errored() == 0
    }

    fn count(&self, matches: impl Fn(&Status) -> bool) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| matches(&outcome.status))
            .count()
    }
}

/// Pairs `status` with the identity and expectation of `test`.
pub(crate) fn outcome(test: &PlannedTest, status: Status) -> TestOutcome {
    TestOutcome {
        id: test.id.clone(),
        dispatch: test.dispatch(),
        expected: test.expected.clone(),
        status,
    }
}

/// Compares GPU result words with the test expectation, preserving every mismatch.
/// Panics if the readback length does not match the planned result size.
pub(crate) fn evaluate(test: &PlannedTest, slots: &[u32]) -> Status {
    assert_eq!(
        slots.len(),
        test.slots(),
        "readback size must match the compiled plan"
    );
    let mut actual = Vec::new();
    let mut failures = Vec::new();
    for (invocation, words) in slots
        .chunks_exact(test.expected.components.len())
        .enumerate()
    {
        let mut components = Vec::new();
        for (index, (&word, &expected)) in words.iter().zip(&test.expected.components).enumerate() {
            let value = match expected {
                ScalarValue::Bool(_) => ScalarValue::Bool(word != 0),
                ScalarValue::I32(_) => ScalarValue::I32(word as i32),
                ScalarValue::U32(_) => ScalarValue::U32(word),
                ScalarValue::F32(_) => ScalarValue::F32(f32::from_bits(word)),
            };
            components.push(value);
            if value != expected {
                let [x, y, _] = test.dispatch();
                let group = invocation as u32 / test.workgroup_size();
                failures.push(Failure {
                    workgroup: [group % x, group / x % y, group / x / y],
                    lane: invocation as u32 % test.workgroup_size(),
                    index,
                    actual: value,
                    expected,
                });
            }
        }
        actual.push(Value {
            shape: test.expected.shape.clone(),
            components,
        });
    }
    if failures.is_empty() {
        Status::Passed { actual }
    } else {
        Status::Failed { actual, failures }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, TestInput, compile};
    use wesl::resolver::VirtualResolver;

    #[test]
    fn float_comparison_is_numeric_and_preserves_actual_bits() {
        let mut resolver = VirtualResolver::new();
        resolver.add_module(
            "package::test".parse().unwrap(),
            "@expects(vec3f(0.0, 1.0, 0.0)) fn test_values() -> vec3f { return vec3f(); }".into(),
        );
        let plan = compile(
            &TestInput {
                resolver: &resolver,
                modules: vec!["package::test".parse().unwrap()],
            },
            &CompileOptions::default(),
        )
        .unwrap()
        .plans
        .remove(0)
        .1;
        let status = evaluate(
            &plan.tests()[0],
            &[(-0.0f32).to_bits(), 1.5f32.to_bits(), f32::NAN.to_bits()],
        );
        let Status::Failed { actual, failures } = status else {
            panic!("expected a failure, got {status:?}");
        };
        assert_eq!(failures.len(), 2);
        let shape = &plan.tests()[0].expected().shape;
        assert_eq!(shape.component(failures[0].index), Component::Vector(1));
        assert_eq!(failures[0].actual, ScalarValue::F32(1.5));
        assert!(matches!(failures[1].actual, ScalarValue::F32(v) if v.is_nan()));
        assert!(
            matches!(actual[0].components[0], ScalarValue::F32(v) if v.to_bits() == (-0.0f32).to_bits())
        );
    }
}
