use super::{PlannedTest, TestId};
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
    /// Zero-based local invocation index.
    pub lane: u32,
    /// Position within the scalar, vector, matrix, or array result.
    pub component: Component,
    /// Value returned by the shader.
    pub actual: ScalarValue,
    /// Value required by `@expects`.
    pub expected: ScalarValue,
}

/// Results from all lanes of one test at one configuration.
#[derive(Clone, Debug)]
pub struct TestOutcome {
    /// Source function and execution configuration.
    pub id: TestId,
    /// Expected return value, shared by all lanes.
    pub expected: Value,
    /// Returned values indexed by lane, including successful lanes.
    pub actual: Vec<Value>,
    /// Every mismatched component, ordered by lane and then component.
    pub failures: Vec<Failure>,
}
impl TestOutcome {
    /// Whether every component on every lane matched the expectation.
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Completed test results, including assertion failures.
///
/// Counts refer to test/configuration pairs, not lanes or components. A report
/// from [`super::RunError::completed`] may contain only part of a plan.
/// See [`super::Runner::run`] for an example of handling failures.
#[derive(Clone, Debug, Default)]
pub struct TestReport {
    /// Completed outcomes in execution order.
    pub outcomes: Vec<TestOutcome>,
}
impl TestReport {
    /// Number of test/configuration pairs with no mismatches.
    pub fn passed(&self) -> usize {
        self.outcomes.iter().filter(|r| r.passed()).count()
    }
    /// Number of test/configuration pairs with at least one mismatch.
    pub fn failed(&self) -> usize {
        self.outcomes.len() - self.passed()
    }
    /// Whether there are no assertion failures. True for an empty report;
    /// this does not imply that every requested test ran.
    pub fn is_success(&self) -> bool {
        self.failed() == 0
    }
}

/// Compares GPU result words with the test expectation, preserving every mismatch.
/// Panics if the readback length does not match the planned result size.
pub(super) fn evaluate(test: &PlannedTest, slots: &[u32]) -> TestOutcome {
    assert_eq!(
        slots.len(),
        test.slots(),
        "readback size must match the compiled plan"
    );
    let mut actual = Vec::new();
    let mut failures = Vec::new();
    for (lane, words) in slots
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
                let component = match test.expected.shape {
                    ValueShape::Scalar => Component::Scalar,
                    ValueShape::Vector(_) => Component::Vector(index),
                    ValueShape::Matrix { rows, .. } => Component::Matrix {
                        column: index / rows,
                        row: index % rows,
                    },
                    ValueShape::Array(_) => Component::Array(index),
                };
                failures.push(Failure {
                    lane: lane as u32,
                    component,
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
    TestOutcome {
        id: test.id.clone(),
        expected: test.expected.clone(),
        actual,
        failures,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CompileOptions, TestInput, compile};
    use super::*;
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
        .unwrap();
        let report = evaluate(
            &plan.tests()[0],
            &[(-0.0f32).to_bits(), 1.5f32.to_bits(), f32::NAN.to_bits()],
        );
        assert_eq!(report.failures.len(), 2);
        assert_eq!(report.failures[0].component, Component::Vector(1));
        assert_eq!(report.failures[0].actual, ScalarValue::F32(1.5));
        assert!(matches!(report.failures[1].actual, ScalarValue::F32(v) if v.is_nan()));
        assert!(
            matches!(report.actual[0].components[0], ScalarValue::F32(v) if v.to_bits() == (-0.0f32).to_bits())
        );
    }
}
