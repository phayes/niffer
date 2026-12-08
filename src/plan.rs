use crate::{UnresolvedOverride, Value};
use std::sync::Arc;

/// Identifies a test function and the configuration used to run it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestId {
    /// Path of the module containing this test, such as `package::arithmetic`.
    pub module: String,
    /// Test function name as written in the source, including `test_`.
    pub function: String,
    /// Label identifying the settings used for this test run, taken from
    /// [`Configuration::name`](crate::Configuration::name).
    pub configuration: String,
}

/// One compiled test at one configuration, available through [`TestPlan::tests`].
/// Use its methods to inspect the expected result, generated shader, and GPU
/// resource requirements before running it.
#[derive(Clone, Debug)]
pub struct PlannedTest {
    pub(crate) id: TestId,
    pub(crate) source_range: std::ops::Range<usize>,
    pub(crate) workgroup_size: u32,
    pub(crate) required: bool,
    pub(crate) workgroup_storage_bytes: u64,
    pub(crate) enable_subgroups: bool,
    pub(crate) expected: Value,
    pub(crate) wgsl: Arc<str>,
    pub(crate) entry_point: String,
    pub(crate) constants: Vec<(String, f64)>,
    // Generated override name that the runner sets to workgroup_size.
    // None for single-invocation tests, whose shader specifies a size of 1.
    pub(crate) lanes_key: Option<String>,
    // Fresh storage buffers for this test and its setup dispatches.
    pub(crate) buffers: Vec<TestBuffer>,
    // Setup dispatches in execution order.
    pub(crate) setup: Vec<Step>,
    // Group 1 bindings paired with indices into `buffers`.
    pub(crate) bindings: Vec<(u32, usize)>,
}

#[derive(Clone, Debug)]
pub(crate) struct TestBuffer {
    pub(crate) words: u32,
    pub(crate) fill: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub(crate) entry_point: String,
    pub(crate) bindings: Vec<(u32, usize)>,
}

impl PlannedTest {
    /// Returns the test module, function name, and configuration label.
    pub fn id(&self) -> &TestId {
        &self.id
    }
    /// Returns the byte range of the function declaration in the original WESL
    /// module named by [`Self::id`].
    pub fn source_range(&self) -> std::ops::Range<usize> {
        self.source_range.clone()
    }
    /// Returns how many GPU lanes execute this test.
    pub fn workgroup_size(&self) -> u32 {
        self.workgroup_size
    }
    /// Returns `true` if the test takes a lane index or a struct of GPU builtin
    /// values and runs as a workgroup (a group of GPU lanes).
    /// Returns `false` for a test with no arguments, which runs on one lane.
    /// A workgroup test still returns `true` when its configured size is one.
    pub fn is_workgroup(&self) -> bool {
        self.lanes_key.is_some()
    }
    /// Returns `true` if exceeding a GPU resource limit checked before execution
    /// should report an error, or `false` if it should skip the test.
    /// See [`Configuration::required`](crate::Configuration::required) for details.
    pub fn is_required(&self) -> bool {
        self.required
    }
    /// Returns the largest shared workgroup memory requirement across this
    /// test and its setup dispatches, after applying override values.
    pub fn workgroup_storage_bytes(&self) -> u64 {
        self.workgroup_storage_bytes
    }
    /// Returns the value every lane must produce to pass.
    pub fn expected(&self) -> &Value {
        &self.expected
    }
    /// Returns the compiled WGSL, including entry points for tests and setup steps.
    ///
    /// Within a plan, tests from the same module share this source across all
    /// configurations. Use [`Self::entry_point`] to select this test.
    ///
    /// Workgroup sizes are supplied separately through a generated `override`
    /// with no default value. The runner sets it to [`Self::workgroup_size`].
    /// This override is not included in [`Self::constants`], so those constants
    /// alone are not enough to run a workgroup test outside the runner.
    pub fn wgsl(&self) -> &str {
        &self.wgsl
    }
    /// Returns this test's compute entry point in [`Self::wgsl`].
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }
    /// Returns override values to use for this test's GPU pipeline, keyed by
    /// linked name or numeric `@id`. Includes configuration values declared
    /// by the shader and this test's `@pipeline_override` values.
    pub fn constants(&self) -> &[(String, f64)] {
        &self.constants
    }
    /// Returns each `@buffer` allocation's size in bytes, in declaration order.
    /// Views share their source allocation and do not add another entry.
    /// Empty for tests without storage buffers.
    pub fn storage_buffer_bytes(&self) -> Vec<u64> {
        self.buffers
            .iter()
            .map(|buffer| u64::from(buffer.words) * 4)
            .collect()
    }
    // Total result words: one 32-bit word per returned component per lane.
    pub(crate) fn slots(&self) -> usize {
        self.workgroup_size as usize * self.expected.components.len()
    }
    // Bytes needed for all lanes' results, with four bytes per component.
    pub(crate) fn result_bytes(&self) -> u64 {
        u64::from(self.workgroup_size) * self.expected.components.len() as u64 * 4
    }
}

/// A collection of compiled tests, with one entry for each test and configuration pair.
/// Create it with [`compile()`](crate::compile()), then inspect or filter the tests
/// before executing them with [`Runner::run`](crate::Runner::run).
/// Creating and inspecting a plan does not require a GPU.
#[derive(Clone, Debug)]
pub struct TestPlan {
    pub(crate) tests: Vec<PlannedTest>,
    pub(crate) modules_without_tests: Vec<String>,
    pub(crate) unresolved_overrides: Vec<UnresolvedOverride>,
}

impl TestPlan {
    /// Keeps only tests for which `predicate` returns `true`, in their original order.
    /// Removed tests will have no results when the plan runs. To include them in the
    /// results as skipped tests, leave them in the plan and select tests with
    /// [`Runner::run_selected`](crate::Runner::run_selected).
    pub fn retain(&mut self, predicate: impl FnMut(&PlannedTest) -> bool) {
        self.tests.retain(predicate);
    }

    /// Returns tests in execution order, with a separate entry for each configuration.
    pub fn tests(&self) -> &[PlannedTest] {
        &self.tests
    }

    /// Returns the paths of modules that had no active `test_` functions when compiled,
    /// in the order supplied in the input. This can happen when `@if` flags disable tests.
    /// The list is empty unless
    /// [`CompileOptions::allow_modules_without_tests`](crate::CompileOptions::allow_modules_without_tests)
    /// is enabled. Removing tests with [`Self::retain`] does not update this list.
    pub fn modules_without_tests(&self) -> &[String] {
        &self.modules_without_tests
    }

    /// Returns configured references with no matching declaration in any test
    /// module or its imports, along with the reason each failed to match.
    /// Each reference appears once, in the order first configured.
    ///
    /// This list is empty unless
    /// [`CompileOptions::allow_unresolved_overrides`](crate::CompileOptions::allow_unresolved_overrides)
    /// was enabled. It describes compilation results; filtering tests with
    /// [`Self::retain`] does not change it.
    pub fn unresolved_overrides(&self) -> &[UnresolvedOverride] {
        &self.unresolved_overrides
    }
}
