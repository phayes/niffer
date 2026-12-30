use crate::{
    Value,
    texture::{TestSampler, TestTexture},
};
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

/// Controls how Metal evaluates floating-point expressions in a test and its
/// setup steps. Other GPU backends ignore `@metal_math` and still run the test.
///
/// Before macOS 15 or iOS 18, both settings disable fast math and behave alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalMath {
    /// Metal may reorder and combine operations for speed, which can change results.
    Relaxed,
    /// Metal preserves the order of operations and uses precise math functions.
    /// It can still combine a multiply and an add, rounding only once.
    Strict,
}

impl MetalMath {
    // Parses the setting in `@metal_math(strict)` or `@metal_math(relaxed)`.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "relaxed" => Some(Self::Relaxed),
            "strict" => Some(Self::Strict),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Strict => "strict",
        }
    }
}

/// One compiled test at one configuration, available through [`TestPlan::tests`].
/// Use its methods to inspect the expected result, generated shader, and GPU
/// resource requirements before running it.
#[derive(Clone, Debug)]
pub struct PlannedTest {
    pub(crate) id: TestId,
    pub(crate) source_range: std::ops::Range<usize>,
    pub(crate) workgroup_size: u32,
    pub(crate) dispatch: [u32; 3],
    pub(crate) result_words: u32,
    pub(crate) required: bool,
    pub(crate) workgroup_storage_bytes: u64,
    pub(crate) enable_subgroups: bool,
    // Without `@metal_math`, the test inherits the runner's setting.
    pub(crate) metal_math: Option<MetalMath>,
    pub(crate) expected: Value,
    pub(crate) wgsl: Arc<str>,
    pub(crate) entry_point: String,
    pub(crate) constants: Vec<(String, f64)>,
    // Generated override name that the runner sets to workgroup_size.
    // None for tests without arguments, whose shader specifies a size of 1.
    pub(crate) lanes_key: Option<String>,
    // Fresh storage buffers for this test and its setup dispatches.
    pub(crate) buffers: Vec<TestBuffer>,
    // Setup dispatches in execution order.
    pub(crate) setup: Vec<Step>,
    // Textures start at zero before the first setup step of each run.
    pub(crate) textures: Vec<TestTexture>,
    pub(crate) samplers: Vec<TestSampler>,
    // Group 1 binding numbers and resources used by the test entry point.
    // Each setup step has its own list.
    pub(crate) bindings: Vec<(u32, Resource)>,
}

// Selects an entry in `PlannedTest` by resource type and zero-based index.
// Two bindings with the same `Resource` share the same GPU object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Resource {
    Buffer(usize),
    Texture(usize),
    Sampler(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct TestBuffer {
    pub(crate) words: u32,
    pub(crate) init: BufferInit,
}

#[derive(Clone, Debug)]
pub(crate) enum BufferInit {
    Fill(u32),
    Data(Arc<[u32]>),
}

#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub(crate) dispatch: [u32; 3],
    pub(crate) entry_point: String,
    pub(crate) bindings: Vec<(u32, Resource)>,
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
    /// Workgroup counts along X, Y and Z for the test itself.
    pub fn dispatch(&self) -> [u32; 3] {
        self.dispatch
    }
    /// Workgroup counts for each setup step in execution order.
    pub fn setup_dispatches(&self) -> impl ExactSizeIterator<Item = [u32; 3]> + '_ {
        self.setup.iter().map(|step| step.dispatch)
    }
    /// Returns how many GPU lanes execute in each workgroup.
    pub fn workgroup_size(&self) -> u32 {
        self.workgroup_size
    }
    /// Returns `true` for tests with arguments, run at the configured workgroup sizes.
    /// A test with no arguments runs one lane per workgroup.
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
    /// Returns the test's `@metal_math` setting, which also applies to setup steps.
    /// `None` means the test uses the suite default set by
    /// [`Runner::with_metal_strict_math`](crate::Runner::with_metal_strict_math).
    pub fn metal_math(&self) -> Option<MetalMath> {
        self.metal_math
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
    /// Supply this override in addition to [`Self::constants`] when running a
    /// workgroup test outside the runner.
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
    /// Each source allocation has one entry, shared by all its views.
    /// Empty for tests without storage buffers.
    pub fn storage_buffer_bytes(&self) -> Vec<u64> {
        self.buffers
            .iter()
            .map(|buffer| u64::from(buffer.words) * 4)
            .collect()
    }
    // Total result words: one 32-bit word per returned component per lane.
    pub(crate) fn slots(&self) -> usize {
        self.result_words as usize
    }
    // Bytes needed for all lanes' results, with four bytes per component.
    pub(crate) fn result_bytes(&self) -> u64 {
        u64::from(self.result_words) * 4
    }
}

/// Tests prepared for one shader mode, with an entry for each test function
/// and applicable configuration. A function tested at several workgroup sizes
/// has a separate entry for each size.
///
/// Obtain plans from [`CompiledSuite::plans`](crate::CompiledSuite::plans).
/// Inspect or filter them without a GPU, then execute a plan with
/// [`Runner::run`](crate::Runner::run). A plan may be empty if its mode excludes
/// all tests.
#[derive(Clone, Debug)]
pub struct TestPlan {
    pub(crate) tests: Vec<PlannedTest>,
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
}
