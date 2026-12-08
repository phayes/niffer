//! Test WESL shader functions on a GPU and see which results differ from expectations.
//!
//! Write tests as ordinary WESL functions with expected return values. Only
//! running tests needs a GPU; compiling and inspecting them does not.
//!
//! - [Write shader tests](#writing-shader-tests): signatures, expectations,
//!   floating-point comparisons, and workgroups.
//! - [Compile and run from Rust](#compiling-and-running-from-rust): start with
//!   sources in memory or discover files on disk.
//! - [Read results](#reading-results): distinguish assertion failures from
//!   compilation and execution errors.
//!
//! # Choose an API
//!
//! - [`compile()`] and [`Runner`] compile and execute a single test plan.
//! - [`Suite`] tests combinations of feature flags and workgroup sizes.
//! - [`TestFiles`] discovers test files on disk.
//! - [`write_report`] formats suite results; [`write_test_report`] formats one plan.
//!
//! No crate features are enabled by default. Enable `config` to load project
//! settings with `config::Project`, or `cli` to build the `niffer` command
//! (which also enables `config`).
//!
//! # Writing shader tests
//!
//! Start each test function name with `test_` and add `@expects(...)` to state
//! its expected return value. Use other names for helper functions and leave
//! off the expectation attribute. Imported functions can be called from tests;
//! they are not discovered as additional tests.
//!
//! ```wesl
//! fn round_up(value: u32, multiple: u32) -> u32 {
//!     return ((value + multiple - 1u) / multiple) * multiple;
//! }
//!
//! @expects(12u)
//! fn test_round_up() -> u32 {
//!     return round_up(10u, 3u);
//! }
//!
//! @expects(vec2<bool>(true))
//! fn test_round_up_boundaries() -> vec2<bool> {
//!     return vec2(round_up(0u, 3u) == 0u, round_up(9u, 3u) == 9u);
//! }
//! ```
//!
//! Return the value being tested so a failure can show the expected and actual
//! values. To check several conditions in one test, return a boolean vector;
//! the report identifies which components failed.
//!
//! ## Return types and expectations
//!
//! Tests must return one of these types:
//!
//! - A scalar: `bool`, `i32`, `u32`, or `f32`.
//! - A vector of those scalar types, with 2–4 components.
//! - A matrix of `f32`, with 2–4 columns and 2–4 rows.
//! - A fixed-size array of those scalar types, such as `array<u32, 6>`.
//!
//! Arrays of vectors, nested arrays, and structs are not supported. The expectation
//! must match the return type and shape: `@expects(vec2u(4u))` expects two
//! fours, while `@expects(4u)` expects a scalar. Matrix constructors list columns.
//!
//! Inside `@expects(...)`, use literals and scalar, vector, matrix, or array
//! constructors. Named constants, arithmetic, and function calls are not
//! supported. For a calculated expectation, compare inside the test and
//! return a boolean with `@expects(true)`.
//!
//! Arrays let you check more than four values while keeping failures tied to
//! individual elements:
//!
//! ```wesl
//! @expects(array(1u, 4u, 9u, 16u, 25u))
//! fn test_squares() -> array<u32, 5> {
//!     var squares: array<u32, 5>;
//!     for (var i = 0u; i < 5u; i++) {
//!         squares[i] = (i + 1u) * (i + 1u);
//!     }
//!     return squares;
//! }
//! ```
//!
//! ## Floating-point comparisons
//!
//! Floating-point results must equal the expectation exactly. Positive and
//! negative zero compare equal; NaN never matches. For calculations that may
//! round differently, compare within a suitable tolerance in the test:
//!
//! ```wesl
//! @expects(true)
//! fn test_square_root() -> bool {
//!     return abs(sqrt(2.0) - 1.41421356) <= 0.000001;
//! }
//! ```
//!
//! An absolute tolerance limits the difference between values. A relative
//! tolerance scales that limit with their magnitude; combine both when values
//! may be near zero. Choose reference values independently of the function
//! being tested, and cover both typical inputs and boundary cases.
//!
//! ## Test signatures
//!
//! A workgroup is a group of GPU invocations that can share memory and
//! synchronize. Each invocation is called a lane. Choose a signature based on
//! the inputs your test needs:
//!
//! - **No arguments:** run once using [`CompileOptions::invocation`].
//! - **One `u32` argument:** run on every lane at each size in
//!   [`CompileOptions::workgroups`]. The argument is the lane index, starting at zero.
//! - **One struct argument:** receive GPU builtin values on every lane at each
//!   workgroup size. Every member must have a builtin attribute, including
//!   one `@builtin(local_invocation_index)` member. Struct and member names
//!   are up to you.
//!
//! Every lane must return the expected value. Other signatures are not supported.
//!
//! ## Workgroup tests
//!
//! ```wesl
//! var<workgroup> shared_value: u32;
//!
//! fn broadcast_first(value: u32, lane: u32) -> u32 {
//!     if lane == 0u {
//!         shared_value = value;
//!     }
//!     workgroupBarrier();
//!     return shared_value;
//! }
//!
//! @expects(7u)
//! fn test_broadcast(lane: u32) -> u32 {
//!     return broadcast_first(lane + 7u, lane);
//! }
//! ```
//!
//! When writing workgroup tests:
//!
//! - Include size one and odd sizes to exercise boundary cases.
//! - Have all participating lanes reach operations such as
//!   `workgroupBarrier()`; do not place them inside `if lane == 0u`.
//! - Each test starts with fresh private and workgroup memory. To test reuse
//!   of temporary storage, call the operation repeatedly within one test.
//!
//! Write tests as ordinary functions without compute entry-point attributes.
//! Test modules and imported dependencies can declare the storage buffers
//! described below. Other resource bindings, such as textures and uniforms,
//! are not supported.
//!
//! ### Subgroup operations
//!
//! Subgroup operations coordinate smaller groups of lanes within a workgroup.
//! To test them through the Rust API:
//!
//! 1. Set [`CompileOptions::enable_subgroups`].
//! 2. Set any WESL conditional flags separately in [`CompileOptions::features`].
//! 3. Use a device with `wgpu::Features::SUBGROUP` enabled. [`Runner::new`]
//!    enables this feature when the GPU supports it.
//!
//! For suites, set [`Mode::enable_subgroups`]. On a device without subgroup
//! support enabled, all tests in that mode are skipped, even at required sizes.
//!
//! ## Pipeline overrides
//!
//! An `override` is a shader constant whose value can be set when a GPU
//! pipeline is created. Add `@pipeline_override(NAME, value)` to set one for a
//! single test. Use the name visible in the test module and a literal matching
//! the override's type. Repeat the attribute to set multiple overrides.
//!
//! ```wesl
//! override CAPACITY: u32;
//! var<workgroup> items: array<u32, CAPACITY>;
//!
//! @pipeline_override(CAPACITY, 600u)
//! @expects(599u)
//! fn test_last_item() -> u32 {
//!     items[CAPACITY - 1u] = CAPACITY - 1u;
//!     return items[CAPACITY - 1u];
//! }
//! ```
//!
//! Compilation reports an error for the test if:
//!
//! - `NAME` does not refer to a shader override;
//! - the test sets the same override twice;
//! - the value is not a literal of the override's type;
//! - the test sets an override its [`Configuration::constants`] already set;
//! - an override the test uses has no value: no default, and nothing sets it.
//!
//! Each test uses its own override values, even when tests share shader source.
//!
//! ## Storage buffers and setup steps
//!
//! Use storage buffers to test functions that read or modify data across
//! dispatches. Declare `array<u32>` or `array<atomic<u32>>` variables in
//! `@group(1)`, each with a distinct binding number, then add these attributes
//! to the test:
//!
//! - **`@buffer(NAME, words, fill)`** allocates a fresh buffer for every run.
//!   `words` is a positive count of 32-bit words; each word starts at `fill`.
//!   Both values must be `u32` literals.
//! - **`@buffer_view(VIEW, NAME)`** binds `VIEW` to the buffer allocated for
//!   `NAME`. Use this to read atomic storage through a read-only binding.
//! - **`@setup(FUNCTION)`** runs a separate dispatch before the test, sharing
//!   its buffers and workgroup size. Repeat the attribute to run steps in order.
//!
//! ```wesl
//! @group(1) @binding(0) var<storage, read_write> table: array<atomic<u32>>;
//! @group(1) @binding(1) var<storage, read> frozen: array<u32>;
//!
//! fn fill_table(lane: u32) {
//!     atomicStore(&table[lane], lane * 10u);
//! }
//!
//! @buffer(table, 1024u, 0xffffffffu)
//! @buffer_view(frozen, table)
//! @setup(fill_table)
//! @expects(true)
//! fn test_read_after_fill(lane: u32) -> bool {
//!     return frozen[lane] == lane * 10u;
//! }
//! ```
//!
//! Setup functions must be declared in the test module, have a name without
//! the `test_` prefix, and return nothing. They may take no argument, a `u32`
//! lane index, or a builtin struct, independently of the test's signature.
//! Each step uses the test's pipeline override values. Storage writes survive
//! between steps; private and workgroup memory start fresh for each dispatch.
//!
//! ### Buffer requirements
//!
//! - Give every storage variable used by the test or its setup functions a
//!   `@buffer` or `@buffer_view`. A view must name a variable with a `@buffer`.
//! - Use group 1 for storage; group 0 is reserved for test results. Give each
//!   variable its own binding number, including views of the same buffer.
//! - Do not use the same buffer through both read-write and read-only bindings
//!   in one dispatch. Use separate setup and test steps instead.
//! - Size buffers for every configured workgroup size. The word count is fixed;
//!   it does not grow with the number of lanes.
//!
//! Invalid declarations fail during compilation. GPU limit checks include
//! each buffer and the largest workgroup memory requirement across all steps.
//! Every dispatch runs one workgroup; this does not test contention between
//! multiple workgroups running at once.
//!
//! # Compiling and running from Rust
//!
//! A WESL resolver supplies source text for modules and their imports. This
//! example uses a [`wesl::resolver::VirtualResolver`] to store source in memory.
//! It compiles one plan, opens a GPU, and checks the returned report.
//!
//! ```no_run
//! use niffer::{compile, CompileOptions, Runner, TestInput};
//! use niffer::wesl::resolver::VirtualResolver;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut resolver = VirtualResolver::new();
//! let module = "package::arithmetic".parse()?;
//! resolver.add_module(module, r#"
//!     @expects(12u)
//!     fn test_round_up() -> u32 {
//!         return ((10u + 3u - 1u) / 3u) * 3u;
//!     }
//! "#.into());
//! let input = TestInput {
//!     resolver: &resolver,
//!     modules: vec!["package::arithmetic".parse()?],
//! };
//! let plan = compile(&input, &CompileOptions::default())?;
//! // Select a GPU and run the compiled tests, waiting for their results.
//! let report = pollster::block_on(Runner::new())?.run(&plan);
//! // Execution errors are recorded in the report alongside test failures.
//! assert!(report.is_success(), "{report:#?}");
//! # Ok(())
//! # }
//! ```
//!
//! Compilation validates the shader and how its tests are declared. Run the
//! plan to check actual results. [`Runner::new`] selects a GPU and returns an
//! error if none is available. To use an existing GPU device, call
//! [`Runner::from_device`].
//!
//! ## Read files and test multiple configurations
//!
//! Use the [`TestFiles`] example to discover files on disk and connect library
//! imports with a WESL router. With the `config` feature, `config::Project`
//! loads the same project settings as the CLI.
//!
//! Use [`Suite::compile`] to prepare tests for several modes (combinations of
//! feature flags) and workgroup sizes, then [`CompiledSuite::run`] to execute
//! them on a GPU. Every input module must contain a test in at least one mode.
//! When calling
//! [`compile()`] directly, each module must contain a test unless
//! [`CompileOptions::allow_modules_without_tests`] is enabled.
//!
//! # Reading results
//!
//! [`Runner::run`] returns a report with one [`TestOutcome`] for every planned
//! test/configuration pair, in plan order. Each outcome's
//! [`Status`] says what happened:
//!
//! - **[`Status::Passed`]:** the test ran and every value matched.
//! - **[`Status::Failed`]:** the test ran and returned an unexpected value.
//! - **[`Status::Errored`]:** setup, execution, or reading results failed.
//!   Other tests are still attempted; a shared GPU error can affect several tests.
//! - **[`Status::Skipped`]:** the test was not run; the [`SkipReason`] says why.
//!
//! Call [`TestReport::is_success`] or [`SuiteReport::is_success`] to check
//! that nothing failed or errored. Skipped tests do not count against success.
//!
//! Errors that prevent tests from running are returned separately from reports.
//! [`compile()`] returns a [`CompileError`] for invalid inputs or settings, or a
//! list of failing test modules, each with the first problem found while compiling
//! it or its imports. The displayed text groups identical problems and names all
//! affected test modules; the list still contains a separate entry for each module.
//! [`Suite::compile`] returns a [`SuiteError`]; compilation failures include
//! every failing mode (a combination of feature flags). Identical messages,
//! including their affected module names, are also grouped across modes.
//! [`Runner::new`] returns a [`DeviceError`] if it cannot open a GPU.
//!
//! Each [`Failure`] identifies the lane, component, and expected and actual
//! values. Indices start at zero; arrays report the element index, and matrices
//! report column and row indices.
//! Counts refer to test/configuration pairs, not individual lanes.
//!
//! A successful report can be empty or fully skipped. Review which tests ran
//! and why others were skipped. Tests removed with [`TestPlan::retain`] do not
//! appear in the report at all.

mod compile;
#[cfg(feature = "config")]
pub mod config;
mod discover;
mod expectation;
mod export;
mod filter;
mod gpu;
mod report;
mod suite;
mod text;

pub use compile::compile;
pub use discover::TestFiles;
pub use export::write_wgsl;
pub use filter::Filter;
pub use gpu::Runner;
pub use report::{
    Component, Failure, ScalarValue, SkipReason, Status, TestOutcome, TestReport, Value, ValueShape,
};
pub use suite::{CompiledSuite, Mode, ModeReport, SizeOverride, Suite, SuiteError, SuiteReport};
pub use text::{write_report, write_test_report};
/// The WESL compiler used by niffer. Use this re-export for resolver and module
/// path types compatible with [`TestInput`].
pub use wesl;
/// The GPU API used by niffer. Use this re-export to create a compatible device
/// for [`Runner::from_device`].
pub use wgpu;

use std::{collections::BTreeMap, fmt, sync::Arc};
use wesl::{resolver::Resolver, syntax::ModulePath};

/// Test modules and the resolver used to read them. See the [crate guide](self)
/// for an example.
pub struct TestInput<'a> {
    /// Provides source text for test modules and their imports.
    pub resolver: &'a dyn Resolver,
    /// Modules to search for test functions, in order. Must be nonempty and contain no duplicates.
    pub modules: Vec<ModulePath>,
}

/// Settings for one test run: a label, a lane count, and shader override values.
///
/// ```
/// use niffer::Configuration;
///
/// let mut config = Configuration::new("eight lanes", 8);
/// config.constants.insert("SIZE".into(), 8.0);
/// ```
#[derive(Clone, Debug)]
pub struct Configuration {
    /// Label used in reports. Must be nonempty and unique across all configurations.
    pub name: String,
    /// Number of lanes along the X axis. Must be at least one.
    pub workgroup_size: u32,
    /// Shader override values, keyed by their linked WGSL name or numeric `@id`.
    /// Values must be finite. Keys absent from the shader are ignored. Set
    /// size-dependent overrides here; changing `workgroup_size` does not set them.
    pub constants: BTreeMap<String, f64>,
    /// Whether exceeding a resource limit checked before execution counts as
    /// an error. If `true`, the test reports [`Status::Errored`]; if `false`,
    /// it reports [`Status::Skipped`]. Missing subgroup support always skips
    /// the test. Other GPU errors are reported for either setting.
    pub required: bool,
}

impl Configuration {
    /// Creates a configuration with `required` set to `true` and no shader
    /// overrides, using the given label and lane count. [`compile()`] validates it.
    pub fn new(name: impl Into<String>, workgroup_size: u32) -> Self {
        Self {
            name: name.into(),
            workgroup_size,
            constants: BTreeMap::new(),
            required: true,
        }
    }
}

/// Controls which configurations tests compile for and which features they can use.
///
/// By default, both no-argument and workgroup tests use one lane, with no
/// overrides or enabled features. Add sizes to test cooperation between lanes:
///
/// ```
/// use niffer::{CompileOptions, Configuration};
///
/// let options = CompileOptions {
///     workgroups: [1, 3, 8].into_iter()
///         .map(|size| Configuration::new(format!("size={size}"), size))
///         .collect(),
///     ..Default::default()
/// };
/// ```
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// Configuration for tests with no arguments. Its workgroup size must be 1.
    pub invocation: Configuration,
    /// Configurations for tests taking a lane index or a struct of GPU builtins.
    /// Provide at least one configuration when these tests are present.
    pub workgroups: Vec<Configuration>,
    /// Flags used by WESL `@if` attributes, such as `("subgroups", true)`.
    pub features: BTreeMap<String, bool>,
    /// Enables shader subgroup operations. The GPU device must have
    /// `wgpu::Features::SUBGROUP` enabled. Set any WESL flags separately.
    pub enable_subgroups: bool,
    /// Allows modules with no active `test_` functions and records them in
    /// [`TestPlan::modules_without_tests`]. This is useful when `@if` flags
    /// disable all tests in a module. When testing multiple flag combinations,
    /// check that each module has tests in at least one combination.
    pub allow_modules_without_tests: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            invocation: Configuration::new("invocation", 1),
            workgroups: vec![Configuration::new("workgroup_size=1", 1)],
            features: BTreeMap::new(),
            enable_subgroups: false,
            allow_modules_without_tests: false,
        }
    }
}

/// Identifies a test function and the configuration used to run it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestId {
    /// Path of the test module, for example `package::arithmetic`.
    pub module: String,
    /// Test function name as written in the source, including `test_`.
    pub function: String,
    /// Configuration label supplied in [`Configuration::name`].
    pub configuration: String,
}

/// One compiled test at one configuration, available through [`TestPlan::tests`].
/// Use its methods to inspect the expected result, generated shader, and GPU
/// resource requirements before running it.
#[derive(Clone, Debug)]
pub struct PlannedTest {
    id: TestId,
    source_range: std::ops::Range<usize>,
    workgroup_size: u32,
    required: bool,
    workgroup_storage_bytes: u64,
    enable_subgroups: bool,
    expected: Value,
    wgsl: Arc<str>,
    entry_point: String,
    constants: Vec<(String, f64)>,
    // Fresh storage buffers for this test and its setup dispatches.
    buffers: Vec<TestBuffer>,
    // Setup dispatches in execution order.
    setup: Vec<Step>,
    // Group 1 bindings paired with indices into `buffers`.
    bindings: Vec<(u32, usize)>,
}

#[derive(Clone, Debug)]
struct TestBuffer {
    words: u32,
    fill: u32,
}

#[derive(Clone, Debug)]
struct Step {
    entry_point: String,
    bindings: Vec<(u32, usize)>,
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
    /// Returns whether exceeding a checked GPU resource limit is an error; see
    /// [`Configuration::required`].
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
    /// Returns the compiled WGSL source, including generated compute entry points.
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
    fn slots(&self) -> usize {
        self.workgroup_size as usize * self.expected.components.len()
    }
}

/// Compiled tests ready to pass to [`Runner::run`].
/// Create a plan with [`compile()`]; no GPU is needed until it runs.
#[derive(Clone, Debug)]
pub struct TestPlan {
    tests: Vec<PlannedTest>,
    modules_without_tests: Vec<String>,
}

impl TestPlan {
    /// Keeps tests for which `predicate` returns true, preserving their order.
    /// Removed tests get no outcome when the plan runs. To report them as
    /// skipped instead, keep them and use [`Runner::run_selected`].
    pub fn retain(&mut self, predicate: impl FnMut(&PlannedTest) -> bool) {
        self.tests.retain(predicate);
    }

    /// Returns tests in execution order, with a separate entry for each configuration.
    pub fn tests(&self) -> &[PlannedTest] {
        &self.tests
    }

    /// Returns modules with no active `test_` functions at compilation, in input
    /// order. This list is empty unless
    /// [`CompileOptions::allow_modules_without_tests`] is enabled. Filtering
    /// with [`Self::retain`] does not change it.
    pub fn modules_without_tests(&self) -> &[String] {
        &self.modules_without_tests
    }
}

/// A compilation failure identifying the test module and the problem found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleError {
    /// Path of the test module, for example `package::arithmetic`.
    pub module: String,
    /// The first problem found while compiling the module or its imports.
    pub diagnostic: String,
}

impl fmt::Display for ModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "in test module {}: {}", self.module, self.diagnostic)
    }
}

/// Why [`compile()`] could not produce a test plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// The inputs or settings are invalid, so no module was compiled.
    Invalid(String),
    /// A separate entry for every test module that failed to compile, in input
    /// order, with the first problem found in the module or its imports.
    /// The displayed text groups identical problems and names all affected
    /// test modules, for example `in test modules a, b: ...`.
    Modules(Vec<ModuleError>),
}

impl CompileError {
    // Return the invalid-input message unchanged, or group identical module
    // problems into messages that name all affected test modules.
    pub(crate) fn messages(&self) -> Vec<String> {
        match self {
            Self::Invalid(message) => vec![message.clone()],
            Self::Modules(errors) => grouped_messages(
                errors
                    .iter()
                    .map(|error| (error.module.as_str(), error.diagnostic.clone())),
                "in test module",
                "in test modules",
            ),
        }
    }
}

// Group identical messages and prefix each with its module or mode names,
// using the singular prefix for one name and the plural prefix for several.
// For example: `in test modules a, b: message`. Keep first-appearance order.
pub(crate) fn grouped_messages<'a>(
    pairs: impl IntoIterator<Item = (&'a str, String)>,
    singular: &str,
    plural: &str,
) -> Vec<String> {
    let mut groups: Vec<(String, Vec<&str>)> = Vec::new();
    for (label, message) in pairs {
        match groups.iter_mut().find(|(seen, _)| *seen == message) {
            Some((_, labels)) => labels.push(label),
            None => groups.push((message, vec![label])),
        }
    }
    groups
        .iter()
        .map(|(message, labels)| {
            let noun = if labels.len() == 1 { singular } else { plural };
            format!("{noun} {}: {message}", labels.join(", "))
        })
        .collect()
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.messages().join("\n"))
    }
}
impl std::error::Error for CompileError {}

/// An error that prevented [`Runner::new`] from opening a GPU device.
#[derive(Debug)]
pub struct DeviceError {
    /// Explanation of why no device could be opened.
    pub diagnostic: String,
}
impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.diagnostic)
    }
}
impl std::error::Error for DeviceError {}
