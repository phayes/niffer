use std::collections::BTreeMap;
use wesl::{resolver::Resolver, syntax::ModulePath};

/// Selects the modules to search for tests and provides access to their source code.
/// Pass this to [`compile()`](crate::compile()) to prepare the tests for execution.
/// See the [crate guide](crate) for an example.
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
    /// Controls what happens when a test needs more GPU resources than the device allows.
    /// For limits checked before execution, `true` reports
    /// [`Status::Errored`](crate::Status::Errored), while `false` reports
    /// [`Status::Skipped`](crate::Status::Skipped).
    /// Missing subgroup support always skips the test, regardless of this setting.
    /// Other GPU errors are still reported with either setting.
    pub required: bool,
}

impl Configuration {
    /// Creates settings for a test run with the given report label and number of GPU lanes.
    /// Starts with no shader override values and [`required`](Self::required) set to `true`.
    /// The label must be nonempty and unique among configurations, and the lane count
    /// must be at least one. These values are checked by [`compile()`](crate::compile()).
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
    /// Allows compilation to succeed when a module has no active `test_` functions.
    /// Defaults to `false`. Enable this when, for example, `@if` flags disable all tests
    /// in a module. Modules without tests are listed in
    /// [`TestPlan::modules_without_tests`](crate::TestPlan::modules_without_tests).
    /// When testing several flag combinations, use that list to check that each module
    /// has tests in at least one combination.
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
