use crate::ScalarValue;
use std::{collections::BTreeMap, fmt};
use wesl::{resolver::Resolver, syntax::ModulePath};

/// Identifies a shader `override`: a constant whose value can be set for a test run.
///
/// Supply the module that declares the constant and its name in that module.
/// For example, use `mylib::context::WORKGROUP_SIZE` for a library constant,
/// or `package::math::SIZE` for one declared in the test module `package::math`.
/// A module that merely imports the constant is not its declaring module.
///
/// ```
/// use niffer::OverrideRef;
///
/// let size: OverrideRef = "mylib::context::WORKGROUP_SIZE".parse()?;
/// assert_eq!(size.name, "WORKGROUP_SIZE");
/// assert_eq!(size.to_string(), "mylib::context::WORKGROUP_SIZE");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OverrideRef {
    /// Module where the `override` is declared, such as `mylib::context`.
    pub module: ModulePath,
    /// Name following `override` in the shader source, such as `WORKGROUP_SIZE`.
    pub name: String,
}

impl fmt::Display for OverrideRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}::{}", self.module, self.name)
    }
}

impl std::str::FromStr for OverrideRef {
    type Err = OverrideRefError;

    /// Reads the declaring module and constant name from a string such as
    /// `mylib::context::WORKGROUP_SIZE`. Both parts are required, separated by
    /// `::`, and the module path must be valid WESL syntax. Compilation checks
    /// whether the named shader constant exists.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (module, name) = s
            .rsplit_once("::")
            .ok_or_else(|| OverrideRefError::MissingModule(s.to_owned()))?;
        if name.is_empty() {
            return Err(OverrideRefError::MissingName(s.to_owned()));
        }
        Ok(Self {
            module: module
                .parse()
                .map_err(|e| OverrideRefError::InvalidModule {
                    input: s.to_owned(),
                    reason: format!("{e}"),
                })?,
            name: name.to_owned(),
        })
    }
}

/// A missing or invalid part of a shader constant reference ([`OverrideRef`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OverrideRefError {
    /// The input has no `::` separator. Include the declaring module, as in
    /// `mylib::context::WORKGROUP_SIZE`. Contains the original input string.
    #[error("override `{0}` needs a module path, as in `package::NAME`")]
    MissingModule(String),
    /// The constant name is missing after the final `::`. Add the name from
    /// the shader's `override` declaration. Contains the original input string.
    #[error("override `{0}` needs a name after the module path")]
    MissingName(String),
    /// The module path before the final `::` is not valid WESL syntax.
    #[error("override `{input}`: {reason}")]
    InvalidModule {
        /// Original string passed to the parser.
        input: String,
        /// Explanation of what is invalid in the module path.
        reason: String,
    },
}

/// Selects the modules to search for tests and provides access to their source code.
/// Pass this to [`compile()`](crate::compile()) to prepare the tests for execution.
/// See the [crate guide](crate) for an example.
pub struct TestInput<'a> {
    /// Provides source text for test modules and their imports.
    pub resolver: &'a dyn Resolver,
    /// Modules to search for test functions, in order. Must be nonempty and contain no duplicates.
    pub modules: Vec<ModulePath>,
}

/// Settings for one test run: a report label, the number of GPU lanes, and
/// values for shader `override` constants.
///
/// This example sets `WORKGROUP_SIZE` to the lane count (8) and `CAPACITY`
/// to a fixed value (64). Each reference names the module declaring the constant.
///
/// ```
/// use niffer::{Configuration, ScalarValue};
///
/// let mut config = Configuration::new("eight lanes", 8);
/// config.size_overrides.push("mylib::context::WORKGROUP_SIZE".parse()?);
/// config.overrides.push(("mylib::table::CAPACITY".parse()?, ScalarValue::U32(64)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Configuration {
    /// Label used in reports. Must be nonempty and unique across all configurations.
    pub name: String,
    /// Number of lanes along the X axis. Must be at least one.
    pub workgroup_size: u32,
    /// Shader constants to set, paired with their values. Use the same type as
    /// the shader declaration: for example, [`ScalarValue::U32`] for `u32`.
    /// Floating-point values must be finite. List each override at most once
    /// across this field and [`Self::size_overrides`].
    ///
    /// Tests that do not use a constant are unaffected. Each reference must
    /// match a declaration in a test module or its imports, even if unused.
    /// Otherwise compilation fails, unless
    /// [`CompileOptions::allow_unresolved_overrides`] is enabled.
    pub overrides: Vec<(OverrideRef, ScalarValue)>,
    /// Shader constants to set to the lane count in [`Self::workgroup_size`].
    /// Each must be declared as `u32`, `i32`, or `f32`; compilation fails if
    /// the lane count cannot be converted to that type without loss.
    /// The uniqueness and matching requirements of [`Self::overrides`] also apply.
    pub size_overrides: Vec<OverrideRef>,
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
            overrides: Vec::new(),
            size_overrides: Vec::new(),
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
    /// Allows configured overrides to have no matching declaration in the
    /// test modules or their imports. Defaults to `false`: unmatched references
    /// cause [`CompileError::UnresolvedOverrides`](crate::CompileError::UnresolvedOverrides).
    ///
    /// Enable this when compiling several feature flag combinations that may
    /// disable different overrides with `@if`. Then use
    /// [`TestPlan::unresolved_overrides`](crate::TestPlan::unresolved_overrides)
    /// to check that each reference matches in at least one combination.
    pub allow_unresolved_overrides: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            invocation: Configuration::new("invocation", 1),
            workgroups: vec![Configuration::new("workgroup_size=1", 1)],
            features: BTreeMap::new(),
            enable_subgroups: false,
            allow_modules_without_tests: false,
            allow_unresolved_overrides: false,
        }
    }
}
