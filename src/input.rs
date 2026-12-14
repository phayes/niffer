use crate::ScalarValue;
use std::{collections::BTreeMap, fmt, sync::Arc};

/// Named sets of buffer data. `fixture(scan.counts)` reads the `counts`
/// array of 32-bit words in the `scan` set. The words are shared across
/// modes and configurations. Each GPU run gets its own writable copy.
pub type Fixtures = BTreeMap<String, BTreeMap<String, Arc<[u32]>>>;
use wesl::{resolver::Resolver, syntax::ModulePath};

/// Identifies a shader `override`: a constant whose value can be set for a test run.
///
/// Supply the module that declares the constant and its name in that module.
/// For example, use `mylib::context::WORKGROUP_SIZE` for a library constant,
/// or `package::math::SIZE` for one declared in the test module `package::math`.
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
    /// Values for shader `override` constants, named by their declaring module
    /// and constant name. Match the shader's type: for example, use
    /// [`ScalarValue::U32`] for `u32`. Floating-point values must be finite.
    /// Set each constant at most once across this field and [`Self::size_overrides`].
    ///
    /// A value affects only tests that use the constant. Each reference must
    /// still match a declaration in a test module or its imports in at least
    /// one configured mode, or compilation fails. An unused declaration counts
    /// as a match; the constant need not exist in every mode.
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

/// A named shader variant to compile and test.
///
/// Feature flags select which code WESL includes through `@if` conditions.
/// Use multiple modes to test different code paths, such as versions with and
/// without subgroup operations. Each mode produces a separate test plan.
/// Enabling subgroup operations also requires setting [`Self::enable_subgroups`]:
///
/// ```
/// use niffer::Mode;
///
/// let mut subgroups = Mode::new("subgroups");
/// subgroups.features.insert("subgroups".into(), true);
/// subgroups.enable_subgroups = true;
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mode {
    /// Label identifying this variant in reports and compilation errors.
    /// Must be nonempty and unique among the modes being compiled.
    pub name: String,
    /// Flags that select code guarded by WESL `@if` conditions. For example,
    /// `("extra", true)` includes code marked `@if(extra)`.
    /// Enable GPU subgroup capabilities separately with [`Self::enable_subgroups`].
    pub features: BTreeMap<String, bool>,
    /// Allows this mode's shaders to use subgroup operations, which coordinate
    /// smaller groups of GPU lanes within a workgroup. Defaults to `false`.
    /// Set any `@if` flags selecting subgroup code separately in [`Self::features`].
    ///
    /// When `true`, all tests in this mode require a device with
    /// `wgpu::Features::SUBGROUP` enabled. The runner skips them if that feature
    /// is unavailable, even if an individual test does not use subgroup operations.
    pub enable_subgroups: bool,
}

impl Mode {
    /// Creates a shader variant with the given report label, no feature flags
    /// set, and subgroup operations disabled. Compilation checks that the label
    /// is nonempty and unique among the supplied modes.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            features: BTreeMap::new(),
            enable_subgroups: false,
        }
    }
}

/// Selects shader variants and test-run settings for [`compile()`](crate::compile()).
/// The invocation and workgroup configurations apply to every mode.
///
/// The default has one mode named `default`, with no feature flags set and
/// subgroup operations disabled. All tests run with one GPU lane and no
/// configured override values. Add workgroup sizes to test cooperation
/// between lanes:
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
    /// Data available to `@buffer(name, fixture(set.field))`.
    pub fixtures: Fixtures,
    /// Shader variants to compile, in the order their plans and results appear.
    /// Supply at least one mode, with nonempty, distinct names. Each input
    /// module must contain a test enabled in at least one mode, but a mode's
    /// plan may be empty if its flags exclude all tests.
    pub modes: Vec<Mode>,
    /// Configuration for tests with no arguments. Its workgroup size must be 1.
    pub invocation: Configuration,
    /// Configurations for tests taking a lane index, a builtin struct or builtin arguments.
    /// Provide at least one configuration when these tests are present.
    pub workgroups: Vec<Configuration>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            modes: vec![Mode::new("default")],
            fixtures: Fixtures::new(),
            invocation: Configuration::new("invocation", 1),
            workgroups: vec![Configuration::new("workgroup_size=1", 1)],
        }
    }
}
