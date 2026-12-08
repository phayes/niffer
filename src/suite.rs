use crate::{
    CompileError, CompileOptions, Configuration, Filter, RunError, Runner, TestId, TestInput,
    TestPlan, TestReport, compile,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};
use wesl::{Mangler, syntax::ModulePath};

/// Required lane counts used by the default suite.
const DEFAULT_SIZES: &[u32] = &[1, 2, 3, 7, 8, 31, 32, 64, 127, 128, 255, 256];
/// Additional default lane counts, tested when GPU limits permit.
const DEFAULT_OPTIONAL_SIZES: &[u32] = &[257, 511, 512, 1023, 1024];
/// Report label for tests with no arguments.
const INVOCATION: &str = "invocation";

/// A named set of WESL feature flags, used to test one version of the shader.
/// For example, separate modes can test code with and without subgroup operations.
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
    /// Label shown in reports. Must be nonempty and unique within the [`Suite`].
    pub name: String,
    /// Values for WESL `@if` flags; see [`CompileOptions::features`].
    pub features: BTreeMap<String, bool>,
    /// Enables subgroup operations in the shader. [`Suite::run`] skips this
    /// mode if the device lacks `SUBGROUP`. Set WESL flags separately.
    pub enable_subgroups: bool,
}

impl Mode {
    /// Creates a named mode with no feature flags set and subgroup support disabled.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            features: BTreeMap::new(),
            enable_subgroups: false,
        }
    }
}

/// A shader override whose value should match the number of lanes in a test.
/// A [`Suite`] sets it for each configuration, for example to keep a library's
/// `WORKGROUP_SIZE` override in sync with the actual workgroup size.
///
/// ```
/// use niffer::SizeOverride;
///
/// let size: SizeOverride = "package::context::WORKGROUP_SIZE".parse()?;
/// assert_eq!(size.name, "WORKGROUP_SIZE");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SizeOverride {
    /// Path of the module declaring the override, for example `mylib::context`.
    pub module: ModulePath,
    /// Override name as written in its declaring module.
    pub name: String,
}

impl SizeOverride {
    /// Returns the linked shader name to use as a key in
    /// [`Configuration::constants`].
    pub fn key(&self) -> String {
        wesl::mangler::EscapeMangler.mangle(&self.module, &self.name)
    }
}

impl std::str::FromStr for SizeOverride {
    type Err = String;

    /// Parses an override path such as `mylib::context::WORKGROUP_SIZE`.
    /// The module path is required; a bare override name is rejected.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (module, name) = s.rsplit_once("::").ok_or_else(|| {
            format!("size override `{s}` needs a module path, as in `package::NAME`")
        })?;
        Ok(Self {
            module: module
                .parse()
                .map_err(|e| format!("size override `{s}`: {e}"))?,
            name: name.to_owned(),
        })
    }
}

/// A project's test settings: feature-flag combinations and workgroup sizes.
///
/// [`Self::check`] compiles every mode without a GPU. [`Self::run`] then runs
/// the checked suite, adding optional sizes the device supports and skipping
/// modes it cannot run.
///
/// ```no_run
/// use niffer::{Filter, Runner, Suite, TestInput, wesl::resolver::VirtualResolver};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut resolver = VirtualResolver::new();
/// resolver.add_module("package::lanes".parse()?,
///     "@expects(true) fn test_lane(lane: u32) -> bool { return lane < 1024u; }".into());
/// let input = TestInput { resolver: &resolver, modules: vec!["package::lanes".parse()?] };
///
/// let suite = Suite::default();
/// // Compile first, so source errors appear even without a GPU.
/// let checked = suite.check(&input)?;
/// let runner = pollster::block_on(Runner::new())?;
/// let report = suite.run(&input, checked, &runner, &Filter::default())?;
/// assert!(report.is_success());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Suite {
    /// Feature-flag combinations to test. Provide at least one mode, with
    /// distinct names. Each test module must have tests in at least one mode.
    pub modes: Vec<Mode>,
    /// Required lane counts for tests taking a lane index or builtin struct.
    /// Values must be positive and unique. Unsupported sizes cause a run error.
    pub sizes: Vec<u32>,
    /// Additional lane counts to try when the GPU supports them. Values must
    /// be positive, unique, and absent from [`Self::sizes`]. Skips are reported.
    pub optional_sizes: Vec<u32>,
    /// Shader overrides to set to each configuration's lane count, or `1`
    /// for tests with no arguments. An override is ignored when it is absent
    /// from the compiled shader.
    pub size_overrides: Vec<SizeOverride>,
}

impl Default for Suite {
    /// Creates one mode named `default` with no features or size overrides.
    /// Required sizes are 1, 2, 3, 7, 8, 31, 32, 64, 127, 128, 255, and 256.
    /// Optional sizes are 257, 511, 512, 1023, and 1024.
    fn default() -> Self {
        Self {
            modes: vec![Mode::new("default")],
            sizes: DEFAULT_SIZES.to_vec(),
            optional_sizes: DEFAULT_OPTIONAL_SIZES.to_vec(),
            size_overrides: Vec::new(),
        }
    }
}

/// Tests compiled by [`Suite::check`] at the required workgroup sizes.
/// Pass this report to [`Suite::run`] to run them on a GPU.
#[derive(Clone, Debug)]
pub struct CheckReport {
    /// Compiled plan for each mode, in the order configured in the suite.
    pub plans: Vec<(Mode, TestPlan)>,
}

impl CheckReport {
    /// Counts compiled test/configuration pairs across all modes. A function
    /// tested at several sizes or in several modes is counted once for each.
    pub fn tests(&self) -> usize {
        self.plans.iter().map(|(_, plan)| plan.tests().len()).sum()
    }
}

/// A test skipped at an optional size because it exceeds a GPU resource limit.
#[derive(Clone, Debug)]
pub struct OmittedTest {
    /// Identifies the skipped test and configuration.
    pub id: TestId,
    /// Explanation of the resource limit that prevented this test from running.
    pub diagnostic: String,
}

/// Results or a reason for skipping one mode in [`Suite::run`].
#[derive(Clone, Debug)]
pub enum ModeOutcome {
    /// Execution finished for this mode, possibly with no matching tests.
    Ran {
        /// Outcomes of the tests actually executed.
        report: TestReport,
        /// Count of test/configuration pairs removed by the name filter.
        filtered_out: usize,
        /// Tests skipped at optional sizes because of GPU resource limits.
        omitted: Vec<OmittedTest>,
        /// Lane counts actually tested by workgroup tests. Tests with no
        /// arguments are excluded.
        executed_sizes: BTreeSet<u32>,
    },
    /// The mode was skipped because the device does not support it.
    Skipped {
        /// Explanation of why this mode could not run.
        reason: String,
    },
}

/// A mode's name and outcome in a [`SuiteReport`].
#[derive(Clone, Debug)]
pub struct ModeReport {
    /// Label from [`Mode::name`].
    pub mode: String,
    /// Test results or the reason this mode was skipped.
    pub outcome: ModeOutcome,
}

/// Results from [`Suite::run`], including tests and configurations skipped.
///
/// Review the skips as well as the pass count: skipped tests have not been
/// checked on this GPU.
#[derive(Clone, Debug, Default)]
pub struct SuiteReport {
    /// GPU adapter information, if available from the runner.
    pub adapter: Option<wgpu::AdapterInfo>,
    /// Optional sizes skipped in every mode because they exceed the device
    /// limits for total lanes or lanes along the X axis.
    pub skipped_sizes: Vec<u32>,
    /// Outcomes in suite order. In a partial report, only completed or skipped
    /// modes are included.
    pub modes: Vec<ModeReport>,
}

impl SuiteReport {
    /// Counts passing test/configuration pairs across the modes that ran.
    pub fn passed(&self) -> usize {
        self.reports().map(TestReport::passed).sum()
    }

    /// Counts failing test/configuration pairs across the modes that ran.
    pub fn failed(&self) -> usize {
        self.reports().map(TestReport::failed).sum()
    }

    /// Returns true if no recorded test failed, even if no tests ran.
    /// Skipped modes, sizes, and tests do not count as failures.
    pub fn is_success(&self) -> bool {
        self.failed() == 0
    }

    // Visit completed modes only; skipped modes have no test results.
    fn reports(&self) -> impl Iterator<Item = &TestReport> {
        self.modes.iter().filter_map(|mode| match &mode.outcome {
            ModeOutcome::Ran { report, .. } => Some(report),
            ModeOutcome::Skipped { .. } => None,
        })
    }
}

/// An error that prevented a suite from compiling or completing execution.
/// Unexpected test results are recorded separately; check [`SuiteReport::is_success`].
#[derive(Debug)]
pub enum SuiteError {
    /// Invalid suite settings, such as duplicate mode names or zero sizes.
    Invalid(String),
    /// Compilation failed in one mode.
    Compile {
        /// Name of the mode that failed to compile.
        mode: String,
        /// Details of the compilation error.
        error: CompileError,
    },
    /// Modules with no active `test_` functions in any mode. Check that the
    /// configured modes enable the `@if` flags used by their tests.
    Untested(Vec<String>),
    /// A GPU error stopped execution of a mode.
    Run {
        /// Name of the interrupted mode.
        mode: String,
        /// Error details and results completed within the interrupted mode.
        error: Box<RunError>,
        /// Results and skips recorded before the interrupted mode.
        report: Box<SuiteReport>,
    },
}

impl fmt::Display for SuiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Compile { mode, error } => write!(f, "mode {mode}: {error}"),
            Self::Untested(modules) => write!(
                f,
                "test module(s) {modules:?} have no test_ functions under any mode"
            ),
            Self::Run { mode, error, .. } => write!(f, "mode {mode}: {error}"),
        }
    }
}

impl std::error::Error for SuiteError {}

impl Suite {
    /// Checks all modes at the required sizes in [`Self::sizes`], without a GPU.
    /// Each input module must contain tests in at least one mode. Optional
    /// sizes are not checked here.
    ///
    /// # Errors
    ///
    /// - [`SuiteError::Invalid`]: suite settings are invalid.
    /// - [`SuiteError::Compile`]: compilation failed in a mode.
    /// - [`SuiteError::Untested`]: a module has no tests in any mode.
    pub fn check(&self, input: &TestInput<'_>) -> Result<CheckReport, SuiteError> {
        self.validate()?;
        let plans = self
            .modes
            .iter()
            .map(|mode| Ok((mode.clone(), self.compile_mode(input, mode, &self.sizes)?)))
            .collect::<Result<Vec<_>, SuiteError>>()?;
        ensure_every_module_tested(&plans)?;
        Ok(CheckReport { plans })
    }

    /// Compiles a single mode at the supplied lane counts without using a GPU.
    ///
    /// Use this to inspect or export a plan at sizes other than [`Self::sizes`].
    /// No-argument tests are also included. Modules with no active tests are
    /// recorded in [`TestPlan::modules_without_tests`]; this method does not
    /// perform the cross-mode coverage check that [`Self::check`] does.
    pub fn compile_mode(
        &self,
        input: &TestInput<'_>,
        mode: &Mode,
        sizes: &[u32],
    ) -> Result<TestPlan, SuiteError> {
        let options = CompileOptions {
            invocation: self.configuration(INVOCATION.into(), 1),
            workgroups: sizes
                .iter()
                .map(|&size| self.configuration(format!("workgroup_size={size}"), size))
                .collect(),
            features: mode.features.clone(),
            enable_subgroups: mode.enable_subgroups,
            // Allow flags to disable a module's tests in this mode. `check`
            // verifies that another mode includes them.
            allow_modules_without_tests: true,
        };
        compile(input, &options).map_err(|error| SuiteError::Compile {
            mode: mode.name.clone(),
            error,
        })
    }

    /// Executes a checked suite on the runner's GPU, reporting results and skips.
    ///
    /// `checked` must come from [`Self::check`] on the same `input` and suite.
    /// The name filter limits execution, not compilation. Unexpected return
    /// values appear in the report and do not stop later tests; check
    /// [`SuiteReport::is_success`] for assertion failures.
    ///
    /// # Device support and skips
    ///
    /// - Optional sizes are included when the GPU supports them.
    /// - Modes requiring [`Mode::enable_subgroups`] are skipped when the device
    ///   lacks `SUBGROUP`.
    /// - Tests exceeding GPU resource limits at optional sizes are skipped.
    /// - At required sizes, exceeded limits stop execution with [`SuiteError::Run`].
    ///
    /// # Errors
    ///
    /// Compilation at additional sizes can return [`SuiteError::Compile`].
    /// GPU failures return [`SuiteError::Run`], which includes completed modes
    /// and partial results from the interrupted mode.
    pub fn run(
        &self,
        input: &TestInput<'_>,
        checked: CheckReport,
        runner: &Runner,
        filter: &Filter,
    ) -> Result<SuiteReport, SuiteError> {
        // Separate optional sizes supported by the device from reported skips.
        let (optional, skipped_sizes) = self.split_optional_sizes(&runner.limits());
        let mut report = SuiteReport {
            adapter: runner.adapter_info().cloned(),
            skipped_sizes,
            modes: Vec::new(),
        };
        let sizes: Vec<u32> = self.sizes.iter().chain(&optional).copied().collect();

        for (mode, plan) in checked.plans {
            if mode.enable_subgroups && !runner.supports_subgroups() {
                report.modes.push(ModeReport {
                    mode: mode.name,
                    outcome: ModeOutcome::Skipped {
                        reason: "adapter does not support SUBGROUP".into(),
                    },
                });
                continue;
            }

            // Reuse the checked plan unless supported optional sizes need adding.
            let mut plan = if optional.is_empty() {
                plan
            } else {
                self.compile_mode(input, &mode, &sizes)?
            };

            // Count name-filter exclusions separately from resource-limit skips.
            let before = plan.tests().len();
            plan.retain(|test| filter.matches(test.id()));
            let filtered_out = before - plan.tests().len();
            let omitted =
                omit_unsupported_optional(&mut plan, &optional, |test| runner.check_limits(test));
            let executed_sizes = plan
                .tests()
                .iter()
                .filter(|test| test.id().configuration != INVOCATION)
                .map(|test| test.workgroup_size())
                .collect();

            match runner.run(&plan) {
                Ok(tests) => report.modes.push(ModeReport {
                    mode: mode.name,
                    outcome: ModeOutcome::Ran {
                        report: tests,
                        filtered_out,
                        omitted,
                        executed_sizes,
                    },
                }),
                Err(error) => {
                    return Err(SuiteError::Run {
                        mode: mode.name,
                        error: Box::new(error),
                        report: Box::new(report),
                    });
                }
            }
        }
        Ok(report)
    }

    // Require distinct mode labels and positive, nonoverlapping size lists.
    fn validate(&self) -> Result<(), SuiteError> {
        let invalid = |message: String| Err(SuiteError::Invalid(message));
        if self.modes.is_empty() {
            return invalid("a suite needs at least one mode".into());
        }
        let mut names = BTreeSet::new();
        for mode in &self.modes {
            if mode.name.is_empty() || !names.insert(&mode.name) {
                return invalid(format!(
                    "mode names must be nonempty and unique: {:?}",
                    mode.name
                ));
            }
        }
        let mut sizes = BTreeSet::new();
        for &size in self.sizes.iter().chain(&self.optional_sizes) {
            if size == 0 || !sizes.insert(size) {
                return invalid(format!(
                    "workgroup sizes must be positive and appear once across sizes and optional sizes: {size}"
                ));
            }
        }
        Ok(())
    }

    // Partition optional sizes into supported and skipped lists, checking
    // both the total lane limit and the limit along the X axis.
    fn split_optional_sizes(&self, limits: &wgpu::Limits) -> (Vec<u32>, Vec<u32>) {
        self.optional_sizes.iter().partition(|&&size| {
            size <= limits.max_compute_invocations_per_workgroup
                && size <= limits.max_compute_workgroup_size_x
        })
    }

    // Create a configuration and set all size-dependent overrides to its lane count.
    fn configuration(&self, name: String, size: u32) -> Configuration {
        let mut config = Configuration::new(name, size);
        for size_override in &self.size_overrides {
            config
                .constants
                .insert(size_override.key(), f64::from(size));
        }
        config
    }
}

// Reject modules left without tests in every mode. The plans must have
// been compiled from the same input modules.
fn ensure_every_module_tested(plans: &[(Mode, TestPlan)]) -> Result<(), SuiteError> {
    let untested: Vec<String> = plans
        .first()
        .map(|(_, plan)| plan.modules_without_tests())
        .unwrap_or_default()
        .iter()
        .filter(|module| {
            plans
                .iter()
                .all(|(_, plan)| plan.modules_without_tests().contains(module))
        })
        .cloned()
        .collect();
    if untested.is_empty() {
        Ok(())
    } else {
        Err(SuiteError::Untested(untested))
    }
}

// Remove optional configurations that fail the resource check, recording
// each reason. Keep required configurations so execution reports an error.
fn omit_unsupported_optional(
    plan: &mut TestPlan,
    optional: &[u32],
    mut check: impl FnMut(&crate::PlannedTest) -> anyhow::Result<()>,
) -> Vec<OmittedTest> {
    let mut omitted = Vec::new();
    plan.retain(|test| {
        if test.id().configuration != INVOCATION
            && optional.contains(&test.workgroup_size())
            && let Err(error) = check(test)
        {
            omitted.push(OmittedTest {
                id: test.id().clone(),
                diagnostic: format!("{error:#}"),
            });
            return false;
        }
        true
    });
    omitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use wesl::resolver::VirtualResolver;

    fn input<'a>(resolver: &'a VirtualResolver<'a>) -> TestInput<'a> {
        TestInput {
            resolver,
            modules: vec!["package::tests".parse().unwrap()],
        }
    }

    fn resolver(source: &str) -> VirtualResolver<'static> {
        let mut resolver = VirtualResolver::new();
        resolver.add_module("package::tests".parse().unwrap(), source.to_owned().into());
        resolver
    }

    #[test]
    fn unsupported_optional_cases_are_reported_but_baseline_remains_mandatory() {
        let resolver =
            resolver("@expects(true) fn test_lane(lane: u32) -> bool { return lane >= 0u; }");
        let suite = Suite {
            sizes: vec![256],
            optional_sizes: vec![257],
            ..Default::default()
        };
        let mut plan = suite
            .compile_mode(&input(&resolver), &suite.modes[0], &[256, 257])
            .unwrap();
        let omitted = omit_unsupported_optional(&mut plan, &suite.optional_sizes, |_| {
            anyhow::bail!("scratch limit")
        });
        assert_eq!(plan.tests().len(), 1);
        assert_eq!(plan.tests()[0].id().configuration, "workgroup_size=256");
        assert_eq!(omitted.len(), 1);
        assert_eq!(omitted[0].id.configuration, "workgroup_size=257");
        assert_eq!(omitted[0].diagnostic, "scratch limit");
    }

    #[test]
    fn every_module_needs_tests_under_some_mode() {
        let resolver = resolver("@if(extra) @expects(1u) fn test_extra() -> u32 { return 1u; }");
        let mut extra = Mode::new("extra");
        extra.features.insert("extra".into(), true);
        let suite = |modes| Suite {
            modes,
            ..Default::default()
        };
        let checked = suite(vec![Mode::new("plain"), extra.clone()])
            .check(&input(&resolver))
            .unwrap();
        assert_eq!(checked.plans[0].1.tests().len(), 0);
        assert_eq!(checked.plans[1].1.tests().len(), 1);
        match suite(vec![Mode::new("plain")]).check(&input(&resolver)) {
            Err(SuiteError::Untested(modules)) => assert_eq!(modules, ["package::tests"]),
            other => panic!("expected an untested module, got {other:?}"),
        }
    }

    #[test]
    fn size_overrides_follow_each_configuration() {
        // Imported overrides use their linked names as configuration keys.
        let mut resolver = resolver(
            "import package::context::SIZE;
             @expects(true) fn test_size(lane: u32) -> bool { return SIZE >= 1u && lane < SIZE; }
             @expects(1u) fn test_single() -> u32 { return SIZE; }",
        );
        resolver.add_module(
            "package::context".parse().unwrap(),
            "override SIZE: u32;".into(),
        );
        let suite = Suite {
            sizes: vec![3, 8],
            size_overrides: vec!["package::context::SIZE".parse().unwrap()],
            ..Default::default()
        };
        let checked = suite.check(&input(&resolver)).unwrap();
        let constants: Vec<_> = checked.plans[0]
            .1
            .tests()
            .iter()
            .map(|test| (test.id().configuration.clone(), test.constants().to_vec()))
            .collect();
        let key = "package::context::SIZE"
            .parse::<SizeOverride>()
            .unwrap()
            .key();
        assert_ne!(key, "SIZE");
        assert_eq!(
            constants,
            [
                ("invocation".into(), vec![(key.clone(), 1.0)]),
                ("workgroup_size=3".into(), vec![(key.clone(), 3.0)]),
                ("workgroup_size=8".into(), vec![(key, 8.0)]),
            ]
        );
        // Removing the configuration value leaves SIZE unset, which must fail compilation.
        let unset = Suite {
            size_overrides: Vec::new(),
            ..suite
        };
        assert!(matches!(
            unset.check(&input(&resolver)),
            Err(SuiteError::Compile { .. })
        ));
    }

    #[test]
    fn invalid_settings_are_rejected_before_compiling() {
        let resolver = resolver("@expects(true) fn test_ok() -> bool { return true; }");
        let invalid =
            |suite: Suite| matches!(suite.check(&input(&resolver)), Err(SuiteError::Invalid(_)));
        assert!(invalid(Suite {
            modes: Vec::new(),
            ..Default::default()
        }));
        assert!(invalid(Suite {
            modes: vec![Mode::new("a"), Mode::new("a")],
            ..Default::default()
        }));
        assert!(invalid(Suite {
            sizes: vec![1, 8],
            optional_sizes: vec![8],
            ..Default::default()
        }));
        assert!(invalid(Suite {
            sizes: vec![0],
            ..Default::default()
        }));
        assert!(!invalid(Suite::default()));
    }

    #[test]
    fn optional_sizes_follow_both_device_limits() {
        let suite = Suite::default();
        let split = |invocations, x| {
            suite.split_optional_sizes(&wgpu::Limits {
                max_compute_invocations_per_workgroup: invocations,
                max_compute_workgroup_size_x: x,
                ..Default::default()
            })
        };
        assert_eq!(split(256, 256), (vec![], vec![257, 511, 512, 1023, 1024]));
        assert_eq!(split(1024, 512), (vec![257, 511, 512], vec![1023, 1024]));
        assert_eq!(split(1024, 1024), (vec![257, 511, 512, 1023, 1024], vec![]));
        assert_eq!(split(300, 1024), (vec![257], vec![511, 512, 1023, 1024]));
    }

    #[test]
    fn size_override_paths_need_a_module() {
        assert!("SIZE".parse::<SizeOverride>().is_err());
        let parsed: SizeOverride = "lib::a::b::SIZE".parse().unwrap();
        assert_eq!(parsed.module, "lib::a::b".parse().unwrap());
        assert_eq!(parsed.name, "SIZE");
    }
}
