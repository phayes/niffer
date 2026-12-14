use crate::{
    CompileError, CompileOptions, Configuration, Filter, Fixtures, Mode, OverrideRef, Runner,
    TestInput, TestPlan, TestReport, compile,
};
use std::collections::BTreeSet;

/// Required lane counts used by the default suite.
const DEFAULT_SIZES: &[u32] = &[1, 2, 3, 7, 8, 31, 32, 64, 127, 128, 255, 256];
/// Additional default lane counts, tested when GPU limits permit.
const DEFAULT_OPTIONAL_SIZES: &[u32] = &[257, 511, 512, 1023, 1024];
/// Report label for tests with no arguments.
const INVOCATION: &str = "invocation";

/// Settings for testing shaders with several combinations of feature flags
/// (modes) and workgroup sizes.
///
/// [`Self::compile`] compiles every mode at required and optional workgroup
/// sizes without a GPU. Call [`CompiledSuite::run`] on its result to run the
/// tests. Optional sizes allow testing larger workgroups on capable GPUs
/// without treating known resource limits on smaller GPUs as errors.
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
/// // Report compilation errors before selecting a GPU.
/// let compiled = Suite::default().compile(&input)?;
/// let runner = Runner::new()?;
/// let report = compiled.run(&runner, &Filter::default());
/// assert!(report.is_success());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Suite {
    /// Data available to `@buffer(name, fixture(set.field))`.
    pub fixtures: Fixtures,
    /// Feature-flag combinations to test. Provide at least one mode, with
    /// distinct names. Each test module must have tests in at least one mode.
    pub modes: Vec<Mode>,
    /// Required lane counts per workgroup for tests with arguments.
    /// Values must be positive and unique. Exceeding a resource limit checked
    /// before execution is an error. Missing subgroup support still skips tests.
    pub sizes: Vec<u32>,
    /// Additional lane counts to try when the GPU supports them. Values must
    /// be positive, unique, and absent from [`Self::sizes`]. Exceeding a resource
    /// limit checked before execution skips the test. Other GPU errors still
    /// count as errors.
    pub optional_sizes: Vec<u32>,
    /// Shader constants to set to the lane count, or `1` for tests with no
    /// arguments. Name each by its declaring module and override name.
    /// Each must have type `u32`, `i32`, or `f32` and accept the configured sizes
    /// without loss. Duplicate references are rejected.
    ///
    /// Tests that do not use a constant are unaffected. Each reference must
    /// match a declaration in a test module or its imports in at least one
    /// mode, even if the declaration is unused.
    pub size_overrides: Vec<OverrideRef>,
}

impl Default for Suite {
    /// Creates one mode named `default` with no features or size overrides.
    /// Required sizes are 1, 2, 3, 7, 8, 31, 32, 64, 127, 128, 255, and 256.
    /// Optional sizes are 257, 511, 512, 1023, and 1024.
    fn default() -> Self {
        Self {
            modes: vec![Mode::new("default")],
            fixtures: Fixtures::new(),
            sizes: DEFAULT_SIZES.to_vec(),
            optional_sizes: DEFAULT_OPTIONAL_SIZES.to_vec(),
            size_overrides: Vec::new(),
        }
    }
}

/// A collection of test plans returned by [`compile()`] or [`Suite::compile`],
/// one for each requested shader mode.
///
/// The compiled tests are ready for execution. Inspect the plans on the CPU,
/// or pass a [`Runner`] and a [`Filter`] to [`Self::run`] to execute them on a
/// GPU and collect results across all modes.
#[derive(Clone, Debug)]
pub struct CompiledSuite {
    /// Each mode paired with its compiled tests, in the order supplied for
    /// compilation. A mode's plan may be empty if its flags exclude all tests.
    pub plans: Vec<(Mode, TestPlan)>,
}

impl CompiledSuite {
    /// Counts compiled test/configuration pairs across all modes. A function
    /// tested at several sizes or in several modes is counted once for each.
    pub fn tests(&self) -> usize {
        self.plans.iter().map(|(_, plan)| plan.tests().len()).sum()
    }

    /// Runs the compiled tests on the runner's GPU, one mode at a time.
    ///
    /// The report has one outcome for every compiled test, including those
    /// excluded by `filter`, which are reported as skipped. Missing subgroup
    /// support also skips tests. Exceeding a checked resource limit skips an
    /// optional configuration and errors on a required one. Other execution
    /// errors are recorded for each affected test. See [`Runner::run`] for
    /// details of each status.
    ///
    /// Check [`SuiteReport::is_success`] for failures and errors.
    pub fn run(&self, runner: &Runner, filter: &Filter) -> SuiteReport {
        let modes = self
            .plans
            .iter()
            .map(|(mode, plan)| {
                let report = runner.run_selected(plan, |test| filter.matches(test.id()));
                let executed_sizes = plan
                    .tests()
                    .iter()
                    .zip(&report.outcomes)
                    .filter(|(test, outcome)| test.is_workgroup() && outcome.actual().is_some())
                    .map(|(test, _)| test.workgroup_size())
                    .collect();
                ModeReport {
                    mode: mode.name.clone(),
                    report,
                    executed_sizes,
                }
            })
            .collect();
        SuiteReport {
            adapter: runner.adapter_info().cloned(),
            modes,
        }
    }
}

/// One mode's results in a [`SuiteReport`].
#[derive(Clone, Debug)]
pub struct ModeReport {
    /// Label from [`Mode::name`].
    pub mode: String,
    /// One outcome for every test compiled in this mode.
    pub report: TestReport,
    /// Lane counts at which at least one workgroup test passed or failed.
    /// Errored and skipped tests, and tests with no arguments, are excluded.
    pub executed_sizes: BTreeSet<u32>,
}

/// Results from [`CompiledSuite::run`], with one outcome for every compiled test.
///
/// Review the skips as well as the pass count: skipped tests have not been
/// checked on this GPU.
#[derive(Clone, Debug, Default)]
pub struct SuiteReport {
    /// GPU adapter information, if available from the runner.
    pub adapter: Option<wgpu::AdapterInfo>,
    /// Results for each mode, in suite order.
    pub modes: Vec<ModeReport>,
}

impl SuiteReport {
    /// Counts passing test/configuration pairs across all modes.
    pub fn passed(&self) -> usize {
        self.modes.iter().map(|mode| mode.report.passed()).sum()
    }

    /// Counts failing test/configuration pairs across all modes.
    pub fn failed(&self) -> usize {
        self.modes.iter().map(|mode| mode.report.failed()).sum()
    }

    /// Counts test/configuration pairs with errors across all modes.
    pub fn errored(&self) -> usize {
        self.modes.iter().map(|mode| mode.report.errored()).sum()
    }

    /// Counts skipped test/configuration pairs across all modes.
    pub fn skipped(&self) -> usize {
        self.modes.iter().map(|mode| mode.report.skipped()).sum()
    }

    /// Returns true if every outcome is passed or skipped, including when no
    /// tests ran.
    pub fn is_success(&self) -> bool {
        self.failed() == 0 && self.errored() == 0
    }
}

impl Suite {
    /// Prepares the supplied test modules for all of this suite's modes,
    /// without using a GPU or running tests.
    ///
    /// Workgroup tests compile at every required and optional size; tests with
    /// no arguments use one lane per group. Each module must declare a test enabled
    /// in at least one mode. Supply source text and imports through `input`'s
    /// resolver, then call [`CompiledSuite::run`] on the result to execute tests.
    ///
    /// Optional sizes must compile successfully too. Tests at these sizes are
    /// skipped when they exceed device limits checked before execution.
    ///
    /// # Errors
    ///
    /// Returns [`CompileError::Invalid`] for invalid settings, including zero
    /// or repeated sizes and empty or duplicate mode names. Other input
    /// requirements and errors are the same as for [`compile()`].
    pub fn compile(&self, input: &TestInput<'_>) -> Result<CompiledSuite, CompileError> {
        self.validate()?;
        let sized = |sizes: &[u32], required| {
            sizes
                .iter()
                .map(|&size| Configuration {
                    required,
                    ..self.configuration(format!("workgroup_size={size}"), size)
                })
                .collect::<Vec<_>>()
        };
        let options = CompileOptions {
            fixtures: self.fixtures.clone(),
            modes: self.modes.clone(),
            invocation: self.configuration(INVOCATION.into(), 1),
            workgroups: [sized(&self.sizes, true), sized(&self.optional_sizes, false)].concat(),
        };
        compile(input, &options)
    }

    // Reject zero sizes and duplicates within or across the two size lists.
    // The shared compile function validates modes and configurations.
    fn validate(&self) -> Result<(), CompileError> {
        let mut sizes = BTreeSet::new();
        for &size in self.sizes.iter().chain(&self.optional_sizes) {
            if size == 0 || !sizes.insert(size) {
                return Err(CompileError::Invalid(format!(
                    "workgroup sizes must be positive and appear once across sizes and optional sizes: {size}"
                )));
            }
        }
        Ok(())
    }

    // Creates settings that assign this lane count to every size override in the suite.
    fn configuration(&self, name: String, size: u32) -> Configuration {
        Configuration {
            size_overrides: self.size_overrides.clone(),
            ..Configuration::new(name, size)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UnresolvedReason;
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
    fn optional_sizes_are_compiled_but_only_baseline_sizes_are_mandatory() {
        // Both size lists must compile. Only baseline sizes and no-argument
        // tests are marked as required for the runner's resource checks.
        let resolver = resolver(
            "@expects(true) fn test_lane(lane: u32) -> bool { return lane >= 0u; }
             @expects(true) fn test_single() -> bool { return true; }",
        );
        let suite = Suite {
            sizes: vec![256],
            optional_sizes: vec![257],
            ..Default::default()
        };
        let compiled = suite.compile(&input(&resolver)).unwrap();
        let tests: Vec<_> = compiled.plans[0]
            .1
            .tests()
            .iter()
            .map(|test| (test.id().configuration.as_str(), test.is_required()))
            .collect();
        assert_eq!(
            tests,
            [
                ("invocation", true),
                ("workgroup_size=256", true),
                ("workgroup_size=257", false),
            ]
        );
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
        let compiled = suite(vec![Mode::new("plain"), extra.clone()])
            .compile(&input(&resolver))
            .unwrap();
        assert_eq!(compiled.plans[0].1.tests().len(), 0);
        assert_eq!(compiled.plans[1].1.tests().len(), 1);
        match suite(vec![Mode::new("plain")]).compile(&input(&resolver)) {
            Err(CompileError::Untested(modules)) => assert_eq!(modules, ["package::tests"]),
            other => panic!("expected an untested module, got {other:?}"),
        }
    }

    #[test]
    fn every_size_override_needs_a_match_under_some_mode() {
        // Without the extra flag, both EXTRA and the test that uses it are disabled.
        let resolver = resolver(
            "@if(extra) override EXTRA: u32 = 1u;
             @if(extra) @expects(true) fn test_extra(lane: u32) -> bool { return lane < EXTRA; }
             @expects(true) fn test_plain() -> bool { return true; }",
        );
        let mut extra = Mode::new("extra");
        extra.features.insert("extra".into(), true);
        let suite = |modes, size_override: &str| Suite {
            modes,
            sizes: vec![3],
            optional_sizes: Vec::new(),
            fixtures: Fixtures::new(),
            size_overrides: vec![size_override.parse().unwrap()],
        };
        let compiled = suite(
            vec![Mode::new("plain"), extra.clone()],
            "package::tests::EXTRA",
        )
        .compile(&input(&resolver))
        .unwrap();
        let sized = &compiled.plans[1].1.tests()[1];
        assert_eq!(sized.id().function, "test_extra");
        assert_eq!(sized.constants(), &[("EXTRA".into(), 3.0)]);

        let unresolved = |modes, size_override: &str| match suite(modes, size_override)
            .compile(&input(&resolver))
        {
            Err(CompileError::UnresolvedOverrides(unresolved)) => unresolved,
            other => panic!("expected an unresolved override, got {other:?}"),
        };
        // No match is possible when the only mode disables EXTRA.
        let missing = unresolved(vec![Mode::new("plain")], "package::tests::EXTRA");
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].reason, UnresolvedReason::NoSuchOverride);
        // Enabling EXTRA cannot make the misspelled name EXTR match.
        let typo = unresolved(
            vec![Mode::new("plain"), extra.clone()],
            "package::tests::EXTR",
        );
        assert_eq!(typo[0].reference.to_string(), "package::tests::EXTR");
        assert_eq!(typo[0].reason, UnresolvedReason::NoSuchOverride);
        // The declaring module must be a test module or one of its imports.
        let stray = unresolved(vec![Mode::new("plain"), extra], "package::other::EXTRA");
        assert_eq!(stray[0].reason, UnresolvedReason::ModuleNotImported);
    }

    #[test]
    fn unmatched_size_overrides_are_reported_with_the_failures_they_cause() {
        // NEEDED has no default value. Misspelling its name in the configuration
        // leaves it without a value and causes compilation to fail.
        let resolver = resolver(
            "override NEEDED: u32;
             @if(extra) override EXTRA: u32 = 1u;
             @expects(true) fn test_lane(lane: u32) -> bool { return lane < NEEDED; }",
        );
        let mut extra = Mode::new("extra");
        extra.features.insert("extra".into(), true);
        let suite = Suite {
            modes: vec![Mode::new("plain"), extra],
            sizes: vec![3],
            optional_sizes: Vec::new(),
            fixtures: Fixtures::new(),
            size_overrides: vec![
                "package::tests::NEDED".parse().unwrap(),
                // EXTRA exists in the extra mode, so it must not be reported as unmatched.
                "package::tests::EXTRA".parse().unwrap(),
            ],
        };
        let error = suite.compile(&input(&resolver)).unwrap_err();
        let CompileError::Modules { errors, unresolved } = &error else {
            panic!("expected module errors, got {error:?}");
        };
        let modes: Vec<_> = errors.iter().map(|e| e.mode.as_str()).collect();
        assert_eq!(modes, ["plain", "extra"]);
        for failure in errors {
            assert!(failure.diagnostic.contains("has no value"), "{error}");
        }
        let references: Vec<_> = unresolved.iter().map(|u| u.reference.to_string()).collect();
        assert_eq!(references, ["package::tests::NEDED"]);
        assert_eq!(unresolved[0].reason, UnresolvedReason::NoSuchOverride);
        let text = error.to_string();
        assert!(
            text.starts_with(
                "modes plain, extra: override `package::tests::NEDED` was not set: \
                 module `package::tests` has no override `NEDED`\n"
            ),
            "{text}"
        );
        assert!(!text.contains("EXTRA"), "{text}");
    }

    #[test]
    fn compile_errors_from_every_mode_are_reported_once_each() {
        // The shared error should appear once with both mode names. The
        // second module adds an error only when the `extra` flag is enabled.
        let mut resolver = resolver("fn test_always() -> u32 { return 1u; }");
        resolver.add_module(
            "package::gated".parse().unwrap(),
            "@expects(1u) fn test_ok() -> u32 { return 1u; }
             @if(extra) fn test_gated() -> u32 { return 1u; }"
                .into(),
        );
        let mut extra = Mode::new("extra");
        extra.features.insert("extra".into(), true);
        let suite = Suite {
            modes: vec![Mode::new("plain"), extra],
            ..Default::default()
        };
        let error = suite
            .compile(&TestInput {
                resolver: &resolver,
                modules: vec![
                    "package::tests".parse().unwrap(),
                    "package::gated".parse().unwrap(),
                ],
            })
            .unwrap_err();

        let CompileError::Modules { errors, .. } = &error else {
            panic!("expected module errors, got {error:?}");
        };
        let failures: Vec<_> = errors
            .iter()
            .map(|e| (e.mode.as_str(), e.module.as_str()))
            .collect();
        assert_eq!(
            failures,
            [
                ("plain", "package::tests"),
                ("extra", "package::tests"),
                ("extra", "package::gated")
            ]
        );
        assert_eq!(
            error.to_string(),
            "modes plain, extra: in test module package::tests: \
             in `test_always` of package::tests (package::tests:1:1)\n\
             test_always: test functions require @expects(...)\n\
             mode extra: in test module package::gated: \
             in `test_gated` of package::gated (package::gated:2:14)\n\
             test_gated: test functions require @expects(...)"
        );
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
            optional_sizes: vec![16],
            size_overrides: vec!["package::context::SIZE".parse().unwrap()],
            ..Default::default()
        };
        let compiled = suite.compile(&input(&resolver)).unwrap();
        let constants: Vec<_> = compiled.plans[0]
            .1
            .tests()
            .iter()
            .map(|test| (test.id().configuration.clone(), test.constants().to_vec()))
            .collect();
        let key = wesl::Mangler::mangle(
            &wesl::mangler::EscapeMangler,
            &"package::context".parse().unwrap(),
            "SIZE",
        );
        assert_ne!(key, "SIZE");
        assert_eq!(
            constants,
            [
                ("invocation".into(), vec![(key.clone(), 1.0)]),
                ("workgroup_size=3".into(), vec![(key.clone(), 3.0)]),
                ("workgroup_size=8".into(), vec![(key.clone(), 8.0)]),
                ("workgroup_size=16".into(), vec![(key, 16.0)]),
            ]
        );
        // Removing the configuration value leaves SIZE unset, which must fail compilation.
        let unset = Suite {
            size_overrides: Vec::new(),
            ..suite
        };
        assert!(matches!(
            unset.compile(&input(&resolver)),
            Err(CompileError::Modules { .. })
        ));
    }

    #[test]
    fn invalid_settings_are_rejected_before_compiling() {
        let resolver = resolver("@expects(true) fn test_ok() -> bool { return true; }");
        let invalid = |suite: Suite| {
            matches!(
                suite.compile(&input(&resolver)),
                Err(CompileError::Invalid(_))
            )
        };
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
    fn size_override_paths_need_a_module() {
        assert!("SIZE".parse::<OverrideRef>().is_err());
        assert!("lib::a::".parse::<OverrideRef>().is_err());
        let parsed: OverrideRef = "lib::a::b::SIZE".parse().unwrap();
        assert_eq!(parsed.module, "lib::a::b".parse().unwrap());
        assert_eq!(parsed.name, "SIZE");
    }
}
