use crate::{CompiledModule, SkipReason, Status, SuiteReport, TestReport};
use std::{collections::BTreeSet, io};

/// Writes a text report for results from [`compile_modules`](crate::compile_modules).
/// The CLI uses this format for shaders listed in `[compile] dirs`.
///
/// A module with only successful results gets one line, such as
/// `  OK package::blur (plain, wide)`. A module with failures gets a `FAIL`
/// line for each distinct diagnostic, listing the modes that reported it.
/// Successful modes for that module are omitted. The final line gives the
/// number of modules compiled, or the number that failed.
///
/// Returns any error encountered while writing to `out`.
pub fn write_module_report(out: &mut impl io::Write, modules: &[CompiledModule]) -> io::Result<()> {
    // Preserve the input order when listing unique modules and modes.
    let mut names: Vec<&str> = Vec::new();
    let mut modes: Vec<&str> = Vec::new();
    for compiled in modules {
        if !names.contains(&compiled.module.as_str()) {
            names.push(&compiled.module);
        }
        if !modes.contains(&compiled.mode.as_str()) {
            modes.push(&compiled.mode);
        }
    }

    // Show a shared diagnostic once, with all the modes that reported it.
    let mut failed = 0;
    for name in &names {
        let results = modules.iter().filter(|m| m.module == *name);
        let mut failures: Vec<(&str, Vec<&str>)> = Vec::new();
        let mut passed = Vec::new();
        for compiled in results {
            match &compiled.result {
                Ok(_) => passed.push(compiled.mode.as_str()),
                Err(error) => match failures
                    .iter_mut()
                    .find(|(diagnostic, _)| *diagnostic == error.diagnostic)
                {
                    Some((_, modes)) => modes.push(&compiled.mode),
                    None => failures.push((&error.diagnostic, vec![&compiled.mode])),
                },
            }
        }
        if failures.is_empty() {
            writeln!(out, "  OK {name} ({})", passed.join(", "))?;
            continue;
        }
        failed += 1;
        for (diagnostic, modes) in failures {
            writeln!(out, "  FAIL {name} ({}): {diagnostic}", modes.join(", "))?;
        }
    }
    if failed == 0 {
        writeln!(
            out,
            "Compiled {} module(s) in {} mode(s).",
            names.len(),
            modes.len()
        )
    } else {
        writeln!(
            out,
            "{failed} of {} module(s) failed to compile.",
            names.len()
        )
    }
}

/// Maximum lane indices and mismatch details shown per failing test.
const SHOWN: usize = 8;

/// Formats suite results using the same text output as `niffer test`.
///
/// Includes GPU information when available, then each mode's results as
/// [`write_test_report`] formats them, followed by the workgroup sizes that
/// ran. Write errors from `out` are returned to the caller.
///
/// ```
/// use niffer::{SuiteReport, write_report};
///
/// let mut out = Vec::new();
/// write_report(&mut out, &SuiteReport::default(), false)?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn write_report(
    out: &mut impl io::Write,
    report: &SuiteReport,
    verbose: bool,
) -> io::Result<()> {
    if let Some(info) = &report.adapter {
        writeln!(out, "GPU: {} ({:?})", info.name, info.backend)?;
    }
    for mode in &report.modes {
        writeln!(out, "Mode: {}", mode.mode)?;
        write_test_report(out, &mode.report, verbose)?;
        writeln!(out, "Executed workgroup sizes: {:?}", mode.executed_sizes)?;
    }
    Ok(())
}

/// Formats one plan's results, followed by counts for each status.
///
/// - Skipped tests are summarized first, as one line per reason with a count.
/// - Failures and errors are then listed, grouped by module and
///   configuration. Each failing test shows up to eight mismatches.
/// - Set `verbose` to also list passing tests and each test skipped for a
///   reason other than being excluded by the runner's selection.
///
/// Returns any write error from `out`.
pub fn write_test_report(
    out: &mut impl io::Write,
    report: &TestReport,
    verbose: bool,
) -> io::Result<()> {
    // Summarize skips by reason, in the order each reason first appears.
    let mut skips: Vec<(&SkipReason, usize)> = Vec::new();
    for result in &report.outcomes {
        if let Status::Skipped(reason) = &result.status {
            match skips.iter_mut().find(|(seen, _)| *seen == reason) {
                Some((_, count)) => *count += 1,
                None => skips.push((reason, 1)),
            }
        }
    }
    for (reason, count) in skips {
        match reason {
            SkipReason::Filtered => {
                writeln!(out, "{count} test/configuration(s) filtered out.")?;
            }
            _ => writeln!(out, "SKIP {count} test/configuration(s): {reason}")?,
        }
    }

    let mut previous = None;
    for result in &report.outcomes {
        let listed = match &result.status {
            Status::Failed { .. } | Status::Errored { .. } => true,
            Status::Skipped(SkipReason::Filtered) => false,
            Status::Passed { .. } | Status::Skipped(_) => verbose,
        };
        if !listed {
            continue;
        }

        // Start a heading when the displayed module or configuration changes.
        let group = (&result.id.module, &result.id.configuration);
        if previous != Some(group) {
            writeln!(out, "{} [{}]", result.id.module, result.id.configuration)?;
            previous = Some(group);
        }
        let (actual, failures) = match &result.status {
            Status::Passed { .. } => {
                writeln!(out, "  PASS {}", result.id.function)?;
                continue;
            }
            Status::Skipped(reason) => {
                writeln!(out, "  SKIP {} ({reason})", result.id.function)?;
                continue;
            }
            Status::Errored { diagnostic } => {
                writeln!(out, "  ERROR {}: {diagnostic}", result.id.function)?;
                continue;
            }
            Status::Failed { actual, failures } => (actual, failures),
        };

        // List each mismatched component once, then summarize which lanes failed.
        let indices: BTreeSet<_> = failures.iter().map(|f| f.index).collect();
        let mut summary = format!(
            "failed assertions {:?} of {}",
            Vec::from_iter(indices),
            result.expected.components.len()
        );
        if result.dispatch != [1; 3] {
            // Components from the same invocation are consecutive in readback order.
            let count = failures
                .chunk_by(|a, b| a.workgroup == b.workgroup && a.lane == b.lane)
                .count();
            summary.push_str(&format!(
                " in {count} of {} invocations across grid {:?}",
                actual.len(),
                result.dispatch
            ));
        } else if actual.len() > 1 {
            let lanes: BTreeSet<_> = failures.iter().map(|f| f.lane).collect();
            let shown = lanes
                .iter()
                .take(SHOWN)
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let more = if lanes.len() > SHOWN { ", …" } else { "" };
            summary.push_str(&format!(
                " in {} of {} lanes: [{shown}{more}]",
                lanes.len(),
                actual.len()
            ));
        }

        // Limit detailed mismatches to keep large workgroup failures readable.
        writeln!(out, "  FAIL {} ({summary})", result.id.function)?;
        for failure in failures.iter().take(SHOWN) {
            write!(out, "    ")?;
            if result.dispatch != [1; 3] {
                write!(out, "workgroup {:?}, ", failure.workgroup)?;
            }
            writeln!(
                out,
                "lane {} {:?}: expected {}, received {}",
                failure.lane,
                result.expected.shape.component(failure.index),
                failure.expected,
                failure.actual
            )?;
        }
        if failures.len() > SHOWN {
            writeln!(out, "    … {} more mismatches", failures.len() - SHOWN)?;
        }
    }
    writeln!(
        out,
        "{} passed, {} failed, {} errored, {} skipped.",
        report.passed(),
        report.failed(),
        report.errored(),
        report.skipped()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Failure, LimitError, ModeReport, ScalarValue, TestId, TestOutcome, Value, ValueShape,
    };

    fn id(function: &str, configuration: &str) -> TestId {
        TestId {
            module: "package::lanes".into(),
            function: function.into(),
            configuration: configuration.into(),
        }
    }

    // Build a result with `lanes` invocations; only the listed lanes fail.
    fn outcome(function: &str, lanes: u32, failing: &[u32]) -> TestOutcome {
        let value = |ok| Value {
            shape: ValueShape::Scalar,
            components: vec![ScalarValue::Bool(ok)],
        };
        let actual = (0..lanes)
            .map(|lane| value(!failing.contains(&lane)))
            .collect();
        let failures: Vec<_> = failing
            .iter()
            .map(|&lane| Failure {
                workgroup: [0; 3],
                lane,
                index: 0,
                actual: ScalarValue::Bool(false),
                expected: ScalarValue::Bool(true),
            })
            .collect();
        TestOutcome {
            dispatch: [1; 3],
            id: id(function, &format!("workgroup_size={lanes}")),
            expected: value(true),
            status: if failures.is_empty() {
                Status::Passed { actual }
            } else {
                Status::Failed { actual, failures }
            },
        }
    }

    // Build an errored or skipped outcome for a test configured with `lanes` lanes.
    fn unrun(function: &str, lanes: u32, status: Status) -> TestOutcome {
        TestOutcome {
            status,
            ..outcome(function, lanes, &[])
        }
    }

    fn sample() -> SuiteReport {
        let limit = || {
            Status::Skipped(SkipReason::DeviceLimit(LimitError::WorkgroupSize {
                size: 512,
            }))
        };
        let subgroup = || Status::Skipped(SkipReason::MissingFeature("SUBGROUP".into()));
        let filtered = || Status::Skipped(SkipReason::Filtered);
        SuiteReport {
            adapter: None,
            modes: vec![
                ModeReport {
                    mode: "plain".into(),
                    report: TestReport {
                        outcomes: vec![
                            unrun("test_other", 3, filtered()),
                            outcome("test_ok", 3, &[]),
                            unrun("test_another", 10, filtered()),
                            outcome("test_bad", 10, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
                            unrun(
                                "test_broken",
                                10,
                                Status::Errored {
                                    diagnostic: "GPU rejected the test harness".into(),
                                },
                            ),
                            unrun("test_ok", 512, limit()),
                            unrun("test_bad", 512, limit()),
                        ],
                    },
                    executed_sizes: [3, 10].into(),
                },
                ModeReport {
                    mode: "subgroups".into(),
                    report: TestReport {
                        outcomes: vec![unrun("test_ok", 3, subgroup())],
                    },
                    executed_sizes: BTreeSet::new(),
                },
            ],
        }
    }

    const FAILURE: &str = "  FAIL test_bad (failed assertions [0] of 1 in 10 of 10 lanes: [0, 1, 2, 3, 4, 5, 6, 7, …])\n    \
         lane 0 Scalar: expected true, received false\n    \
         lane 1 Scalar: expected true, received false\n    \
         lane 2 Scalar: expected true, received false\n    \
         lane 3 Scalar: expected true, received false\n    \
         lane 4 Scalar: expected true, received false\n    \
         lane 5 Scalar: expected true, received false\n    \
         lane 6 Scalar: expected true, received false\n    \
         lane 7 Scalar: expected true, received false\n    \
         … 2 more mismatches\n";

    #[test]
    fn report_lists_skips_failures_errors_and_totals() {
        let report = sample();
        let mut out = Vec::new();
        write_report(&mut out, &report, false).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!(
                "Mode: plain\n\
                 2 test/configuration(s) filtered out.\n\
                 SKIP 2 test/configuration(s): workgroup size 512 exceeds device limits\n\
                 package::lanes [workgroup_size=10]\n\
                 {FAILURE}  \
                 ERROR test_broken: GPU rejected the test harness\n\
                 1 passed, 1 failed, 1 errored, 4 skipped.\n\
                 Executed workgroup sizes: {{3, 10}}\n\
                 Mode: subgroups\n\
                 SKIP 1 test/configuration(s): device does not support SUBGROUP\n\
                 0 passed, 0 failed, 0 errored, 1 skipped.\n\
                 Executed workgroup sizes: {{}}\n"
            )
        );
        assert_eq!(
            (
                report.passed(),
                report.failed(),
                report.errored(),
                report.skipped()
            ),
            (1, 1, 1, 5)
        );
        assert!(!report.is_success());
    }

    #[test]
    fn verbose_report_also_lists_passes_and_unfiltered_skips() {
        let mut out = Vec::new();
        write_test_report(&mut out, &sample().modes[0].report, true).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!(
                "2 test/configuration(s) filtered out.\n\
                 SKIP 2 test/configuration(s): workgroup size 512 exceeds device limits\n\
                 package::lanes [workgroup_size=3]\n  \
                 PASS test_ok\n\
                 package::lanes [workgroup_size=10]\n\
                 {FAILURE}  \
                 ERROR test_broken: GPU rejected the test harness\n\
                 package::lanes [workgroup_size=512]\n  \
                 SKIP test_ok (workgroup size 512 exceeds device limits)\n  \
                 SKIP test_bad (workgroup size 512 exceeds device limits)\n\
                 1 passed, 1 failed, 1 errored, 4 skipped.\n"
            )
        );
    }

    #[test]
    fn errors_fail_a_report_but_skips_do_not() {
        let report = |status| TestReport {
            outcomes: vec![outcome("test_ok", 3, &[]), unrun("test_x", 3, status)],
        };
        assert!(report(Status::Skipped(SkipReason::Filtered)).is_success());
        assert!(
            !report(Status::Errored {
                diagnostic: "lost".into()
            })
            .is_success()
        );
    }
}
