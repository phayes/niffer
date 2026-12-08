use crate::{Component, ModeOutcome, SuiteReport, TestReport, ValueShape};
use std::{collections::BTreeSet, io};

/// Maximum lane indices and mismatch details shown per failing test.
const SHOWN: usize = 8;

/// Formats suite results using the same text output as `niffer test`.
///
/// Includes GPU information when available, skips, filter counts, failures,
/// and totals for each mode. Failure details are limited to eight mismatches
/// per test. Set `verbose` to also list passing tests. Write errors from `out`
/// are returned to the caller.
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
    for size in &report.skipped_sizes {
        writeln!(
            out,
            "SKIP workgroup_size={size}: exceeds device invocation or X-dimension limit"
        )?;
    }
    for mode in &report.modes {
        let (report, filtered_out, omitted, executed_sizes) = match &mode.outcome {
            ModeOutcome::Ran {
                report,
                filtered_out,
                omitted,
                executed_sizes,
            } => (report, filtered_out, omitted, executed_sizes),
            ModeOutcome::Skipped { reason } => {
                writeln!(out, "SKIP mode {}: {reason}", mode.mode)?;
                continue;
            }
        };
        writeln!(out, "Mode: {}", mode.mode)?;
        if *filtered_out > 0 {
            writeln!(out, "{filtered_out} test/configuration(s) filtered out.")?;
        }
        for test in omitted {
            writeln!(
                out,
                "SKIP {}::{} [{}]: {}",
                test.id.module, test.id.function, test.id.configuration, test.diagnostic
            )?;
        }
        if !omitted.is_empty() {
            writeln!(
                out,
                "{} optional test/configuration(s) omitted due to device resource limits.",
                omitted.len()
            )?;
        }
        write_test_report(out, report, verbose)?;
        writeln!(out, "Executed workgroup sizes: {executed_sizes:?}")?;
    }
    Ok(())
}

/// Formats one plan's results, grouped by module and configuration, followed
/// by pass and fail counts. Shows up to eight mismatches per failing test.
/// Set `verbose` to also list passing tests.
///
/// Use this to print [`crate::RunError::completed`] after an interrupted run;
/// those results are not in the suite report passed to [`write_report`].
/// Returns any write error from `out`.
pub fn write_test_report(
    out: &mut impl io::Write,
    report: &TestReport,
    verbose: bool,
) -> io::Result<()> {
    let mut previous = None;
    for result in &report.outcomes {
        if result.passed() && !verbose {
            continue;
        }

        // Start a heading when the displayed module or configuration changes.
        let group = (&result.id.module, &result.id.configuration);
        if previous != Some(group) {
            writeln!(out, "{} [{}]", result.id.module, result.id.configuration)?;
            previous = Some(group);
        }
        if result.passed() {
            writeln!(out, "  PASS {}", result.id.function)?;
            continue;
        }

        // Collect failed component indices. Flatten matrix coordinates column
        // by column, then summarize the affected lanes.
        let indices: BTreeSet<_> = result
            .failures
            .iter()
            .map(|f| match f.component {
                Component::Scalar => 0,
                Component::Vector(i) | Component::Array(i) => i,
                Component::Matrix { column, row } => match result.expected.shape {
                    ValueShape::Matrix { rows, .. } => column * rows + row,
                    _ => unreachable!("matrix component of a non-matrix value"),
                },
            })
            .collect();
        let mut summary = format!(
            "failed assertions {:?} of {}",
            Vec::from_iter(indices),
            result.expected.components.len()
        );
        if result.actual.len() > 1 {
            let lanes: BTreeSet<_> = result.failures.iter().map(|f| f.lane).collect();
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
                result.actual.len()
            ));
        }

        // Limit detailed mismatches to keep large workgroup failures readable.
        writeln!(out, "  FAIL {} ({summary})", result.id.function)?;
        for failure in result.failures.iter().take(SHOWN) {
            writeln!(
                out,
                "    lane {} {:?}: expected {}, received {}",
                failure.lane, failure.component, failure.expected, failure.actual
            )?;
        }
        if result.failures.len() > SHOWN {
            writeln!(
                out,
                "    … {} more mismatches",
                result.failures.len() - SHOWN
            )?;
        }
    }
    writeln!(
        out,
        "{} passed, {} failed.",
        report.passed(),
        report.failed()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Failure, ModeReport, OmittedTest, ScalarValue, TestId, TestOutcome, Value};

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
        TestOutcome {
            id: id(function, &format!("workgroup_size={lanes}")),
            expected: value(true),
            actual: (0..lanes)
                .map(|lane| value(!failing.contains(&lane)))
                .collect(),
            failures: failing
                .iter()
                .map(|&lane| Failure {
                    lane,
                    component: Component::Scalar,
                    actual: ScalarValue::Bool(false),
                    expected: ScalarValue::Bool(true),
                })
                .collect(),
        }
    }

    #[test]
    fn report_lists_skips_failures_and_totals() {
        let report = SuiteReport {
            adapter: None,
            skipped_sizes: vec![1024],
            modes: vec![
                ModeReport {
                    mode: "plain".into(),
                    outcome: ModeOutcome::Ran {
                        report: TestReport {
                            outcomes: vec![
                                outcome("test_ok", 3, &[]),
                                outcome("test_bad", 10, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
                            ],
                        },
                        filtered_out: 2,
                        omitted: vec![OmittedTest {
                            id: id("test_big", "workgroup_size=512"),
                            diagnostic: "too much workgroup storage".into(),
                        }],
                        executed_sizes: [3, 10].into(),
                    },
                },
                ModeReport {
                    mode: "subgroups".into(),
                    outcome: ModeOutcome::Skipped {
                        reason: "adapter does not support SUBGROUP".into(),
                    },
                },
            ],
        };
        let mut out = Vec::new();
        write_report(&mut out, &report, false).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "SKIP workgroup_size=1024: exceeds device invocation or X-dimension limit\n\
             Mode: plain\n\
             2 test/configuration(s) filtered out.\n\
             SKIP package::lanes::test_big [workgroup_size=512]: too much workgroup storage\n\
             1 optional test/configuration(s) omitted due to device resource limits.\n\
             package::lanes [workgroup_size=10]\n  \
             FAIL test_bad (failed assertions [0] of 1 in 10 of 10 lanes: [0, 1, 2, 3, 4, 5, 6, 7, …])\n    \
             lane 0 Scalar: expected true, received false\n    \
             lane 1 Scalar: expected true, received false\n    \
             lane 2 Scalar: expected true, received false\n    \
             lane 3 Scalar: expected true, received false\n    \
             lane 4 Scalar: expected true, received false\n    \
             lane 5 Scalar: expected true, received false\n    \
             lane 6 Scalar: expected true, received false\n    \
             lane 7 Scalar: expected true, received false\n    \
             … 2 more mismatches\n\
             1 passed, 1 failed.\n\
             Executed workgroup sizes: {3, 10}\n\
             SKIP mode subgroups: adapter does not support SUBGROUP\n"
        );
        assert_eq!((report.passed(), report.failed()), (1, 1));
        assert!(!report.is_success());
    }
}
