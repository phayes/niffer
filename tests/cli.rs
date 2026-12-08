use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
use tempfile::TempDir;

// Copies the `basic` fixture project into a new temporary directory.
fn fixture() -> TempDir {
    let temp = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/basic");
    for entry in walkdir::WalkDir::new(&source) {
        let entry = entry.unwrap();
        let target = temp
            .path()
            .join(entry.path().strip_prefix(&source).unwrap());
        if entry.file_type().is_dir() {
            fs::create_dir_all(&target).unwrap();
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
    temp
}

// Runs `niffer` in `dir` with `args`.
fn niffer(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_niffer"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

// Replaces `from` with `to` in the fixture file at `path`, which must contain it.
fn edit(dir: &Path, path: &str, from: &str, to: &str) {
    let path = dir.join(path);
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains(from), "{} lacks {from:?}", path.display());
    fs::write(path, text.replace(from, to)).unwrap();
}

#[test]
fn check_compiles_every_mode_from_a_nested_directory() {
    let project = fixture();
    let output = niffer(&project.path().join("shaders/math"), &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
    // The plain mode has one workgroup test at four sizes (three required,
    // one optional) and two no-argument tests. Wide adds test_wide_only.
    assert_eq!(
        stdout(&output),
        "Compiled 13 test/configuration(s) in 2 mode(s).\n"
    );

    let output = niffer(
        project.path(),
        &["check", "--mode", "plain", "--sizes", "4"],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    // --sizes replaces the required sizes; the optional size is still compiled.
    assert_eq!(
        stdout(&output),
        "Compiled 4 test/configuration(s) in 1 mode(s).\n"
    );
}

#[test]
fn check_reports_modules_without_tests_in_any_mode() {
    let project = fixture();
    edit(
        project.path(),
        "shaders/math/div.test.wesl",
        "@if(wide)",
        "@if(never)",
    );
    // div still has other tests, so add a file whose only test is gated.
    fs::write(
        project.path().join("shaders/gated.test.wesl"),
        "@if(never) @expects(1u) fn test_never() -> u32 { return 1u; }",
    )
    .unwrap();
    let output = niffer(project.path(), &["check"]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("package::gated"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn unknown_modes_and_bad_config_paths_are_errors() {
    let project = fixture();
    let output = niffer(project.path(), &["check", "--mode", "nope"]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("unknown mode `nope`"),
        "{}",
        stderr(&output)
    );

    let output = niffer(
        project.path(),
        &["check", "--config", "shaders/context.wesl"],
    );
    assert!(!output.status.success());
    assert!(stderr(&output).contains("--config"), "{}", stderr(&output));
}

#[test]
fn export_writes_one_file_per_mode_and_module() {
    let project = fixture();
    let out = project.path().join("wgsl");
    let output = niffer(project.path(), &["export-wgsl", out.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        stdout(&output).starts_with("Wrote 4 WGSL file(s)"),
        "{}",
        stdout(&output)
    );

    let read = |path: &str| fs::read_to_string(out.join(path)).unwrap();
    let lanes = read("plain/package/lanes.wgsl");
    assert!(lanes.contains("@compute"), "{lanes}");
    // Required and optional sizes share one file. Their values must not be
    // fixed in the shader's workgroup_size attributes.
    for size in [3, 8, 64] {
        assert!(
            !lanes.contains(&format!("@workgroup_size({size})")),
            "{lanes}"
        );
    }
    // Only the wide mode enables the `wide` flag and includes test_wide_only.
    assert!(!read("plain/package/math/div.wgsl").contains("test_wide_only"));
    assert!(read("wide/package/math/div.wgsl").contains("test_wide_only"));
    let files: Vec<PathBuf> = walkdir::WalkDir::new(&out)
        .into_iter()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    assert_eq!(files.len(), 4);
}

// The tests below need a GPU adapter.

#[test]
fn test_reports_failures_and_exits_nonzero() {
    let project = fixture();
    edit(
        project.path(),
        "shaders/math/div.test.wesl",
        "@expects(4u)",
        "@expects(5u)",
    );
    let output = niffer(project.path(), &["test"]);
    assert!(!output.status.success());
    let text = stdout(&output);
    assert!(text.contains("Mode: plain\npackage::math::div [invocation]\n  FAIL test_rounds_up (failed assertions [0] of 1)\n    lane 0 Scalar: expected 5u, received 4u\n"), "{text}");
    assert!(
        text.contains("5 passed, 1 failed, 0 errored, 0 skipped."),
        "{text}"
    );
    assert!(text.contains("2 test(s) failed, 0 errored."), "{text}");
    // Passing tests are listed only with --verbose.
    assert!(!text.contains("PASS"), "{text}");
}

#[test]
fn test_filters_by_a_relative_part_of_the_full_name() {
    let project = fixture();
    let output = niffer(
        project.path(),
        &["test", "-v", "--mode", "wide", "math::div::test_wide"],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("  PASS test_wide_only\n"), "{text}");
    assert!(!text.contains("test_rounds_up"), "{text}");
    assert!(!text.contains("test_lane_sum"), "{text}");
    assert!(
        text.contains("1 passed, 0 failed, 0 errored, 6 skipped."),
        "{text}"
    );
    assert!(
        text.contains("6 test/configuration(s) filtered out."),
        "{text}"
    );
}

// Exercises array results and ordered dispatches through project discovery,
// modes, required/optional sizes, export, and CLI reporting.
fn storage_project() -> TempDir {
    let project = fixture();
    fs::write(
        project.path().join("shaders/storage.test.wesl"),
        r#"
        @group(1) @binding(0) var<storage, read_write> words: array<atomic<u32>>;
        @group(1) @binding(1) var<storage, read> view: array<u32>;
        fn seed(lane: u32) {
            if lane == 0u {
                for (var i = 0u; i < 5u; i++) { atomicStore(&words[i], i + 1u); }
            }
        }
        fn double(lane: u32) {
            if lane == 0u {
                for (var i = 0u; i < 5u; i++) {
                    atomicStore(&words[i], atomicLoad(&words[i]) * 2u);
                }
            }
        }
        @buffer(words, 5u, 99u)
        @buffer_view(view, words)
        @setup(seed) @setup(double)
        @expects(array(2u, 4u, 6u, 8u, 10u))
        fn test_storage(lane: u32) -> array<u32, 5> {
            return array(view[0], view[1], view[2], view[3], view[4]);
        }
        "#,
    )
    .unwrap();
    project
}

#[test]
fn check_and_export_include_array_tests_and_setup_entry_points() {
    let project = storage_project();
    let output = niffer(project.path(), &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        stdout(&output),
        "Compiled 21 test/configuration(s) in 2 mode(s).\n"
    );

    let out = project.path().join("wgsl");
    let output = niffer(project.path(), &["export-wgsl", out.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    let shader = fs::read_to_string(out.join("plain/package/storage.wgsl")).unwrap();
    assert_eq!(shader.matches("@compute").count(), 3);
    assert!(shader.contains("@group(1)"), "{shader}");
    assert!(!shader.contains("@buffer") && !shader.contains("@setup"));
}

#[test]
fn storage_setup_runs_at_each_size_and_array_failures_are_reported() {
    let project = storage_project();
    let output = niffer(project.path(), &["test", "--mode", "plain", "storage"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(
        text.contains("4 passed, 0 failed, 0 errored, 6 skipped."),
        "{text}"
    );
    assert!(
        text.contains("Executed workgroup sizes: {1, 3, 8, 64}"),
        "{text}"
    );

    edit(
        project.path(),
        "shaders/storage.test.wesl",
        "@expects(array(2u, 4u, 6u, 8u, 10u))",
        "@expects(array(2u, 4u, 6u, 8u, 11u))",
    );
    let output = niffer(project.path(), &["test", "--mode", "plain", "storage"]);
    assert!(!output.status.success());
    let text = stdout(&output);
    assert!(text.contains("failed assertions [4] of 5"), "{text}");
    assert!(
        text.contains("lane 0 Array(4): expected 11u, received 10u"),
        "{text}"
    );
    assert!(text.contains("4 test(s) failed, 0 errored."), "{text}");
}

#[test]
fn example_project_compiles_and_passes() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let config = examples.to_str().unwrap();

    // Check that the examples compile in both modes at every required and
    // optional size, without needing a GPU.
    let output = niffer(&examples, &["check", "--config", config]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        stdout(&output),
        "Compiled 75 test/configuration(s) in 2 mode(s).\n"
    );

    // Attempt both modes on the GPU, including optional sizes when supported.
    // The precise mode has one additional test selected by @if.
    let output = niffer(&examples, &["test", "--config", config]);
    assert!(output.status.success(), "{}", stdout(&output));
    let text = stdout(&output);
    assert!(
        text.contains("38 passed, 0 failed, 0 errored, 0 skipped."),
        "{text}"
    );
    assert!(
        text.contains("37 passed, 0 failed, 0 errored, 0 skipped."),
        "{text}"
    );
}

#[test]
fn check_rejects_size_overrides_that_match_nothing() {
    let project = fixture();
    // Keep the valid size override so the only failure comes from the added typo.
    edit(
        project.path(),
        "niffer.toml",
        "\"basic::context::GROUP_SIZE\"",
        "\"basic::context::GROUP_SIZE\", \"basic::context::GROUP_SIZ\"",
    );
    let output = niffer(project.path(), &["check"]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("module `basic::context` has no override `GROUP_SIZ`"),
        "{}",
        stderr(&output)
    );

    // Replacing the valid entry with the typo leaves GROUP_SIZE without a
    // value. Report the typo alongside the resulting compilation error.
    let project = fixture();
    edit(
        project.path(),
        "niffer.toml",
        "basic::context::GROUP_SIZE",
        "basic::context::GROUP_SIZ",
    );
    let output = niffer(project.path(), &["check"]);
    assert!(!output.status.success());
    let text = stderr(&output);
    assert!(
        text.contains("module `basic::context` has no override `GROUP_SIZ`"),
        "{text}"
    );
    assert!(text.contains("has no value"), "{text}");
}
