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
fn check_links_a_local_project_from_its_own_wesl_root() {
    let project = fixture();
    let root = project.path();
    let dep = root.join("vendor/crates/math");
    fs::create_dir_all(&dep).unwrap();
    fs::write(
        dep.join("wesl.toml"),
        "edition = \"2026_pre\"\nroot = \"../../src\"\n",
    )
    .unwrap();
    fs::create_dir(root.join("vendor/src")).unwrap();
    fs::rename(
        root.join("shaders/math/div.wesl"),
        root.join("vendor/src/div.wesl"),
    )
    .unwrap();
    edit(
        root,
        "wesl.toml",
        "root = \"shaders\"",
        "[dependencies]\nops = { path = \"vendor/crates/math\" }",
    );
    edit(root, "shaders/math/div.test.wesl", "basic::math::", "ops::");
    let output = niffer(&root.join("shaders/math"), &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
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
    // One shader per mode and module, each with its test manifest beside it.
    let mut names: Vec<String> = files
        .iter()
        .map(|f| {
            f.strip_prefix(&out)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "plain/package/lanes.tests.json",
            "plain/package/lanes.wgsl",
            "plain/package/math/div.tests.json",
            "plain/package/math/div.wgsl",
            "wide/package/lanes.tests.json",
            "wide/package/lanes.wgsl",
            "wide/package/math/div.tests.json",
            "wide/package/math/div.wgsl",
        ]
    );
}

// Copy the basic fixture and configure its `consumers` directory for `[compile]`.
fn consumer_fixture() -> TempDir {
    let project = fixture();
    let config = project.path().join("niffer.toml");
    let text = fs::read_to_string(&config).unwrap();
    fs::write(
        config,
        format!("{text}\n[compile]\ndirs = [\"consumers\"]\n"),
    )
    .unwrap();
    project
}

#[test]
fn check_compiles_consumer_shaders_in_every_mode() {
    let project = consumer_fixture();
    let output = niffer(project.path(), &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
    // The intentionally invalid `ignored.test.wesl` must be excluded by its suffix.
    assert_eq!(
        stdout(&output),
        "Shaders from [compile] dirs:\n\
         \x20 OK package::blur (plain, wide)\n\
         \x20 OK package::common (plain, wide)\n\
         Compiled 2 module(s) in 2 mode(s).\n\
         Compiled 13 test/configuration(s) in 2 mode(s).\n"
    );

    // Selecting a mode limits shader compilation as well as test compilation.
    let output = niffer(project.path(), &["check", "--mode", "wide"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        stdout(&output).contains("  OK package::blur (wide)\n"),
        "{}",
        stdout(&output)
    );
}

// The consumer relies on its import to enable ray queries. Removing the
// library's directive should make the same consumer fail in `niffer check`.
#[test]
fn check_accepts_ray_queries_only_when_enabled() {
    let project = consumer_fixture();
    let library = "enable wgpu_ray_query;
        public fn blocked(scene: acceleration_structure, start: vec3f, towards: vec3f) -> bool {
            var query: ray_query;
            rayQueryInitialize(&query, scene, RayDesc(4u, 0xffu, 0.0, 1.0, start, towards));
            while rayQueryProceed(&query) {}
            return rayQueryGetCommittedIntersection(&query).kind != RAY_QUERY_INTERSECTION_NONE;
        }";
    let consumer = "import basic::trace::blocked;
        @group(0) @binding(0) var scene: acceleration_structure;
        @group(0) @binding(1) var<storage, read_write> result: u32;
        @compute @workgroup_size(1) fn main() {
            result = u32(blocked(scene, vec3f(), vec3f(0.0, 0.0, 1.0)));
        }";
    fs::write(project.path().join("shaders/trace.wesl"), library).unwrap();
    fs::write(project.path().join("consumers/shadow.wesl"), consumer).unwrap();
    let output = niffer(project.path(), &["check"]);
    assert!(output.status.success(), "{}", stdout(&output));
    assert!(
        stdout(&output).contains("  OK package::shadow (plain, wide)\n"),
        "{}",
        stdout(&output)
    );

    edit(
        project.path(),
        "shaders/trace.wesl",
        "enable wgpu_ray_query;",
        "",
    );
    let output = niffer(project.path(), &["check"]);
    assert!(!output.status.success(), "{}", stdout(&output));
    assert!(
        stdout(&output).contains("FAIL package::shadow")
            && stdout(&output).contains("wgpu_ray_query"),
        "{}",
        stdout(&output)
    );
}

#[test]
fn consumer_failures_are_mapped_to_source_and_stop_other_commands() {
    let project = consumer_fixture();
    // Add a type error that is included only when the `wide` feature is enabled.
    edit(
        project.path(),
        "consumers/common.wesl",
        "public fn scaled",
        "@if(wide) fn broken() -> u32 { return 1.5; }\n\npublic fn scaled",
    );
    let output = niffer(project.path(), &["check"]);
    assert!(!output.status.success());
    let text = stdout(&output);
    // `blur` uses `common::scaled`, so the unrelated `broken` function is not
    // included in its compiled shader. Compiling `common` itself catches the error.
    assert!(
        text.contains("  OK package::blur (plain, wide)\n"),
        "{text}"
    );
    // Report the failing function and its original WESL file, line, and column.
    assert!(
        text.contains("  FAIL package::common (wide): in `broken` of package::common ("),
        "{text}"
    );
    assert!(text.contains("consumers/common.wesl:5:1)\n"), "{text}");
    assert!(
        text.ends_with(
            "1 of 2 module(s) failed to compile.\n\
             Compiled 13 test/configuration(s) in 2 mode(s).\n"
        ),
        "{text}"
    );

    // A shader failure must prevent GPU test execution and all WGSL exports.
    let output = niffer(project.path(), &["test"]);
    assert!(!output.status.success());
    assert!(!stdout(&output).contains("GPU:"), "{}", stdout(&output));
    let out = project.path().join("wgsl");
    let output = niffer(project.path(), &["export-wgsl", out.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(!out.exists());
}

#[test]
fn export_writes_consumer_shaders_beside_the_tests() {
    let project = consumer_fixture();
    let out = project.path().join("wgsl");
    let output = niffer(project.path(), &["export-wgsl", out.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    // Expect four test exports in total, plus two shaders in each of two modes.
    assert_eq!(
        stdout(&output).lines().last().unwrap(),
        format!("Wrote 8 WGSL file(s) to {}.", out.display())
    );
    let read = |path: &str| fs::read_to_string(out.join(path)).unwrap();
    let blur = read("plain/compile/package/blur.wgsl");
    // Preserve the shader's compute and fragment entry points and workgroup size.
    assert!(blur.contains("fn main("), "{blur}");
    assert!(blur.contains("fn shade("), "{blur}");
    assert!(blur.contains("@workgroup_size("), "{blur}");
    // The exported constant must reflect each mode's feature flags.
    assert!(read("plain/compile/package/common.wgsl").contains("2u"));
    assert!(read("wide/compile/package/common.wgsl").contains("4u"));
    assert!(out.join("plain/package/lanes.wgsl").is_file());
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

    // The manifest beside the shader says how to run the test at each size:
    // the 5-word allocation filled with 99 is bound at the view's binding for
    // the test, and at the atomic binding for each setup step, seed first.
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("plain/package/storage.tests.json")).unwrap(),
    )
    .unwrap();
    let tests = manifest["tests"].as_array().unwrap();
    let sizes: Vec<_> = tests.iter().map(|t| t["workgroup_size"].clone()).collect();
    assert_eq!(sizes, [1, 3, 8, 64]);
    let binding = |b: u32| serde_json::json!({ "group": 1, "binding": b, "buffer": 0 });
    let expected: Vec<_> = [2u32, 4, 6, 8, 10]
        .iter()
        .map(|v| serde_json::json!({ "type": "u32", "value": v }))
        .collect();
    assert_eq!(
        tests[1],
        serde_json::json!({
            "function": "test_storage",
            "configuration": "workgroup_size=3",
            "workgroup_size": 3,
            "dispatch": [1, 1, 1],
            "required": true,
            "entry_point": "niffer_test_harness_main_0",
            "lanes_override": "niffer_test_harness_lanes",
            "constants": {},
            "metal_math": null,
            "results": { "group": 0, "binding": 0, "words_per_lane": 5 },
            "expected": expected,
            "buffers": [{ "words": 5, "fill": 99 }],
            "textures": [],
            "samplers": [],
            "bindings": [binding(1)],
            "setup": [
                { "entry_point": "niffer_test_harness_setup_0_0", "dispatch": [1, 1, 1], "bindings": [binding(0)] },
                { "entry_point": "niffer_test_harness_setup_0_1", "dispatch": [1, 1, 1], "bindings": [binding(0)] },
            ],
        })
    );
    // The setup entry points named in the manifest are the ones that call
    // seed and then double.
    for (step, function) in [(0, "seed"), (1, "double")] {
        let entry = format!("fn niffer_test_harness_setup_0_{step}(");
        let at = shader.find(&entry).unwrap();
        assert!(
            shader[at..]
                .lines()
                .nth(1)
                .unwrap()
                .starts_with(&format!("{function}("))
        );
    }
    assert_eq!(tests[3]["required"], false);

    // A workgroup test gets the configured size overrides; a single-invocation
    // test has no lanes override.
    let lanes: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("plain/package/lanes.tests.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        lanes["tests"][2]["constants"],
        serde_json::json!({ "basic_context__1GROUP_SIZE": 8.0 })
    );
    let div: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("plain/package/math/div.tests.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(div["tests"][0]["lanes_override"], serde_json::Value::Null);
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
        "Compiled 91 test/configuration(s) in 2 mode(s).\n"
    );

    // Attempt both modes on the GPU, including optional sizes when supported.
    // The precise mode has one additional test selected by @if.
    let output = niffer(&examples, &["test", "--config", config]);
    assert!(output.status.success(), "{}", stdout(&output));
    let text = stdout(&output);
    assert!(
        text.contains("46 passed, 0 failed, 0 errored, 0 skipped."),
        "{text}"
    );
    assert!(
        text.contains("45 passed, 0 failed, 0 errored, 0 skipped."),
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

#[test]
fn fixtures_are_resolved_relative_to_the_project_and_embedded_in_exports() {
    let project = fixture();
    let dir = project.path();
    edit(
        dir,
        "niffer.toml",
        "[library]",
        "[fixtures]\nscan = \"counts.json\"\n[library]",
    );
    fs::write(dir.join("counts.json"), r#"{"counts":[3,0,2,4294967295]}"#).unwrap();
    fs::write(
        dir.join("shaders/data.test.wesl"),
        r#"
        @group(1) @binding(0) var<storage, read> counts: array<vec2u>;
        @group(1) @binding(1) var<storage, read> extra: array<u32>;
        @buffer(counts, fixture(scan.counts))
        @buffer(extra, array(7, 0xffu))
        @expects(8u) fn test_sum() -> u32 { return counts[1].x + counts[1].y + extra[0]; }
    "#,
    )
    .unwrap();
    let out = dir.join("out");
    let output = niffer(
        &dir.join("shaders/math"),
        &["export-wgsl", out.to_str().unwrap()],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("plain/package/data.tests.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        manifest["tests"][0]["buffers"],
        serde_json::json!([
            { "words": 4, "data": [3, 0, 2, 4294967295u32] },
            { "words": 2, "data": [7, 255] }
        ])
    );
    for bad in [
        r#"{"counts":[]}"#,
        r#"{"counts":[-1]}"#,
        r#"{"counts":[4294967296]}"#,
        r#"{"counts":[1.5]}"#,
    ] {
        fs::write(dir.join("counts.json"), bad).unwrap();
        let output = niffer(dir, &["check"]);
        assert!(!output.status.success(), "{bad}");
        assert!(
            stderr(&output).contains("counts.json"),
            "{}",
            stderr(&output)
        );
    }
}

#[test]
fn consumer_variants_select_roots_without_multiplying_tests() {
    let project = consumer_fixture();
    let dir = project.path();
    edit(
        dir,
        "niffer.toml",
        "[compile]",
        "[tests]\nmetal_strict_math = true\n[compile]",
    );
    edit(
        dir,
        "niffer.toml",
        "dirs = [\"consumers\"]",
        r#"dirs = ["consumers"]
[[compile.variants]]
name = "small"
modules = ["package::blur"]
[[compile.variants]]
name = "large"
modules = ["package::blur"]
features = { wide = true }
"#,
    );
    let output = niffer(dir, &["check", "--mode", "wide"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("package::blur (small, large)"), "{text}");
    assert!(text.contains("package::common (wide)"), "{text}");
    assert!(
        text.contains("7 test/configuration(s) in 1 mode(s)"),
        "{text}"
    );
    let output = niffer(dir, &["export-wgsl", "out"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let read = |name: &str| {
        fs::read_to_string(dir.join(format!("out/{name}/compile/package/blur.wgsl"))).unwrap()
    };
    assert_ne!(read("small"), read("large"));
    assert!(!dir.join("out/plain/compile/package/blur.wgsl").exists());
    edit(dir, "niffer.toml", "large", "small");
    assert!(stderr(&niffer(dir, &["check"])).contains("duplicate compile variant"));
    edit(dir, "niffer.toml", "package::blur", "package::typo");
    assert!(stderr(&niffer(dir, &["check"])).contains("unknown compile module"));
}

#[test]
fn typed_storage_uses_padded_array_stride() {
    let project = fixture();
    let dir = project.path();
    let file = "shaders/typed.test.wesl";
    fs::write(
        dir.join(file),
        r#"
struct Point { p: vec3f, }
@group(1) @binding(0) var<storage, read> points: array<Point>;
@buffer(points, 8u, 0u)
@expects(0.0)
fn test_read() -> f32 { return points[1].p.z; }
"#,
    )
    .unwrap();
    let output = niffer(dir, &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
    edit(dir, file, "8u", "6u");
    assert!(!niffer(dir, &["check"]).status.success());
}

#[test]
fn storage_structs_can_end_in_an_array() {
    // The count and its padding take 4 words. The remaining 8 words hold two 4-word points.
    let project = fixture();
    let dir = project.path();
    let file = "shaders/list.test.wesl";
    fs::write(
        dir.join(file),
        r#"
struct Point { p: vec3f, }
struct List { count: u32, points: array<Point>, }
@group(1) @binding(0) var<storage, read> list: List;
@buffer(list, 12u, 7u)
@expects(vec2u(7u, 2u))
fn test_read() -> vec2u { return vec2u(list.count, arrayLength(&list.points)); }
"#,
    )
    .unwrap();
    let output = niffer(dir, &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));

    // Ten words leave room for one and a half points. Four words hold only the header.
    for (from, to) in [("12u", "10u"), ("10u", "4u")] {
        edit(dir, file, from, to);
        let error = stderr(&niffer(dir, &["check"]));
        assert!(
            error.contains("`list` needs 4 words plus a multiple of 4"),
            "{error}"
        );
    }

    // A fixed-length array at the end of a struct does not qualify as a runtime-sized array.
    edit(dir, file, "array<Point>", "array<Point, 2>");
    assert!(stderr(&niffer(dir, &["check"])).contains("structs that end in such an array"));
}

#[test]
fn storage_structs_include_their_padding() {
    // The vector takes 4 words and the first array element takes 1. The vector also requires
    // 4-word alignment, so padding brings the minimum buffer size up to 8 words.
    let project = fixture();
    let dir = project.path();
    let file = "shaders/list.test.wesl";
    fs::write(
        dir.join(file),
        r#"
struct List { first: vec4u, rest: array<u32>, }
@group(1) @binding(0) var<storage, read> list: List;
@buffer(list, 8u, 7u)
@expects(4u)
fn test_length() -> u32 { return arrayLength(&list.rest); }
"#,
    )
    .unwrap();
    let output = niffer(dir, &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));

    edit(dir, file, "8u", "7u");
    let error = stderr(&niffer(dir, &["check"]));
    assert!(error.contains("at least 8"), "{error}");
    edit(dir, file, "@buffer(list, 7u", "@buffer(list, 9u");
    let output = niffer(dir, &["check"]);
    assert!(output.status.success(), "{}", stderr(&output));
}
