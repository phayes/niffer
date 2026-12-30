use niffer::{
    CompileOptions, Component, Configuration, MetalMath, Mode, ScalarValue as S, SkipReason,
    Status, TestInput, ValueShape, wesl,
};
use wesl::resolver::VirtualResolver;

fn compile(source: &str) -> Result<niffer::TestPlan, niffer::CompileError> {
    compile_with(source, &CompileOptions::default())
}

fn compile_with(
    source: &str,
    options: &CompileOptions,
) -> Result<niffer::TestPlan, niffer::CompileError> {
    let mut resolver = VirtualResolver::new();
    let path: wesl::syntax::ModulePath = "package::tests".parse().unwrap();
    resolver.add_module(path.clone(), source.to_owned().into());
    niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: vec![path],
        },
        options,
    )
    .map(only_plan)
}

// Extract the single expected plan; panic if the suite has any other number of modes.
fn only_plan(mut compiled: niffer::CompiledSuite) -> niffer::TestPlan {
    assert_eq!(compiled.plans.len(), 1);
    compiled.plans.remove(0).1
}

// Create a named shader variant with these flags; leave subgroup operations disabled.
fn mode(name: &str, features: &[(&str, bool)]) -> Mode {
    let mut mode = Mode::new(name);
    for &(feature, enabled) in features {
        mode.features.insert(feature.into(), enabled);
    }
    mode
}

// Extract the single module error expected by these tests. Panic for invalid
// inputs or settings, or if the number of failing modules is not one.
fn module_error(error: niffer::CompileError) -> niffer::ModuleError {
    match error {
        niffer::CompileError::Modules { mut errors, .. } if errors.len() == 1 => errors.remove(0),
        other => panic!("expected one module error, got {other:?}"),
    }
}

#[test]
fn api_compiles_typed_expectations_without_a_repository_or_gpu() {
    let plan = compile(
        "
        @expects(vec2<bool>(true)) fn test_predicate() -> vec2<bool> { return vec2(true); }
        @expects(false) fn test_false() -> bool { return false; }
        @expects(4) fn test_abstract() -> u32 { return 4u; }
        @expects(-2147483648) fn test_min() -> i32 { return -2147483648; }
        @expects(4294967295u) fn test_max() -> u32 { return 4294967295u; }
        @expects(vec3(1.0, 2.0, 3.0)) fn test_vector() -> vec3f { return vec3f(); }
        @expects(mat2x3f(vec3f(1, 2, 3), vec3f(4, 5, 6)))
        fn test_matrix() -> mat2x3f { return mat2x3f(); }
        @expects(vec2i()) fn test_zero() -> vec2i { return vec2i(); }
        @expects(vec4u(7)) fn test_splat() -> vec4u { return vec4u(7); }
        @expects(array<u32, 5>(1u, 2u, 3u, 4u, 5u))
        fn test_array() -> array<u32, 5> { return array<u32, 5>(); }
        @expects(array(true, false)) fn test_bool_array() -> array<bool, 2> { return array<bool, 2>(); }
        @expects(array<i32, 3>()) fn test_zero_array() -> array<i32, 3> { return array<i32, 3>(); }
        @expects(1 + 2) fn test_arithmetic() -> u32 { return 3u; }
        @expects(abs(-1)) fn test_builtin() -> i32 { return 1i; }
    ",
    )
    .unwrap();
    assert_eq!(plan.tests().len(), 14);
    let find = |name| {
        plan.tests()
            .iter()
            .find(|t| t.id().function == name)
            .unwrap()
    };
    assert_eq!(
        find("test_false").expected().components,
        vec![S::Bool(false)]
    );
    assert_eq!(find("test_abstract").expected().components, vec![S::U32(4)]);
    assert_eq!(
        find("test_min").expected().components,
        vec![S::I32(i32::MIN)]
    );
    assert_eq!(
        find("test_max").expected().components,
        vec![S::U32(u32::MAX)]
    );
    assert_eq!(
        find("test_matrix").expected().shape,
        ValueShape::Matrix {
            columns: 2,
            rows: 3
        }
    );
    assert_eq!(
        find("test_matrix").expected().components,
        (1..=6).map(|v| S::F32(v as f32)).collect::<Vec<_>>()
    );
    assert_eq!(find("test_zero").expected().components, vec![S::I32(0); 2]);
    assert_eq!(find("test_splat").expected().components, vec![S::U32(7); 4]);
    assert_eq!(find("test_array").expected().shape, ValueShape::Array(5));
    assert_eq!(
        find("test_array").expected().components,
        (1..=5).map(S::U32).collect::<Vec<_>>()
    );
    assert_eq!(
        find("test_bool_array").expected().components,
        vec![S::Bool(true), S::Bool(false)]
    );
    assert_eq!(
        find("test_zero_array").expected().components,
        vec![S::I32(0); 3]
    );
    // Expectations can calculate values with arithmetic and constant WGSL builtin calls.
    assert_eq!(
        find("test_arithmetic").expected().components,
        vec![S::U32(3)]
    );
    assert_eq!(find("test_builtin").expected().components, vec![S::I32(1)]);
    assert!(plan.tests().iter().all(|t| !t.wgsl().contains("@expects")));
}

#[test]
fn expectations_call_wgsl_builtins_even_when_the_shader_shadows_them() {
    // In `@expects(abs(-1))`, `abs` means the WGSL builtin and yields 1.
    // The test body calls the shader's own `abs` function, which adds 10.
    let plan = compile(
        "
        fn abs(x: i32) -> i32 { return x + 10; }
        @expects(abs(-1)) fn test_shadowed() -> i32 { return abs(-9); }
    ",
    )
    .unwrap();
    assert_eq!(plan.tests()[0].expected().components, vec![S::I32(1)]);
}

#[test]
fn invalid_expectations_and_signatures_fail_during_compilation() {
    for source in [
        "fn test_numeric() -> u32 { return 1u; }",
        "@expects() fn test_bad() -> bool { return true; }",
        "@expects(true, false) fn test_bad() -> bool { return true; }",
        "@expects(true) @expects(true) fn test_bad() -> bool { return true; }",
        "@expects(true) fn helper() -> bool { return true; } @expects(true) fn test_ok() -> bool { return helper(); }",
        "@expects(1u) fn test_bad() -> vec2u { return vec2u(1); }",
        "@expects(vec3u(1)) fn test_bad() -> vec2u { return vec2u(1); }",
        "@expects(1i) fn test_bad() -> u32 { return 1u; }",
        "@expects(4294967296) fn test_bad() -> u32 { return 1u; }",
        "const value = 1u; @expects(value) fn test_bad() -> u32 { return 1u; }",
        "fn one() -> u32 { return 1u; } @expects(one()) fn test_bad() -> u32 { return one(); }",
        "@expects(lane) fn test_bad(lane: u32) -> u32 { return lane; }",
        "fn test_bad(x: f32) -> bool { return true; }",
        "fn test_bad(x: u32, y: u32) -> bool { return true; }",
        "fn test_bad() {}",
        "struct S { x: u32 } @expects(1u) fn test_bad() -> S { return S(1u); }",
        "@expects(array<u32, 3>(1u, 2u, 3u)) fn test_bad() -> array<u32, 2> { return array<u32, 2>(); }",
        "@expects(array<u32, 2>(1u, 2u)) fn test_bad() -> array<i32, 2> { return array<i32, 2>(); }",
        "@expects(array(vec2u(1u))) fn test_bad() -> array<vec2u, 1> { return array<vec2u, 1>(); }",
    ] {
        let error = module_error(compile(source).unwrap_err());
        assert_eq!(error.module, "package::tests");
    }
    // A module containing only helper functions produces an Untested error.
    assert_eq!(
        compile("fn helper() -> bool { return true; }").unwrap_err(),
        niffer::CompileError::Untested(vec!["package::tests".into()])
    );
}

#[test]
fn every_failing_module_is_reported_in_input_order() {
    let sources = [
        (
            "package::missing_import",
            "import package::nowhere::f; @expects(1u) fn test_a() -> u32 { return f(); }",
        ),
        (
            "package::good",
            "@expects(1u) fn test_b() -> u32 { return 1u; }",
        ),
        (
            "package::no_expectation",
            "fn test_c() -> u32 { return 1u; }",
        ),
        (
            "package::type_error",
            "@expects(1u) fn test_d() -> u32 { return 1.5; }",
        ),
    ];
    let mut resolver = VirtualResolver::new();
    for (path, source) in sources {
        resolver.add_module(path.parse().unwrap(), source.into());
    }
    let error = niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: sources.map(|(path, _)| path.parse().unwrap()).to_vec(),
        },
        &CompileOptions::default(),
    )
    .unwrap_err();

    // Report all failing modules in input order, omitting the successful one.
    let niffer::CompileError::Modules { errors, .. } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    let modules: Vec<_> = errors.iter().map(|e| e.module.as_str()).collect();
    assert_eq!(
        modules,
        [
            "package::missing_import",
            "package::no_expectation",
            "package::type_error"
        ]
    );
    assert!(
        errors[1]
            .diagnostic
            .contains("test_c: test functions require @expects(...)"),
        "{error}"
    );
    let text = error.to_string();
    for module in modules {
        assert!(
            text.contains(&format!("in test module {module}: ")),
            "{text}"
        );
    }
}

#[test]
fn a_problem_shared_by_several_modules_is_displayed_once() {
    // Test modules a and b import the same library module with a syntax error.
    // The third test module, own, has a test with no expected result (@expects).
    let mut resolver = VirtualResolver::new();
    for (path, source) in [
        ("package::shared", "fn broken( -> u32 { return 1u; }"),
        (
            "package::a",
            "import package::shared::broken; @expects(1u) fn test_a() -> u32 { return broken(); }",
        ),
        ("package::own", "fn test_own() -> u32 { return 1u; }"),
        (
            "package::b",
            "import package::shared::broken; @expects(1u) fn test_b() -> u32 { return broken(); }",
        ),
    ] {
        resolver.add_module(path.parse().unwrap(), source.into());
    }
    let error = niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: ["package::a", "package::own", "package::b"]
                .map(|path| path.parse().unwrap())
                .to_vec(),
        },
        &CompileOptions::default(),
    )
    .unwrap_err();

    // The error still lists every failing module separately.
    let niffer::CompileError::Modules { errors, .. } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    assert_eq!(errors.len(), 3);
    assert_eq!(errors[0].diagnostic, errors[2].diagnostic);

    // The displayed text shows the shared problem once, naming both test modules
    // that import the library. The third module's problem appears separately.
    let shared = &errors[0].diagnostic;
    assert_eq!(
        error.to_string(),
        format!(
            "mode default: in test modules package::a, package::b: {shared}\n\
             mode default: in test module package::own: in `test_own` of package::own (package::own:1:1)\n\
             test_own: test functions require @expects(...)"
        )
    );
}

#[test]
fn problems_are_grouped_by_module_within_a_mode_then_across_modes() {
    // The library module package::shared has a syntax error. package::a always
    // imports it; package::b refers to it only in the extra mode. That mode
    // also enables a test in package::own without the required @expects attribute.
    let sources = [
        ("package::shared", "fn broken( -> u32 { return 1u; }"),
        (
            "package::a",
            "import package::shared::broken; @expects(1u) fn test_a() -> u32 { return broken(); }",
        ),
        (
            "package::b",
            "@if(extra) fn uses() -> u32 { return package::shared::broken(); }
             @expects(1u) fn test_b() -> u32 { return 1u; }",
        ),
        (
            "package::own",
            "@expects(1u) fn test_own() -> u32 { return 1u; }
             @if(extra) fn test_gated() -> u32 { return 1u; }",
        ),
    ];
    let mut resolver = VirtualResolver::new();
    for (path, source) in sources {
        resolver.add_module(path.parse().unwrap(), source.into());
    }
    // Compile the given test modules; package::shared is only ever imported.
    let compile_modules = |modules: &[&str]| {
        niffer::compile(
            &TestInput {
                resolver: &resolver,
                modules: modules.iter().map(|path| path.parse().unwrap()).collect(),
            },
            &CompileOptions {
                modes: vec![mode("plain", &[]), mode("extra", &[("extra", true)])],
                ..Default::default()
            },
        )
        .unwrap_err()
    };
    let error = compile_modules(&["package::a", "package::b", "package::own"]);
    let niffer::CompileError::Modules { errors, .. } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    let shared = &errors[0].diagnostic;
    assert!(shared.contains("fn broken( ->"), "{shared}");
    // Keep separate messages for the modes: the same syntax error affects
    // only package::a in plain, but both package::a and package::b in extra.
    let gated = "mode extra: in test module package::own: \
         in `test_gated` of package::own (package::own:2:14)\n\
         test_gated: test functions require @expects(...)";
    assert_eq!(
        error.to_string(),
        format!(
            "mode plain: in test module package::a: {shared}\n\
             mode extra: in test modules package::a, package::b: {shared}\n\
             {gated}"
        )
    );

    // With only package::own as input, the message should name only the failing extra mode.
    let error = compile_modules(&["package::own"]);
    assert_eq!(error.to_string(), gated);
}

#[test]
fn every_result_type_requires_an_expectation() {
    for (ty, value) in [
        ("bool", "true"),
        ("bool", "false"),
        ("vec2<bool>", "vec2(true)"),
        ("u32", "1u"),
        ("vec2f", "vec2f(1.0)"),
        ("mat2x2f", "mat2x2f()"),
    ] {
        for arguments in ["", "lane: u32"] {
            let source = format!("fn test_missing({arguments}) -> {ty} {{ return {value}; }}");
            let error = module_error(compile(&source).unwrap_err());
            assert_eq!(error.module, "package::tests");
            assert!(
                error
                    .diagnostic
                    .contains("test_missing: test functions require @expects(...)"),
                "{error}"
            );
        }
    }
}

#[test]
fn configurations_are_explicit_and_specialized_before_execution() {
    let mut options = CompileOptions {
        workgroups: [1, 3, 8]
            .into_iter()
            .map(|size| {
                let mut c = Configuration::new(format!("size={size}"), size);
                c.overrides
                    .push(("package::tests::SIZE".parse().unwrap(), S::U32(size)));
                c
            })
            .collect(),
        ..Default::default()
    };
    let source = "override SIZE: u32; var<workgroup> scratch: array<u32, SIZE>;
        @expects(true) fn test_single() -> bool { return true; }
        @expects(true) fn test_lanes(lane: u32) -> bool { scratch[lane] = lane; workgroupBarrier(); return scratch[lane] == lane; }";
    let plan = compile_with(source, &options).unwrap();
    assert_eq!(plan.tests().len(), 4);
    for (test, size) in plan.tests()[1..].iter().zip([1, 3, 8]) {
        assert_eq!(test.workgroup_size(), size);
        assert_eq!(test.constants(), &[("SIZE".into(), size as f64)]);
    }
    options.workgroups[1].overrides[0].1 = S::U32(0);
    let error = compile_with(source, &options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("specializing package::tests::test_lanes [size=3]")
    );
    options.workgroups.clear();
    assert!(compile_with(source, &options).is_err());
}

// Creates a configuration for each requested workgroup size and sets the
// fixture's SIZE override to that size.
fn sized_options(sizes: &[u32]) -> CompileOptions {
    CompileOptions {
        workgroups: sizes
            .iter()
            .map(|&size| {
                let mut c = Configuration::new(format!("size={size}"), size);
                c.size_overrides = vec!["package::tests::SIZE".parse().unwrap()];
                c
            })
            .collect(),
        ..Default::default()
    }
}

// Includes a single-invocation test and a workgroup test that counts active
// GPU lanes. The workgroup test passes when the count matches SIZE.
const LANE_COUNT_SOURCE: &str = "override SIZE: u32; var<workgroup> count: atomic<u32>;
    @expects(true) fn test_single() -> bool { return true; }
    @expects(true) fn test_count(lane: u32) -> bool {
        atomicAdd(&count, 1u);
        workgroupBarrier();
        return atomicLoad(&count) == SIZE;
    }";

#[test]
fn every_size_of_a_module_shares_one_shader() {
    let plan = compile_with(LANE_COUNT_SOURCE, &sized_options(&[1, 3, 8])).unwrap();
    assert_eq!(plan.tests().len(), 4);
    let shader = plan.tests()[0].wgsl();
    for test in plan.tests() {
        assert!(
            std::ptr::eq(test.wgsl(), shader),
            "{}",
            test.id().configuration
        );
    }
    // Only the single-invocation test has a fixed size in the shader.
    // Configured workgroup sizes are supplied through an override.
    assert_eq!(shader.matches("@workgroup_size(1)").count(), 1, "{shader}");
    for size in [3, 8] {
        assert!(
            !shader.contains(&format!("@workgroup_size({size})")),
            "{shader}"
        );
    }
}

#[test]
fn gpu_runs_one_shader_at_each_lane_count() {
    let plan = compile_with(LANE_COUNT_SOURCE, &sized_options(&[1, 3, 8])).unwrap();
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert_eq!(report.passed(), 4, "{report:#?}");
    assert!(report.is_success());
}

#[test]
fn imported_tests_are_not_discovered_and_attributes_survive_linking() {
    let mut resolver = VirtualResolver::new();
    resolver.add_module(
        "package::helper".parse().unwrap(),
        "@expects(7u) fn test_helper() -> u32 { return 7u; }".into(),
    );
    resolver.add_module("package::root".parse().unwrap(), "import package::helper::test_helper; @expects(7u) fn test_root() -> u32 { return test_helper(); }".into());
    let plan = niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: vec!["package::root".parse().unwrap()],
        },
        &CompileOptions::default(),
    )
    .map(only_plan)
    .unwrap();
    assert_eq!(plan.tests().len(), 1);
    assert_eq!(plan.tests()[0].id().function, "test_root");
}

#[test]
fn conditional_tests_and_harness_names_do_not_collide() {
    let source = "fn niffer_test_harness_main_0() -> bool { return true; }
        @if(extra) @expects(3u) fn test_extra() -> u32 { return 3u; }
        @expects(true) fn test_base() -> bool { return niffer_test_harness_main_0(); }";
    assert_eq!(compile(source).unwrap().tests().len(), 1);
    let options = CompileOptions {
        modes: vec![mode("extra", &[("extra", true)])],
        ..Default::default()
    };
    assert_eq!(compile_with(source, &options).unwrap().tests().len(), 2);
}

#[test]
fn plan_retains_original_function_ranges_and_rejects_ambiguous_inputs() {
    let source = "// original source\n@expects(1u) fn test_one() -> u32 { return 1u; }";
    let plan = compile(source).unwrap();
    assert!(source[plan.tests()[0].source_range()].contains("fn test_one"));
    let mut options = CompileOptions::default();
    options.workgroups[0].name = options.invocation.name.clone();
    assert!(matches!(
        compile_with(source, &options).unwrap_err(),
        niffer::CompileError::Invalid(_)
    ));
    options = CompileOptions::default();
    options.workgroups[0].workgroup_size = 0;
    assert!(compile_with(source, &options).is_err());
    let resolver = VirtualResolver::new();
    for modules in [vec![], vec!["package::a".parse().unwrap(); 2]] {
        assert!(matches!(
            niffer::compile(
                &TestInput {
                    resolver: &resolver,
                    modules
                },
                &CompileOptions::default()
            )
            .unwrap_err(),
            niffer::CompileError::Invalid(_)
        ));
    }
}

#[test]
fn gpu_reports_values_and_isolates_private_and_workgroup_state() {
    let source = "var<private> private_state: u32;
        var<workgroup> shared_state: u32;
        @expects(9u) fn test_write() -> u32 { private_state = 9u; shared_state = 9u; return private_state; }
        @expects(vec2u(0)) fn test_fresh() -> vec2u { return vec2u(private_state, shared_state); }
        @expects(vec2f(1.0)) fn test_float() -> vec2f { return vec2f(1.0, 1.5); }
        @expects(false) fn test_false() -> bool { return false; }
        @expects(-2i) fn test_signed() -> i32 { return -2i; }
        @expects(4294967295u) fn test_unsigned() -> u32 { return 4294967295u; }
        @expects(mat2x3f(vec3f(1,2,3),vec3f(4,5,6))) fn test_matrix() -> mat2x3f { return mat2x3f(vec3f(1,2,3),vec3f(4,9,6)); }
        @expects(vec2u(0)) fn test_lane(lane: u32) -> vec2u { return vec2u(0u, lane % 2u); }
        @expects(array(-1i, 0i, 1i, 2i, 3i)) fn test_array() -> array<i32, 5> { return array(-1i, 0i, 1i, 2i, 3i); }
        @expects(array(1u, 2u, 3u, 4u, 5u)) fn test_array_mismatch() -> array<u32, 5> { return array(1u, 2u, 3u, 4u, 6u); }
        @expects(array(true, false, true, true, false)) fn test_bool_array(lane: u32) -> array<bool, 5> { return array(true, false, true, lane != 2u, false); }";
    let options = CompileOptions {
        workgroups: vec![Configuration::new("four", 4)],
        ..Default::default()
    };
    let plan = compile_with(source, &options).unwrap();
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert_eq!(report.passed(), 6);
    assert_eq!(report.failed(), 5);
    let array = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_array_mismatch")
        .unwrap();
    assert_eq!(array.failures().len(), 1);
    assert_eq!(
        array.expected.shape.component(array.failures()[0].index),
        Component::Array(4)
    );
    assert_eq!(array.failures()[0].actual, S::U32(6));
    let bools = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_bool_array")
        .unwrap();
    assert_eq!(bools.actual().unwrap()[0].components[1], S::Bool(false));
    assert_eq!(bools.failures().len(), 1);
    assert_eq!(
        (
            bools.failures()[0].lane,
            bools.expected.shape.component(bools.failures()[0].index)
        ),
        (2, Component::Array(3))
    );
    assert!(!report.is_success());
    let float = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_float")
        .unwrap();
    assert_eq!(float.failures()[0].actual, S::F32(1.5));
    let matrix = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_matrix")
        .unwrap();
    assert_eq!(
        matrix.expected.shape.component(matrix.failures()[0].index),
        Component::Matrix { column: 1, row: 1 }
    );
    assert_eq!(matrix.failures()[0].expected, S::F32(5.0));
    let lanes = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_lane")
        .unwrap();
    assert_eq!(lanes.actual().unwrap().len(), 4);
    assert_eq!(
        lanes.failures().iter().map(|f| f.lane).collect::<Vec<_>>(),
        vec![1, 3]
    );
}

// Labels each status or skip reason for concise assertions.
fn label(outcome: &niffer::TestOutcome) -> &'static str {
    match &outcome.status {
        Status::Passed { .. } => "pass",
        Status::Failed { .. } => "fail",
        Status::Errored { .. } => "error",
        Status::Skipped(SkipReason::Filtered) => "filtered",
        Status::Skipped(SkipReason::DeviceLimit(_)) => "limit",
        Status::Skipped(SkipReason::MissingFeature(_)) => "feature",
    }
}

// Requests the default device limits so assertions do not depend on the
// adapter's maximums: 256 lanes per workgroup and 128 MiB per storage binding.
fn default_limit_runner() -> niffer::Runner {
    use niffer::wgpu;
    pollster::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
        niffer::Runner::from_device(device, queue)
    })
}

#[test]
fn gpu_reports_one_outcome_per_test_when_some_cannot_run() {
    let source = "@group(1) @binding(0) var<storage, read_write> table: array<u32>;
        @expects(1u) fn test_before(lane: u32) -> u32 { return 1u; }
        // 1 GiB exceeds the 128 MiB storage binding limit requested by this test.
        @buffer(table, 0x10000000u, 0u)
        @expects(0u) fn test_too_big(lane: u32) -> u32 { return table[lane]; }
        @expects(2u) fn test_left_out(lane: u32) -> u32 { return 2u; }
        @expects(3u) fn test_after(lane: u32) -> u32 { return 3u; }";
    let mut optional = Configuration::new("optional", 512);
    optional.required = false;
    let options = CompileOptions {
        workgroups: vec![
            Configuration::new("four", 4),
            Configuration::new("required", 512),
            optional,
            Configuration::new("eight", 8),
        ],
        ..Default::default()
    };
    let plan = compile_with(source, &options).unwrap();
    let report =
        default_limit_runner().run_selected(&plan, |test| test.id().function != "test_left_out");

    // Every planned test is reported, in plan order, whatever happened to it.
    let ids: Vec<_> = report.outcomes.iter().map(|o| &o.id).collect();
    let planned: Vec<_> = plan.tests().iter().map(|t| t.id()).collect();
    assert_eq!(ids, planned);
    let labels: Vec<_> = report
        .outcomes
        .iter()
        .map(|o| (o.id.configuration.as_str(), label(o)))
        .collect();
    let each = |configuration, labels: [&'static str; 4]| labels.map(|l| (configuration, l));
    assert_eq!(
        labels,
        [
            // An error in one test leaves its neighbours running.
            each("four", ["pass", "error", "filtered", "pass"]),
            // 512 lanes exceed the device limit: an error where required,
            // a skip where optional.
            each("required", ["error", "error", "filtered", "error"]),
            each("optional", ["limit", "limit", "filtered", "limit"]),
            each("eight", ["pass", "error", "filtered", "pass"]),
        ]
        .concat(),
        "{report:#?}"
    );
    assert_eq!(
        (
            report.passed(),
            report.failed(),
            report.errored(),
            report.skipped()
        ),
        (4, 0, 5, 7)
    );
    assert!(!report.is_success());
    let Status::Errored { diagnostic } = &report.outcomes[1].status else {
        unreachable!()
    };
    assert!(diagnostic.contains("storage buffer"), "{diagnostic}");
}

#[test]
fn gpu_rejecting_one_pipeline_leaves_other_tests_running() {
    // Eight test buffers plus the result buffer exceed the device's default
    // limit of eight storage buffers per shader stage. Compilation and the
    // runner's initial checks accept this; GPU pipeline validation rejects it.
    let buffers: Vec<_> = (0..8).map(|i| format!("b{i}")).collect();
    let declarations: String = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| {
            format!("@group(1) @binding({i}) var<storage, read_write> {b}: array<u32>;\n")
        })
        .collect();
    let attributes: String = buffers
        .iter()
        .map(|b| format!("@buffer({b}, 1u, 1u) "))
        .collect();
    let sum = buffers
        .iter()
        .map(|b| format!("{b}[0]"))
        .collect::<Vec<_>>()
        .join(" + ");
    let source = format!(
        "{declarations}
        @expects(1u) fn test_before() -> u32 {{ return 1u; }}
        {attributes}
        @expects(8u) fn test_too_many_buffers() -> u32 {{ return {sum}; }}
        @buffer(b0, 1u, 3u)
        @expects(3u) fn test_after() -> u32 {{ return b0[0]; }}"
    );
    let plan = compile(&source).unwrap();
    let report = default_limit_runner().run(&plan);
    let labels: Vec<_> = report.outcomes.iter().map(label).collect();
    assert_eq!(labels, ["pass", "error", "pass"], "{report:#?}");
}

#[test]
fn gpu_storage_buffers_are_filled_fresh_and_shared_with_setup_steps() {
    let source = "@group(1) @binding(0) var<storage, read_write> table: array<atomic<u32>>;
        @group(1) @binding(1) var<storage, read> view: array<u32>;
        @group(1) @binding(2) var<storage, read_write> words: array<u32>;
        fn add_lane(lane: u32) { atomicAdd(&table[lane], lane + 1u); }
        fn double(lane: u32) { atomicStore(&table[lane], atomicLoad(&table[lane]) * 2u); }
        fn touch_nothing() {}
        // In order, each word is (10 + lane + 1) * 2; reversed, 10 * 2 + lane + 1.
        @buffer(table, 4u, 10u) @buffer_view(view, table) @setup(add_lane) @setup(double)
        @expects(true) fn test_setup_order(lane: u32) -> bool { return view[lane] == (11u + lane) * 2u; }
        // Each test gets new buffers: the write here must not reach test_fresh.
        @buffer(table, 4u, 7u)
        @expects(7u) fn test_fill(lane: u32) -> u32 { let v = atomicLoad(&table[lane]); atomicStore(&table[lane], 99u); return v; }
        @buffer(table, 4u, 7u)
        @expects(7u) fn test_fresh(lane: u32) -> u32 { return atomicLoad(&table[lane]); }
        @buffer(words, 3u, 0xfffffffeu) @setup(touch_nothing)
        @expects(vec3u(0xfffffffeu)) fn test_invocation() -> vec3u { return vec3u(words[0], words[1], words[2]); }
        // Two buffers with different fills, bindings out of order, and a view
        // of the second: each binding must reach its own buffer.
        @group(1) @binding(7) var<storage, read_write> second: array<u32>;
        @group(1) @binding(5) var<storage, read> second_view: array<u32>;
        fn mark_second(lane: u32) { second[lane] = second[lane] + lane; }
        @buffer(table, 4u, 3u) @buffer(second, 4u, 100u) @buffer_view(second_view, second) @setup(mark_second)
        @expects(vec2u(3u, 100u)) fn test_two_buffers(lane: u32) -> vec2u { return vec2u(atomicLoad(&table[lane]), second_view[lane] - lane); }";
    let options = CompileOptions {
        workgroups: vec![Configuration::new("four", 4)],
        ..Default::default()
    };
    let plan = compile_with(source, &options).unwrap();
    let fill = plan
        .tests()
        .iter()
        .find(|t| t.id().function == "test_invocation")
        .unwrap();
    assert_eq!(fill.storage_buffer_bytes(), vec![12]);
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert!(report.is_success(), "{report:#?}");
    assert_eq!(report.passed(), 5);
}

#[test]
fn invalid_storage_buffers_and_setup_fail_with_their_reason() {
    let atomic = "@group(1) @binding(0) var<storage, read_write> b: array<atomic<u32>>;";
    for (source, reason) in [
        (
            "@group(0) @binding(1) var<storage, read_write> b: array<u32>; @expects(0u) fn test_x() -> u32 { return b[0]; }".to_owned(),
            "group 0 belongs to the test harness",
        ),
        (
            "@group(1) @binding(0) var<storage, read_write> b: array<f32, 1>; @buffer(b, 1u, 0u) @expects(0.0) fn test_x() -> f32 { return b[0]; }".to_owned(),
            "must be storage buffers of",
        ),
        (
            "@group(1) @binding(0) var<uniform> b: vec4u; @expects(0u) fn test_x() -> u32 { return b.x; }".to_owned(),
            "must be storage buffers of",
        ),
        (
            "@group(1) @binding(0) var<storage, read_write> b: array<u32>; @group(1) @binding(0) var<storage, read> c: array<u32>; @buffer(b, 1u, 0u) @expects(0u) fn test_x() -> u32 { return b[0]; }".to_owned(),
            "is used twice",
        ),
        (
            format!("{atomic} @expects(0u) fn test_x() -> u32 {{ return atomicLoad(&b[0]); }}"),
            "gives it no @buffer or @buffer_view",
        ),
        (
            format!("{atomic} fn fill() {{ atomicStore(&b[0], 1u); }} @setup(fill) @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "gives it no @buffer or @buffer_view",
        ),
        (
            format!("{atomic} @group(1) @binding(1) var<storage, read> v: array<u32>; @buffer(b, 1u, 0u) @buffer_view(v, b) @expects(0u) fn test_x() -> u32 {{ return atomicLoad(&b[0]) + v[0]; }}"),
            "one read-write and one read-only",
        ),
        (
            format!("{atomic} @group(1) @binding(1) var<storage, read> v: array<u32>; fn both() {{ atomicStore(&b[0], v[0]); }} @buffer(b, 1u, 0u) @buffer_view(v, b) @setup(both) @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "one read-write and one read-only",
        ),
        (
            format!("{atomic} @buffer(b, 0u, 0u) @expects(0u) fn test_x() -> u32 {{ return atomicLoad(&b[0]); }}"),
            "needs at least one word",
        ),
        (
            format!("{atomic} @buffer(b, 1u, 0u) @buffer(b, 1u, 0u) @expects(0u) fn test_x() -> u32 {{ return atomicLoad(&b[0]); }}"),
            "given a buffer twice",
        ),
        (
            format!("{atomic} @buffer(c, 1u, 0u) @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "`c` is not a @group(1) storage variable",
        ),
        (
            format!("{atomic} @buffer(b, 1u, 1.5) @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "fill value must be a u32 literal",
        ),
        (
            format!("{atomic} @buffer(b, 1u) @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "expected array(...) or fixture(set.field)",
        ),
        (
            format!("{atomic} @group(1) @binding(1) var<storage, read> v: array<u32>; @buffer_view(v, b) @expects(0u) fn test_x() -> u32 {{ return v[0]; }}"),
            "has no @buffer in this test",
        ),
        (
            "fn one() -> u32 { return 1u; } @setup(one) @expects(0u) fn test_x() -> u32 { return 0u; }".to_owned(),
            "must not return a value",
        ),
        (
            "@setup(missing) @expects(0u) fn test_x() -> u32 { return 0u; }".to_owned(),
            "not a function declared in this test module",
        ),
        (
            "@expects(0u) fn test_a() -> u32 { return 0u; } @setup(test_a) @expects(0u) fn test_x() -> u32 { return 0u; }".to_owned(),
            "must not start with `test_`",
        ),
        (
            format!("{atomic} @buffer(b, 1u, 0u) fn helper() {{}} @expects(0u) fn test_x() -> u32 {{ return 0u; }}"),
            "only allowed on test_ functions",
        ),
    ] {
        let error = module_error(compile(&source).unwrap_err());
        assert!(
            error.diagnostic.contains(reason),
            "expected `{reason}` for {source}, got: {}",
            error.diagnostic
        );
    }
}

#[test]
fn buffer_word_counts_are_non_negative_integer_literals() {
    let source = |words: &str| {
        format!(
            "@group(1) @binding(0) var<storage, read_write> b: array<u32>;
            @buffer(b, {words}, 0u) @expects(0u) fn test_x() -> u32 {{ return b[0]; }}"
        )
    };
    for (words, count) in [("64u", 64u64), ("64", 64), ("0xffffffffu", 0xffff_ffff)] {
        let plan = compile(&source(words)).unwrap();
        assert_eq!(
            plan.tests()[0].storage_buffer_bytes(),
            vec![count * 4],
            "{words}"
        );
    }
    for words in ["-1", "1.0", "4294967296"] {
        let error = module_error(compile(&source(words)).unwrap_err());
        assert!(
            error
                .diagnostic
                .contains("the word count must be a u32 literal"),
            "{words}: {}",
            error.diagnostic
        );
    }
}

#[test]
fn errors_found_after_parsing_report_their_attribute_or_test() {
    let atomic = "@group(1) @binding(0) var<storage, read_write> b: array<atomic<u32>>;";
    for (source, line, column, reason) in [
        // Invalid expectations, setup functions, and buffers identify the attribute.
        (
            "fn helper() {}\n@expects(1i) fn test_x() -> u32 { return 1u; }".to_owned(),
            2,
            1,
            "invalid expectation",
        ),
        (
            "@expects(0u)\n  @setup(missing) fn test_x() -> u32 { return 0u; }".to_owned(),
            2,
            3,
            "not a function declared in this test module",
        ),
        (
            format!(
                "{atomic}\n@expects(0u) @buffer(b, 0u, 0u) fn test_x() -> u32 {{ return atomicLoad(&b[0]); }}"
            ),
            2,
            14,
            "needs at least one word",
        ),
        // A missing `@expects` points to the test declaration.
        (
            "\n\nfn test_x() -> u32 { return 1u; }".to_owned(),
            3,
            1,
            "test functions require @expects(...)",
        ),
        // `dpdx` is not allowed in compute shaders. Even without an exact
        // error position, the diagnostic should identify the test declaration.
        (
            "@expects(0.0) fn test_x() -> f32 { return dpdx(1.0); }".to_owned(),
            1,
            1,
            "is invalid",
        ),
    ] {
        let error = module_error(compile(&source).unwrap_err());
        let location = error
            .location
            .unwrap_or_else(|| panic!("no location for {source}: {}", error.diagnostic));
        assert_eq!(
            (
                location.module.as_str(),
                location.declaration.as_str(),
                location.line,
                location.column
            ),
            ("package::tests", "test_x", line, column),
            "{source}"
        );
        assert!(
            error.diagnostic.contains(reason),
            "expected `{reason}` for {source}, got: {}",
            error.diagnostic
        );
        // Diagnostics must not use the ambiguous default source label `wgsl`.
        assert!(
            !error.diagnostic.contains("─ wgsl:"),
            "{}",
            error.diagnostic
        );
    }
}

#[test]
fn builtin_context_is_forwarded_without_library_specific_names() {
    // This compilation fixture uses a placeholder expectation. The assertions
    // below check feature gating and harness wiring.
    let source = "struct Inputs {
        @builtin(local_invocation_index) index: u32,
        @if(subgroups) @builtin(subgroup_id) group: u32,
        @if(subgroups) @builtin(num_subgroups) count: u32,
    }
    @expects(0u) fn test_context(input: Inputs) -> u32 {
        @if(subgroups) { return input.group + input.count + subgroupAdd(input.index); }
        @if(!subgroups) { return input.index; }
    }";
    for enabled in [false, true] {
        let mut subgroups = mode("subgroups", &[("subgroups", enabled)]);
        subgroups.enable_subgroups = enabled;
        let options = CompileOptions {
            modes: vec![subgroups.clone()],
            workgroups: vec![Configuration::new("seven", 7)],
            ..Default::default()
        };
        let plan = compile_with(source, &options).unwrap();
        assert_eq!(plan.tests().len(), 1);
        let test = &plan.tests()[0];
        assert_eq!(test.workgroup_size(), 7);
        assert!(test.wgsl().contains("ctx.index * 1u"));
        assert_eq!(test.wgsl().contains("@builtin(subgroup_id)"), enabled);
        if enabled {
            // Keep subgroup code selected by the WESL flag, but disable permission
            // to use subgroup operations. Compilation should reject the shader.
            subgroups.enable_subgroups = false;
            let disabled = CompileOptions {
                modes: vec![subgroups],
                ..options
            };
            assert!(compile_with(source, &disabled).is_err());
        }
    }
}

#[test]
fn context_requires_builtins_and_a_local_index() {
    for members in [
        "index: u32",
        "@builtin(subgroup_id) group: u32",
        "@builtin(local_invocation_index) index: u32, other: u32",
        "@builtin(local_invocation_index) a: u32, @builtin(local_invocation_index) b: u32",
    ] {
        let source = format!(
            "struct Inputs {{ {members} }} @expects(true) fn test_bad(ctx: Inputs) -> bool {{ return true; }}"
        );
        assert!(compile(&source).is_err(), "accepted {members}");
    }
}

// A module whose tests need a workgroup array sized by a no-default override.
const CAPACITY_SOURCE: &str = "override CAPACITY: u32;
    var<workgroup> items: array<u32, CAPACITY>;
    fn fill() -> u32 { items[CAPACITY - 1u] = CAPACITY; workgroupBarrier(); return items[CAPACITY - 1u]; }";

#[test]
fn pipeline_overrides_apply_to_their_own_test() {
    let source = format!(
        "{CAPACITY_SOURCE}
        @pipeline_override(CAPACITY, 4u) @expects(4u) fn test_small() -> u32 {{ return fill(); }}
        @expects(600u) @pipeline_override(CAPACITY, 600) fn test_large(lane: u32) -> u32 {{ return fill(); }}
        @expects(true) fn test_unrelated() -> bool {{ return true; }}"
    );
    let plan = compile(&source).unwrap();
    let test = |name: &str| {
        plan.tests()
            .iter()
            .find(|t| t.id().function == name)
            .unwrap()
    };
    assert_eq!(test("test_small").constants(), &[("CAPACITY".into(), 4.0)]);
    assert_eq!(
        test("test_large").constants(),
        &[("CAPACITY".into(), 600.0)]
    );
    assert!(test("test_unrelated").constants().is_empty());
    // Storage follows each test's own value: 4 and 600 four-byte words.
    assert_eq!(test("test_small").workgroup_storage_bytes(), 16);
    assert_eq!(test("test_large").workgroup_storage_bytes(), 2400);
    assert_eq!(test("test_unrelated").workgroup_storage_bytes(), 0);
}

#[test]
fn pipeline_overrides_resolve_imports_ids_and_types() {
    let mut resolver = VirtualResolver::new();
    resolver.add_module(
        "package::lib".parse().unwrap(),
        "public override POOL: u32; @id(7) public override SCALE: f32; public override FLAG: bool;
         public fn read() -> f32 { return f32(POOL) * SCALE * select(0.0, 1.0, FLAG); }"
            .into(),
    );
    resolver.add_module(
        "package::root".parse().unwrap(),
        "import package::lib::{POOL, SCALE, FLAG, read};
         @pipeline_override(POOL, 8u) @pipeline_override(SCALE, -0.5) @pipeline_override(FLAG, true)
         @expects(-4.0) fn test_read() -> f32 { return read(); }"
            .into(),
    );
    let plan = niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: vec!["package::root".parse().unwrap()],
        },
        &CompileOptions::default(),
    )
    .map(only_plan)
    .unwrap();
    let pool = wesl::Mangler::mangle(
        &wesl::mangler::EscapeMangler,
        &"package::lib".parse().unwrap(),
        "POOL",
    );
    let flag = wesl::Mangler::mangle(
        &wesl::mangler::EscapeMangler,
        &"package::lib".parse().unwrap(),
        "FLAG",
    );
    let mut constants = plan.tests()[0].constants().to_vec();
    constants.sort_by(|a, b| a.0.cmp(&b.0));
    let mut expected = vec![(pool, 8.0), ("7".to_owned(), -0.5), (flag, 1.0)];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(constants, expected);
}

#[test]
fn pipeline_override_misuse_fails_during_compilation() {
    let fill = "fn test_bad() -> u32 { return fill(); }";
    for (attributes, message) in [
        ("@expects(1u)", "has no value"),
        (
            "@pipeline_override(CAPACITY, 4u) @pipeline_override(CAPACITY, 5u) @expects(4u)",
            "sets `CAPACITY` a second time",
        ),
        (
            "@pipeline_override(OTHER, 4u) @expects(4u)",
            "`OTHER` is not a pipeline override",
        ),
        (
            "@pipeline_override(LIMIT, 4u) @expects(4u)",
            "`LIMIT` is not a pipeline override",
        ),
        (
            "@pipeline_override(CAPACITY, 2u + 2u) @expects(4u)",
            "the value must be a literal",
        ),
        (
            "@pipeline_override(CAPACITY, -1i) @expects(4u)",
            "expected to be `u32`",
        ),
        (
            "@pipeline_override(CAPACITY) @expects(4u)",
            "expected two arguments",
        ),
        (
            "@pipeline_override(4u, CAPACITY) @expects(4u)",
            "must name a pipeline override",
        ),
    ] {
        let source = format!("const LIMIT = 4u; {CAPACITY_SOURCE} {attributes} {fill}");
        let error = module_error(compile(&source).unwrap_err());
        assert!(
            error.diagnostic.contains("test_bad") && error.diagnostic.contains(message),
            "{attributes}: {error}"
        );
    }

    // Only tests may carry the attribute.
    let source = format!(
        "{CAPACITY_SOURCE} @pipeline_override(CAPACITY, 4u) fn helper() -> u32 {{ return fill(); }}
        @expects(4u) fn test_ok() -> u32 {{ return helper(); }}"
    );
    assert!(
        module_error(compile(&source).unwrap_err())
            .diagnostic
            .contains("only allowed on test_ functions")
    );

    // A configuration and a test cannot both set the same override.
    let mut options = CompileOptions::default();
    options
        .invocation
        .overrides
        .push(("package::tests::CAPACITY".parse().unwrap(), S::U32(4)));
    let source = format!("{CAPACITY_SOURCE} @pipeline_override(CAPACITY, 4u) @expects(4u) {fill}");
    let error = module_error(compile_with(&source, &options).unwrap_err());
    assert!(
        error
            .diagnostic
            .contains("which configuration `invocation` already sets"),
        "{error}"
    );
}

#[test]
fn modules_need_tests_in_at_least_one_mode() {
    let source = "@if(extra) @expects(1u) fn test_extra() -> u32 { return 1u; }";
    let compile_modes = |modes| {
        compile_modes(
            &[("package::tests", source)],
            &CompileOptions {
                modes,
                ..Default::default()
            },
        )
    };
    // This module contributes no tests in plain, but its test in extra satisfies
    // the requirement. Compiling plain alone must report the module as untested.
    let compiled =
        compile_modes(vec![mode("plain", &[]), mode("extra", &[("extra", true)])]).unwrap();
    assert!(compiled.plans[0].1.tests().is_empty());
    assert_eq!(compiled.plans[1].1.tests().len(), 1);
    assert_eq!(
        compile_modes(vec![mode("plain", &[])]).unwrap_err(),
        niffer::CompileError::Untested(vec!["package::tests".into()])
    );
}

// Register each source in an in-memory resolver and compile all supplied paths
// as test modules, in order. Imports must also resolve from these sources.
fn compile_modes(
    sources: &[(&str, &str)],
    options: &CompileOptions,
) -> Result<niffer::CompiledSuite, niffer::CompileError> {
    let mut resolver = VirtualResolver::new();
    for &(path, source) in sources {
        resolver.add_module(path.parse().unwrap(), source.to_owned().into());
    }
    niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: sources
                .iter()
                .map(|(path, _)| path.parse().unwrap())
                .collect(),
        },
        options,
    )
}

#[test]
fn gpu_applies_each_tests_override_values() {
    let source = format!(
        "{CAPACITY_SOURCE}
        @pipeline_override(CAPACITY, 3u) @expects(3u) fn test_three() -> u32 {{ return fill(); }}
        @pipeline_override(CAPACITY, 600u) @expects(600u) fn test_large() -> u32 {{ return fill(); }}
        @pipeline_override(CAPACITY, 5u) @expects(5u) fn test_lanes(lane: u32) -> u32 {{ return fill(); }}"
    );
    let options = CompileOptions {
        workgroups: vec![Configuration::new("four", 4)],
        ..Default::default()
    };
    let plan = compile_with(&source, &options).unwrap();
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert_eq!(report.passed(), 3, "{report:#?}");
    assert!(report.is_success());
}

// Provides library overrides with several scalar types and a numeric @id.
// One test module imports some of them and declares a local override;
// another imports nothing, so its tests need no override values.
fn override_resolver() -> VirtualResolver<'static> {
    let mut resolver = VirtualResolver::new();
    resolver.add_module(
        "package::lib".parse().unwrap(),
        "public override SIZE: u32; @id(7) public override TAGGED: i32 = 1i;
         public override FLAG: bool = false; public override SPARE: u32 = 0u;"
            .into(),
    );
    resolver.add_module(
        "package::root".parse().unwrap(),
        "import package::lib::{SIZE, TAGGED, FLAG};
         override LOCAL: u32 = 99u;
         @expects(true) fn test_all(lane: u32) -> bool {
             return SIZE == LOCAL && TAGGED == 5i && !FLAG && lane < SIZE;
         }"
        .into(),
    );
    resolver.add_module(
        "package::plain".parse().unwrap(),
        "@expects(true) fn test_plain(lane: u32) -> bool { return true; }".into(),
    );
    resolver
}

fn compile_overrides(
    configure: impl FnOnce(&mut CompileOptions),
) -> Result<niffer::TestPlan, niffer::CompileError> {
    let resolver = override_resolver();
    let mut options = CompileOptions {
        workgroups: vec![Configuration::new("size=4", 4)],
        ..Default::default()
    };
    configure(&mut options);
    niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: vec![
                "package::root".parse().unwrap(),
                "package::plain".parse().unwrap(),
            ],
        },
        &options,
    )
    .map(only_plan)
}

#[test]
fn configuration_overrides_resolve_by_declaring_module() {
    let plan = compile_overrides(|options| {
        let config = &mut options.workgroups[0];
        config.size_overrides = vec![
            "package::lib::SIZE".parse().unwrap(),
            // A reference can name an override declared in the test module itself.
            "package::root::LOCAL".parse().unwrap(),
        ];
        config.overrides = vec![
            ("package::lib::TAGGED".parse().unwrap(), S::I32(5)),
            // An unused declaration in an imported module still counts as a match.
            ("package::lib::SPARE".parse().unwrap(), S::U32(3)),
        ];
    })
    .unwrap();
    let size = wesl::Mangler::mangle(
        &wesl::mangler::EscapeMangler,
        &"package::lib".parse().unwrap(),
        "SIZE",
    );
    let constants = |function: &str| {
        let test = plan
            .tests()
            .iter()
            .find(|test| test.id().function == function)
            .unwrap();
        let mut constants = test.constants().to_vec();
        constants.sort_by(|a, b| a.0.cmp(&b.0));
        constants
    };
    // TAGGED uses its numeric @id as the pipeline key; the others use linked names.
    let mut expected = vec![
        (size, 4.0),
        ("LOCAL".to_owned(), 4.0),
        ("7".to_owned(), 5.0),
    ];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(constants("test_all"), expected);
    // The module without imports receives no values for these overrides.
    assert!(constants("test_plain").is_empty());
}

#[test]
fn configuration_overrides_that_match_nothing_are_errors() {
    use niffer::{CompileError, UnresolvedReason};
    let unmatched = |options: &mut CompileOptions| {
        options.workgroups[0].size_overrides = vec![
            "package::lib::SIZE".parse().unwrap(),
            "package::lib::SIZ".parse().unwrap(),
            "package::nowhere::SIZE".parse().unwrap(),
        ];
    };
    let expected = [
        ("package::lib::SIZ", UnresolvedReason::NoSuchOverride),
        (
            "package::nowhere::SIZE",
            UnresolvedReason::ModuleNotImported,
        ),
    ];
    let error = compile_overrides(unmatched).unwrap_err();
    let CompileError::UnresolvedOverrides(unresolved) = &error else {
        panic!("expected unresolved overrides, got {error:?}");
    };
    let found: Vec<_> = unresolved
        .iter()
        .map(|u| (u.reference.to_string(), u.reason))
        .collect();
    assert_eq!(
        found,
        expected.map(|(reference, reason)| (reference.to_owned(), reason))
    );
    let text = error.to_string();
    assert!(
        text.contains("module `package::lib` has no override `SIZ`"),
        "{text}"
    );
    assert!(
        text.contains("no test module imports from `package::nowhere`"),
        "{text}"
    );
}

#[test]
fn configuration_overrides_need_a_match_in_at_least_one_mode() {
    use niffer::{CompileError, UnresolvedReason};
    // The reference matches EXTRA only in the extra mode. That single match
    // is enough for both modes to compile; plain alone must reject the reference.
    let sources = [(
        "package::tests",
        "@if(extra) override EXTRA: u32 = 1u; @expects(1u) fn test_one() -> u32 { return 1u; }",
    )];
    let compile_modes = |modes| {
        let mut options = CompileOptions {
            modes,
            ..Default::default()
        };
        options.workgroups[0].size_overrides = vec!["package::tests::EXTRA".parse().unwrap()];
        compile_modes(&sources, &options)
    };
    let compiled =
        compile_modes(vec![mode("plain", &[]), mode("extra", &[("extra", true)])]).unwrap();
    assert_eq!(compiled.plans.len(), 2);
    let error = compile_modes(vec![mode("plain", &[])]).unwrap_err();
    let CompileError::UnresolvedOverrides(unresolved) = &error else {
        panic!("expected unresolved overrides, got {error:?}");
    };
    assert_eq!(unresolved.len(), 1);
    assert_eq!(unresolved[0].reference.to_string(), "package::tests::EXTRA");
    assert_eq!(unresolved[0].reason, UnresolvedReason::NoSuchOverride);
}

#[test]
fn unmatched_overrides_are_listed_with_the_module_errors_they_may_cause() {
    use niffer::CompileError;
    // SIZE has no default value. Configuring SIZ instead leaves SIZE without
    // a value, so the error should report both the typo and the compilation failure.
    let misspelled = |options: &mut CompileOptions| {
        options.workgroups[0].size_overrides = vec!["package::lib::SIZ".parse().unwrap()];
    };
    let error = compile_overrides(misspelled).unwrap_err();
    let CompileError::Modules { errors, unresolved } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    assert_eq!(errors.len(), 1);
    assert!(errors[0].diagnostic.contains("has no value"), "{error}");
    assert_eq!(unresolved.len(), 1);
    assert_eq!(unresolved[0].reference.to_string(), "package::lib::SIZ");
    let text = error.to_string();
    assert!(
        text.starts_with("mode default: override `package::lib::SIZ` was not set: "),
        "{text}"
    );

    // A syntax error prevents checking the broken module for overrides.
    // It might contain a match, so no references can be reported as unmatched.
    let mut resolver = override_resolver();
    resolver.add_module(
        "package::broken".parse().unwrap(),
        "fn broken( -> u32 { return 1u; }".into(),
    );
    let mut options = CompileOptions {
        workgroups: vec![Configuration::new("size=4", 4)],
        ..Default::default()
    };
    misspelled(&mut options);
    let error = niffer::compile(
        &TestInput {
            resolver: &resolver,
            modules: vec![
                "package::root".parse().unwrap(),
                "package::broken".parse().unwrap(),
            ],
        },
        &options,
    )
    .unwrap_err();
    let CompileError::Modules { errors, unresolved } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    assert_eq!(errors.len(), 2);
    assert!(unresolved.is_empty(), "{error}");

    // An incomplete lookup in any mode prevents reporting unmatched overrides
    // for the whole suite. Here, enabling broken makes package::gated refer to
    // a missing module, so its override declarations cannot all be checked.
    resolver.add_module(
        "package::gated".parse().unwrap(),
        "@if(broken) fn g() -> u32 { return package::nowhere::f(); }
         @expects(1u) fn test_gated() -> u32 { return 1u; }"
            .into(),
    );
    let compile_modes = |modes| {
        niffer::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec![
                    "package::root".parse().unwrap(),
                    "package::gated".parse().unwrap(),
                ],
            },
            &CompileOptions {
                modes,
                ..options.clone()
            },
        )
        .unwrap_err()
    };
    // In plain, all override lookups complete, so the misspelled SIZ is reported.
    // Adding broken makes a lookup incomplete and suppresses that report.
    let error = compile_modes(vec![mode("plain", &[])]);
    let CompileError::Modules { errors, unresolved } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    assert_eq!(errors.len(), 1);
    assert_eq!(unresolved.len(), 1, "{error}");
    let error = compile_modes(vec![
        mode("plain", &[]),
        mode("broken", &[("broken", true)]),
    ]);
    let CompileError::Modules { errors, unresolved } = &error else {
        panic!("expected module errors, got {error:?}");
    };
    let failures: Vec<_> = errors
        .iter()
        .map(|e| (e.mode.as_str(), e.module.as_str()))
        .collect();
    assert_eq!(
        failures,
        [
            ("plain", "package::root"),
            ("broken", "package::root"),
            ("broken", "package::gated")
        ]
    );
    assert!(errors[2].diagnostic.contains("nowhere"), "{error}");
    assert!(unresolved.is_empty(), "{error}");
}

#[test]
fn configuration_override_values_must_fit_the_declared_type() {
    use niffer::CompileError;
    let diagnostic = |configure: fn(&mut Configuration)| {
        let error = compile_overrides(|options| configure(&mut options.workgroups[0])).unwrap_err();
        match error {
            CompileError::Modules { errors, .. } if errors.len() == 1 => {
                assert_eq!(errors[0].module, "package::root");
                errors[0].diagnostic.clone()
            }
            other => panic!("expected one module error, got {other:?}"),
        }
    };
    // Size overrides must be numeric; a bool cannot hold a lane count.
    let text = diagnostic(|config| {
        config.size_overrides = vec!["package::lib::FLAG".parse().unwrap()];
    });
    assert!(
        text.contains("`package::lib::FLAG`") && text.contains("declared as bool"),
        "{text}"
    );
    // Even a positive i32 value is rejected for an override declared as u32.
    let text = diagnostic(|config| {
        config.overrides = vec![("package::lib::SIZE".parse().unwrap(), S::I32(4))];
    });
    assert!(
        text.contains("`package::lib::SIZE` to 4i") && text.contains("declared as u32"),
        "{text}"
    );

    // The same reference cannot appear in both override fields of a configuration.
    let error = compile_overrides(|options| {
        let config = &mut options.workgroups[0];
        config.size_overrides = vec!["package::lib::SIZE".parse().unwrap()];
        config.overrides = vec![("package::lib::SIZE".parse().unwrap(), S::U32(4))];
    })
    .unwrap_err();
    assert!(
        matches!(&error, CompileError::Invalid(text) if text.contains("more than once")),
        "{error:?}"
    );
}

#[test]
fn size_overrides_convert_to_signed_and_float_types() {
    let source = "override COUNT: i32 = 0i; override WIDTH: f32 = 0.0;
        @expects(true) fn test_sizes(lane: u32) -> bool { return COUNT == 6i && WIDTH == 6.0; }";
    let options = |size, overrides: &[&str]| {
        let mut config = Configuration::new("sized", size);
        config.size_overrides = overrides.iter().map(|o| o.parse().unwrap()).collect();
        CompileOptions {
            workgroups: vec![config],
            ..Default::default()
        }
    };
    let (count, width) = ("package::tests::COUNT", "package::tests::WIDTH");
    let plan = compile_with(source, &options(6, &[count, width])).unwrap();
    assert_eq!(
        plan.tests()[0].constants(),
        &[("COUNT".into(), 6.0), ("WIDTH".into(), 6.0)]
    );

    // A floating-point override value cannot be infinity or NaN.
    let mut infinite = options(6, &[count]);
    infinite.workgroups[0].overrides = vec![(width.parse().unwrap(), S::F32(f32::INFINITY))];
    let error = compile_with(source, &infinite).unwrap_err();
    assert!(
        matches!(&error, niffer::CompileError::Invalid(text) if text.contains("finite")),
        "{error:?}"
    );
}

#[test]
fn gpu_applies_overrides_declared_by_the_test_module() {
    let plan = compile_overrides(|options| {
        let config = &mut options.workgroups[0];
        config.size_overrides = vec![
            "package::lib::SIZE".parse().unwrap(),
            "package::root::LOCAL".parse().unwrap(),
        ];
        config.overrides = vec![("package::lib::TAGGED".parse().unwrap(), S::I32(5))];
    })
    .unwrap();
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert_eq!(report.passed(), 2, "{report:#?}");
    assert!(report.is_success());
}

// Writes (relative path, source) fixtures to a temporary directory and compiles
// its .test.wesl files. Other files can be imported through the mylib module.
// Expects exactly one module error and returns it with the directory handle.
fn file_error(files: &[(&str, &str)]) -> (tempfile::TempDir, niffer::ModuleError) {
    let dir = tempfile::tempdir().unwrap();
    for (path, source) in files {
        let path = dir.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    let tests = niffer::TestFiles::scan(&[dir.path()], ".test.wesl").unwrap();
    let modules = tests.modules();
    let mut router = wesl::resolver::Router::new();
    router.mount_resolver(
        "mylib".parse().unwrap(),
        wesl::resolver::FileResolver::new(dir.path()),
    );
    router.mount_resolver(niffer::TestFiles::ROOT.parse().unwrap(), tests);
    let input = TestInput {
        resolver: &router,
        modules,
    };
    let error = module_error(niffer::compile(&input, &CompileOptions::default()).unwrap_err());
    (dir, error)
}

// Extracts the final file name from a location that must include a UTF-8 file path.
fn file_name(location: &niffer::SourceLocation) -> &str {
    let file = location.file.as_deref().expect("file name");
    std::path::Path::new(file)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
}

#[test]
fn type_error_reports_the_test_file_declaration_and_line() {
    let (_dir, error) = file_error(&[(
        "probe.test.wesl",
        "// A test whose body does not type-check.\n\n\
         @expects(1u) fn test_bad() -> u32 {\n    return 1.0;\n}\n",
    )]);
    let location = error.location.expect("location");
    assert_eq!(
        (location.module.as_str(), file_name(&location)),
        ("package::probe", "probe.test.wesl")
    );
    assert_eq!(
        (location.declaration.as_str(), location.line),
        ("test_bad", 3)
    );
    assert!(
        error.diagnostic.contains("probe.test.wesl:3:1") && error.diagnostic.contains("test_bad"),
        "{}",
        error.diagnostic
    );
}

#[test]
fn error_in_an_imported_function_reports_the_library_file() {
    let (_dir, error) = file_error(&[
        (
            "math.wesl",
            "// Library helpers.\npublic fn broken() -> u32 {\n    return 1.0;\n}\n",
        ),
        (
            "probe.test.wesl",
            "import mylib::math::broken;\n@expects(1u) fn test_ok() -> u32 { return broken(); }\n",
        ),
    ]);
    let location = error.location.expect("location");
    assert_eq!(
        (location.module.as_str(), file_name(&location)),
        ("mylib::math", "math.wesl")
    );
    assert_eq!(
        (location.declaration.as_str(), location.line),
        ("broken", 2)
    );
}

#[test]
fn wrong_arity_buffer_reports_the_attribute_position() {
    let (_dir, error) = file_error(&[(
        "probe.test.wesl",
        "@group(1) @binding(0) var<storage, read_write> t: array<u32>;\n\
         @expects(0u)\n    @buffer(t)\nfn test_x() -> u32 { return t[0]; }\n",
    )]);
    let location = error.location.expect("location");
    assert_eq!(file_name(&location), "probe.test.wesl");
    assert_eq!(
        (
            location.declaration.as_str(),
            location.line,
            location.column
        ),
        ("test_x", 3, 5)
    );
    let position = format!("{}:3:5", location.file.as_deref().unwrap());
    assert!(
        error.diagnostic.contains(&position)
            && error
                .diagnostic
                .contains("expected (variable, words, fill) or (variable, initializer)"),
        "{}",
        error.diagnostic
    );
}

#[test]
fn a_package_imported_by_the_library_and_the_test_is_one_package() {
    // The library and the test both import `dep`; a `dep` struct made in the
    // test must be the type the library function takes.
    let root = tempfile::tempdir().unwrap();
    let write = |path: &str, source: &str| {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    };
    write(
        "dep/thing.wesl",
        "public struct Thing { value: u32 }\npublic fn make() -> Thing { return Thing(7u); }\n",
    );
    write(
        "lib/use.wesl",
        "import dep::thing::Thing;\npublic fn value_of(t: Thing) -> u32 { return t.value; }\n",
    );
    write(
        "tests/probe.test.wesl",
        "import mylib::use::value_of;\nimport dep::thing::make;\n\
         @expects(7u) fn test_shared() -> u32 { return value_of(make()); }\n",
    );

    let tests = niffer::TestFiles::scan(&[root.path().join("tests")], ".test.wesl").unwrap();
    let modules = tests.modules();
    let mut router = wesl::resolver::Router::new();
    let mount = |router: &mut wesl::resolver::Router, name: &str, dir: &str| {
        router.mount_resolver(
            name.parse().unwrap(),
            wesl::resolver::FileResolver::new(root.path().join(dir)),
        );
    };
    mount(&mut router, "mylib", "lib");
    mount(&mut router, "dep", "dep");
    router.mount_resolver(niffer::TestFiles::ROOT.parse().unwrap(), tests);
    let input = TestInput {
        resolver: &router,
        modules,
    };
    let compiled = niffer::compile(&input, &CompileOptions::default()).unwrap();
    assert_eq!(compiled.tests(), 1);

    // `compile_modules` must also treat the library's dependency and the
    // shader's direct import as the same package, so their types agree.
    write(
        "consumers/probe.wesl",
        "import mylib::use::value_of;\nimport dep::thing::make;\n\
         @group(0) @binding(0) var<storage, read_write> out: u32;\n\
         @compute @workgroup_size(1) fn main() { out = value_of(make()); }\n",
    );
    let shaders =
        niffer::TestFiles::scan_shaders(&[root.path().join("consumers")], ".test.wesl").unwrap();
    let modules = shaders.modules();
    router.mount_resolver(niffer::TestFiles::ROOT.parse().unwrap(), shaders);
    let input = TestInput {
        resolver: &router,
        modules,
    };
    let compiled = niffer::compile_modules(&input, &[Mode::new("default")]).unwrap();
    assert!(compiled[0].result.is_ok(), "{:?}", compiled[0].result);
}

// Compile an in-memory shader as `package::shader` in each supplied mode.
fn compile_shader(source: &str, modes: &[Mode]) -> Vec<niffer::CompiledModule> {
    let mut resolver = VirtualResolver::new();
    let path: wesl::syntax::ModulePath = "package::shader".parse().unwrap();
    resolver.add_module(path.clone(), source.to_owned().into());
    niffer::compile_modules(
        &TestInput {
            resolver: &resolver,
            modules: vec![path],
        },
        modes,
    )
    .unwrap()
}

#[test]
fn compiled_shaders_keep_entry_points_and_unset_overrides() {
    // An ordinary shader can keep GPU resources, multiple entry points, and
    // an override whose value will be supplied when a pipeline is created.
    let source = "
        override SIZE: u32;
        @group(0) @binding(0) var<storage, read_write> total: u32;
        var<workgroup> scratch: array<u32, SIZE>;
        @compute @workgroup_size(SIZE)
        fn main(@builtin(local_invocation_index) lane: u32) {
            scratch[lane] = lane;
            workgroupBarrier();
            if lane == 0u { total = scratch[SIZE - 1u]; }
        }
        @fragment fn shade() -> @location(0) vec4f { return vec4f(1.0); }
    ";
    let compiled = compile_shader(source, &[Mode::new("default")]);
    assert_eq!(compiled.len(), 1);
    assert_eq!(
        (compiled[0].mode.as_str(), compiled[0].module.as_str()),
        ("default", "package::shader")
    );
    let wgsl = compiled[0]
        .result
        .as_ref()
        .unwrap_or_else(|e| panic!("{e}"));
    let module = niffer::wgpu::naga::front::wgsl::parse_str(wgsl).unwrap();
    let entry_points: Vec<_> = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(entry_points, ["main", "shade"]);
}

#[test]
fn compiled_shaders_validate_subgroups_only_in_modes_that_enable_them() {
    let source = "
        @group(0) @binding(0) var<storage, read_write> total: u32;
        @compute @workgroup_size(32)
        fn main(@builtin(local_invocation_index) lane: u32) {
            let sum = subgroupAdd(lane);
            if lane == 0u { total = sum; }
        }
    ";
    let mut subgroups = Mode::new("subgroups");
    subgroups.enable_subgroups = true;
    let compiled = compile_shader(source, &[Mode::new("plain"), subgroups]);
    let modes: Vec<_> = compiled.iter().map(|c| c.mode.as_str()).collect();
    assert_eq!(modes, ["plain", "subgroups"]);
    let error = compiled[0].result.as_ref().unwrap_err();
    assert_eq!(
        (error.mode.as_str(), error.module.as_str()),
        ("plain", "package::shader")
    );
    assert!(
        error.diagnostic.contains("Naga validation failed"),
        "{error}"
    );
    // Locate the subgroup error at `main` in the original shader source.
    let location = error.location.as_ref().expect("a source location");
    assert_eq!((location.declaration.as_str(), location.line), ("main", 3));
    assert!(compiled[1].result.is_ok(), "{:?}", compiled[1].result);
}

#[test]
fn compiled_shaders_use_each_modes_features() {
    // Enabling the `broken` feature includes a function with an undefined name.
    let source = "
        @if(broken) fn bad() -> u32 { return missing_value; }
        @compute @workgroup_size(1) fn main() {}
    ";
    let compiled = compile_shader(
        source,
        &[
            mode("ok", &[("broken", false)]),
            mode("bad", &[("broken", true)]),
        ],
    );
    assert!(compiled[0].result.is_ok(), "{:?}", compiled[0].result);
    let error = compiled[1].result.as_ref().unwrap_err();
    assert!(error.diagnostic.contains("missing_value"), "{error}");
}

#[test]
fn compiling_shaders_needs_modules_and_valid_modes() {
    let resolver = VirtualResolver::new();
    let invalid = |modules: Vec<&str>, modes: &[Mode]| {
        let input = TestInput {
            resolver: &resolver,
            modules: modules.iter().map(|m| m.parse().unwrap()).collect(),
        };
        matches!(
            niffer::compile_modules(&input, modes),
            Err(niffer::CompileError::Invalid(_))
        )
    };
    let default = [Mode::new("default")];
    assert!(invalid(Vec::new(), &default));
    assert!(invalid(vec!["package::a"], &[]));
    assert!(invalid(vec!["package::a", "package::a"], &default));
    assert!(invalid(
        vec!["package::a"],
        &[Mode::new("x"), Mode::new("x")]
    ));
    // A valid module path that cannot be resolved yields a module result
    // containing an error, rather than rejecting the whole request.
    assert!(!invalid(vec!["package::a"], &default));
}

const GRID: &str = r#"
    struct Context { @builtin(local_invocation_index) lane: u32 }
    @group(1) @binding(0) var<storage, read_write> sums: array<atomic<u32>>;
    fn accumulate(ctx: Context, @builtin(workgroup_id) id: vec3u,
                  @builtin(num_workgroups) grid: vec3u) {
        let i = id.x + grid.x * (id.y + grid.y * id.z);
        atomicAdd(&sums[i], (ctx.lane + 1u) * (i + grid.z));
    }
    fn sum_pairs(@builtin(global_invocation_id) id: vec3u) {
        if id.x == 0u {
            let i = id.y * 2u;
            atomicStore(&sums[i], atomicLoad(&sums[i]) + atomicLoad(&sums[i + 1u]));
        }
    }
    @buffer(sums, 12u, 0u)
    @setup(accumulate, 2u, 3u, 2u)
    @setup(sum_pairs, 1, 6, 1)
    @dispatch(3, 2, 1)
    @expects(0u)
    fn test_pairs(@builtin(workgroup_id) id: vec3u, lane: u32) -> u32 {
        let pair = id.x + 3u * id.y;
        return atomicLoad(&sums[pair * 2u]) - 6u * (5u + 4u * pair);
    }
"#;

#[test]
fn dispatch_plan_and_export_keep_each_grid() {
    let options = CompileOptions {
        workgroups: vec![Configuration::new("three", 3)],
        ..Default::default()
    };
    let plan = compile_with(GRID, &options).unwrap();
    let test = &plan.tests()[0];
    assert_eq!(test.dispatch(), [3, 2, 1]);
    assert_eq!(
        test.setup_dispatches().collect::<Vec<_>>(),
        [[2, 3, 2], [1, 6, 1]]
    );
    let dir = tempfile::tempdir().unwrap();
    niffer::write_wgsl(dir.path(), &[(Mode::new("plain"), plan)]).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("plain/package/tests.tests.json")).unwrap(),
    )
    .unwrap();
    let test = &manifest["tests"][0];
    assert_eq!(test["dispatch"], serde_json::json!([3, 2, 1]));
    assert_eq!(test["setup"][0]["dispatch"], serde_json::json!([2, 3, 2]));
    assert_eq!(test["setup"][1]["dispatch"], serde_json::json!([1, 6, 1]));
}

#[test]
fn gpu_dispatch_steps_share_storage_and_report_local_coordinates() {
    let source = format!(
        r#"{GRID}
        struct Input {{
            @builtin(workgroup_id) group: vec3u,
            @builtin(local_invocation_index) index: u32,
        }}
        @dispatch(2, 3, 2) @expects(vec2u(7u, 0u))
        fn test_position(input: Input, @builtin(local_invocation_id) local: vec3u) -> vec2u {{
            let bad = all(input.group == vec3u(1, 1, 1)) && local.x == 2u;
            return vec2u(7u, select(0u, 99u, bad));
        }}
        @dispatch(2, 1, 2) @expects(5u)
        fn test_implicit() -> u32 {{ return 5u; }}
        @dispatch(2, 1, 2) @expects(9u)
        fn test_global(@builtin(global_invocation_id) id: vec3u) -> u32 {{
            return id.x + 10u * id.z;
        }}
    "#
    );
    let plan = compile_with(
        &source,
        &CompileOptions {
            workgroups: vec![Configuration::new("three", 3)],
            ..Default::default()
        },
    )
    .unwrap();
    let report = niffer::Runner::new().unwrap().run(&plan);
    let find = |name| {
        report
            .outcomes
            .iter()
            .find(|o| o.id.function == name)
            .unwrap()
    };
    let pairs = find("test_pairs");
    assert!(pairs.passed(), "{pairs:?}");
    assert_eq!(pairs.actual().unwrap().len(), 18);
    let implicit = find("test_implicit");
    assert!(implicit.passed(), "{implicit:?}");
    assert_eq!(implicit.actual().unwrap().len(), 4);
    let pos = find("test_position");
    assert_eq!(pos.actual().unwrap().len(), 36);
    assert_eq!(
        pos.actual().unwrap()[29].components,
        [S::U32(7), S::U32(99)]
    );
    assert_eq!(pos.failures().len(), 1);
    let failure = &pos.failures()[0];
    assert_eq!(failure.workgroup, [1, 1, 1]);
    assert_eq!(failure.lane, 2);
    assert_eq!(failure.index, 1);
    let global = find("test_global");
    let values: Vec<_> = global
        .actual()
        .unwrap()
        .iter()
        .map(|v| v.components[0])
        .collect();
    assert_eq!(
        values,
        [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15].map(S::U32)
    );
    let mut text = Vec::new();
    niffer::write_test_report(&mut text, &report, false).unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(
        text.contains("workgroup [1, 1, 1], lane 2 Vector(1)"),
        "{text}"
    );
    assert!(text.contains("in 12 of 12 invocations"), "{text}");
}

#[test]
fn dispatch_rejects_bad_counts_and_signatures() {
    for (attribute, message) in [
        ("@dispatch(1, 1)", "three workgroup counts"),
        (
            "@dispatch(1, 1, 1) @dispatch(2, 1, 1)",
            "duplicate @dispatch",
        ),
        ("@dispatch(1, 0, 2)", "must be positive"),
        ("@setup(seed, 2, 1, 0)", "must be positive"),
        ("@setup(seed, 2)", "three workgroup counts"),
        ("@dispatch(1 + 2, 1, 1)", "u32 literals"),
        ("@setup(seed, 1, -1, 1)", "u32 literals"),
        ("@dispatch(65536, 65536, 1)", "exceed u32 indexing"),
    ] {
        let source = format!(
            "fn seed() {{}}\n{attribute}\n@expects(0u) fn test_x() -> u32 {{ return 0u; }}"
        );
        let error = module_error(compile(&source).unwrap_err());
        assert!(error.diagnostic.contains(message), "{}", error.diagnostic);
    }
    for args in [
        "@builtin(workgroup_id) group: u32",
        "@builtin(workgroup_id) a: vec3u, @builtin(workgroup_id) b: vec3u",
        "lane: u32, @builtin(local_invocation_index) duplicate: u32",
        "a: u32, b: u32",
        "@builtin(position) pos: vec4f",
    ] {
        let source = format!("@expects(7u) fn test_x({args}) -> u32 {{ return 7u; }}");
        assert!(compile(&source).is_err(), "accepted {args}");
    }
}

// In f32, 2²⁴ + 1 rounds back to 2²⁴, so (2²⁴ + 1) - 2²⁴ gives 0.
// Relaxed math may cancel the two powers of two before rounding, leaving 1.
// Each test returns the setup step's result followed by its own result.
const METAL_MATH: &str = "
    @group(1) @binding(0) var<storage, read_write> values: array<f32>;
    fn rounding() -> f32 { return (values[0] + values[1]) - values[0]; }
    fn store_rounding() { values[2] = rounding(); }
    @buffer(values, array(0x4b800000u, 0x3f800000u, 0u)) @setup(store_rounding)
    @expects(vec2f(0.0))
    fn test_unset() -> vec2f { return vec2f(values[2], rounding()); }
    @metal_math(strict)
    @buffer(values, array(0x4b800000u, 0x3f800000u, 0u)) @setup(store_rounding)
    @expects(vec2f(0.0))
    fn test_strict() -> vec2f { return vec2f(values[2], rounding()); }
    @metal_math(relaxed)
    @buffer(values, array(0x4b800000u, 0x3f800000u, 0u)) @setup(store_rounding)
    @expects(vec2f(1.0))
    fn test_relaxed() -> vec2f { return vec2f(values[2], rounding()); }";

#[test]
fn gpu_metal_math_overrides_the_runner_for_tests_and_setup() {
    let plan = compile(METAL_MATH).unwrap();
    let runner = niffer::Runner::new().unwrap();
    if runner.adapter_info().unwrap().backend != niffer::wgpu::Backend::Metal {
        eprintln!("skipped: @metal_math only affects the Metal backend");
        return;
    }

    // Results follow declaration order: no attribute, strict, then relaxed.
    let run = |runner: &niffer::Runner| -> [Vec<S>; 3] {
        let outcomes = runner.run(&plan).outcomes;
        let values = outcomes
            .iter()
            .map(|o| o.actual().unwrap()[0].components.clone());
        values.collect::<Vec<_>>().try_into().unwrap()
    };
    let exact = vec![S::F32(0.0); 2];
    let [relaxed, strict_test, relaxed_test] = run(&runner);
    if relaxed == exact && relaxed_test == exact {
        eprintln!("skipped: this Metal compiler gives the same result in both settings");
        return;
    }

    // Only the test without the attribute follows the runner's setting.
    assert_eq!(relaxed, vec![S::F32(1.0); 2]);
    assert_eq!(strict_test, exact);
    assert_eq!(relaxed_test, relaxed);
    assert_eq!(
        run(&runner.with_metal_strict_math(true)),
        [exact.clone(), exact, relaxed]
    );
}

#[test]
fn metal_math_is_recorded_in_the_plan_and_manifest() {
    let plan = compile(METAL_MATH).unwrap();
    let settings: Vec<_> = plan.tests().iter().map(|t| t.metal_math()).collect();
    assert_eq!(
        settings,
        [None, Some(MetalMath::Strict), Some(MetalMath::Relaxed)]
    );

    let dir = tempfile::tempdir().unwrap();
    niffer::write_wgsl(dir.path(), &[(Mode::new("plain"), plan)]).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("plain/package/tests.tests.json")).unwrap(),
    )
    .unwrap();
    let settings: Vec<_> = (0..3)
        .map(|i| &manifest["tests"][i]["metal_math"])
        .collect();
    assert_eq!(
        settings,
        [
            &serde_json::json!(null),
            &serde_json::json!("strict"),
            &serde_json::json!("relaxed"),
        ]
    );
}

#[test]
fn metal_math_misuse_fails_during_compilation() {
    for (attribute, message) in [
        ("@metal_math", "expected one setting"),
        ("@metal_math(strict, relaxed)", "expected one setting"),
        ("@metal_math(fast)", "unknown setting `fast`"),
        ("@metal_math(true)", "strict or relaxed"),
        (
            "@metal_math(strict) @metal_math(relaxed)",
            "duplicate @metal_math",
        ),
    ] {
        let source = format!("{attribute} @expects(0u) fn test_x() -> u32 {{ return 0u; }}");
        let error = module_error(compile(&source).unwrap_err());
        assert!(
            error.diagnostic.contains(message),
            "{attribute}: {}",
            error.diagnostic
        );
    }

    // Only test functions can specify `@metal_math`. Helpers and setup
    // functions inherit the calling test's setting.
    let source = "@metal_math(strict) fn helper() -> u32 { return 0u; }
        @expects(0u) fn test_x() -> u32 { return helper(); }";
    let error = module_error(compile(source).unwrap_err());
    assert!(
        error.diagnostic.contains("only allowed on test_ functions"),
        "{}",
        error.diagnostic
    );
}

#[test]
fn unused_setup_builtin_is_valid_when_its_test_is_disabled() {
    let source = "
        fn seed(@builtin(workgroup_id) group: vec3u) {}
        @if(extra) @setup(seed, 3, 1, 1)
        @expects(1u) fn test_extra() -> u32 { return 1u; }
        @expects(2u) fn test_always() -> u32 { return 2u; }
    ";
    let plan = compile_with(
        source,
        &CompileOptions {
            modes: vec![mode("plain", &[("extra", false)])],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plan.tests().len(), 1);
    assert_eq!(plan.tests()[0].id().function, "test_always");
}

#[test]
fn inline_and_fixture_buffers_preserve_word_order_across_vector_views() {
    let source = r#"
        @group(1) @binding(0) var<storage, read_write> pairs: array<vec2u>;
        @group(1) @binding(1) var<storage, read> quads: array<vec4u>;
        @group(1) @binding(2) var<storage, read> bias: array<vec2u>;
        fn add() {
            pairs[1] += bias[0];
        }
        @buffer(pairs, fixture(scan.counts))
        @buffer_view(quads, pairs)
        @buffer(bias, array(7, 0x100u))
        @setup(add)
        @expects(vec4u(1u, 0x12345678u, 6u, 259u))
        fn test_add() -> vec4u { return quads[0]; }

        @buffer(pairs, fixture(scan.counts))
        @expects(vec2u(0xffffffffu, 3u))
        fn test_fresh() -> vec2u { return pairs[1]; }
    "#;
    let mut options = CompileOptions::default();
    options
        .fixtures
        .entry("scan".into())
        .or_default()
        .insert("counts".into(), [1, 0x12345678, u32::MAX, 3].into());
    let plan = compile_with(source, &options).unwrap();
    let add = plan
        .tests()
        .iter()
        .find(|t| t.id().function == "test_add")
        .unwrap();
    assert_eq!(add.storage_buffer_bytes(), [16, 8]);
    let report = niffer::Runner::new().unwrap().run(&plan);
    assert_eq!(report.passed(), 2, "{report:#?}");
}

#[test]
fn buffer_initializers_and_views_are_checked_before_gpu_execution() {
    for (attributes, reason) in [
        ("@buffer(b, array())", "at least one word"),
        ("@buffer(b, array(1, -2))", "literal"),
        ("@buffer(b, array(1, 4294967296))", "does not fit"),
        (
            "@buffer(b, fixture(missing.data))",
            "unknown fixture `missing.data`",
        ),
        ("@buffer(b, fixture(data))", "expected fixture(set.field)"),
        ("@buffer(b, array(1, 2, 3))", "multiple of 2"),
        ("@buffer(b, 3u, 5u)", "multiple of 2"),
        ("@buffer(b, 2u, 5u) @buffer_view(v, b)", "multiple of 4"),
    ] {
        let source = format!(
            "
            @group(1) @binding(0) var<storage, read_write> b: array<vec2u>;
            @group(1) @binding(1) var<storage, read> v: array<vec4u>;
            {attributes}
            @expects(0u) fn test_bad() -> u32 {{ return b[0].x; }}"
        );
        let error = compile(&source).unwrap_err().to_string();
        assert!(error.contains(reason), "{attributes}: {error}");
    }
}

#[test]
fn gpu_textures_of_each_dimension_are_zeroed_filled_and_viewed() {
    // Give X, Y and Z different place values so the result reveals swapped axes.
    let source = "
        @group(1) @binding(0) var line_out: texture_storage_1d<r32uint, write>;
        @group(1) @binding(1) var line: texture_1d<u32>;
        @group(1) @binding(6) var plane_out: texture_storage_2d<rgba16sint, write>;
        @group(1) @binding(3) var plane: texture_2d<i32>;
        @group(1) @binding(4) var volume: texture_storage_3d<r32float, read_write>;
        @group(1) @binding(5) var volume_view: texture_3d<f32>;
        @group(1) @binding(2) var<storage, read_write> words: array<u32>;
        fn fill(@builtin(workgroup_id) id: vec3u) {
            let code = id.x + 10u * id.y + 100u * id.z;
            // Write each texel of the smaller textures from only one workgroup.
            if id.z == 0u {
                if id.y == 0u { textureStore(line_out, id.x, vec4u(id.x + 1u)); }
                textureStore(plane_out, id.xy, vec4i(-i32(id.x + 10u * id.y)));
            }
            textureStore(volume, id, vec4f(f32(code)));
        }
        fn double(@builtin(workgroup_id) id: vec3u) {
            textureStore(volume, id, 2.0 * textureLoad(volume, id));
        }

        @texture(line_out, r32uint, 5) @texture_view(line, line_out)
        @texture(plane_out, rgba16sint, 5, 3) @texture_view(plane, plane_out)
        @texture(volume, r32float, 5, 3, 2) @texture_view(volume_view, volume)
        @setup(fill, 5, 3, 2) @setup(double, 5, 3, 2)
        @expects(vec3f(5.0, -24.0, 248.0))
        fn test_last_texels() -> vec3f {
            return vec3f(
                f32(textureLoad(line, 4, 0).x),
                f32(textureLoad(plane, vec2u(4, 2), 0).x),
                textureLoad(volume_view, vec3u(4, 2, 1), 0).x,
            );
        }

        @texture(line, r32uint, 5) @texture(plane, rgba16sint, 5, 3) @texture(volume_view, r32float, 5, 3, 2)
        @buffer(words, 1u, 7u)
        @expects(array(5u, 5u, 3u, 5u, 3u, 2u, 7u))
        fn test_sizes_beside_a_buffer() -> array<u32, 7> {
            let p = textureDimensions(plane);
            let v = textureDimensions(volume_view);
            return array(textureDimensions(line), p.x, p.y, v.x, v.y, v.z, words[0]);
        }

        // The last texel must start at zero even though test_last_texels writes there.
        @texture(volume, r32float, 5, 3, 2)
        @expects(0.0)
        fn test_fresh() -> f32 { return textureLoad(volume, vec3u(4, 2, 1)).x; }
    ";
    let report = niffer::Runner::new()
        .unwrap()
        .run(&compile(source).unwrap());
    assert_eq!(report.passed(), 3, "{report:#?}");
}

#[test]
fn gpu_samplers_apply_their_filter_and_edge_rule() {
    // The ramp holds 0, 1, 2 and 3. Sampling 1.5 texel widths to the left
    // of the ramp distinguishes clamping (0), repeating (2) and mirroring (1).
    let source = |filter: &str, edge: &str, u: &str, expected: &str| {
        format!(
            "@group(1) @binding(0) var ramp_out: texture_storage_2d<rgba16float, write>;
            @group(1) @binding(1) var ramp: texture_2d<f32>;
            @group(1) @binding(2) var s: sampler;
            fn fill(@builtin(workgroup_id) id: vec3u) {{ textureStore(ramp_out, id.xy, vec4f(f32(id.x))); }}
            @texture(ramp_out, rgba16float, 4, 1) @texture_view(ramp, ramp_out)
            @sampler(s, {filter}, {edge}) @setup(fill, 4, 1, 1)
            @expects(true)
            fn test_sample() -> bool {{
                return abs(textureSampleLevel(ramp, s, vec2f({u}, 0.5), 0.0).x - {expected}) < 0.02;
            }}"
        )
    };
    let runner = niffer::Runner::new().unwrap();
    for (filter, edge, u, expected) in [
        ("nearest", "clamp_to_edge", "-0.375", "0.0"),
        ("nearest", "repeat", "-0.375", "2.0"),
        ("nearest", "mirror_repeat", "-0.375", "1.0"),
        ("nearest", "clamp_to_edge", "0.45", "1.0"),
        ("linear", "clamp_to_edge", "0.45", "1.3"),
    ] {
        let report = runner.run(&compile(&source(filter, edge, u, expected)).unwrap());
        assert_eq!(report.passed(), 1, "{filter} {edge} at {u}: {report:#?}");
    }
}

#[test]
fn gpu_accepts_every_documented_texture_format() {
    let mut source = String::new();
    for (format, scalar, value) in [
        ("rgba8unorm", "f32", "1.0"),
        ("rgba8snorm", "f32", "-1.0"),
        ("rgba8uint", "u32", "200u"),
        ("rgba8sint", "i32", "-100i"),
        ("rgba16uint", "u32", "60000u"),
        ("rgba16sint", "i32", "-30000i"),
        ("rgba16float", "f32", "-0.5"),
        ("r32uint", "u32", "4000000000u"),
        ("r32sint", "i32", "-2000000000i"),
        ("r32float", "f32", "0.1f"),
        ("rg32uint", "u32", "4000000000u"),
        ("rg32sint", "i32", "-2000000000i"),
        ("rg32float", "f32", "0.1f"),
        ("rgba32uint", "u32", "4000000000u"),
        ("rgba32sint", "i32", "-2000000000i"),
        ("rgba32float", "f32", "0.1f"),
    ] {
        let binding = 2 * source.matches("@expects").count();
        source += &format!(
            "@group(1) @binding({binding}) var {format}_out: texture_storage_2d<{format}, write>;
            @group(1) @binding({}) var {format}_in: texture_2d<{scalar}>;
            fn write_{format}() {{ textureStore({format}_out, vec2u(1, 0), vec4<{scalar}>({value})); }}
            @texture({format}_out, {format}, 2, 1) @texture_view({format}_in, {format}_out)
            @setup(write_{format}) @expects({value})
            fn test_{format}() -> {scalar} {{ return textureLoad({format}_in, vec2u(1, 0), 0).x; }}\n",
            binding + 1,
        );
    }
    let report = niffer::Runner::new()
        .unwrap()
        .run(&compile(&source).unwrap());
    assert_eq!(report.passed(), 16, "{report:#?}");
}

#[test]
fn texture_mistakes_are_reported_without_a_gpu() {
    let sampled = "textureSampleLevel(t, s, vec2f(0.5), 0.0).x";
    let loaded = "textureLoad(t, vec2u(0), 0).x";
    for (attributes, body, reason) in [
        // Check argument counts, sizes and supported names.
        ("@texture(t, rgba16float)", loaded, "one to three sizes"),
        (
            "@texture(t, rgba16float, 4, 4, 4, 4)",
            loaded,
            "one to three sizes",
        ),
        (
            "@texture(t, rgba16float, 4, 0)",
            loaded,
            "sizes must be positive",
        ),
        ("@texture(t, rgba16float, 4, 1.5)", loaded, "u32 literals"),
        (
            "@texture(t, r16float, 4, 4)",
            loaded,
            "unsupported format `r16float`",
        ),
        ("@texture_view(v)", loaded, "expected two arguments"),
        (
            "@sampler(s, cubic, repeat)",
            loaded,
            "expected nearest or linear",
        ),
        ("@sampler(s, linear)", loaded, "a filter and an edge rule"),
        // Check variable types, missing view sources and duplicate assignments.
        (
            "@texture(t, rgba16float, 4)",
            loaded,
            "`t` is a 2D texture, but the test gives 1 sizes",
        ),
        (
            "@texture(t, rgba8uint, 4, 4)",
            loaded,
            "does not match rgba8uint",
        ),
        (
            "@texture(w, r32float, 4, 4)",
            "0.0",
            "does not match r32float",
        ),
        (
            "@texture(s, rgba16float, 4, 4)",
            loaded,
            "`s` is not a @group(1) texture variable",
        ),
        (
            "@sampler(t, linear, repeat)",
            loaded,
            "`t` is not a @group(1) sampler variable",
        ),
        (
            "@buffer(t, 4u, 0u)",
            loaded,
            "`t` is not a @group(1) storage variable",
        ),
        (
            "@texture_view(t, w)",
            loaded,
            "`w` has no @texture in this test",
        ),
        (
            "@texture(t, rgba16float, 4, 4) @texture(t, rgba16float, 4, 4)",
            loaded,
            "given a texture twice",
        ),
        (
            "@sampler(s, linear, repeat) @sampler(s, linear, repeat)",
            loaded,
            "given a sampler twice",
        ),
        // Check for missing resources, unsupported sampling and conflicting views.
        ("", loaded, "gives it no @texture or @texture_view"),
        (
            "@texture(t, rgba16float, 4, 4)",
            sampled,
            "gives it no @sampler",
        ),
        (
            "@texture(t, rgba32float, 4, 4) @sampler(s, nearest, repeat)",
            sampled,
            "read it with textureLoad",
        ),
        (
            "@texture(w, rgba16float, 4, 4) @texture_view(t, w) @setup(copy)",
            "0.0",
            "while writing it",
        ),
    ] {
        let source = format!(
            "@group(1) @binding(0) var t: texture_2d<f32>;
            @group(1) @binding(1) var w: texture_storage_2d<rgba16float, write>;
            @group(1) @binding(2) var s: sampler;
            fn copy() {{ textureStore(w, vec2u(0), textureLoad(t, vec2u(1), 0)); }}
            {attributes}
            @expects(0.0) fn test_bad() -> f32 {{ return {body}; }}"
        );
        let error = compile(&source)
            .expect_err(&format!("{attributes} should fail"))
            .to_string();
        assert!(error.contains(reason), "{attributes}: {error}");
    }

    // Reject unsupported shader types even when only a setup step uses them.
    for (ty, reason) in [
        ("texture_cube<f32>", "cube textures"),
        ("texture_2d_array<f32>", "texture arrays"),
        ("texture_depth_2d", "depth, multisampled"),
        ("texture_multisampled_2d<f32>", "depth, multisampled"),
        (
            "texture_storage_2d<r8unorm, write>",
            "must use one of these formats",
        ),
        (
            "texture_storage_2d<rgba16float, read_write>",
            "read_write access needs r32float",
        ),
        ("sampler_comparison", "samplers without comparison"),
    ] {
        let source = format!(
            "@group(1) @binding(0) var x: {ty};
            fn take(y: {ty}) {{}}
            fn touch() {{ take(x); }}
            @setup(touch) @expects(0u) fn test_bad() -> u32 {{ return 0u; }}"
        );
        let error = compile(&source)
            .expect_err(&format!("{ty} should fail"))
            .to_string();
        assert!(error.contains(reason), "{ty}: {error}");
    }
}

#[test]
fn exported_manifests_describe_textures_and_samplers() {
    let source = "
        @group(1) @binding(0) var t: texture_storage_3d<rgba16float, write>;
        @group(1) @binding(4) var v: texture_3d<f32>;
        @group(1) @binding(2) var s: sampler;
        fn fill() { textureStore(t, vec3u(0), vec4f(1.0)); }
        @texture(t, rgba16float, 4, 3, 2) @texture_view(v, t) @sampler(s, linear, mirror_repeat)
        @setup(fill) @expects(true)
        fn test_export() -> bool { return textureSampleLevel(v, s, vec3f(0.0), 0.0).x > 0.0; }";
    let dir = tempfile::tempdir().unwrap();
    niffer::write_wgsl(
        dir.path(),
        &[(mode("default", &[]), compile(source).unwrap())],
    )
    .unwrap();
    let text =
        std::fs::read_to_string(dir.path().join("default/package/tests.tests.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
    let test = &manifest["tests"][0];
    assert_eq!(
        test["textures"],
        serde_json::json!([{ "format": "rgba16float", "size": [4, 3, 2] }])
    );
    assert_eq!(
        test["samplers"],
        serde_json::json!([{ "filter": "linear", "address_mode": "mirror-repeat" }])
    );
    let mut bindings = test["bindings"].as_array().unwrap().clone();
    bindings.sort_by_key(|b| b["binding"].as_u64());
    assert_eq!(
        bindings,
        [
            serde_json::json!({ "group": 1, "binding": 2, "sampler": 0 }),
            serde_json::json!({ "group": 1, "binding": 4, "texture": 0 }),
        ]
    );
    assert_eq!(
        test["setup"][0]["bindings"],
        serde_json::json!([{ "group": 1, "binding": 0, "texture": 0 }])
    );
}
