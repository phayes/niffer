use niffer::{
    CompileOptions, Component, Configuration, ScalarValue as S, TestInput, ValueShape, wesl,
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
    ",
    )
    .unwrap();
    assert_eq!(plan.tests().len(), 12);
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
    assert!(plan.tests().iter().all(|t| !t.wgsl().contains("@expects")));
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
        "@expects(1 + 2) fn test_bad() -> u32 { return 3u; }",
        "@expects(abs(-1)) fn test_bad() -> i32 { return 1i; }",
        "const value = 1u; @expects(value) fn test_bad() -> u32 { return 1u; }",
        "@expects(lane) fn test_bad(lane: u32) -> u32 { return lane; }",
        "fn test_bad(x: f32) -> bool { return true; }",
        "fn test_bad(x: u32, y: u32) -> bool { return true; }",
        "fn test_bad() {}",
        "struct S { x: u32 } @expects(1u) fn test_bad() -> S { return S(1u); }",
        "@expects(array<u32, 3>(1u, 2u, 3u)) fn test_bad() -> array<u32, 2> { return array<u32, 2>(); }",
        "@expects(array<u32, 2>(1u, 2u)) fn test_bad() -> array<i32, 2> { return array<i32, 2>(); }",
        "@expects(array(vec2u(1u))) fn test_bad() -> array<vec2u, 1> { return array<vec2u, 1>(); }",
        "fn helper() -> bool { return true; }",
    ] {
        let error = compile(source).unwrap_err();
        assert_eq!(error.module.as_deref(), Some("package::tests"));
    }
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
            let error = compile(&source).unwrap_err();
            assert_eq!(error.module.as_deref(), Some("package::tests"));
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
                c.constants.insert("SIZE".into(), size as f64);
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
    options.workgroups[1].constants.insert("SIZE".into(), 0.0);
    let error = compile_with(source, &options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("specializing package::tests::test_lanes [size=3]")
    );
    options.workgroups.clear();
    assert!(compile_with(source, &options).is_err());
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
    let mut options = CompileOptions::default();
    options.features.insert("extra".into(), true);
    assert_eq!(compile_with(source, &options).unwrap().tests().len(), 2);
}

#[test]
fn plan_retains_original_function_ranges_and_rejects_ambiguous_inputs() {
    let source = "// original source\n@expects(1u) fn test_one() -> u32 { return 1u; }";
    let plan = compile(source).unwrap();
    assert!(source[plan.tests()[0].source_range()].contains("fn test_one"));
    let mut options = CompileOptions::default();
    options.workgroups[0].name = options.invocation.name.clone();
    assert!(compile_with(source, &options).unwrap_err().module.is_none());
    options = CompileOptions::default();
    options.workgroups[0].workgroup_size = 0;
    assert!(compile_with(source, &options).is_err());
    let resolver = VirtualResolver::new();
    for modules in [vec![], vec!["package::a".parse().unwrap(); 2]] {
        assert!(
            niffer::compile(
                &TestInput {
                    resolver: &resolver,
                    modules
                },
                &CompileOptions::default()
            )
            .unwrap_err()
            .module
            .is_none()
        );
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
    let report = pollster::block_on(niffer::Runner::new())
        .unwrap()
        .run(&plan)
        .unwrap();
    assert_eq!(report.passed(), 6);
    assert_eq!(report.failed(), 5);
    let array = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_array_mismatch")
        .unwrap();
    assert_eq!(array.failures.len(), 1);
    assert_eq!(array.failures[0].component, Component::Array(4));
    assert_eq!(array.failures[0].actual, S::U32(6));
    let bools = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_bool_array")
        .unwrap();
    assert_eq!(bools.actual[0].components[1], S::Bool(false));
    assert_eq!(bools.failures.len(), 1);
    assert_eq!(
        (bools.failures[0].lane, &bools.failures[0].component),
        (2, &Component::Array(3))
    );
    assert!(!report.is_success());
    let float = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_float")
        .unwrap();
    assert_eq!(float.failures[0].actual, S::F32(1.5));
    let matrix = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_matrix")
        .unwrap();
    assert_eq!(
        matrix.failures[0].component,
        Component::Matrix { column: 1, row: 1 }
    );
    assert_eq!(matrix.failures[0].expected, S::F32(5.0));
    let lanes = report
        .outcomes
        .iter()
        .find(|o| o.id.function == "test_lane")
        .unwrap();
    assert_eq!(lanes.actual.len(), 4);
    assert_eq!(
        lanes.failures.iter().map(|f| f.lane).collect::<Vec<_>>(),
        vec![1, 3]
    );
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
    let report = pollster::block_on(niffer::Runner::new())
        .unwrap()
        .run(&plan)
        .unwrap();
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
            "@group(1) @binding(0) var<storage, read_write> b: array<f32>; @buffer(b, 1u, 0u) @expects(0.0) fn test_x() -> f32 { return b[0]; }".to_owned(),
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
            "expected three arguments",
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
        let error = compile(&source).unwrap_err();
        assert!(
            error.diagnostic.contains(reason),
            "expected `{reason}` for {source}, got: {}",
            error.diagnostic
        );
    }
}

#[test]
fn builtin_context_is_forwarded_without_library_specific_names() {
    // Compilation-only fixture: the expectation is deliberately not a GPU
    // correctness assertion. Check feature gating and harness wiring below.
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
        let options = CompileOptions {
            workgroups: vec![Configuration::new("seven", 7)],
            features: [("subgroups".to_owned(), enabled)].into(),
            enable_subgroups: enabled,
            ..Default::default()
        };
        let plan = compile_with(source, &options).unwrap();
        assert_eq!(plan.tests().len(), 1);
        let test = &plan.tests()[0];
        assert_eq!(test.workgroup_size(), 7);
        assert!(test.wgsl().contains("ctx.index * 1u"));
        assert_eq!(test.wgsl().contains("@builtin(subgroup_id)"), enabled);
        if enabled {
            let disabled = CompileOptions {
                enable_subgroups: false,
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
        let error = compile(&source).unwrap_err();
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
        compile(&source)
            .unwrap_err()
            .diagnostic
            .contains("only allowed on test_ functions")
    );

    // A configuration and a test cannot both set the same override.
    let mut options = CompileOptions::default();
    options.invocation.constants.insert("CAPACITY".into(), 4.0);
    let source = format!("{CAPACITY_SOURCE} @pipeline_override(CAPACITY, 4u) @expects(4u) {fill}");
    let error = compile_with(&source, &options).unwrap_err();
    assert!(
        error
            .diagnostic
            .contains("which configuration `invocation` already sets"),
        "{error}"
    );
}

#[test]
fn modules_without_tests_are_listed_only_when_allowed() {
    let source = "@if(extra) @expects(1u) fn test_extra() -> u32 { return 1u; }";
    assert!(
        compile(source)
            .unwrap_err()
            .diagnostic
            .contains("has no test_ functions")
    );
    let mut options = CompileOptions {
        allow_modules_without_tests: true,
        ..Default::default()
    };
    let plan = compile_with(source, &options).unwrap();
    assert!(plan.tests().is_empty());
    assert_eq!(plan.modules_without_tests(), ["package::tests"]);
    options.features.insert("extra".into(), true);
    let plan = compile_with(source, &options).unwrap();
    assert_eq!(plan.tests().len(), 1);
    assert!(plan.modules_without_tests().is_empty());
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
    let report = pollster::block_on(niffer::Runner::new())
        .unwrap()
        .run(&plan)
        .unwrap();
    assert_eq!(report.passed(), 3, "{report:#?}");
    assert!(report.is_success());
}
