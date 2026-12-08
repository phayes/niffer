# niffer

niffer is an experimental testing framework for WESL shaders. Write tests
alongside your shader code and run them on a GPU, with support for testing
different workgroup sizes and feature combinations. You can also check that
your tests compile without a GPU.

- [Get started](#get-started): install the CLI and run your first test.
- [Write tests](#write-tests): choose return values and test multiple GPU lanes.
- [Use the CLI](#use-the-cli): select tests, check compilation, and export WGSL.
- [Configure a project](#configure-a-project): set imports, workgroup sizes, and modes.
- [Use the Rust API](#use-the-rust-api): compile and run tests from your application.

## Get started

### Install

Install from this checkout with the `cli` feature. niffer is not published on
crates.io.

```sh
cargo install --path . --features cli
```

### Create a project

Create `niffer.toml` in your project directory:

```toml
[library]
name = "mylib"
```

By default, niffer looks for tests under `shaders`. Save this as
`shaders/arithmetic.test.wesl`:

```wesl
@expects(4u)
fn test_rounds_up() -> u32 {
    return (10u + 3u - 1u) / 3u;
}
```

Run these commands from the project directory:

```sh
niffer check       # check compilation; no GPU needed
niffer test        # run on the GPU
```

To test your own library, import its functions using the name from
`[library]`. For example, a public `div_ceil` function in
`shaders/math/div.wesl` is available as:

```wesl
import mylib::math::div::div_ceil;

@expects(4u)
fn test_rounds_up() -> u32 {
    return div_ceil(10u, 3u);
}
```

See [the example project](examples) for tests stored alongside library
sources, covering lanes, storage buffers, and modes.

## Write tests

Name test files `*.test.wesl`. In each file, start test function names with
`test_` and add `@expects(...)`. Use other function names for helpers.

### Choose a return value

Return the value you want to check so failures show both the expected and
actual values. Supported return types are:

- Scalars: `bool`, `i32`, `u32`, and `f32`.
- Vectors of those scalar types.
- Matrices of `f32`.
- Fixed-size arrays of those scalar types, such as `array<u32, 6>`.

The expectation must match the return type and shape. Use literals or scalar,
vector, matrix, and array constructors in `@expects(...)`. For a calculated
expectation, compare inside the test and return a boolean.

Floating-point comparisons are exact. To allow rounding differences, choose
a tolerance appropriate to your calculation and compare inside the test:

```wesl
@expects(true)
fn test_square_root() -> bool {
    return abs(sqrt(2.0) - 1.41421356) <= 0.000001;
}
```

### Test multiple lanes

A workgroup is a group of GPU invocations that can share memory and
synchronize. Each invocation is called a lane.

- A test with no arguments runs once.
- A test with one `u32` argument runs on every lane. The argument is the lane
  index, starting at zero, and every lane must return the expected value.
- Workgroup tests repeat at each configured workgroup size.

Each test starts with fresh private and workgroup memory.

### Test storage buffers

Use storage buffers to test functions that modify data or read it in a later
dispatch. Declare buffers in `@group(1)` and describe them on the test:

- `@buffer(NAME, words, fill)` creates a fresh buffer of 32-bit words, all set
  to the fill value, for each run.
- `@buffer_view(VIEW, NAME)` gives another binding access to the same buffer.
- `@setup(FUNCTION)` runs a separate dispatch before the test, sharing its
  buffers and workgroup size. Repeat it for steps that run in order.

Buffers support `array<u32>` and `array<atomic<u32>>`. Setup functions return
nothing and take the same supported argument forms as tests. Size buffers for
the largest workgroup you run. Other resource bindings, such as textures and
uniforms, are not supported.

## Use the CLI

Run commands from a directory containing `wesl.toml` or `niffer.toml`, or any
directory below it. Use `--config PATH` to select a project directory or either
settings file explicitly.

```sh
niffer check                          # compile tests at required sizes
niffer test                           # run tests and report failures and skips
niffer test math::div                  # run names containing math::div
niffer test rounds_up --verbose        # also print passing tests
niffer test --mode plain --sizes 1,3,8  # choose a mode and required sizes
niffer export-wgsl out/                # export shaders without a GPU
```

### Select tests and configurations

- **Name filters** are case-sensitive substrings, such as `math::div` in
  `math::div::test_rounds_up`. Multiple filters match any of the supplied
  strings. Filters limit execution; all tests in the selected modes still compile.
- **`--mode NAME`** selects a configured mode. Repeat it to select several modes.
  Each discovered test file must contain a test in at least one selected mode.
- **`--sizes 1,3,8`** replaces required workgroup sizes. Other configured optional
  sizes remain enabled for GPU runs.

`check` and `export-wgsl` use required sizes only. `test` also tries optional
sizes supported by the GPU. Run `niffer <command> --help` for command details.

### Read the results

Failures identify the lane and return-value component that differed. The CLI
prints up to eight mismatch details per failing test. Totals count each
function/configuration pair, so a function tested at several sizes or in
several modes is counted more than once.

- Test failures, compilation errors, and GPU errors produce a nonzero exit status.
- Skipped tests and an empty filter selection do not count as failures.
- Review the skips and counts to confirm which tests actually ran.

### Export WGSL

Use `niffer export-wgsl out/` to inspect shaders or check them with another
shader compiler. Exporting creates missing directories and overwrites matching
files. Use a new or empty output directory to avoid stale files.

Exported files contain shader source, including setup entry points. Pipeline
override values, buffer allocation settings, and setup execution order are not
saved alongside it.

### Select a GPU

Set these environment variables before running `niffer test`:

- `WGPU_BACKEND`: limit backends, for example to `vulkan`, `metal`, `dx12`, or `gl`.
- `WGPU_POWER_PREF`: request `low` or `high` power preference.

GPU execution fails if no suitable adapter is available.

## Configure a project

Use `niffer.toml` for test settings. Paths are relative to the project directory.
The source root comes from `wesl.toml`, or defaults to `shaders` when that file
is absent.

### Set library imports and test directories

```toml
[library]
name = "mylib"

[tests]
dirs = ["shaders"]
suffix = ".test.wesl"

[packages]
otherlib = "vendor/otherlib/shaders"
```

The library name is the import prefix, such as `mylib` in `mylib::math`.
If `[library] name` is omitted, niffer uses the first available name from:

1. `[package] name` in `Cargo.toml`, replacing hyphens with underscores.
2. `name` in `package.json`, dropping any `@scope/` prefix and replacing hyphens
   and dots with underscores. For example, `@org/my-lib.wgsl` becomes `my_lib_wgsl`.

If neither provides a name, set `[library] name`. Invalid manifests are errors
when niffer reads them.

Within tests, `package::` refers to test modules. Import library code with its
library name, and list other libraries under `[packages]`. Dependencies from
`wesl.toml` are not loaded automatically.

### Choose workgroup sizes and modes

```toml
[workgroups]
sizes = [1, 3, 8]
optional_sizes = [64, 256]

[[modes]]
name = "plain"
features = { subgroups = false }

[[modes]]
name = "subgroups"
features = { subgroups = true }
subgroups = true
```

- **Required sizes** must be supported by the GPU; otherwise execution fails.
- **Optional sizes** are tried when supported. Resource limits can cause skips.
- **Modes** are named combinations of WESL feature flags for testing different
  `@if` branches. Subgroup support is enabled separately with `subgroups = true`;
  a mode requiring it is skipped on GPUs without support.

To keep a shader override equal to the current workgroup size, add
`size_overrides = ["mylib::context::WORKGROUP_SIZE"]` under `[workgroups]`, using
the path of your override. It is set to `1` for tests with no arguments.

The crate's `config` module documents all settings and defaults.

## Use the Rust API

Choose the API for the task:

- **`compile` and `Runner`** compile and run tests from any WESL resolver.
- **`Suite`** tests multiple modes and workgroup sizes.
- **`TestFiles`** discovers files on disk.
- **`config::Project`** loads project settings with the `config` feature enabled.
- **`write_report`** formats suite results as CLI-style text.

A run can complete even when assertions fail. Check the report's `is_success()`
method, and review skips and test counts when you need to confirm coverage.

No crate features are enabled by default. Enable `config` for project settings
or `cli` for the command-line tool, which also enables `config`. Use the
`niffer::wesl` and `niffer::wgpu` re-exports when you need compatible resolver
or device types.

Build the crate documentation with `cargo doc --all-features --no-deps --open`
for Rust examples using sources in memory and files on disk.
