# niffer

niffer is an experimental testing framework for WESL shaders. Write tests
alongside your shader code and run them on a GPU, with support for testing
different workgroup sizes and feature combinations.

**Stability:** `niffer` is a custom development tool and will never get a 1.0 stable release. It will eventaully be retired and replaced with [wgsl-test](https://wesl-lang.dev/docs/wgsl-test). 

### Comparison with `wgsl-test`:

Choose `niffer` when you need these features. This also doubles as a list for when `niffer` will be retired and replaced with `wgsl-test`.

 - Expect values for i32, bool, matrices and arrays
 - Lane tests across workgroup sizes and modes
 - Independent 3D dispatch grids for setup steps and tests sharing buffers
 - Storage buffers initialized from a fill value, inline words or JSON fixtures
 - Textures and samplers, including 3D and storage textures
 - Failure output shows the actual value and expected value

## Get started

### Install

Install from this checkout. niffer is not published on crates.io.

```sh
cargo install --path .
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

The expectation must match the return type and shape. `@expects(...)` takes a
WGSL constant expression: literals, constructors, arithmetic such as `1u + 2u`,
and builtins allowed in constant expressions, such as `abs(-1)`. It cannot use
named constants or functions declared in your shader, and a builtin name always
means the WGSL builtin. For other calculated expectations, compare inside the
test and return a boolean.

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

- A test with no arguments runs one lane per workgroup.
- A test with one `u32` argument runs on every lane. The argument is the lane
  index, starting at zero, and every lane must return the expected value.
- Tests with arguments repeat at each configured workgroup size. You can
  pass a struct of builtin inputs containing `@builtin(local_invocation_index)`
  in place of the lane index.

Each test starts with fresh private and workgroup memory.

### Test storage buffers

Use storage buffers to test functions that modify data or read it in a later
dispatch. Declare buffers in `@group(1)` and describe them on the test:

- `@buffer(NAME, words, fill)` creates a fresh buffer of 32-bit words, all set
  to the fill value, for each run.
- `@buffer(NAME, array(3u, 0u, 2u, 4u))` supplies the initial words inline.
- `@buffer(NAME, fixture(scan.counts))` reads words from a named JSON fixture.
  Both forms infer the word count and create a fresh buffer for each run.
- `@buffer_view(VIEW, NAME)` gives another binding access to the same buffer.
- `@setup(FUNCTION)` runs a separate dispatch before the test, sharing its
  buffers and workgroup size. Repeat it for steps that run in order.

Use runtime-sized storage arrays with a stride divisible by four bytes, or
structs that end in one.
Count raw 32-bit words including padding. For instance, each element of
`array<vec3f>` takes four words. For structs use the WGSL storage layout.
Each binding and view must contain whole elements.
Setup functions return nothing and accept the same arguments as tests.
Make sure each buffer can hold all the data your largest workgroup uses.
Tests cannot bind uniform buffers.

### Test textures

Use a texture to test a shader that works on a line, a 2D image or a 3D
volume. Each element of a texture is called a *texel*. Declare each texture
and sampler in `@group(1)` with a distinct `@binding` number, then add
attributes to the test function.

- `@texture(NAME, format, x, y, z)` gives `NAME` a fresh texture filled with
  zeroes on each run. Give the width for 1D, add the height for 2D and
  include the depth for 3D. Each size must be a positive integer literal.
- `@texture_view(VIEW, NAME)` lets `VIEW` use the same texels as `NAME`.
- `@sampler(NAME, filter, edge)` controls how to read between texels and
  beyond the edges. Choose `nearest` to pick one texel or `linear` to blend
  nearby values. Use `clamp_to_edge` to extend the edge value, `repeat` to
  tile the texture or `mirror_repeat` to flip every other tile.

Here the setup step writes each texel's x coordinate through `volume_out`.
The test reads through `volume` at the center of the texture, halfway
between 1 and 2. Linear filtering gives an expected value of 1.5.

```wesl
@group(1) @binding(0) var volume_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var volume: texture_3d<f32>;
@group(1) @binding(2) var smooth_sampler: sampler;

// Store each texel's x coordinate.
fn fill(@builtin(workgroup_id) id: vec3u) {
    textureStore(volume_out, id, vec4f(f32(id.x)));
}

@texture(volume_out, rgba16float, 4, 2, 2)
@texture_view(volume, volume_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(fill, 4, 2, 2)
@expects(true)
fn test_halfway() -> bool {
    let value = textureSampleLevel(volume, smooth_sampler, vec3f(0.5), 0.0).x;
    return abs(value - 1.5) < 0.01;
}
```

niffer supports 16 [texture formats](src/lib.rs). Use `rgba8unorm`,
`rgba8snorm` or `rgba16float` with a sampler. For other formats, read a
texel directly with `textureLoad`. To read and write through one storage
variable, use `read_write` with `r32float`, `r32uint` or `r32sint`.

Use separate steps to write a texture and sample it through another view.
Run `niffer check` to catch incompatible formats and conflicting views
without a GPU. The [blur example](examples/shaders/texture/blur.test.wesl)
shows how to sample a 3D texture and update a texture in place.

### Share test data with other tools

Name a JSON file in `niffer.toml`. Paths are relative to the project directory.

```toml
[fixtures]
scan = "tests/scan.json"
```

Each file contains an object whose fields are nonempty arrays of unsigned
32-bit integers. Use WESL identifiers for the fixture and field names.

```json
{ "counts": [3, 0, 2, 4], "offsets": [0, 3, 3, 5] }
```

```wesl
@group(1) @binding(0) var<storage, read> counts: array<vec2u>;

@buffer(counts, fixture(scan.counts))
@expects(vec2u(5u, 4u))
fn test_pair_sum() -> vec2u {
    return counts[0] + counts[1];
}
```

`niffer check` validates the files, field references and buffer sizes without
a GPU. `export-wgsl` embeds the resolved words in the test manifest.

### Run multiple workgroups

Use `@setup(function, x, y, z)` to choose the number of workgroups for a
setup step. Use `@dispatch(x, y, z)` for the test itself. Each grid defaults
independently to `(1, 1, 1)`. Supply all three counts as positive integer
literals. Workgroup size still comes from the test configuration.

Here six workgroups write to three counters. A second dispatch checks each
counter after both contributing workgroups have finished.

```wesl
import examples::context::WORKGROUP_SIZE;

@group(1) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;

fn count(@builtin(workgroup_id) id: vec3u) {
    atomicAdd(&counts[id.x], 1u);
}

@buffer(counts, 3u, 0u)
@setup(count, 3, 2, 1)
@dispatch(3, 1, 1)
@expects(true)
fn test_counts(@builtin(workgroup_id) id: vec3u) -> bool {
    return atomicLoad(&counts[id.x]) == 2u * WORKGROUP_SIZE;
}
```

Tests and setup functions can take `@builtin(workgroup_id)`,
`@builtin(num_workgroups)`, `@builtin(global_invocation_id)` and
`@builtin(local_invocation_id)` as `vec3u` arguments, alongside a lane or
builtin struct. Supply each builtin only once. A lane index starts at zero
in each workgroup. Every lane in every group must pass. Failure details
include the workgroup coordinates and local lane.

Size shared storage for the whole dispatch. Workgroups may run in any order.
Use separate setup steps for phases that depend on all earlier writes.
See the [histogram example](examples/shaders/storage/histogram.test.wesl).

## Use the CLI

Run commands from a directory containing `wesl.toml` or `niffer.toml`, or any
directory below it. Use `--config PATH` to select a project directory or either
settings file explicitly.

```sh
niffer check                          # compile tests at every configured size, and [compile] shaders
niffer test                           # run tests and report failures, errors and skips
niffer test math::div                  # run names containing math::div
niffer test rounds_up --verbose        # also print passing tests
niffer test --mode plain --sizes 1,3,8  # choose a mode and required sizes
niffer export-wgsl out/                # export shaders without a GPU
```

### Select tests and configurations

- **Name filters** are case-sensitive substrings of the full test name shown in
  reports, such as `math::div` in `package::math::div::test_rounds_up`. Because
  the `package` root is part of the name, `package` matches every test and
  `::stats` matches the top-level `package::stats` module. Multiple filters match any of the
  supplied strings. Filters limit execution; all tests in the selected modes still
  compile.
- **`--mode NAME`** selects a configured mode. Repeat it to select several modes.
  Each discovered test file must contain a test in at least one selected mode.
- **`--sizes 1,3,8`** replaces required workgroup sizes. Other configured optional
  sizes remain enabled.

Every command compiles both required and optional sizes. `test` skips tests the
GPU cannot run at an optional size. Run `niffer <command> --help` for command
details.

### Read the results

Failures identify the lane and return-value component that differed. The CLI
prints up to eight mismatch details per failing test. Totals count each
function/configuration pair, so a function tested at several sizes or in
several modes is counted more than once.

Every test at every configuration ends in one of four states:

- **Passed** or **failed**: the test ran, and its values did or did not match.
- **Errored**: the GPU could not run the test, for example because a required
  size exceeds a device limit. The remaining tests still run.
- **Skipped**: the test was not run. A name filter left it out, the GPU cannot
  run it at an optional size, or the GPU lacks subgroup support the mode needs.
  Skips are summarized by reason; `--verbose` lists each one.

Failures, errors, and compilation errors produce a nonzero exit status. A run
with only passed or skipped tests, including an empty filter selection, succeeds.
Review the skips and counts to confirm which tests actually ran.

If the project lists [shaders to compile](#compile-shaders-that-use-your-library),
`check` and `test` first print one line per shader: `OK` with the modes it
compiled in, or `FAIL` with the failing modes and the error, pointing to the
declaration in the original file. A failing shader gives a nonzero exit status,
and `test` then runs no tests.

### Export WGSL

Use `niffer export-wgsl out/` to inspect shaders or check them with another
shader compiler. Exporting creates missing directories and overwrites matching
files. Use a new or empty output directory to avoid stale files.

Each mode and test module gets one file, shared by all workgroup sizes. For
example, module `package::math::div` in mode `default` is saved as
`default/package/math/div.wgsl`. Files include the shader code and entry points
for tests and setup steps. To run an exported workgroup test, supply its size
through the generated `override`, which has no default value.

To run tests outside niffer, open `<module>.tests.json` beside the exported
shader. Each test and configuration has an entry with the entry point,
workgroup size, size `override` and other override values. It also lists the
words each lane should write to the results buffer at `@group(0) @binding(0)`.

The manifest gives each buffer's size and initial `fill` value or `data`
array, each texture's format and dimensions, and each sampler's settings.
Run the setup steps in the listed order before the test. Use each step's
`bindings` to connect its `@group(1)` variables to the listed resources.
Reuse those resources across steps so the test sees what setup wrote.

Each test and setup entry has a `dispatch` array of X, Y and Z workgroup
counts. Results are contiguous by local lane within each workgroup, with
workgroups ordered by X fastest, then Y, then Z. Compare
`f32` results numerically, so that positive and negative zero are equal and NaN
never matches. The API documentation of `write_wgsl` describes every field.

Shaders from `[compile] dirs` are written under a `compile` directory in each
mode, so `package::blur` in mode `default` is saved as
`default/compile/package/blur.wgsl`. Each holds the shader linked with its
imports, including its own entry points. Nothing is exported if a test or
shader fails to compile.

### Select a GPU

- `WGPU_BACKEND`: limit backends, for example to `vulkan`, `metal`, `dx12`, or `gl`.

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
workgroup = { cargo = "workgroup" }
```

The library name is the import prefix, such as `mylib` in `mylib::math`.
If `[library] name` is omitted, niffer uses the first available name from:

1. `[package] name` in `Cargo.toml`, replacing hyphens with underscores.
2. `name` in `package.json`, dropping any `@scope/` prefix and replacing hyphens
   and dots with underscores. For example, `@org/my-lib.wgsl` becomes `my_lib_wgsl`.

If neither provides a name, set `[library] name`. Invalid manifests are errors
when niffer reads them.

Within tests, `package::` refers to test modules. Import library code with its
library name, and declare local projects in **`wesl.toml`**:

```toml
[dependencies]
otherlib = { path = "../otherlib" }
```

Here `otherlib::math` resolves under the `root` in `../otherlib/wesl.toml`,
or under `../otherlib/shaders` by default. Paths are relative to the
declaring manifest. No Cargo lookup is needed for local paths.

List each project you import, including shared dependencies. Niffer reads
direct path dependencies only. Use `[packages]` in **`niffer.toml`** for
other dependencies or to override a WESL path for tests.

Each `[packages]` entry is either a directory of shader sources or a Cargo
package, written `{ cargo = "crate-name" }`. For a Cargo package, niffer runs
`cargo metadata` in the project directory, finds that package among the
project's dependencies, and uses the `root` from its `wesl.toml`, or its
`shaders` directory when it has no `wesl.toml`. Add the crate to your
`Cargo.toml` dependencies first. This keeps `niffer.toml` free of paths into
Cargo's download cache, so it can be committed.

### Compile shaders that use your library

```toml
[compile]
dirs = ["tests/shaders"]
```

Shaders in these directories are compiled and validated, but never run. Use
them for example programs or downstream fixtures that import your library and
declare their own entry points. Every `*.wesl` file that does not end in the
test suffix is included, named like a test file: `tests/shaders/blur.wesl`
becomes `package::blur`. In these files, `package::` refers to other files in
the compile directories.

In each mode, every shader is linked with the library and `[packages]` using
that mode's feature flags, keeps its entry points, and must pass Naga
validation. Subgroup operations are allowed only in modes with
`subgroups = true`. Pipeline overrides without a default are left unset.

Use `[compile]` to check shaders that use wgpu's experimental ray queries.
A ray query asks the GPU where a ray hits a scene. Add `enable wgpu_ray_query;`
to each file that uses them. When another shader imports a query function,
the linker includes the directive in the resulting WGSL.

Niffer can validate these shaders without a GPU. Its tests cannot bind an
`acceleration_structure`, the index of scene geometry that the GPU searches,
so they cannot run queries against a scene. Browsers do not support this
extension.

To compile selected shaders with their own settings, list exact module
paths in a named variant. For example, this consumer reads a shared buffer
through a read-only pointer.

```toml
[[compile.variants]]
name = "read_only"
modules = ["package::blur"]
features = { read_only = true }
```

Named roots compile only in their explicit variants, including when using
`--mode`. Unlisted roots still compile in each selected test mode. All
files remain available to imports. Name a root in multiple variants to
exercise several feature combinations. Each variant has its own export
directory and can set `subgroups = true`. Variant names must be unique.
Variants never add runs to the test suite.

### Set Metal arithmetic

Use `metal_strict_math = true` in `[tests]` to request safe arithmetic and
precise functions on Metal for both setup and test pipelines. The default
is false. Other backends ignore this option. For the Rust API use
`Runner::with_metal_strict_math`. When running exported WGSL separately,
set the same pipeline option on the host.

To choose the setting for one test, add `@metal_math(strict)` or
`@metal_math(relaxed)`. It takes priority over the suite-wide setting and
also applies to the test's setup steps. Test manifests list it as
`metal_math`.

```wesl
@group(1) @binding(0) var<storage, read_write> values: array<f32>;

// The buffer holds the bits of 2^24 and 1.0. Their sum rounds to 2^24.
@metal_math(strict)
@buffer(values, array(0x4b800000u, 0x3f800000u))
@expects(0.0)
fn test_rounds_as_written() -> f32 {
    return (values[0] + values[1]) - values[0];
}
```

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

- **Required sizes** must be supported by the GPU; a test it cannot run at one
  is reported as an error.
- **Optional sizes** are tried when supported; a test the GPU cannot run at one
  is reported as skipped.
- **Modes** are named combinations of WESL feature flags for testing different
  `@if` branches. Subgroup support is enabled separately with `subgroups = true`;
  the tests of a mode requiring it are skipped on GPUs without support.

To keep a shader override equal to the current workgroup size, add
`size_overrides = ["mylib::context::WORKGROUP_SIZE"]` under `[workgroups]`, using
the path of the module that declares your override, followed by its name. It is
set to `1` for tests with no arguments. An entry that matches no override in any
test file is reported as an error.

The crate's `config` module documents all settings and defaults.

## Examples

See the [Examples](https://github.com/phayes/niffer/tree/master/examples) directory for complete examples. 

## Rust API

niffer also comes with a rust API for using niffer within your own rust projects. 

Running tests requires a GPU. Compilation runs on the CPU.

Until niffer is released to crates.io, you can access these docs with:

```bash
cargo doc --open
```

## AI Usage Policy
AI use is allowed for the following:

 - Code exploration and understanding
 - Generating tests
 - Creating normal code / function blocks as long as the code is then reviewed by a human. 
