//! Test WESL shader functions on a GPU and see which results differ from expectations.
//!
//! Write tests as ordinary WESL functions with expected return values. Running
//! tests requires a GPU. Compilation and inspection run on the CPU.
//!
//! - [Write shader tests](#writing-shader-tests): signatures, expectations,
//!   floating-point comparisons, and workgroups.
//! - [Compile and run from Rust](#compiling-and-running-from-rust): start with
//!   sources in memory or discover files on disk.
//! - [Read results](#reading-results): distinguish assertion failures from
//!   compilation and execution errors.
//!
//! # Choose an API
//!
//! - Use [`compile()`] to prepare shader tests and [`Runner`] to run them on a GPU.
//! - Use [`Suite`] to test several combinations of WESL conditional flags and
//!   workgroup sizes (the number of GPU lanes running together).
//! - Use [`TestFiles`] to find and read test files on disk.
//! - Use [`config::Project`] to load source locations and test settings from
//!   `wesl.toml` and `niffer.toml`.
//! - Use [`write_report`] to display results for a suite, or [`write_test_report`]
//!   for a single compiled test plan.
//! - Use [`compile_modules`] to check shaders without running tests or using a
//!   GPU. For example, check that programs importing your library compile in
//!   each feature mode. Display results with [`write_module_report`] and save
//!   successful shaders as WGSL with [`write_module_wgsl`].
//!
//! # Writing shader tests
//!
//! Start each test function name with `test_` and add `@expects(...)` to state
//! its expected return value. Use other names for helper functions and leave
//! off the expectation attribute. Tests can call imported functions. Discovery
//! selects test functions declared in each test module.
//!
//! ```wesl
//! fn round_up(value: u32, multiple: u32) -> u32 {
//!     return ((value + multiple - 1u) / multiple) * multiple;
//! }
//!
//! @expects(12u)
//! fn test_round_up() -> u32 {
//!     return round_up(10u, 3u);
//! }
//!
//! @expects(vec2<bool>(true))
//! fn test_round_up_boundaries() -> vec2<bool> {
//!     return vec2(round_up(0u, 3u) == 0u, round_up(9u, 3u) == 9u);
//! }
//! ```
//!
//! Return the value being tested so a failure can show the expected and actual
//! values. To check several conditions in one test, return a boolean vector;
//! the report identifies which components failed.
//!
//! ## Return types and expectations
//!
//! Tests must return one of these types:
//!
//! - A scalar: `bool`, `i32`, `u32`, or `f32`.
//! - A vector of those scalar types, with 2–4 components.
//! - A matrix of `f32`, with 2–4 columns and 2–4 rows.
//! - A fixed-size array of those scalar types, such as `array<u32, 6>`.
//!
//! Arrays of vectors, nested arrays, and structs are not supported. The expectation
//! must match the return type and shape: `@expects(vec2u(4u))` expects two
//! fours, while `@expects(4u)` expects a scalar. Matrix constructors list columns.
//!
//! Inside `@expects(...)`, use a WGSL constant expression: a value that can
//! be calculated before the shader runs. You can use literals, scalar, vector,
//! matrix, or array constructors, arithmetic such as `1u + 2u`, and WGSL builtins
//! that support constant expressions, such as `abs(-1)`.
//! The expression is evaluated on its own and cannot refer to shader declarations,
//! including named constants, user functions, or test arguments such as `lane`.
//! A builtin name always refers to the WGSL builtin, even if the shader declares
//! a function with the same name. To check a value that depends on shader
//! declarations or runtime calculations, compare inside the test and return
//! a boolean with `@expects(true)`.
//!
//! Arrays let you check more than four values while keeping failures tied to
//! individual elements:
//!
//! ```wesl
//! @expects(array(1u, 4u, 9u, 16u, 25u))
//! fn test_squares() -> array<u32, 5> {
//!     var squares: array<u32, 5>;
//!     for (var i = 0u; i < 5u; i++) {
//!         squares[i] = (i + 1u) * (i + 1u);
//!     }
//!     return squares;
//! }
//! ```
//!
//! ## Floating-point comparisons
//!
//! Floating-point results must equal the expectation exactly. Positive and
//! negative zero compare equal; NaN never matches. For calculations that may
//! round differently, compare within a suitable tolerance in the test:
//!
//! ```wesl
//! @expects(true)
//! fn test_square_root() -> bool {
//!     return abs(sqrt(2.0) - 1.41421356) <= 0.000001;
//! }
//! ```
//!
//! An absolute tolerance limits the difference between values. A relative
//! tolerance scales that limit with their magnitude; combine both when values
//! may be near zero. Choose reference values independently of the function
//! being tested, and cover both typical inputs and boundary cases.
//!
//! ## Test signatures
//!
//! A workgroup is a group of GPU invocations that can share memory and
//! synchronize. Each invocation is called a lane. Choose a signature based on
//! the inputs your test needs:
//!
//! - **No arguments:** run one lane per workgroup using [`CompileOptions::invocation`].
//! - **One `u32` argument:** run on every lane at each size in
//!   [`CompileOptions::workgroups`]. The argument is the lane index, starting at zero.
//! - **One struct argument:** receive GPU builtin values on every lane at each
//!   workgroup size. Every member must have a builtin attribute, including
//!   one `@builtin(local_invocation_index)` member. Struct and member names
//!   are up to you.
//!
//! Tests and setup functions can also take any of these `vec3u` parameters,
//! alone or alongside a lane or context, in any order:
//!
//! - `@builtin(workgroup_id)` and `@builtin(num_workgroups)` for the current grid.
//! - `@builtin(global_invocation_id)` and `@builtin(local_invocation_id)` for
//!   individual invocations.
//!
//! A `u32` lane can explicitly use `@builtin(local_invocation_index)`. Supply
//! each builtin only once across arguments and struct members. Tests with
//! any arguments run at each configured workgroup size. All lanes must
//! return the expected value.
//!
//! ## Workgroup tests
//!
//! ```wesl
//! var<workgroup> shared_value: u32;
//!
//! fn broadcast_first(value: u32, lane: u32) -> u32 {
//!     if lane == 0u {
//!         shared_value = value;
//!     }
//!     workgroupBarrier();
//!     return shared_value;
//! }
//!
//! @expects(7u)
//! fn test_broadcast(lane: u32) -> u32 {
//!     return broadcast_first(lane + 7u, lane);
//! }
//! ```
//!
//! When writing workgroup tests:
//!
//! - Include size one and odd sizes to exercise boundary cases.
//! - Have all participating lanes reach operations such as
//!   `workgroupBarrier()`, including when the call is inside a branch.
//! - Each test starts with fresh private and workgroup memory. To test reuse
//!   of temporary storage, call the operation repeatedly within one test.
//!
//! Write tests as ordinary functions without compute entry-point attributes.
//! Your test module or a module it imports can declare storage buffers,
//! textures and samplers. These are the only resource types tests can bind.
//!
//! ### Subgroup operations
//!
//! Subgroup operations let smaller groups of lanes within a workgroup exchange
//! values and coordinate work. To test shader code that uses them:
//!
//! 1. Set [`Mode::enable_subgroups`] to `true` for the relevant mode in
//!    [`CompileOptions::modes`] or [`Suite::modes`].
//! 2. If the code is guarded by a WESL condition such as `@if(subgroups)`,
//!    also set that flag to `true` in [`Mode::features`]. The flag selects
//!    shader code; `enable_subgroups` allows that code to use subgroup operations.
//! 3. Run with a device that has `wgpu::Features::SUBGROUP` enabled.
//!    [`Runner::new`] enables it automatically when the GPU supports it.
//!
//! Without that device feature, the runner skips every test in a mode with
//! `enable_subgroups` set, even tests that do not use subgroup operations and
//! tests at required sizes. Add a separate mode with subgroup operations
//! disabled to test a fallback version of your shader.
//!
//! ## Pipeline overrides
//!
//! An `override` is a shader constant whose value can be set when a GPU
//! pipeline is created. Add `@pipeline_override(NAME, value)` to set one for a
//! single test. Use the name visible in the test module and a literal matching
//! the override's type. Repeat the attribute to set multiple overrides.
//!
//! ```wesl
//! override CAPACITY: u32;
//! var<workgroup> items: array<u32, CAPACITY>;
//!
//! @pipeline_override(CAPACITY, 600u)
//! @expects(599u)
//! fn test_last_item() -> u32 {
//!     items[CAPACITY - 1u] = CAPACITY - 1u;
//!     return items[CAPACITY - 1u];
//! }
//! ```
//!
//! Compilation reports an error for the test if:
//!
//! - `NAME` does not refer to a shader override;
//! - the test sets the same override twice;
//! - the value is not a literal of the override's type;
//! - the test sets an override its [`Configuration`] already set;
//! - an override the test uses has no value: no default, and nothing sets it.
//!
//! Each test uses its own override values, even when tests share shader source.
//!
//! ## Metal arithmetic
//!
//! Apple's Metal compiler can speed up floating-point calculations by
//! rearranging operations. This can change where rounding occurs and affect
//! whether a test passes. Use `@metal_math` on the test function to choose
//! how Metal evaluates the test and its setup steps.
//!
//! - **`@metal_math(strict)`** preserves the order of operations and uses
//!   precise math functions. Metal can still combine a multiply and an add
//!   into one operation that rounds only once.
//! - **`@metal_math(relaxed)`** allows Metal to reorder and combine operations
//!   for speed. This is the default.
//!
//! On macOS versions before 15 and iOS versions before 18, both settings
//! disable these speed optimizations (fast math) and behave alike.
//!
//! Here, `f32` can represent 2²⁴ exactly, but it can't represent 2²⁴ + 1.
//! With strict math, the sum rounds back to 2²⁴, so subtracting 2²⁴ gives 0.
//! With relaxed math, Metal may cancel the two occurrences of `values[0]`
//! and return `values[1]`, which is 1.
//!
//! ```wesl
//! @group(1) @binding(0) var<storage, read_write> values: array<f32>;
//!
//! // These hexadecimal values encode 2²⁴ and 1.0 as f32 values.
//! @metal_math(strict)
//! @buffer(values, array(0x4b800000u, 0x3f800000u))
//! @expects(0.0)
//! fn test_rounds_as_written() -> f32 {
//!     return (values[0] + values[1]) - values[0];
//! }
//! ```
//!
//! Set the suite default with [`Runner::with_metal_strict_math`] or, for the
//! CLI, `metal_strict_math` in the [project configuration](config). A test's
//! `@metal_math` attribute overrides that default for the test and its setup
//! steps. Other GPU backends ignore the attribute and still run the test.
//!
//! ## Storage buffers and setup steps
//!
//! Use storage buffers to test functions that read or modify data across
//! dispatches. In `@group(1)`, give each buffer a unique binding number. Use a runtime-sized
//! array or a struct ending in one. Each element, including padding, must take a whole
//! number of 32-bit words. Add the following attributes to the test.
//!
//! - **`@buffer(NAME, words, fill)`** allocates a fresh buffer for every run.
//!   `words` is a positive count of 32-bit words; each word starts at `fill`.
//!   Both values must be `u32` literals.
//! - **`@buffer(NAME, array(3u, 0u, 2u, 4u))`** uses a nonempty list of literal
//!   words. The buffer size is the number of words supplied.
//! - **`@buffer(NAME, fixture(scan.counts))`** uses the words from
//!   `scan.counts` in [`Suite::fixtures`] or [`CompileOptions::fixtures`].
//!   The CLI loads these from the [project configuration](config).
//! - **`@buffer_view(VIEW, NAME)`** binds `VIEW` to the buffer allocated for
//!   `NAME`. Use this to read atomic storage through a read-only binding.
//! - **`@setup(FUNCTION)`** runs a separate dispatch before the test, sharing
//!   its buffers and workgroup size. Repeat the attribute to run steps in order.
//!
//! ```wesl
//! @group(1) @binding(0) var<storage, read_write> table: array<atomic<u32>>;
//! @group(1) @binding(1) var<storage, read> frozen: array<u32>;
//!
//! fn fill_table(lane: u32) {
//!     atomicStore(&table[lane], lane * 10u);
//! }
//!
//! @buffer(table, 1024u, 0xffffffffu)
//! @buffer_view(frozen, table)
//! @setup(fill_table)
//! @expects(true)
//! fn test_read_after_fill(lane: u32) -> bool {
//!     return frozen[lane] == lane * 10u;
//! }
//! ```
//!
//! Setup functions must be declared in the test module, have a name without
//! the `test_` prefix, and return nothing. They can use the same inputs as
//! tests, independently of the test's signature.
//! Each step uses the test's pipeline override values. Storage writes survive
//! between steps; private and workgroup memory start fresh for each dispatch.
//!
//! ### Buffer requirements
//!
//! - Give every storage variable used by the test or its setup functions a
//!   `@buffer` or `@buffer_view`. A view must name a variable with a `@buffer`.
//! - Use group 1 for storage; group 0 is reserved for test results. Give each
//!   variable its own binding number, including views of the same buffer.
//! - Use separate setup and test dispatches to access the same buffer through
//!   read-write and read-only bindings.
//! - Size buffers for every configured workgroup size. The word count is fixed
//!   across all lane counts. Each binding and view must contain a whole
//!   number of elements. Include padding in the stride. For example, a `vec2u`
//!   takes two words and both `vec3f` and `vec4u` take four. Structs use the
//!   same storage layout as the compiled shader.
//! - For a struct, include all words before the array. Allow space for at least one element
//!   and any padding required at the end of the struct.
//!
//! Invalid declarations fail during compilation. GPU limit checks include
//! each buffer and the largest workgroup memory requirement across all steps.
//!
//! ## Textures and samplers
//!
//! A texture holds a line, image or volume of values called *texels*. Declare
//! each texture and sampler in `@group(1)` with its own `@binding` number.
//! Use the variable names in attributes on the test function.
//!
//! - **`@texture(NAME, format, x, y, z)`** creates a new texture for each run.
//!   All texels start at zero. Supply just the width for 1D, width and height
//!   for 2D, or width, height and depth for 3D. Use positive integer literals
//!   that fit in a `u32`, such as `4` or `4u`.
//! - **`@texture_view(VIEW, NAME)`** lets a second variable, `VIEW`, use the
//!   entire texture declared by `@texture` for `NAME`. Both see the same data.
//! - **`@sampler(NAME, filter, edge)`** controls how the shader samples a texture.
//!   Use `nearest` to pick one texel or `linear` to blend nearby values.
//!   Outside the texture, `clamp_to_edge` uses the closest edge, `repeat` tiles
//!   the texture and `mirror_repeat` flips every other tile. The same rule
//!   applies along every axis.
//!
//! Here the setup step writes 0, 1, 2 and 3 through the storage texture
//! `ramp_out`. The test samples the same data through `ramp`. Halfway between
//! the middle two texels, the linear filter should return 1.5.
//!
//! ```wesl
//! @group(1) @binding(0) var ramp_out: texture_storage_1d<rgba16float, write>;
//! @group(1) @binding(1) var ramp: texture_1d<f32>;
//! @group(1) @binding(2) var smooth_sampler: sampler;
//!
//! fn fill_ramp(@builtin(workgroup_id) id: vec3u) {
//!     textureStore(ramp_out, id.x, vec4f(f32(id.x)));
//! }
//!
//! @texture(ramp_out, rgba16float, 4)
//! @texture_view(ramp, ramp_out)
//! @sampler(smooth_sampler, linear, clamp_to_edge)
//! @setup(fill_ramp, 4, 1, 1)
//! @expects(true)
//! fn test_halfway() -> bool {
//!     return abs(textureSampleLevel(ramp, smooth_sampler, 0.5, 0.0).x - 1.5) < 0.01;
//! }
//! ```
//!
//! Allow a small tolerance when checking a linear blend because GPUs can
//! round the weights differently.
//!
//! Choose a format that supports the operations your shader uses.
//!
//! - **Sampling** works with `rgba8unorm`, `rgba8snorm` and `rgba16float`. For
//!   all other formats, use `textureLoad` with integer texel coordinates.
//! - **Reading and writing through one variable** requires a storage texture
//!   with `read_write` access and format `r32uint`, `r32sint` or `r32float`.
//! - **Other supported formats** are `rgba8uint`, `rgba8sint`, `rgba16uint`,
//!   `rgba16sint`, `rg32uint`, `rg32sint`, `rg32float`, `rgba32uint`, `rgba32sint`
//!   and `rgba32float`.
//!
//! A storage texture declaration must match the format in `@texture` exactly.
//! For a sampled texture, use `u32` for unsigned integers, `i32` for signed
//! integers and `f32` for floating-point or normalized values. If a step uses
//! a writable binding, use any other view of that texture in a separate step.
//!
//! Each texture has one resolution (mip level 0). Tests do not support texture
//! arrays, cube maps, depth, multisampled or external textures, atomic texture
//! access or comparison samplers.
//!
//! ### Dispatch grids
//!
//! Set the number of workgroups for a setup step with `@setup(function, x, y, z)`
//! and for the final test with `@dispatch(x, y, z)`. Each defaults independently
//! to one workgroup. The three counts must be positive `u32` literals. All
//! steps use the test's workgroup size. For example, this test dispatches six
//! writers per lane, followed by one reader per lane.
//!
//! ```wesl
//! @group(1) @binding(0) var<storage, read_write> hits: array<atomic<u32>>;
//!
//! fn contribute(lane: u32) {
//!     atomicAdd(&hits[lane], 1u);
//! }
//!
//! @buffer(hits, 1024u, 0u)
//! @setup(contribute, 3, 2, 1)
//! @expects(6u)
//! fn test_contributions(lane: u32) -> u32 {
//!     return atomicLoad(&hits[lane]);
//! }
//! ```
//!
//! Workgroups in one dispatch can execute in any order. Use separate steps
//! for dependencies between groups. Size shared buffers for all writers.
//! Each dimension must fit the device limit. Test results must fit both
//! the device's storage buffer limits and `u32` word indexing.
//! [Results](TestOutcome::actual) are ordered by workgroup (X fastest,
//! then Y, then Z) and then by local lane. [Failures](Failure) include
//! the workgroup coordinates and the local lane.
//!
//! # Compiling and running from Rust
//!
//! Tell niffer which modules contain tests and provide a resolver: an object
//! that supplies source text for those modules and their imports. This example
//! stores source in memory with [`wesl::resolver::VirtualResolver`]. It compiles
//! one default shader mode, runs the tests on a GPU, and checks the results.
//!
//! ```no_run
//! use niffer::{compile, CompileOptions, Filter, Runner, TestInput};
//! use niffer::wesl::resolver::VirtualResolver;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut resolver = VirtualResolver::new();
//! let module = "package::arithmetic".parse()?;
//! resolver.add_module(module, r#"
//!     @expects(12u)
//!     fn test_round_up() -> u32 {
//!         return ((10u + 3u - 1u) / 3u) * 3u;
//!     }
//! "#.into());
//! let input = TestInput {
//!     resolver: &resolver,
//!     modules: vec!["package::arithmetic".parse()?],
//! };
//! let compiled = compile(&input, &CompileOptions::default())?;
//! // Open a GPU and run all tests; the default filter excludes none.
//! let report = compiled.run(&Runner::new()?, &Filter::default());
//! // Fail if any test failed or errored. Skipped tests still count as success.
//! assert!(report.is_success(), "{report:#?}");
//! # Ok(())
//! # }
//! ```
//!
//! Compilation validates the shader and how its tests are declared. Run the
//! tests to check actual results. [`Runner::new`] selects a GPU and returns an
//! error if none is available. To use an existing GPU device, call
//! [`Runner::from_device`].
//!
//! ## Read files and test multiple configurations
//!
//! Use [`TestFiles`] to load tests from disk and make your shader library
//! available for imports; its example shows the setup. To share source locations
//! and test settings with the command-line tool, load `wesl.toml` and
//! `niffer.toml` through [`config::Project`].
//!
//! A [`Mode`] selects a shader variant using WESL feature flags. A
//! [`Configuration`] selects how a test runs, including its lane count and
//! override values. Use [`Suite::compile`] for a set of modes and required or
//! optional workgroup sizes. Use [`compile()`] with [`CompileOptions`] when
//! you need to supply individual configurations, such as fixed override values.
//!
//! Both return a [`CompiledSuite`] with one plan per mode. Call
//! [`CompiledSuite::run`] to run the tests on a GPU. Each input module must have
//! a test enabled in at least one mode; it may have no tests in other modes.
//!
//! # Reading results
//!
//! [`Runner::run`] returns a report with one [`TestOutcome`] for every planned
//! test/configuration pair, in plan order. Each outcome's
//! [`Status`] says what happened:
//!
//! - **[`Status::Passed`]:** the test ran and every value matched.
//! - **[`Status::Failed`]:** the test ran and returned an unexpected value.
//! - **[`Status::Errored`]:** setup, execution, or reading results failed.
//!   Other tests are still attempted; a shared GPU error can affect several tests.
//! - **[`Status::Skipped`]:** the test was not run; the [`SkipReason`] says why.
//!
//! Call [`TestReport::is_success`] or [`SuiteReport::is_success`] to check
//! that every outcome is passed or skipped.
//!
//! Errors that prevent tests from running are returned separately from reports.
//! [`compile()`] and [`Suite::compile`] return a [`CompileError`] if compilation
//! fails. A compiled suite is returned only on success. The error identifies
//! invalid settings, shader or test declaration problems, modules with no tests
//! enabled in any mode, or configured overrides with no matching declaration
//! in any mode.
//! For module failures, display the error to see grouped messages with the
//! affected modules and modes, or inspect [`CompileError::Modules`] for the
//! first problem in each failing module and mode. Unmatched override references
//! are included when they can be checked: a misspelled module path or constant
//! name may explain why a shader constant has no value.
//! [`Runner::new`] returns a [`DeviceError`] if it cannot open a GPU.
//!
//! Each [`Failure`] tells you which GPU lane returned a mismatched value,
//! its index in [`Value::components`], and the expected and actual values.
//! Lane and component indices start at zero. Matrix components are counted
//! one column at a time. To display a vector or array index, or a matrix column
//! and row, call `outcome.expected.shape.component(failure.index)`
//! (see [`ValueShape::component`]).
//! Counts refer to test/configuration pairs.
//!
//! A successful report can be empty or fully skipped. Review which tests ran
//! and why others were skipped. Tests removed with [`TestPlan::retain`] do not
//! appear in the report at all.

mod compile;
pub mod config;
mod discover;
mod expectation;
mod export;
mod filter;
mod gpu;
mod input;
mod plan;
mod report;
mod suite;
mod text;
mod texture;

pub use compile::{
    CompileError, CompiledModule, ModuleError, SourceLocation, UnresolvedOverride,
    UnresolvedReason, compile, compile_modules,
};
pub use discover::{ScanError, TestFiles};
pub use export::{ExportError, write_module_wgsl, write_wgsl};
pub use filter::Filter;
pub use gpu::{DeviceError, LimitError, Runner};
pub use input::{
    CompileOptions, Configuration, Fixtures, Mode, OverrideRef, OverrideRefError, TestInput,
};
pub use plan::{MetalMath, PlannedTest, TestId, TestPlan};
pub use report::{
    Component, Failure, ScalarValue, SkipReason, Status, TestOutcome, TestReport, Value, ValueShape,
};
pub use suite::{CompiledSuite, Suite};
pub use suite::{ModeReport, SuiteReport};
pub use text::write_module_report;
pub use text::write_report;
pub use text::write_test_report;
/// The WESL compiler used by niffer. Use this re-export for resolver and module
/// path types compatible with [`TestInput`].
pub use wesl;
/// The GPU API used by niffer. Use this re-export to create a compatible device
/// for [`Runner::from_device`].
pub use wgpu;
