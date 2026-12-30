use crate::{
    CompiledModule, MetalMath, Mode, PlannedTest, ScalarValue, TestPlan,
    plan::{BufferInit, Resource},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

/// A filesystem failure while exporting shaders with [`write_wgsl`].
/// Files written before the failure remain on disk.
#[derive(Debug, thiserror::Error)]
#[error("could not write {}", .path.display())]
pub struct ExportError {
    /// Output directory that could not be created, or shader file that could not be written.
    pub path: PathBuf,
    /// Filesystem error explaining why the export failed.
    #[source]
    pub source: io::Error,
}

/// Writes compiled test shaders to WGSL files and returns the number of files
/// written. Use these files to inspect the generated shader code or check it
/// with another shader compiler, such as Tint. Exporting does not require a GPU.
///
/// # Output layout
///
/// Each mode and test module has one file under `dir`, shared by all test
/// configurations and workgroup sizes. Module paths become directories:
/// `package::math::div` in mode `default` produces
/// `default/package/math/div.wgsl`.
///
/// Files include the shader code and entry points that run tests and setup
/// steps. To run an exported workgroup test, supply its size through the
/// generated `override`, which has no default value.
///
/// # Test manifests
///
/// Beside each shader, `<module>.tests.json` lists everything else needed to
/// run its tests outside niffer, with one entry per test and configuration:
///
/// - `function`, `configuration`, `workgroup_size` and `required`: which test
///   runs at which size, and whether a size the GPU can't run is an error
///   (`true`) or a skip (`false`).
/// - `entry_point`: the compute entry point that runs the test.
/// - `dispatch`: workgroup counts in X, Y, Z order for this entry point.
/// - `lanes_override`: the `override` to set to `workgroup_size`, or `null` for
///   a test that runs one invocation per workgroup.
/// - `constants`: other override values, by name or numeric `@id`.
/// - `metal_math`: `"strict"` or `"relaxed"` for the test and its setup steps.
///   A value of `null` means the test uses the suite default.
/// - `results`: the `@group(0) @binding(0)` buffer the test writes, with
///   `words_per_lane` 32-bit words per invocation. Allow `workgroup_size`
///   invocations per group, ordered by local lane within each workgroup.
///   Workgroups are ordered with X varying fastest, then Y, then Z.
/// - `expected`: what each lane must write, one `{ "type", "value" }` per word.
///   A `bool` is written as `1` or `0`, an `i32` or `f32` as its bits. Compare
///   `f32` values numerically: positive and negative zero are equal, and NaN
///   never matches.
/// - `buffers`: each `@buffer` allocation, with its size in `words` and the
///   repeated `fill` value or the complete `data` array, in declaration order.
/// - `textures` gives the `format` and `size` of each texture. The size lists
///   width, height and depth in texels, omitting unused axes. Create a 1D,
///   2D or 3D texture according to the length of this list. Use one mip level,
///   allow both texture and storage bindings, and initialize every texel to zero
///   before setup.
/// - `samplers` uses WebGPU names for both settings. Apply `filter` to both
///   magnification and minification and `address_mode` to every axis.
/// - `bindings` maps each group 1 binding used by the test to a resource.
///   The `buffer`, `texture` or `sampler` field gives a zero-based index into
///   the corresponding list. Reuse the same allocation for all views of a
///   buffer or texture.
/// - `setup`: the setup entry points, in the order to dispatch them before the
///   test, each with its own `dispatch` and `bindings`. Every dispatch uses the test's
///   workgroup size and the same allocations, so a later step sees what an
///   earlier one wrote.
///
/// The manifest is not counted in the returned number of files.
///
/// # Destination
///
/// Missing directories are created. Existing files at the output paths are
/// overwritten; other files are left in place. Use a new or empty directory
/// to avoid mixing this export with older files.
///
/// Use mode labels without path separators, since each label becomes a directory
/// name. If multiple plans produce the same output path, only the first is written.
///
/// # Errors
///
/// Returns an error if a directory cannot be created or a file cannot be written.
pub fn write_wgsl(dir: &Path, plans: &[(Mode, TestPlan)]) -> Result<usize, ExportError> {
    let mut written = BTreeSet::new();
    for (mode, plan) in plans {
        // Write each module's shader once, and collect its tests' manifest
        // entries, keyed by the manifest's path.
        let mut manifests: BTreeMap<PathBuf, Vec<TestManifest<'_>>> = BTreeMap::new();
        for test in plan.tests() {
            let id = test.id();
            let module = id.module.replace("::", "/");
            let base = dir.join(&mode.name).join(&module);
            let target = base.with_extension("wgsl");
            let manifest = base.with_extension("tests.json");
            if written.insert(target.clone()) {
                write_file(&target, test.wgsl())?;
                manifests.insert(manifest.clone(), Vec::new());
            }
            // A module whose shader an earlier plan wrote keeps that plan's manifest.
            if let Some(entries) = manifests.get_mut(&manifest) {
                entries.push(TestManifest::new(test));
            }
        }

        // Write the manifests.
        for (path, tests) in manifests {
            let text = serde_json::to_string_pretty(&ModuleManifest { tests })
                .expect("a test manifest serializes to JSON");
            write_file(&path, &text)?;
        }
    }
    Ok(written.len())
}

// The tests of one exported module, as written to its `.tests.json` file.
#[derive(Serialize)]
struct ModuleManifest<'a> {
    tests: Vec<TestManifest<'a>>,
}

// One test at one configuration. See `write_wgsl` for the meaning of each field.
#[derive(Serialize)]
struct TestManifest<'a> {
    function: &'a str,
    configuration: &'a str,
    workgroup_size: u32,
    required: bool,
    entry_point: &'a str,
    dispatch: [u32; 3],
    lanes_override: Option<&'a str>,
    constants: BTreeMap<&'a str, f64>,
    metal_math: Option<&'static str>,
    results: ResultsManifest,
    expected: Vec<ExpectedWord>,
    buffers: Vec<BufferManifest<'a>>,
    textures: Vec<TextureManifest<'a>>,
    samplers: Vec<SamplerManifest>,
    bindings: Vec<BindingManifest>,
    setup: Vec<StepManifest<'a>>,
}

#[derive(Serialize)]
struct ResultsManifest {
    group: u32,
    binding: u32,
    words_per_lane: usize,
}

#[derive(Serialize)]
struct ExpectedWord {
    #[serde(rename = "type")]
    kind: &'static str,
    value: u32,
}

#[derive(Serialize)]
#[serde(untagged)]
enum BufferManifest<'a> {
    Fill { words: u32, fill: u32 },
    Data { words: u32, data: &'a [u32] },
}

#[derive(Serialize)]
struct TextureManifest<'a> {
    format: &'static str,
    size: &'a [u32],
}

#[derive(Serialize)]
struct SamplerManifest {
    filter: &'static str,
    address_mode: &'static str,
}

#[derive(Serialize)]
struct BindingManifest {
    group: u32,
    binding: u32,
    #[serde(flatten)]
    resource: ResourceManifest,
}

// A binding stores its index under the resource type, so `"texture": 0`
// selects the first entry in `textures`.
#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum ResourceManifest {
    Buffer(usize),
    Texture(usize),
    Sampler(usize),
}

#[derive(Serialize)]
struct StepManifest<'a> {
    entry_point: &'a str,
    dispatch: [u32; 3],
    bindings: Vec<BindingManifest>,
}

impl<'a> TestManifest<'a> {
    fn new(test: &'a PlannedTest) -> Self {
        let bindings = |pairs: &[(u32, Resource)]| {
            pairs
                .iter()
                .map(|&(binding, resource)| BindingManifest {
                    group: 1,
                    binding,
                    resource: match resource {
                        Resource::Buffer(index) => ResourceManifest::Buffer(index),
                        Resource::Texture(index) => ResourceManifest::Texture(index),
                        Resource::Sampler(index) => ResourceManifest::Sampler(index),
                    },
                })
                .collect()
        };
        Self {
            function: &test.id.function,
            configuration: &test.id.configuration,
            workgroup_size: test.workgroup_size,
            required: test.required,
            entry_point: &test.entry_point,
            dispatch: test.dispatch,
            lanes_override: test.lanes_key.as_deref(),
            constants: test
                .constants
                .iter()
                .map(|(key, value)| (key.as_str(), *value))
                .collect(),
            metal_math: test.metal_math.map(MetalMath::name),
            results: ResultsManifest {
                group: 0,
                binding: 0,
                words_per_lane: test.expected.components.len(),
            },
            expected: test.expected.components.iter().map(expected_word).collect(),
            buffers: test
                .buffers
                .iter()
                .map(|buffer| match &buffer.init {
                    BufferInit::Fill(fill) => BufferManifest::Fill {
                        words: buffer.words,
                        fill: *fill,
                    },
                    BufferInit::Data(data) => BufferManifest::Data {
                        words: buffer.words,
                        data,
                    },
                })
                .collect(),
            textures: test
                .textures
                .iter()
                .map(|texture| TextureManifest {
                    format: texture.format.name,
                    size: &texture.size,
                })
                .collect(),
            samplers: test
                .samplers
                .iter()
                .map(|sampler| SamplerManifest {
                    filter: sampler.filter_name(),
                    address_mode: sampler.address_name(),
                })
                .collect(),
            bindings: bindings(&test.bindings),
            setup: test
                .setup
                .iter()
                .map(|step| StepManifest {
                    entry_point: &step.entry_point,
                    dispatch: step.dispatch,
                    bindings: bindings(&step.bindings),
                })
                .collect(),
        }
    }
}

// The type of an expected scalar and the 32-bit word a passing lane writes for it.
fn expected_word(scalar: &ScalarValue) -> ExpectedWord {
    let (kind, value) = match *scalar {
        ScalarValue::Bool(v) => ("bool", u32::from(v)),
        ScalarValue::I32(v) => ("i32", v as u32),
        ScalarValue::U32(v) => ("u32", v),
        ScalarValue::F32(v) => ("f32", v.to_bits()),
    };
    ExpectedWord { kind, value }
}

/// Subdirectory for shader exports within each mode's output directory.
const MODULE_DIR: &str = "compile";

/// Saves successful results from [`compile_modules`](crate::compile_modules)
/// as WGSL files, returning the number of writes. Failed module results are
/// skipped; inspect them before calling if the entire compilation must succeed.
/// No GPU is needed.
///
/// Module `package::blur` in mode `default` is written to
/// `dir/default/compile/package/blur.wgsl`. The `compile` subdirectory separates
/// these shaders from the usual test exports produced by [`write_wgsl`]. Each
/// file includes the module's imports and its shader entry points. When using
/// it in a GPU pipeline, supply values for `override` constants without defaults.
///
/// Missing directories are created and matching files are overwritten. Other
/// files remain in place; use a new or empty directory to avoid stale exports.
/// Mode names become directory names and should not contain path separators.
/// If entries produce the same path, later writes replace earlier ones.
///
/// # Errors
///
/// Returns an error if a directory cannot be created or a file cannot be written.
/// Files written before an error remain on disk.
pub fn write_module_wgsl(dir: &Path, modules: &[CompiledModule]) -> Result<usize, ExportError> {
    let mut written = 0;
    for compiled in modules {
        let Ok(wgsl) = &compiled.result else {
            continue;
        };
        let module = compiled.module.replace("::", "/");
        let target = dir
            .join(&compiled.mode)
            .join(MODULE_DIR)
            .join(format!("{module}.wgsl"));
        write_file(&target, wgsl)?;
        written += 1;
    }
    Ok(written)
}

// Create parent directories as needed, then write or replace the target file.
fn write_file(target: &Path, text: &str) -> Result<(), ExportError> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|source| ExportError {
            path: parent.to_owned(),
            source,
        })?;
    }
    fs::write(target, text).map_err(|source| ExportError {
        path: target.to_owned(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_words_are_the_bits_a_passing_lane_writes() {
        let words: Vec<_> = [
            ScalarValue::Bool(false),
            ScalarValue::Bool(true),
            ScalarValue::I32(-1),
            ScalarValue::U32(7),
            ScalarValue::F32(-0.0),
            ScalarValue::F32(1.5),
        ]
        .iter()
        .map(|s| {
            let w = expected_word(s);
            (w.kind, w.value)
        })
        .collect();
        assert_eq!(
            words,
            [
                ("bool", 0),
                ("bool", 1),
                ("i32", 0xffff_ffff),
                ("u32", 7),
                ("f32", 0x8000_0000),
                ("f32", 0x3fc0_0000),
            ]
        );
    }
}
