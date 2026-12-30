//! Load source locations and shader test settings from `wesl.toml` and
//! `niffer.toml`.
//!
//! Use [`Project::discover`] to search a starting directory and its parents for
//! a project, or [`Project::load`] to read settings from a directory you specify.
//!
//! # Project files and defaults
//!
//! A project is a directory containing `niffer.toml`, `wesl.toml`, or both.
//! Relative paths in the settings are resolved from that directory.
//!
//! - **Library sources:** the root from `wesl.toml`, or `shaders` when that file
//!   is absent.
//! - **Test files:** `*.test.wesl`, searched recursively under the library root.
//! - **Workgroup sizes:** the required and optional sizes in [`Suite::default`].
//! - **Modes:** one mode named `default`, with no feature flags or subgroup support.
//!
//! All `niffer.toml` settings are optional. Unknown keys are rejected to catch typos.
//!
//! # Library imports
//!
//! The library name is the prefix tests use to import library code, such as
//! `mylib` in `mylib::math`. Set it explicitly in `niffer.toml`:
//!
//! ```toml
//! [library]
//! name = "mylib"
//!
//! [packages]
//! otherlib = "vendor/otherlib/shaders"
//! ```
//!
//! If `[library] name` is omitted, niffer uses the first available name from:
//!
//! 1. `[package] name` in `Cargo.toml`, replacing hyphens with underscores.
//! 2. `name` in `package.json`, dropping any `@scope/` prefix and replacing
//!    hyphens and dots with underscores. For example, `@org/my-lib.wgsl` becomes
//!    `my_lib_wgsl`.
//!
//! A Cargo manifest without a package name still allows the npm name to be used.
//! If neither manifest provides a name, set `[library] name`. Files that niffer
//! reads must be valid, including `package.json` when used for name lookup.
//!
//! Within tests, `package::` is reserved for test modules. Choose a unique name
//! for each library import. Declare local projects in `wesl.toml`:
//!
//! ```toml
//! [dependencies]
//! otherlib = { path = "../otherlib" }
//! ```
//!
//! The path points to a project directory. Its `wesl.toml` selects the shader
//! root, which defaults to `shaders`. Only direct path dependencies are loaded.
//! Use `niffer.toml`'s `[packages]` for other imports or to override a path
//! for testing. A string in `[packages]` points directly to shader sources.
//!
//! ## Shader packages from Cargo dependencies
//!
//! Use a Cargo package's shaders without specifying where Cargo stores it:
//!
//! ```toml
//! [packages]
//! workgroup = { cargo = "workgroup" }
//! ```
//!
//! The key (`workgroup`) is the name used in WESL imports. The `cargo` value
//! must match the package's name in its `Cargo.toml`, including any hyphens.
//! niffer runs `cargo metadata` in the project directory to find that package
//! among the workspace packages and their dependencies, including indirect
//! dependencies. It reads shaders from the package's `wesl.toml` root, or from
//! its `shaders` directory if it has no `wesl.toml`.
//!
//! Loading fails if Cargo fails, no package matches, more than one package
//! matches, or the shader path is not a directory. For example, two versions
//! of the same package are ambiguous. Use a directory path instead if niffer
//! cannot select the package by name.
//!
//! Cargo runs only when a `[packages]` entry uses `cargo`. Set the `CARGO`
//! environment variable to the executable path to use a particular Cargo.
//!
//! # Buffer fixtures
//!
//! Supply a JSON object of nonempty arrays of unsigned 32-bit words,
//! such as `{"counts":[3,0,2,4]}`. Reference a field in WESL with
//! `@buffer(values, fixture(scan.counts))`. The project loads each file
//! into [`Suite::fixtures`] before compiling the tests.
//!
//! ```toml
//! [fixtures]
//! scan = "tests/scan.json"
//! ```
//!
//! # Test discovery
//!
//! Override the search directories or file suffix in `niffer.toml`:
//!
//! ```toml
//! [tests]
//! dirs = ["shaders", "tests/shaders"]
//! suffix = ".test.wesl"
//! ```
//!
//! A path such as `math/div.test.wesl` relative to a search directory becomes
//! `package::math::div`. Paths must form valid WESL module names and be unique
//! across search directories. Missing directories, symbolic links, and a search
//! with no matching files are errors; see [`TestFiles::scan`] for details.
//!
//! Each discovered file must contain a test in at least one selected mode.
//!
//! # Shaders compiled without tests
//!
//! Use `[compile]` to check shaders that use your library, such as example
//! programs, without writing tests for them or running them on a GPU:
//!
//! ```toml
//! [compile]
//! dirs = ["examples/shaders"]
//! ```
//!
//! niffer searches these directories recursively for `.wesl` files, excluding
//! files with the configured test suffix (by default, `.test.wesl`). Each file
//! is compiled separately in every selected mode by default. For example, `blur.wesl`
//! becomes `package::blur`. Within these shaders, `package::` imports refer to
//! other files in the compile directories. Import the library and dependencies
//! using their configured names.
//!
//! Use named variants for roots that need their own WESL flags.
//!
//! ```toml
//! [[compile.variants]]
//! name = "wide_blur"
//! modules = ["package::blur"]
//! features = { wide = true }
//! ```
//!
//! A listed root compiles only in its explicit variants, including when the
//! CLI filters test modes. Other roots follow the selected test modes.
//! The full set of sources remains available for imports in each variant.
//!
//! Compilation combines each shader with its imports and checks the resulting
//! WGSL with Naga, the shader validator. A mode's feature flags control `@if`
//! declarations; subgroup operations require `subgroups = true`. Shaders keep
//! their entry points, the functions a GPU would call to run them. An `override`
//! constant keeps its default, if any; niffer does not assign test override
//! values or workgroup sizes to these shaders.
//!
//! `check`, `test`, and `export-wgsl` all compile these files. If any fails,
//! `test` runs no tests and `export-wgsl` writes no shaders. Missing directories
//! and a search with no matching shaders are errors. Omitting `[compile]` or
//! setting `dirs = []` disables this check. Variants require compile directories.
//!
//! Set `metal_strict_math = true` under `[tests]` to request safe arithmetic
//! and precise functions on Metal. The CLI uses this for test and setup
//! pipelines. Library callers configure [`crate::Runner::with_metal_strict_math`].
//! Use `@metal_math(strict)` or `@metal_math(relaxed)` on a test to override
//! this setting for that test and its setup steps.
//!
//! # Workgroup sizes
//!
//! Tests with arguments run at each configured size.
//! These are the defaults:
//!
//! ```toml
//! [workgroups]
//! sizes = [1, 2, 3, 7, 8, 31, 32, 64, 127, 128, 255, 256]
//! optional_sizes = [257, 511, 512, 1023, 1024]
//! ```
//!
//! - **`sizes`:** required lane counts. Exceeding a resource limit checked
//!   before execution is an error. Missing subgroup support still skips tests.
//! - **`optional_sizes`:** additional lane counts to try on the GPU. Exceeding
//!   a resource limit checked before execution skips the test; other GPU errors
//!   still count as errors. Set `[]` to disable optional sizes.
//! - Both lists must compile successfully. Compilation runs on the CPU; device
//!   limits are checked before GPU execution.
//! - All sizes must be positive and unique across both lists.
//!
//! Tests with no arguments run once per mode, with one lane per workgroup.
//!
//! ## Keep shader constants in sync
//!
//! Use `size_overrides` to set shader overrides to the current lane count:
//!
//! ```toml
//! [workgroups]
//! size_overrides = ["mylib::context::WORKGROUP_SIZE"]
//! ```
//!
//! A shader `override` is a constant you can set for each test run. Name it
//! using the module that declares it, followed by `::` and its name. For a
//! declaration in a test file, use its test module path, such as
//! `package::math::div::SIZE`. The constant must have type `u32`, `i32`, or
//! `f32` and accept the lane count without loss. Tests with no arguments use `1`.
//!
//! Tests that do not use the constant are unaffected. Each entry must match
//! a declaration in a test module or its imports in at least one selected
//! mode, even if unused. Otherwise compilation fails: check the path, name,
//! and any `@if` conditions on the declaration. Leave the list empty if no
//! shader constants need to follow the lane count.
//!
//! For a value specific to one test, use `@pipeline_override(NAME, value)` in
//! its WESL source. A test cannot set an override that its configuration already sets.
//!
//! # Feature modes and subgroups
//!
//! A mode names a combination of WESL feature flags for testing `@if` branches:
//!
//! ```toml
//! [[modes]]
//! name = "plain"
//! features = { subgroups = false }
//!
//! [[modes]]
//! name = "subgroups"
//! features = { subgroups = true }
//! subgroups = true
//! ```
//!
//! - **`name`:** a nonempty label, unique among modes, used in reports and `--mode`.
//! - **`features`:** boolean values for WESL `@if` flags.
//! - **`subgroups`:** whether the shader needs GPU subgroup support; defaults to
//!   `false`. All tests in the mode are skipped if subgroup support is not
//!   enabled on the device, including tests at required sizes.
//!
//! Feature flags and GPU subgroup support are separate settings. Set both when
//! a conditional branch uses subgroup operations.
//!
//! # Use settings from Rust
//!
//! The [`Project`] example discovers files, resolves imports, and compiles a suite.
//! Compilation needs no GPU. To execute the compiled tests, pass a
//! [`Runner`](crate::Runner) to [`CompiledSuite::run`](crate::CompiledSuite::run).
//! Check [`SuiteReport::is_success`](crate::SuiteReport::is_success) on the
//! returned report for test failures and execution errors.

use crate::{Mode, OverrideRef, OverrideRefError, ScanError, Suite, TestFiles};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};
use wesl::resolver::{FileResolver, Router};
use wesl::toml_cfg::{DependenciesConfig, DependencySpec, WeslToml};

/// A failure to find, read, or interpret project settings.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// [`Project::discover`] found neither `niffer.toml` nor `wesl.toml`
    /// in the supplied starting directory or any parent directory.
    #[error("no {CONFIG_FILE} or {WESL_FILE} found in {} or its parent directories", .0.display())]
    NotFound(PathBuf),
    /// The current working directory could not be read, so a relative project
    /// path could not be resolved. Contains the filesystem error.
    #[error("could not resolve the current directory")]
    CurrentDir(#[source] io::Error),
    /// A settings file or package manifest could not be read as text.
    #[error("could not read {}", .path.display())]
    Read {
        /// Path of the file that could not be read.
        path: PathBuf,
        /// Filesystem or text-decoding error that caused the read to fail.
        #[source]
        source: io::Error,
    },
    /// A settings file or package manifest could not be parsed. This also
    /// includes unknown keys in `niffer.toml`, which may indicate a typo.
    #[error("invalid {}: {message}", .path.display())]
    Parse {
        /// Path of the file containing invalid settings or syntax.
        path: PathBuf,
        /// Parser diagnostic describing the invalid content.
        message: String,
    },
    /// No library import name was configured or found in a package manifest.
    /// Set `[library] name` in `niffer.toml`, or supply a package name in
    /// `Cargo.toml` or `package.json`.
    #[error(
        "no library name: set [library] name in {CONFIG_FILE}, \
         or add a {CARGO_FILE} or {NPM_FILE} with a package name"
    )]
    NoLibraryName,
    /// The supplied name in `[packages]` is already used by the project library.
    /// Choose a different import name for the dependency.
    #[error("package `{0}` is named twice; the library is already mounted under it")]
    DuplicatePackage(String),
    /// A library is named `package`, which is reserved for test modules.
    /// Choose a different library or dependency import name.
    #[error(
        "no library can be named `{}`; that name refers to the test files",
        TestFiles::ROOT
    )]
    ReservedPackage,
    /// A configured library or dependency import name is not a valid WESL module path.
    #[error("invalid package name `{name}`: {reason}")]
    InvalidPackageName {
        /// Configured import name that failed validation.
        name: String,
        /// Parser diagnostic explaining why the import name is invalid.
        reason: String,
    },
    /// An entry in `size_overrides` is missing its module path or constant name,
    /// or has an invalid module path. Include the declaring module and constant
    /// name, as in `mylib::context::WORKGROUP_SIZE`.
    #[error(transparent)]
    SizeOverride(#[from] OverrideRefError),
    /// Cargo could not be started to locate a `{ cargo = "..." }` package.
    /// Check that Cargo is installed and that `CARGO`, if set, names an executable.
    #[error("could not run `cargo metadata` in {}; is Cargo installed?", .dir.display())]
    CargoUnavailable {
        /// Working directory used for the Cargo command.
        dir: PathBuf,
        /// Operating system error explaining why Cargo could not start.
        #[source]
        source: io::Error,
    },
    /// Cargo failed to list packages or returned invalid metadata.
    /// Check the diagnostic for manifest or dependency resolution errors.
    #[error("`cargo metadata` failed in {}: {message}", .dir.display())]
    CargoFailed {
        /// Working directory used for the Cargo command.
        dir: PathBuf,
        /// Cargo's diagnostic, or an explanation of invalid metadata output.
        message: String,
    },
    /// No package reported by Cargo matches a `[packages]` entry. Check the
    /// package name and ensure it is a workspace member or dependency.
    #[error(
        "package `{name}`: Cargo package `{cargo}` is not a dependency of the project in {}",
        .dir.display()
    )]
    CargoPackageNotFound {
        /// WESL import name used as the key in `[packages]`.
        name: String,
        /// Package name specified by the entry's `cargo` value.
        cargo: String,
        /// Working directory used for the Cargo command.
        dir: PathBuf,
    },
    /// More than one package reported by Cargo has the requested name.
    /// Use a single matching package or specify its shader directory directly.
    #[error(
        "package `{name}`: the dependency graph has several versions of Cargo package \
         `{cargo}` ({}); depend on a single version",
        .versions.join(", ")
    )]
    CargoPackageAmbiguous {
        /// WESL import name used as the key in `[packages]`.
        name: String,
        /// Package name specified by the entry's `cargo` value.
        cargo: String,
        /// Versions of all matching packages; values may repeat for different sources.
        versions: Vec<String>,
    },
    /// A local WESL dependency has no shader directory at its configured root.
    #[error("package `{name}`: no shader directory at {}", .path.display())]
    NoLocalShaderRoot {
        /// Import name from the project's `wesl.toml`.
        name: String,
        /// Expected shader directory in the dependency.
        path: PathBuf,
    },
    /// A Cargo package's shader path is missing or is not a directory. Check
    /// its `wesl.toml` root, or its `shaders` directory if it has no `wesl.toml`.
    #[error(
        "package `{name}`: Cargo package `{cargo}` has no shader directory at {}",
        .path.display()
    )]
    NoShaderRoot {
        /// WESL import name used as the key in `[packages]`.
        name: String,
        /// Package name specified by the entry's `cargo` value.
        cargo: String,
        /// Expected shader directory, resolved from the package location.
        path: PathBuf,
    },
}

/// File name for niffer test settings.
pub const CONFIG_FILE: &str = "niffer.toml";
/// File name for WESL settings, including the default source directory.
pub const WESL_FILE: &str = "wesl.toml";
/// Rust manifest used to infer the library import name.
const CARGO_FILE: &str = "Cargo.toml";
/// File containing the npm package name, used when no explicit or Cargo name is available.
const NPM_FILE: &str = "package.json";
/// File name suffix used to discover tests unless configured otherwise.
const DEFAULT_SUFFIX: &str = ".test.wesl";

/// Loaded test settings. Paths returned by the loading methods are absolute.
///
/// Use [`Self::discover`] to search parent directories or [`Self::load`] for a
/// known directory. After any adjustments, discover test files and mount them
/// in the library router before compiling:
///
/// ```no_run
/// use niffer::{TestInput, config::Project};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let project = Project::discover(&std::env::current_dir()?)?;
/// let files = project.test_files()?;
/// let modules = files.modules();
/// let mut router = project.router()?;
/// router.mount_resolver(niffer::TestFiles::ROOT.parse()?, files);
/// let compiled = project.suite.compile(&TestInput { resolver: &router, modules })?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Project {
    /// Project directory used to resolve relative configuration paths.
    pub dir: PathBuf,
    /// Feature-flag modes, lane counts, and size overrides for the tests.
    pub suite: Suite,
    /// Directories searched recursively for test files.
    pub test_dirs: Vec<PathBuf>,
    /// Suffix identifying test files, for example `.test.wesl`.
    pub suffix: String,
    /// Directories from `[compile] dirs`, searched recursively for `.wesl`
    /// files to compile without running. An empty list disables this check.
    pub compile_dirs: Vec<PathBuf>,
    /// Explicit modes for individual consumer roots, independent of the test suite.
    pub compile_variants: Vec<CompileVariant>,
    /// Use strict arithmetic for test and setup pipelines on Metal.
    pub metal_strict_math: bool,
    /// Shader directories for the project library and its dependencies, keyed
    /// by WESL import name. Cargo entries are resolved to shader directories.
    /// The name `package` is reserved for discovered test or compile files.
    pub packages: BTreeMap<String, PathBuf>,
}

impl Project {
    /// Searches `start` and then its parents for `niffer.toml` or `wesl.toml`,
    /// loading the first project found.
    ///
    /// Returns an error if neither file is found or if [`Self::load`] fails.
    pub fn discover(start: &Path) -> Result<Self, ConfigError> {
        let start = std::path::absolute(start).map_err(ConfigError::CurrentDir)?;
        for dir in start.ancestors() {
            if dir.join(CONFIG_FILE).is_file() || dir.join(WESL_FILE).is_file() {
                return Self::load(dir);
            }
        }
        Err(ConfigError::NotFound(start))
    }

    /// Loads project settings from `dir`, without searching parent directories.
    /// Both `niffer.toml` and `wesl.toml` are optional; omitted settings use defaults.
    ///
    /// See [library imports](self#library-imports) for how the import name is
    /// chosen from `niffer.toml`, `Cargo.toml`, or `package.json`.
    ///
    /// # Errors
    ///
    /// Returns an error when:
    ///
    /// - No library import name is available.
    /// - A settings file or manifest being read is unreadable or invalid.
    /// - `niffer.toml` contains unknown keys or invalid size override paths.
    /// - Import names are duplicated or use the reserved name `package`.
    /// - A local WESL dependency has no shader directory.
    /// - Cargo fails to list packages, a `cargo` entry has no unique match, or
    ///   the matched package has no shader directory. See
    ///   [Cargo dependencies](self#shader-packages-from-cargo-dependencies).
    ///
    /// Call [`Self::test_files`] to find test sources, then [`Suite::compile`]
    /// to validate the suite settings and compile the tests before execution.
    pub fn load(dir: &Path) -> Result<Self, ConfigError> {
        let dir = std::path::absolute(dir).map_err(ConfigError::CurrentDir)?;

        let (wesl_root, dependencies) = wesl_project(&dir)?;

        // Missing niffer settings leave the defaults in place.
        let config_file = dir.join(CONFIG_FILE);
        let config: ConfigFile = if config_file.is_file() {
            parse_file(&config_file, |text| {
                toml::from_str(text).map_err(|e| e.to_string())
            })?
        } else {
            ConfigFile::default()
        };

        // Assign import names to the main library and additional source directories.
        let library = match config.library.name {
            Some(name) => name,
            None => package_name(&dir)?.ok_or(ConfigError::NoLibraryName)?,
        };
        let mut packages = BTreeMap::from([(library, wesl_root.clone())]);
        // Merge before resolving paths so a test override can replace an
        // absent checkout. Shared imports have one definition across the suite.
        let mut entries = config.packages;
        if let DependenciesConfig::Manual(deps) = dependencies {
            for (name, spec) in deps {
                if let DependencySpec::Path(path) = spec {
                    entries.entry(name).or_insert(PackageEntry::Project(path));
                }
            }
        }
        let mut cargo = None;
        for (name, entry) in entries {
            if packages.contains_key(&name) {
                return Err(ConfigError::DuplicatePackage(name));
            }
            let path = match entry {
                PackageEntry::Path(path) => dir.join(path),
                PackageEntry::Project(path) => {
                    let (root, _) = wesl_project(&dir.join(path))?;
                    if !root.is_dir() {
                        return Err(ConfigError::NoLocalShaderRoot { name, path: root });
                    }
                    root
                }
                PackageEntry::Cargo(CargoEntry { cargo: krate }) => {
                    // Run Cargo once, and only if some entry needs it.
                    let metadata = match &mut cargo {
                        Some(metadata) => metadata,
                        None => cargo.insert(cargo_metadata(&dir, &cargo_program())?),
                    };
                    cargo_shader_root(metadata, &dir, &name, &krate)?
                }
            };
            packages.insert(name, path);
        }
        if packages.contains_key(TestFiles::ROOT) {
            return Err(ConfigError::ReservedPackage);
        }

        // Replace only the suite settings explicitly supplied by the project.
        let mut suite = Suite::default();
        for (name, path) in config.fixtures {
            let fields = parse_file(&dir.join(path), |text| {
                let data: BTreeMap<String, Vec<u32>> =
                    serde_json::from_str(text).map_err(|e| e.to_string())?;
                data.into_iter()
                    .map(|(key, words)| {
                        if words.is_empty() {
                            return Err(format!("fixture `{name}.{key}` needs at least one word"));
                        }
                        Ok((key, words.into()))
                    })
                    .collect()
            })?;
            suite.fixtures.insert(name, fields);
        }
        if let Some(sizes) = config.workgroups.sizes {
            suite.sizes = sizes;
        }
        if let Some(sizes) = config.workgroups.optional_sizes {
            suite.optional_sizes = sizes;
        }
        suite.size_overrides = config
            .workgroups
            .size_overrides
            .iter()
            .map(|path| path.parse::<OverrideRef>())
            .collect::<Result<_, _>>()?;
        if !config.modes.is_empty() {
            suite.modes = config
                .modes
                .into_iter()
                .map(|mode| Mode {
                    name: mode.name,
                    features: mode.features,
                    enable_subgroups: mode.subgroups,
                })
                .collect();
        }

        Ok(Self {
            test_dirs: match config.tests.dirs {
                Some(dirs) => dirs.into_iter().map(|d| dir.join(d)).collect(),
                None => vec![wesl_root],
            },
            suffix: config
                .tests
                .suffix
                .unwrap_or_else(|| DEFAULT_SUFFIX.to_owned()),
            metal_strict_math: config.tests.metal_strict_math,
            compile_variants: config.compile.variants,
            compile_dirs: config
                .compile
                .dirs
                .into_iter()
                .map(|d| dir.join(d))
                .collect(),
            packages,
            suite,
            dir,
        })
    }

    /// Creates a resolver for the library directories in [`Self::packages`].
    /// Before compiling, mount the result of [`Self::test_files`] at
    /// [`TestFiles::ROOT`] in this router.
    ///
    /// Returns an error if an import name cannot be parsed as a WESL module path.
    pub fn router(&self) -> Result<Router, ConfigError> {
        let mut router = Router::new();
        for (name, path) in &self.packages {
            let prefix = name.parse::<wesl::syntax::ModulePath>().map_err(|e| {
                ConfigError::InvalidPackageName {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            router.mount_resolver(prefix, FileResolver::new(path));
        }
        Ok(router)
    }

    /// Discovers files using [`Self::test_dirs`] and [`Self::suffix`].
    /// See [`TestFiles::scan`] for discovery errors.
    pub fn test_files(&self) -> Result<TestFiles, ScanError> {
        TestFiles::scan(&self.test_dirs, &self.suffix)
    }

    /// Finds `.wesl` files under [`Self::compile_dirs`], excluding files with
    /// the test suffix in [`Self::suffix`]. Returns `None` if no directories
    /// are configured. See [`TestFiles::scan_shaders`] for discovery errors.
    ///
    /// Create a router with [`Self::router`] and mount these files at
    /// [`TestFiles::ROOT`]. Pass their [`TestFiles::modules`] to
    /// [`compile_modules`](crate::compile_modules). Use a separate router for
    /// tests, since test files and compile files both use `package::` imports.
    pub fn compile_files(&self) -> Result<Option<TestFiles>, ScanError> {
        if self.compile_dirs.is_empty() {
            return Ok(None);
        }
        TestFiles::scan_shaders(&self.compile_dirs, &self.suffix).map(Some)
    }
}

// Read and parse a configuration file, attaching its path to any read
// error or parser diagnostic so the caller can identify the file to fix.
fn parse_file<T>(
    path: &Path,
    parse: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, ConfigError> {
    let text = fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.to_owned(),
        source,
    })?;
    parse(&text).map_err(|message| ConfigError::Parse {
        path: path.to_owned(),
        message,
    })
}

// Resolve each root relative to its own manifest. The caller decides which
// dependencies to mount and whether the directory must already exist.
fn wesl_project(dir: &Path) -> Result<(PathBuf, DependenciesConfig), ConfigError> {
    let file = dir.join(WESL_FILE);
    if !file.is_file() {
        return Ok((dir.join("shaders"), DependenciesConfig::None));
    }
    let manifest = parse_file(&file, |text| {
        WeslToml::parse_str(text).map_err(|e| e.to_string())
    })?;
    Ok((dir.join(manifest.package.root), manifest.dependencies))
}

// Use the executable in `CARGO` when set; otherwise find `cargo` on PATH.
fn cargo_program() -> std::ffi::OsString {
    std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into())
}

// Package list read from Cargo metadata to locate shader dependencies.
#[derive(Deserialize)]
struct CargoMetadata {
    packages: Vec<CargoPackage>,
}

// A Cargo package's name, version, and manifest location.
#[derive(Deserialize)]
struct CargoPackage {
    name: String,
    version: String,
    manifest_path: PathBuf,
}

// Ask Cargo for workspace packages and their dependencies, including indirect
// dependencies. Preserve command and parsing errors for configuration diagnostics.
fn cargo_metadata(dir: &Path, program: &std::ffi::OsStr) -> Result<CargoMetadata, ConfigError> {
    let output = std::process::Command::new(program)
        .args(["metadata", "--format-version", "1"])
        .current_dir(dir)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|source| ConfigError::CargoUnavailable {
            dir: dir.to_owned(),
            source,
        })?;
    let failed = |message: String| ConfigError::CargoFailed {
        dir: dir.to_owned(),
        message,
    };
    if !output.status.success() {
        return Err(failed(
            String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| failed(format!("unreadable output: {e}")))
}

// Require exactly one Cargo package named `krate` and an existing shader
// directory. Include the WESL import name (`name`) and project directory (`dir`)
// in errors so the reader can identify the configuration entry to fix.
fn cargo_shader_root(
    metadata: &CargoMetadata,
    dir: &Path,
    name: &str,
    krate: &str,
) -> Result<PathBuf, ConfigError> {
    let found: Vec<_> = metadata
        .packages
        .iter()
        .filter(|package| package.name == krate)
        .collect();
    let package = match found.as_slice() {
        [package] => package,
        [] => {
            return Err(ConfigError::CargoPackageNotFound {
                name: name.to_owned(),
                cargo: krate.to_owned(),
                dir: dir.to_owned(),
            });
        }
        several => {
            return Err(ConfigError::CargoPackageAmbiguous {
                name: name.to_owned(),
                cargo: krate.to_owned(),
                versions: several.iter().map(|p| p.version.clone()).collect(),
            });
        }
    };
    let package_dir = package
        .manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."));
    let (root, _) = wesl_project(package_dir)?;
    if !root.is_dir() {
        return Err(ConfigError::NoShaderRoot {
            name: name.to_owned(),
            cargo: krate.to_owned(),
            path: root,
        });
    }
    Ok(root)
}

// Choose an import name when no [library] name was set: try Cargo.toml first,
// then package.json if Cargo.toml is absent or has no package name.
// Return None if neither provides a name. If a file is read, failures to read
// or parse it are errors.
fn package_name(dir: &Path) -> Result<Option<String>, ConfigError> {
    match cargo_package_name(dir)? {
        Some(name) => Ok(Some(name)),
        None => npm_package_name(dir),
    }
}

// Convert the npm name to an import prefix: @org/my-lib.wgsl becomes
// my_lib_wgsl by dropping the scope and replacing hyphens and dots with
// underscores. Return None if package.json is absent or its name is not a
// string. An unreadable file or malformed JSON is an error.
fn npm_package_name(dir: &Path) -> Result<Option<String>, ConfigError> {
    let path = dir.join(NPM_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let manifest: serde_json::Value = parse_file(&path, |text| {
        serde_json::from_str(text).map_err(|e| e.to_string())
    })?;
    Ok(manifest
        .get("name")
        .and_then(serde_json::Value::as_str)
        .map(|name| {
            name.rsplit('/')
                .next()
                .unwrap_or(name)
                .replace(['-', '.'], "_")
        }))
}

// Read the Cargo package name as a WESL import name, replacing hyphens
// with underscores. A missing file or string name returns `None`; read and
// parse errors are propagated.
fn cargo_package_name(dir: &Path) -> Result<Option<String>, ConfigError> {
    let path = dir.join(CARGO_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let manifest: toml::Table = parse_file(&path, |text| {
        toml::from_str(text).map_err(|e| e.to_string())
    })?;
    Ok(manifest
        .get("package")
        .and_then(|package| package.get("name"))
        .and_then(toml::Value::as_str)
        .map(|name| name.replace('-', "_")))
}

// Parsed niffer.toml settings. Missing sections use defaults; unknown keys fail.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ConfigFile {
    library: LibrarySection,
    tests: TestsSection,
    compile: CompileSection,
    packages: BTreeMap<String, PackageEntry>,
    fixtures: BTreeMap<String, PathBuf>,
    workgroups: WorkgroupsSection,
    modes: Vec<ModeSection>,
}

// A `[packages]` entry selects shaders by directory path or Cargo package name.
#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "a shader directory path, or a table such as { cargo = \"crate-name\" }"
)]
enum PackageEntry {
    Path(PathBuf),
    Cargo(CargoEntry),
    // Only wesl.toml paths name project directories.
    #[serde(skip)]
    Project(String),
}

// The `{ cargo = "package-name" }` form of a dependency; extra keys are rejected.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CargoEntry {
    cargo: String,
}

// The [library] section selects the main library's import name.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LibrarySection {
    name: Option<String>,
}

// The [tests] section overrides test search directories and file suffix.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TestsSection {
    metal_strict_math: bool,
    dirs: Option<Vec<PathBuf>>,
    suffix: Option<String>,
}

// Search directories from `[compile]`; an omitted section leaves the list empty.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct CompileSection {
    variants: Vec<CompileVariant>,
    dirs: Vec<PathBuf>,
}

/// One explicit feature combination for selected roots in `[compile] dirs`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompileVariant {
    /// Export folder and diagnostic label, unique across variants.
    pub name: String,
    /// Exact root paths, including the package prefix.
    pub modules: Vec<String>,
    /// Feature settings for each selected root and its dependencies.
    #[serde(default)]
    pub features: BTreeMap<String, bool>,
    /// Allow subgroup operations in this variant.
    #[serde(default)]
    pub subgroups: bool,
}

// The [workgroups] section overrides lane counts and size-dependent shader constants.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct WorkgroupsSection {
    sizes: Option<Vec<u32>>,
    optional_sizes: Option<Vec<u32>>,
    size_overrides: Vec<String>,
}

// Each [[modes]] entry names a feature-flag combination and its subgroup requirement.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeSection {
    name: String,
    #[serde(default)]
    features: BTreeMap<String, bool>,
    #[serde(default)]
    subgroups: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(files: &[(&str, &str)]) -> (tempfile::TempDir, Result<Project, ConfigError>) {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in files {
            fs::write(dir.path().join(name), text).unwrap();
        }
        let project = Project::load(dir.path());
        (dir, project)
    }

    const CARGO: (&str, &str) = (CARGO_FILE, "[package]\nname = \"my-lib\"\n");

    #[test]
    fn defaults_come_from_wesl_toml_and_cargo_toml() {
        let (dir, project) = project(&[
            (WESL_FILE, "edition = \"2026_pre\"\nroot = \"wgsl\"\n"),
            CARGO,
        ]);
        let project = project.unwrap();
        let root = std::path::absolute(dir.path()).unwrap();
        assert_eq!(project.test_dirs, [root.join("wgsl")]);
        assert_eq!(
            project.packages,
            BTreeMap::from([("my_lib".into(), root.join("wgsl"))])
        );
        assert_eq!(project.suffix, ".test.wesl");
        assert!(project.compile_dirs.is_empty());
        assert!(project.compile_files().unwrap().is_none());
        assert_eq!(project.suite.modes, [Mode::new("default")]);
        assert_eq!(project.suite.sizes, Suite::default().sizes);
    }

    #[test]
    fn local_dependencies_use_default_roots_and_allow_test_overrides() {
        let dir = tempfile::tempdir().unwrap();
        write_all(
            dir.path(),
            &[
                CARGO,
                (
                    WESL_FILE,
                    r#"edition = "2026_pre"
                [dependencies]
                local = { path = "vendor/local" }
                other = { path = "missing" }
            "#,
                ),
                ("vendor/local/shaders/math.wesl", ""),
            ],
        );
        let root = std::path::absolute(dir.path()).unwrap();
        let err = Project::load(&root).unwrap_err();
        assert!(matches!(err, ConfigError::NoLocalShaderRoot { name, path }
            if name == "other" && path == root.join("missing/shaders")));

        let loaded = load_with_packages(&root, "other = \"fixtures\"").unwrap();
        assert_eq!(loaded.packages["other"], root.join("fixtures"));
        assert_eq!(loaded.packages["local"], root.join("vendor/local/shaders"));
    }

    #[test]
    fn niffer_toml_overrides_each_setting() {
        let (dir, project) = project(&[
            CARGO,
            (
                CONFIG_FILE,
                r#"
            [library]
            name = "mine"
            [tests]
            dirs = ["a", "b"]
            suffix = ".spec.wesl"
            [compile]
            dirs = ["c"]
            [packages]
            lib = "vendor/lib"
            [workgroups]
            sizes = [1, 4]
            optional_sizes = []
            size_overrides = ["lib::ctx::SIZE"]
            [[modes]]
            name = "sub"
            features = { subgroups = true }
            subgroups = true
            "#,
            ),
        ]);
        let project = project.unwrap();
        let root = std::path::absolute(dir.path()).unwrap();
        assert_eq!(project.test_dirs, [root.join("a"), root.join("b")]);
        assert_eq!(project.suffix, ".spec.wesl");
        assert_eq!(project.compile_dirs, [root.join("c")]);
        assert_eq!(
            project.packages,
            BTreeMap::from([
                ("mine".into(), root.join("shaders")),
                ("lib".into(), root.join("vendor/lib")),
            ])
        );
        assert_eq!(project.suite.sizes, [1, 4]);
        assert!(project.suite.optional_sizes.is_empty());
        assert_eq!(project.suite.size_overrides[0].name, "SIZE");
        assert_eq!(project.suite.modes.len(), 1);
        assert!(project.suite.modes[0].enable_subgroups);
        assert!(project.suite.modes[0].features["subgroups"]);
    }

    #[test]
    fn invalid_settings_are_rejected() {
        let rejected = |text: &str| project(&[CARGO, (CONFIG_FILE, text)]).1.is_err();
        assert!(rejected("[library]\nname = \"package\"\n"));
        assert!(rejected("[packages]\npackage = \"x\"\n"));
        assert!(rejected("[packages]\nmy_lib = \"x\"\n"));
        assert!(rejected("[workgroups]\nsize_overrides = [\"SIZE\"]\n"));
        assert!(rejected("[tests]\nroots = [\"x\"]\n"));
        assert!(!rejected(""));
        // An explicit library name is required when no Cargo manifest supplies one.
        assert!(project(&[(CONFIG_FILE, "")]).1.is_err());
        assert!(
            project(&[(CONFIG_FILE, "[library]\nname = \"x\"\n")])
                .1
                .is_ok()
        );
    }

    #[test]
    fn library_name_falls_back_to_package_json() {
        let packages = |files: &[(&str, &str)]| {
            project(files)
                .1
                .map(|p| p.packages.into_keys().collect::<Vec<_>>())
        };
        let npm = (
            NPM_FILE,
            r#"{ "name": "@org/my-lib.wgsl", "version": "1.0.0" }"#,
        );
        assert_eq!(packages(&[npm]).unwrap(), ["my_lib_wgsl"]);
        assert_eq!(
            packages(&[(NPM_FILE, r#"{ "name": "plain" }"#)]).unwrap(),
            ["plain"]
        );
        // Cargo.toml wins over package.json.
        assert_eq!(packages(&[CARGO, npm]).unwrap(), ["my_lib"]);
        // A Cargo.toml without a package name falls through to package.json.
        assert_eq!(
            packages(&[(CARGO_FILE, "[workspace]\n"), npm]).unwrap(),
            ["my_lib_wgsl"]
        );
        assert!(packages(&[(NPM_FILE, r#"{ "version": "1.0.0" }"#)]).is_err());
        assert!(packages(&[(NPM_FILE, "{ not json")]).is_err());
    }

    // Create fixture files below `root`, including any needed directories.
    fn write_all(root: &Path, files: &[(&str, &str)]) {
        for (name, text) in files {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
    }

    // Create a temporary Cargo project with local dependencies covering both
    // shader locations: a `wgsl` root in `wesl.toml` and the default `shaders`.
    fn cargo_project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_all(
            dir.path(),
            &[
                (
                    CARGO_FILE,
                    "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
                     [dependencies]\nshader-dep = { path = \"shader-dep\" }\n\
                     plain-dep = { path = \"plain-dep\" }\n[workspace]\n",
                ),
                ("src/lib.rs", ""),
                (
                    "shader-dep/Cargo.toml",
                    "[package]\nname = \"shader-dep\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
                ),
                ("shader-dep/src/lib.rs", ""),
                (
                    "shader-dep/wesl.toml",
                    "edition = \"2026_pre\"\nroot = \"wgsl\"\n",
                ),
                (
                    "shader-dep/wgsl/math.wesl",
                    "public fn one() -> u32 { return 1u; }",
                ),
                (
                    "plain-dep/Cargo.toml",
                    "[package]\nname = \"plain-dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
                ),
                ("plain-dep/src/lib.rs", ""),
                ("plain-dep/shaders/two.wesl", ""),
            ],
        );
        dir
    }

    // Replace `niffer.toml` with the supplied `[packages]` entries, then load it.
    fn load_with_packages(dir: &Path, packages: &str) -> Result<Project, ConfigError> {
        fs::write(dir.join(CONFIG_FILE), format!("[packages]\n{packages}")).unwrap();
        Project::load(dir)
    }

    #[test]
    fn cargo_packages_use_their_wesl_root() {
        let project = cargo_project();
        let loaded = load_with_packages(
            project.path(),
            "dep = { cargo = \"shader-dep\" }\nplain = { cargo = \"plain-dep\" }\nlocal = \"vendor\"\n",
        )
        .unwrap();
        let root = std::path::absolute(project.path()).unwrap();
        let canonical = |path: &PathBuf| path.canonicalize().unwrap();
        assert_eq!(
            canonical(&loaded.packages["dep"]),
            canonical(&root.join("shader-dep/wgsl"))
        );
        assert_eq!(
            canonical(&loaded.packages["plain"]),
            canonical(&root.join("plain-dep/shaders"))
        );
        // Loading resolves a directory entry even when the directory does not exist.
        assert_eq!(loaded.packages["local"], root.join("vendor"));
    }

    #[test]
    fn cargo_package_errors_name_the_problem() {
        let project = cargo_project();
        let error = |packages: &str| load_with_packages(project.path(), packages).unwrap_err();

        let missing = error("dep = { cargo = \"not-a-dep\" }\n");
        assert!(
            matches!(&missing, ConfigError::CargoPackageNotFound { name, cargo, .. }
                if name == "dep" && cargo == "not-a-dep"),
            "{missing:?}"
        );

        fs::remove_dir_all(project.path().join("shader-dep/wgsl")).unwrap();
        let no_root = error("dep = { cargo = \"shader-dep\" }\n");
        let ConfigError::NoShaderRoot { path, .. } = &no_root else {
            panic!("expected a missing shader root, got {no_root:?}");
        };
        assert!(path.ends_with("shader-dep/wgsl"), "{path:?}");

        // Reject unsupported package options and values before looking up shaders.
        assert!(matches!(
            error("dep = { cargo = \"shader-dep\", version = \"1\" }\n"),
            ConfigError::Parse { .. }
        ));
        assert!(matches!(error("dep = 3\n"), ConfigError::Parse { .. }));
    }

    #[test]
    fn cargo_packages_need_cargo_and_a_manifest() {
        // A missing Cargo manifest should produce Cargo's own diagnostic.
        let (_dir, loaded) = project(&[(
            CONFIG_FILE,
            "[library]\nname = \"x\"\n[packages]\ndep = { cargo = \"dep\" }\n",
        )]);
        let error = loaded.unwrap_err();
        let ConfigError::CargoFailed { message, .. } = &error else {
            panic!("expected cargo metadata to fail, got {error:?}");
        };
        assert!(message.contains("Cargo.toml"), "{message}");

        let dir = tempfile::tempdir().unwrap();
        let error = cargo_metadata(dir.path(), "no-such-cargo-program".as_ref())
            .err()
            .unwrap();
        assert!(
            matches!(error, ConfigError::CargoUnavailable { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn several_versions_of_a_cargo_package_are_ambiguous() {
        let package = |version: &str| CargoPackage {
            name: "dep".into(),
            version: version.into(),
            manifest_path: PathBuf::from("/nowhere/Cargo.toml"),
        };
        let metadata = CargoMetadata {
            packages: vec![package("1.0.0"), package("2.0.0")],
        };
        let error = cargo_shader_root(&metadata, Path::new("."), "dep", "dep").unwrap_err();
        let ConfigError::CargoPackageAmbiguous { versions, .. } = &error else {
            panic!("expected an ambiguous package, got {error:?}");
        };
        assert_eq!(versions, &["1.0.0", "2.0.0"]);
    }

    #[test]
    fn discovery_finds_the_nearest_project() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a/b");
        fs::create_dir_all(&nested).unwrap();
        fs::write(dir.path().join(CONFIG_FILE), "[library]\nname = \"x\"\n").unwrap();
        let project = Project::discover(&nested).unwrap();
        assert_eq!(project.dir, std::path::absolute(dir.path()).unwrap());
    }
}
