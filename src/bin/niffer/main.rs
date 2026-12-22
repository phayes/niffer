//! Check, run, or export WESL shader tests from the command line.
//!
//! Use `niffer --help` to list commands and `niffer <command> --help` for
//! options. See [`niffer::config`] for project settings in `niffer.toml` and
//! `wesl.toml`.

use anyhow::{Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use niffer::{
    CompiledModule, Filter, Runner, TestFiles, TestInput,
    config::{CONFIG_FILE, Project, WESL_FILE},
    write_module_report, write_report,
};
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

/// Project selection and command parsed by [`Parser::parse`].
#[derive(Parser)]
#[command(name = "niffer", version, about = "Compile and run WESL shader tests")]
struct Cli {
    /// Project directory or path to niffer.toml or wesl.toml.
    /// Defaults to the nearest project in the current directory or its parents.
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

/// Commands for compiling, running, and exporting shader tests.
#[derive(Subcommand)]
enum Command {
    /// Compile tests at required and optional sizes without a GPU.
    /// Each test file must have tests in at least one selected mode.
    /// Also checks shaders listed in `[compile] dirs`. Exits nonzero if any
    /// test or shader fails to compile.
    Check(Selection),
    /// Run tests on a GPU and report failures, errors, skipped counts, and totals.
    /// Checks shaders listed in `[compile] dirs` before running tests. These
    /// shaders are never run; a compilation failure prevents all test execution.
    /// Exits nonzero on test failures, compilation errors, or GPU errors.
    Test {
        /// Run tests whose full names contain any of these case-sensitive strings.
        /// Names look like package::math::div::test_half, so `package`, or part of it
        /// such as `age`, matches every test. `::stats` matches a top-level `stats`
        /// module (package::stats) as well as nested ones such as package::geom::stats.
        /// With no filters, run all tests. All tests compile regardless of filters.
        filters: Vec<String>,
        /// Print passing tests as well as failures.
        #[arg(short, long)]
        verbose: bool,
        #[command(flatten)]
        selection: Selection,
    },
    /// Compile all required and optional sizes, then export WGSL without a GPU.
    /// Writes one file per mode and test module, with a MODULE.tests.json
    /// manifest beside it that describes how to run each test outside niffer:
    /// its size, overrides, buffers, setup steps and expected result. Shaders from `[compile] dirs`
    /// are exported separately under MODE/compile/. No files are written if
    /// any test or shader fails to compile.
    ExportWgsl {
        /// Output directory (created if needed). Matching files are overwritten;
        /// use a new or empty directory to avoid stale exports.
        dir: PathBuf,
        #[command(flatten)]
        selection: Selection,
    },
}

/// Mode and size overrides applied only to this command.
#[derive(Args)]
struct Selection {
    /// Select a configured mode by name. Repeat to select multiple modes.
    #[arg(long = "mode", value_name = "NAME")]
    modes: Vec<String>,
    /// Replace required workgroup sizes with a comma-separated list.
    /// Other configured optional sizes remain enabled.
    #[arg(long, value_delimiter = ',', value_name = "SIZES")]
    sizes: Option<Vec<u32>>,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

// Command action to perform after compilation succeeds.
enum Action {
    Check,
    Test { verbose: bool },
    Export(PathBuf),
}

// Execute the selected command. Return false for test failures or errors;
// skipped tests do not affect success. Return Err for setup, compilation,
// or output errors.
fn run(cli: Cli) -> Result<bool> {
    let mut project = load(cli.config.as_deref())?;
    let (action, filters, selection) = match cli.command {
        Command::Check(selection) => (Action::Check, Vec::new(), selection),
        Command::Test {
            filters,
            verbose,
            selection,
        } => (Action::Test { verbose }, filters, selection),
        Command::ExportWgsl { dir, selection } => (Action::Export(dir), Vec::new(), selection),
    };
    select(&mut project, selection)?;

    // Make both test modules and library imports available to the compiler.
    let files = project.test_files()?;
    let compile_files = project.compile_files()?;
    let modules = files.modules();
    let filter = Filter::new(filters);
    let mut router = project.router()?;
    router.mount_resolver(TestFiles::ROOT.parse()?, files);
    let input = TestInput {
        resolver: &router,
        modules,
    };

    // Report compilation failures from all selected modes before opening a GPU.
    // Name filters limit execution, so excluded tests must still compile.
    // Check `[compile]` shaders before returning any test compilation error.
    let compiled = project.suite.compile(&input);
    let shaders = match compile_files {
        Some(files) => compile_shaders(&project, files)?,
        None if !project.compile_variants.is_empty() => {
            bail!("compile variants require [compile] dirs")
        }
        None => Vec::new(),
    };
    let mut out = io::stdout().lock();
    if !shaders.is_empty() {
        writeln!(out, "Shaders from [compile] dirs:")?;
        write_module_report(&mut out, &shaders)?;
    }
    let compiled = compiled?;
    let shaders_compiled = shaders.iter().all(|shader| shader.result.is_ok());
    let verbose = match action {
        Action::Check => {
            writeln!(
                out,
                "Compiled {} test/configuration(s) in {} mode(s).",
                compiled.tests(),
                compiled.plans.len()
            )?;
            return Ok(shaders_compiled);
        }
        _ if !shaders_compiled => return Ok(false),
        Action::Export(dir) => {
            let written = niffer::write_wgsl(&dir, &compiled.plans)?
                + niffer::write_module_wgsl(&dir, &shaders)?;
            writeln!(out, "Wrote {written} WGSL file(s) to {}.", dir.display())?;
            return Ok(true);
        }
        Action::Test { verbose } => verbose,
    };

    // Request a GPU only for the test command.
    let runner = Runner::new()?.with_metal_strict_math(project.metal_strict_math);
    let report = compiled.run(&runner, &filter);
    write_report(&mut out, &report, verbose)?;
    if !report.is_success() {
        writeln!(
            out,
            "{} test(s) failed, {} errored.",
            report.failed(),
            report.errored()
        )?;
    }
    Ok(report.is_success())
}

// Explicit variants select roots, never dependencies. All compile files
// stay mounted so imports use the feature flags of the importing root.
fn compile_shaders(project: &Project, files: TestFiles) -> Result<Vec<CompiledModule>> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut roots: BTreeMap<_, _> = files
        .modules()
        .into_iter()
        .map(|path| (path.to_string(), path))
        .collect();
    let mut router = project.router()?;
    router.mount_resolver(TestFiles::ROOT.parse()?, files);
    let mut names = BTreeSet::new();
    let mut explicit = BTreeSet::new();
    let mut results = Vec::new();
    for variant in &project.compile_variants {
        let name = &variant.name;
        ensure!(
            !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\']),
            "invalid compile variant name `{name}`"
        );
        ensure!(names.insert(name), "duplicate compile variant `{name}`");
        ensure!(
            !variant.modules.is_empty(),
            "compile variant `{name}` needs at least one module"
        );
        let mut modules = Vec::new();
        for root in &variant.modules {
            let Some(path) = roots.get(root) else {
                bail!("unknown compile module `{root}` in variant `{name}`");
            };
            explicit.insert(root);
            modules.push(path.clone());
        }
        let mode = niffer::Mode {
            name: name.clone(),
            features: variant.features.clone(),
            enable_subgroups: variant.subgroups,
        };
        let input = TestInput {
            resolver: &router,
            modules,
        };
        results.extend(niffer::compile_modules(&input, &[mode])?);
    }
    for root in explicit {
        roots.remove(root);
    }
    if !roots.is_empty() {
        let input = TestInput {
            resolver: &router,
            modules: roots.into_values().collect(),
        };
        results.extend(niffer::compile_modules(&input, &project.suite.modes)?);
    }
    Ok(results)
}

// Load an explicit project path, or search from the current directory
// upward when --config is omitted.
fn load(config: Option<&Path>) -> Result<Project> {
    let Some(path) = config else {
        return Ok(Project::discover(&std::env::current_dir()?)?);
    };
    if path.is_dir() {
        return Ok(Project::load(path)?);
    }
    match path.file_name().and_then(|name| name.to_str()) {
        Some(CONFIG_FILE | WESL_FILE) if path.is_file() => {
            Ok(Project::load(path.parent().unwrap_or(Path::new(".")))?)
        }
        _ => bail!(
            "--config must name a directory, {CONFIG_FILE}, or {WESL_FILE}: {}",
            path.display()
        ),
    }
}

// Apply mode and required-size overrides for this command.
fn select(project: &mut Project, selection: Selection) -> Result<()> {
    let suite = &mut project.suite;
    if !selection.modes.is_empty() {
        for name in &selection.modes {
            if !suite.modes.iter().any(|mode| &mode.name == name) {
                let known: Vec<_> = suite.modes.iter().map(|mode| &mode.name).collect();
                bail!("unknown mode `{name}`; the project has {known:?}");
            }
        }
        suite
            .modes
            .retain(|mode| selection.modes.contains(&mode.name));
    }
    if let Some(sizes) = selection.sizes {
        // Keep other optional sizes, removing only those now explicitly required.
        suite.optional_sizes.retain(|size| !sizes.contains(size));
        suite.sizes = sizes;
    }
    Ok(())
}
