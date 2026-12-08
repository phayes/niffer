//! Check, run, or export WESL shader tests from the command line.
//!
//! Use `niffer --help` to list commands and `niffer <command> --help` for
//! options. See [`niffer::config`] for project settings in `niffer.toml` and
//! `wesl.toml`.

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand};
use niffer::{
    Filter, Runner, TestFiles, TestInput,
    config::{CONFIG_FILE, Project, WESL_FILE},
    write_report,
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
    Check(Selection),
    /// Run tests on a GPU and report failures, errors, skipped counts, and totals.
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
    /// Writes one file per mode and test module.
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
    let compiled = project.suite.compile(&input)?;
    let mut out = io::stdout().lock();
    let verbose = match action {
        Action::Check => {
            writeln!(
                out,
                "Compiled {} test/configuration(s) in {} mode(s).",
                compiled.tests(),
                compiled.plans.len()
            )?;
            return Ok(true);
        }
        Action::Export(dir) => {
            let written = niffer::write_wgsl(&dir, &compiled.plans)?;
            writeln!(out, "Wrote {written} WGSL file(s) to {}.", dir.display())?;
            return Ok(true);
        }
        Action::Test { verbose } => verbose,
    };

    // Request a GPU only for the test command.
    let runner = Runner::new()?;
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
