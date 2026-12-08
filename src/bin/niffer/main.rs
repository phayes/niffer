//! Check, run, or export WESL shader tests from the command line.
//!
//! Use `niffer --help` to list commands and `niffer <command> --help` for
//! options. See [`niffer::config`] for project settings in `niffer.toml` and
//! `wesl.toml`.

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use niffer::{
    Filter, Runner, SuiteError, TestFiles, TestInput,
    config::{CONFIG_FILE, Project, WESL_FILE},
    write_report, write_test_report,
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
    /// Compile tests at required sizes without a GPU.
    /// Each test file must have tests in at least one selected mode.
    Check(Selection),
    /// Run tests on a GPU and print failures, skips, and totals.
    /// Exits nonzero on test failures, compilation errors, or GPU errors.
    Test {
        /// Run names containing any of these case-sensitive substrings.
        /// Names look like math::div::test_half for a function in
        /// math/div.test.wesl. No filters runs all tests; all tests still compile.
        filters: Vec<String>,
        /// Print passing tests as well as failures.
        #[arg(short, long)]
        verbose: bool,
        #[command(flatten)]
        selection: Selection,
    },
    /// Export compiled WGSL at required sizes without a GPU.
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
    /// Other configured optional sizes remain enabled for GPU runs.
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

// Execute the selected command. Return false for test failures and Err
// for setup, compilation, execution, or output errors.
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
    let filter = Filter::new(filters).strip_root(TestFiles::ROOT);
    let mut router = project.router()?;
    router.mount_resolver(TestFiles::ROOT.parse()?, files);
    let input = TestInput {
        resolver: &router,
        modules,
    };

    // Check all selected modes before requesting a GPU, even when execution
    // will be limited by a name filter.
    let checked = project.suite.check(&input)?;
    let mut out = io::stdout().lock();
    let verbose = match action {
        Action::Check => {
            writeln!(
                out,
                "Compiled {} test/configuration(s) in {} mode(s).",
                checked.tests(),
                checked.plans.len()
            )?;
            return Ok(true);
        }
        Action::Export(dir) => {
            let written = niffer::write_wgsl(&dir, &checked.plans)?;
            writeln!(out, "Wrote {written} WGSL file(s) to {}.", dir.display())?;
            return Ok(true);
        }
        Action::Test { verbose } => verbose,
    };

    // Request a GPU only for the test command.
    let runner = pollster::block_on(Runner::new())?;
    match project.suite.run(&input, checked, &runner, &filter) {
        Ok(report) => {
            write_report(&mut out, &report, verbose)?;
            if !report.is_success() {
                writeln!(out, "{} test(s) failed.", report.failed())?;
            }
            Ok(report.is_success())
        }
        Err(SuiteError::Run {
            mode,
            error,
            report,
        }) => {
            // Print completed modes and partial results from the interrupted mode
            // before returning the execution error.
            write_report(&mut out, &report, verbose)?;
            writeln!(out, "Mode: {mode}")?;
            write_test_report(&mut out, &error.completed, verbose)?;
            Err(error).with_context(|| format!("mode {mode}"))
        }
        Err(error) => Err(error.into()),
    }
}

// Load an explicit project path, or search from the current directory
// upward when --config is omitted.
fn load(config: Option<&Path>) -> Result<Project> {
    let Some(path) = config else {
        return Project::discover(&std::env::current_dir()?);
    };
    if path.is_dir() {
        return Project::load(path);
    }
    match path.file_name().and_then(|name| name.to_str()) {
        Some(CONFIG_FILE | WESL_FILE) if path.is_file() => {
            Project::load(path.parent().unwrap_or(Path::new(".")))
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
