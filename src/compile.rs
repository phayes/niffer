use crate::{
    CompileOptions, CompiledSuite, Configuration, Mode, OverrideRef, PlannedTest, ScalarValue,
    TestId, TestInput, TestPlan, Value, ValueShape, expectation,
    plan::{BufferInit, MetalMath, Resource, Step, TestBuffer},
    texture::{self, TestSampler, TestTexture, TexelFormat, TextureBinding},
};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt::Write,
    sync::Arc,
};
use wesl::{
    sourcemap::{BasicSourceMap, SourceMap},
    syntax::{
        Attribute, DeclarationKind, Expression as WExpression, ExpressionNode, GlobalDeclaration,
        LiteralExpression, ModulePath, Span, TranslationUnit,
    },
};

/// Why a configured reference did not match a shader `override` declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnresolvedReason {
    /// The declaring module is neither a test module nor one of its imports.
    /// Check the module path and whether the tests import from it.
    ModuleNotImported,
    /// The module is included, but has no `override` with this name under
    /// the selected feature flags. Check the name and any `@if` conditions.
    NoSuchOverride,
}

/// A configured reference with no matching declaration in any test module or its imports.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{}", self.message())]
pub struct UnresolvedOverride {
    /// Unmatched module and name supplied in [`Configuration::overrides`] or
    /// [`Configuration::size_overrides`].
    pub reference: OverrideRef,
    /// Explanation of why this reference did not match a declaration.
    pub reason: UnresolvedReason,
}

impl UnresolvedOverride {
    fn message(&self) -> String {
        let OverrideRef { module, name } = &self.reference;
        match self.reason {
            UnresolvedReason::ModuleNotImported => format!(
                "override `{}` was not set: no test module imports from `{module}`",
                self.reference
            ),
            UnresolvedReason::NoSuchOverride => format!(
                "override `{}` was not set: module `{module}` has no override `{name}`",
                self.reference
            ),
        }
    }
}

/// A compilation error for a test module, which may come from an imported module.
/// Only the first error found for each test module is reported.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("in test module {module}: {diagnostic}")]
pub struct ModuleError {
    /// Label of the shader variant that failed to compile, from [`Mode::name`].
    pub mode: String,
    /// Test module being compiled when the problem occurred, such as `package::arithmetic`.
    pub module: String,
    /// Description of the compilation problem, including details from the compiler.
    pub diagnostic: String,
    /// Where to look for the problem in the original WESL source, if known.
    /// Attribute errors can point to the attribute. Shader errors point to
    /// the start of the containing declaration.
    /// A missing `@expects` or an error in generated test code points to
    /// the test declaration.
    pub location: Option<SourceLocation>,
}

/// A source position associated with a [`ModuleError`].
/// Line and column numbers refer to the original WESL source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    /// Module containing the reported position, such as `mylib::math::div`.
    /// For errors in imports, this differs from [`ModuleError::module`].
    pub module: String,
    /// File name or display label supplied by the source resolver, if available.
    pub file: Option<String>,
    /// Original name of the function or other declaration at this position.
    pub declaration: String,
    /// Line number in the source, starting at 1.
    pub line: usize,
    /// Column number, starting at 1 and counting Unicode characters.
    pub column: usize,
}

/// A compilation failure from [`compile()`] or [`crate::Suite::compile`].
/// No compiled suite is returned, even if some modules or modes succeeded.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompileError {
    /// Inputs or settings are invalid, such as duplicate mode names or a zero
    /// lane count. Contains a message explaining what to correct.
    #[error("{0}")]
    Invalid(String),
    /// One or more test modules failed to compile.
    /// The error's display text names the affected modes and modules and groups
    /// repeated problems. It lists known unmatched override references first,
    /// since a misspelled constant name may explain a compilation failure.
    #[error("{}", module_messages(errors, unresolved))]
    Modules {
        /// One error per failing module and mode: the first problem found in
        /// that module or its imports. Ordered by the supplied modes, then by
        /// the input modules within each mode.
        errors: Vec<ModuleError>,
        /// Configured override references with no matching declaration in any
        /// test module or its imports across all modes. Check their module
        /// paths, constant names, and the declarations' `@if` conditions.
        ///
        /// The list is also empty if a failure prevented checking any module
        /// in any mode.
        unresolved: Vec<UnresolvedOverride>,
    },
    /// Input module names, in input order, with no locally declared `test_`
    /// functions enabled in any configured mode. Add tests or adjust the modes'
    /// `@if` flags to include existing tests.
    #[error("test module(s) {0:?} have no test_ functions under any mode")]
    Untested(Vec<String>),
    /// Compilation otherwise succeeded, but these configured override
    /// references matched no declaration in any test module or its imports
    /// in any mode. Each reference appears once, in the order first configured.
    /// Check the declaring module path, constant name, and any `@if` conditions
    /// that could exclude the declaration.
    #[error("{}", .0.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n"))]
    UnresolvedOverrides(Vec<UnresolvedOverride>),
}

// Group identical diagnostics by module within each mode, then combine modes
// only when both the diagnostic and affected module list match. Show unmatched
// override references first to highlight possible causes of compilation errors.
// Entries in `errors` must be consecutive for each mode, as returned by `compile()`.
fn module_messages(errors: &[ModuleError], unresolved: &[UnresolvedOverride]) -> String {
    let mut modes: Vec<&str> = errors.iter().map(|error| error.mode.as_str()).collect();
    modes.dedup();
    let messages = modes.into_iter().flat_map(|mode| {
        let modules = errors
            .iter()
            .filter(move |error| error.mode == mode)
            .map(|error| (error.module.as_str(), error.diagnostic.clone()));
        unresolved
            .iter()
            .map(ToString::to_string)
            .chain(grouped_messages(
                modules,
                "in test module",
                "in test modules",
            ))
            .map(move |message| (mode, message))
    });
    grouped_messages(messages, "mode", "modes").join("\n")
}

// Group identical messages and prefix each with its module or mode names,
// using the singular prefix for one name and the plural prefix for several.
// For example: `in test modules a, b: message`. Keep first-appearance order.
fn grouped_messages<'a>(
    pairs: impl IntoIterator<Item = (&'a str, String)>,
    singular: &str,
    plural: &str,
) -> Vec<String> {
    let mut groups: Vec<(String, Vec<&str>)> = Vec::new();
    for (label, message) in pairs {
        match groups.iter_mut().find(|(seen, _)| *seen == message) {
            Some((_, labels)) => labels.push(label),
            None => groups.push((message, vec![label])),
        }
    }
    groups
        .iter()
        .map(|(message, labels)| {
            let noun = if labels.len() == 1 { singular } else { plural };
            format!("{noun} {}: {message}", labels.join(", "))
        })
        .collect()
}

/// A resolver that treats every package as one shared instance, whichever
/// package imports it.
///
/// WESL names a package imported from inside another package `parent/child`.
/// niffer mounts each package once under its own name, so `parent/child` and
/// `child` are the same package: both resolve to `child`, and their
/// declarations link once, as with Cargo packages that share a dependency.
/// A path the wrapped resolver already canonicalizes is left to it.
struct SharedPackages<'a>(&'a dyn wesl::resolver::Resolver);

impl SharedPackages<'_> {
    /// Returns `path` with a nested package origin reduced to its last name.
    fn shared(&self, path: &ModulePath) -> ModulePath {
        let canonical = self.0.canonical_path(path);
        if canonical != *path {
            return canonical;
        }
        match &path.origin {
            wesl::syntax::PathOrigin::Package(name) if name.contains('/') => {
                let child = name.rsplit('/').next().unwrap_or(name).to_owned();
                ModulePath::new(
                    wesl::syntax::PathOrigin::Package(child),
                    path.components.clone(),
                )
            }
            _ => path.clone(),
        }
    }
}

impl wesl::resolver::Resolver for SharedPackages<'_> {
    fn resolve_source<'a>(
        &'a self,
        path: &ModulePath,
    ) -> Result<std::borrow::Cow<'a, str>, wesl::error::ResolveError> {
        self.0.resolve_source(&self.shared(path))
    }
    fn display_name(&self, path: &ModulePath) -> Option<String> {
        self.0.display_name(&self.shared(path))
    }
    fn fs_path(&self, path: &ModulePath) -> Result<std::path::PathBuf, wesl::error::ResolveError> {
        self.0.fs_path(&self.shared(path))
    }
    fn module_path(
        &self,
        fs_path: &std::path::Path,
    ) -> Result<ModulePath, wesl::error::ResolveError> {
        self.0.module_path(fs_path)
    }
    fn canonical_path(&self, path: &ModulePath) -> ModulePath {
        self.shared(path)
    }
}

/// Prepares tests in every requested shader mode without using a GPU or running tests.
///
/// Pass the test module paths and a source resolver in `input`, and select modes
/// and test configurations in `options`. The returned [`CompiledSuite`] contains
/// one plan per mode, in the supplied order. A plan can be empty if that mode's
/// flags exclude all tests. See the [crate example](crate#compiling-and-running-from-rust).
///
/// # Input requirements
///
/// - Supply at least one test module, with no duplicate paths.
/// - Supply at least one mode, with nonempty, distinct names.
/// - Each input module must declare a test enabled in at least one mode.
/// - Each configured override reference must match a declaration in a test
///   module or its imports in at least one mode, even if no test uses it.
/// - Shader code and test declarations included by each mode must be valid,
///   as must the supplied configurations.
///
/// # Errors
///
/// No suite is returned on failure. If several kinds of problem are present,
/// the first applicable error below is returned:
///
/// - [`CompileError::Invalid`]: input paths or settings are invalid.
/// - [`CompileError::Modules`]: a module or its imports failed to compile.
///   Includes the first problem for each failing module in each mode, and
///   unmatched override references when all modules could be checked for them.
/// - [`CompileError::Untested`]: an input module has no tests enabled in any mode.
/// - [`CompileError::UnresolvedOverrides`]: a configured override reference
///   has no matching declaration in any mode.
///
/// Use [`crate::Runner::check_limits`] to check each planned test's device requirements,
/// or run the suite and inspect its report for errors and skips.
pub fn compile(
    input: &TestInput<'_>,
    options: &CompileOptions,
) -> Result<CompiledSuite, CompileError> {
    validate_options(input, options).map_err(|e| CompileError::Invalid(format!("{e:#}")))?;

    let linked = link_all(input, &options.modes);

    // Compile the resolved modules in parallel; this stage no longer calls
    // the resolver. Collect results in the original mode and module order.
    let outcomes: Vec<_> = linked
        .into_par_iter()
        .map(|(index, module, linked)| {
            let outcome = match linked {
                Ok(linked) => compile_module(linked, &module, options, &options.modes[index]),
                Err(error) => ModuleOutcome {
                    overrides: None,
                    result: Err(error),
                },
            };
            (index, module, outcome)
        })
        .collect();

    // A match in any module or mode satisfies an override reference. Report
    // missing matches only if every lookup completed; an unchecked module
    // could contain a declaration that would satisfy the reference.
    let unresolved = outcomes
        .iter()
        .map(|(_, _, outcome)| outcome.overrides.as_deref())
        .collect::<Option<Vec<_>>>()
        .map(unresolved_overrides)
        .unwrap_or_default();

    // Build one plan per mode and collect all module failures, in mode order
    // and then input order.
    // Track modules with tests across modes so a module may be empty in one
    // mode as long as it contributes tests in another.
    let mut plans: Vec<_> = options
        .modes
        .iter()
        .map(|mode| (mode.clone(), TestPlan { tests: Vec::new() }))
        .collect();
    let mut tested = BTreeSet::new();
    let mut errors = Vec::new();
    for (index, module, outcome) in outcomes {
        match outcome.result {
            Ok(tests) => {
                if !tests.is_empty() {
                    tested.insert(module);
                }
                plans[index].1.tests.extend(tests);
            }
            Err(error) => errors.push(module_error(&options.modes[index], module, error)),
        }
    }
    if !errors.is_empty() {
        return Err(CompileError::Modules { errors, unresolved });
    }
    let untested: Vec<_> = input
        .modules
        .iter()
        .map(ToString::to_string)
        .filter(|module| !tested.contains(module))
        .collect();
    if !untested.is_empty() {
        return Err(CompileError::Untested(untested));
    }
    if !unresolved.is_empty() {
        return Err(CompileError::UnresolvedOverrides(unresolved));
    }
    Ok(CompiledSuite { plans })
}

// Resolve imports with each mode's feature flags, retaining shader entry points.
// Results follow mode order, then input module order. Resolve sequentially because
// resolvers are not required to support concurrent calls.
fn link_all(input: &TestInput<'_>, modes: &[Mode]) -> Vec<(usize, String, Result<Linked>)> {
    let mut linked = Vec::new();
    for (index, mode) in modes.iter().enumerate() {
        let mut compiler_options = wesl::CompileOptions {
            keep_main: true,
            ..Default::default()
        };
        for (name, &enabled) in &mode.features {
            compiler_options.features.set(name, enabled);
        }
        let resolver = SharedPackages(input.resolver);
        let compiler = wesl::Compiler::new_with_resolver(compiler_options, &resolver);
        for path in &input.modules {
            linked.push((index, path.to_string(), link(&compiler, path)));
        }
    }
    linked
}

// Attach the mode and module name to a diagnostic, preserving its source location.
fn module_error(mode: &Mode, module: String, error: anyhow::Error) -> ModuleError {
    ModuleError {
        mode: mode.name.clone(),
        module,
        diagnostic: format!("{error:#}"),
        location: error
            .downcast_ref::<Located>()
            .map(|located| located.location.clone()),
    }
}

/// The result of compiling one shader module in one mode with [`compile_modules`].
#[derive(Clone, Debug)]
pub struct CompiledModule {
    /// Name of the mode used for this compilation, from [`Mode::name`].
    pub mode: String,
    /// Path of the input module, such as `package::shaders::blur`.
    pub module: String,
    /// Validated WGSL containing the module and its imports, or the first
    /// compilation error for this module and mode. Errors may originate in
    /// imported code; [`ModuleError::module`] identifies the input module.
    pub result: Result<Arc<str>, ModuleError>,
}

/// Checks shaders without running them or requiring test functions.
/// Use this to check example programs or other shaders that import your library.
/// No GPU is needed.
///
/// Each input module is compiled with its imports in every supplied mode.
/// The mode's feature flags control WESL `@if` declarations. Shader entry
/// points (the functions called by the GPU) are preserved. Naga checks the
/// resulting WGSL, allowing subgroup operations only when
/// [`Mode::enable_subgroups`] is true.
///
/// Shader `override` constants keep their declared defaults. Constants without
/// defaults remain unset; supply their values when creating a GPU pipeline.
/// Test attributes such as `@expects` are not used to create or run tests.
///
/// Returns one [`CompiledModule`] per mode and input module, in that order.
/// Compilation failures do not stop other modules from being checked: inspect
/// every [`CompiledModule::result`] to determine whether all shaders passed.
///
/// # Errors
///
/// Returns [`CompileError::Invalid`] if the module list or mode list is empty,
/// a module is listed twice, or mode names are empty or duplicated. Shader
/// compilation errors are returned inside the individual module results.
pub fn compile_modules(
    input: &TestInput<'_>,
    modes: &[Mode],
) -> Result<Vec<CompiledModule>, CompileError> {
    validate_input(input, modes).map_err(|e| CompileError::Invalid(format!("{e:#}")))?;
    Ok(link_all(input, modes)
        .into_par_iter()
        .map(|(index, module, linked)| {
            let mode = &modes[index];
            let result = linked
                .and_then(|linked| validate_linked(&linked, mode))
                .map_err(|error| module_error(mode, module.clone(), error));
            CompiledModule {
                mode: mode.name.clone(),
                module,
                result,
            }
        })
        .collect())
}

// Generate WGSL and validate it with the mode's subgroup setting. Return the
// WGSL on success, or an error with the original WESL location when available.
fn validate_linked(linked_module: &Linked, mode: &Mode) -> Result<Arc<str>> {
    let linked = LinkedSource::new(&linked_module.syntax);
    let mapping = SourceMapping {
        linked: &linked,
        sources: &linked_module.sources,
        roots: &linked_module.roots,
        harness: None,
    };
    let module = parse_mapped(&linked.text, &mapping)?;
    validate_mapped(&module, &linked.text, mode.enable_subgroups, &mapping)?;
    Ok(linked.text.into())
}

// Collect references with no match in any group, preserving first-seen order.
// Each group records `None` for a match or a reason for a failure. If a module
// was found in any group, report the missing name.
fn unresolved_overrides<'a>(
    groups: impl IntoIterator<Item = &'a [(OverrideRef, Option<UnresolvedReason>)]>,
) -> Vec<UnresolvedOverride> {
    let mut merged: Vec<(OverrideRef, Option<UnresolvedReason>)> = Vec::new();
    for (reference, outcome) in groups.into_iter().flatten() {
        match merged.iter_mut().find(|(seen, _)| seen == reference) {
            Some((_, merged)) => {
                *merged = match (*merged, *outcome) {
                    (None, _) | (_, None) => None,
                    (Some(UnresolvedReason::NoSuchOverride), _)
                    | (_, Some(UnresolvedReason::NoSuchOverride)) => {
                        Some(UnresolvedReason::NoSuchOverride)
                    }
                    _ => Some(UnresolvedReason::ModuleNotImported),
                }
            }
            None => merged.push((reference.clone(), *outcome)),
        }
    }
    merged
        .into_iter()
        .filter_map(|(reference, reason)| {
            Some(UnresolvedOverride {
                reference,
                reason: reason?,
            })
        })
        .collect()
}

// A test module and its imports, with source information for finding tests and overrides.
struct Linked {
    // Shader syntax after combining the test module with its imports.
    syntax: wesl::syntax::TranslationUnit,
    // Functions declared in the test module, mapped from their original names
    // to byte ranges in its source. Excludes imported functions.
    roots: BTreeMap<String, std::ops::Range<usize>>,
    // Paths of the test module and all modules included through its imports.
    modules: Vec<ModulePath>,
    // Override declarations in those modules, including unused declarations
    // omitted from the combined shader.
    overrides: Vec<DeclaredOverride>,
    // Source information used to report errors in the original WESL modules.
    sources: Sources,
}

// Connects declarations in the combined shader to their original WESL
// modules, names, and source text for error reporting.
struct Sources {
    // wesl's record of renamed declarations and loaded module sources.
    sourcemap: BasicSourceMap,
    // Path of the test module, whose declarations keep their names.
    root: ModulePath,
}

// A declaration's original name and module, including the module's source text.
struct Origin<'a> {
    module: ModulePath,
    name: String,
    source: &'a str,
    // File name of the module, if its resolver provides one.
    file: Option<String>,
}

// A compilation diagnostic with a position in the original WESL source.
// Displaying it prints the diagnostic.
#[derive(Debug, thiserror::Error)]
#[error("{diagnostic}")]
struct Located {
    diagnostic: String,
    location: SourceLocation,
}

impl Sources {
    // Looks up a declaration by its name in the combined shader. Returns its
    // original name and source module, or None if the source is unavailable.
    fn origin(&self, linked: &str) -> Option<Origin<'_>> {
        let (module, name) = match self.sourcemap.item(linked) {
            Some(entry) => (entry.path.clone(), entry.name.clone()),
            None => (self.root.clone(), linked.to_owned()),
        };
        Some(Origin {
            source: self.sourcemap.source(&module)?,
            file: self.sourcemap.display_name(&module).map(str::to_owned),
            module,
            name,
        })
    }

    // Reports an attribute error using the function's linked name and the
    // attribute's byte span in its original module. Includes the source and
    // position when available; otherwise reports the name and message.
    fn attribute_error(&self, linked: &str, span: Span, message: String) -> anyhow::Error {
        let Some(origin) = self.origin(linked) else {
            return anyhow::anyhow!("{linked}: {message}");
        };
        let diagnostic = wesl::error::Diagnostic::from(wesl::Error::Custom(message))
            .with_module_path(origin.module.clone(), origin.file.clone())
            .with_source(origin.source.to_owned())
            .with_span(span)
            .with_declaration(origin.name.clone())
            .render_plain();
        match origin.location(span.start) {
            Some(location) => Located {
                diagnostic,
                location,
            }
            .into(),
            None => anyhow::anyhow!("{diagnostic}"),
        }
    }
}

impl Origin<'_> {
    // Converts a byte offset in the original module's source to a location.
    // Returns None if the offset is out of bounds or splits a UTF-8 character.
    fn location(&self, offset: usize) -> Option<SourceLocation> {
        let before = self.source.get(..offset)?;
        let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
        Some(SourceLocation {
            module: self.module.to_string(),
            file: self.file.clone(),
            declaration: self.name.clone(),
            line: before.matches('\n').count() + 1,
            column: before[line_start..].chars().count() + 1,
        })
    }
}

// The combined shader text and declaration positions used to trace errors.
struct LinkedSource {
    // Shader text before generated test entry points are appended.
    text: String,
    // Declarations in source order, with positions in both source versions.
    declarations: Vec<LinkedDeclaration>,
}

// A top-level declaration in the combined shader and its original source span.
struct LinkedDeclaration {
    // Byte range in LinkedSource::text, excluding the end offset.
    range: std::ops::Range<usize>,
    // Name after linking, or None for unnamed declarations such as const_assert.
    name: Option<String>,
    // Byte span in the declaration's original WESL module.
    span: Span,
}

impl LinkedSource {
    // Formats the shader just like TranslationUnit::Display and records
    // each declaration's byte range in the resulting text.
    fn new(syntax: &TranslationUnit) -> Self {
        let mut text = String::new();
        for import in &syntax.imports {
            writeln!(text, "{import}\n").unwrap();
        }
        if !syntax.global_directives.is_empty() {
            let directives: Vec<_> = syntax
                .global_directives
                .iter()
                .map(ToString::to_string)
                .collect();
            write!(text, "{}\n\n", directives.join("\n")).unwrap();
        }
        let mut declarations = Vec::new();
        for declaration in &syntax.global_declarations {
            let name = match declaration.node() {
                GlobalDeclaration::Void => continue,
                GlobalDeclaration::Declaration(d) => Some(d.ident.to_string()),
                GlobalDeclaration::TypeAlias(t) => Some(t.ident.to_string()),
                GlobalDeclaration::Struct(s) => Some(s.ident.to_string()),
                GlobalDeclaration::Function(f) => Some(f.ident.to_string()),
                GlobalDeclaration::ConstAssert(_) | GlobalDeclaration::Compound(_) => None,
            };
            if !declarations.is_empty() {
                text.push_str("\n\n");
            }
            let start = text.len();
            write!(text, "{declaration}").unwrap();
            declarations.push(LinkedDeclaration {
                range: start..text.len(),
                name,
                span: declaration.span(),
            });
        }
        text.push('\n');
        Self { text, declarations }
    }
}

// Maps errors in generated WGSL back to declarations in the original WESL.
struct SourceMapping<'a> {
    // Combined shader text and its declaration positions.
    linked: &'a LinkedSource,
    // Original module sources and declaration names.
    sources: &'a Sources,
    // Function names and byte ranges in the original test module.
    roots: &'a BTreeMap<String, std::ops::Range<usize>>,
    // Generated test code, if appended after the shader and a newline.
    harness: Option<&'a Harness>,
}

impl SourceMapping<'_> {
    // Maps a generated WGSL byte offset to the start of its original
    // declaration. Test and setup entry points map to the test declaration.
    // Returns None when no original location can be found.
    fn locate(&self, offset: usize) -> Option<SourceLocation> {
        let linked = &self.linked.text;
        if offset >= linked.len() {
            let offset = offset.checked_sub(linked.len() + 1)?;
            let entry = self
                .harness?
                .tests
                .iter()
                .find(|entry| entry.range.contains(&offset))?;
            let start = self.roots.get(&entry.test)?.start;
            return self.sources.origin(&entry.test)?.location(start);
        }
        let declaration = self
            .linked
            .declarations
            .iter()
            .find(|d| d.range.start <= offset && offset <= d.range.end)?;
        // A `const_assert` has no name to find its module by.
        self.sources
            .origin(declaration.name.as_deref()?)?
            .location(declaration.span.start)
    }

    // Adds an original WESL location to a compiler error when possible.
    // First tries `span` in the generated WGSL, then the test associated with
    // `entry_point`. If neither identifies a location, keeps only the message.
    fn error(
        &self,
        span: Option<naga::Span>,
        entry_point: Option<&str>,
        rendered: String,
    ) -> anyhow::Error {
        let location = span
            .and_then(|span| span.to_range())
            .and_then(|range| self.locate(range.start))
            .or_else(|| self.locate_entry_point(entry_point?));
        located(location, rendered)
    }

    // Locate the original declaration behind an entry point. Generated test and
    // setup entry points map to their test; ordinary shaders map to their own
    // entry point. Return None when no source location is available.
    fn locate_entry_point(&self, name: &str) -> Option<SourceLocation> {
        let Some(harness) = self.harness else {
            return test_location(self.sources, self.roots, name);
        };
        let entry = harness
            .tests
            .iter()
            .find(|entry| entry.entry_point == name || entry.setup.iter().any(|s| s == name))?;
        test_location(self.sources, self.roots, &entry.test)
    }
}

// Finds the start of the named test's declaration in the original WESL.
// Returns None if its source or declaration position is unavailable.
fn test_location(
    sources: &Sources,
    roots: &BTreeMap<String, std::ops::Range<usize>>,
    test: &str,
) -> Option<SourceLocation> {
    sources.origin(test)?.location(roots.get(test)?.start)
}

// Reports a problem at the named test's declaration, such as a missing
// `@expects`. Includes the source location when available.
fn test_error(
    sources: &Sources,
    roots: &BTreeMap<String, std::ops::Range<usize>>,
    test: &str,
    message: String,
) -> anyhow::Error {
    located(test_location(sources, roots, test), message)
}

// Creates an error from `message`, prefixed with the declaration name and
// source position when known. Also preserves that position for
// `ModuleError::location`. Without a location, returns just the message.
fn located(location: Option<SourceLocation>, message: String) -> anyhow::Error {
    let Some(location) = location else {
        return anyhow::anyhow!("{message}");
    };
    let file = location.file.as_deref().unwrap_or(&location.module);
    Located {
        diagnostic: format!(
            "in `{}` of {} ({file}:{}:{})\n{message}",
            location.declaration, location.module, location.line, location.column
        ),
        location,
    }
    .into()
}

// Connects an override's declaring module and original name to its name after linking.
struct DeclaredOverride {
    module: ModulePath,
    name: String,
    linked: String,
}

// Compiles the test module at `path` and its imports into one shader, retaining
// the source locations of tests and the original module and name of each override.
fn link<R: wesl::resolver::Resolver>(
    compiler: &wesl::Compiler<R>,
    path: &ModulePath,
) -> Result<Linked> {
    let linked = compiler
        .compile_module(path)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let root = linked.modules.first().context("missing root module")?;
    let root_path = root.path.clone();
    let roots = root
        .syntax
        .global_declarations
        .iter()
        .filter_map(|decl| {
            if let GlobalDeclaration::Function(f) = decl.node() {
                Some((f.ident.to_string(), decl.span().range()))
            } else {
                None
            }
        })
        .collect();

    // Linking renames imported declarations. Recover their original names
    // from the source map; declarations in the test module keep their names.
    let sourcemap = linked.sourcemap.context("missing source map")?;
    let mut overrides = Vec::new();
    for module in &linked.modules {
        for declaration in &module.syntax.global_declarations {
            let GlobalDeclaration::Declaration(declaration) = declaration.node() else {
                continue;
            };
            if declaration.kind != DeclarationKind::Override {
                continue;
            }
            let linked_name = declaration.ident.to_string();
            let name = sourcemap
                .item(&linked_name)
                .map_or_else(|| linked_name.clone(), |entry| entry.name.clone());
            overrides.push(DeclaredOverride {
                module: module.path.clone(),
                name,
                linked: linked_name,
            });
        }
    }
    Ok(Linked {
        sources: Sources {
            sourcemap,
            root: root_path,
        },
        modules: linked.modules.iter().map(|m| m.path.clone()).collect(),
        syntax: linked.syntax,
        roots,
        overrides,
    })
}

fn validate_options(input: &TestInput<'_>, options: &CompileOptions) -> Result<()> {
    validate_input(input, &options.modes)?;
    ensure!(
        options.invocation.workgroup_size == 1,
        "invocation configuration must have workgroup size 1"
    );
    let mut names = BTreeSet::new();
    for config in std::iter::once(&options.invocation).chain(&options.workgroups) {
        ensure!(
            !config.name.is_empty() && names.insert(&config.name),
            "configuration names must be nonempty and unique"
        );
        ensure!(config.workgroup_size > 0, "workgroup size must be positive");
        let mut overrides = HashSet::new();
        for reference in configured_overrides(config) {
            ensure!(
                overrides.insert(reference),
                "configuration `{}` sets override `{reference}` more than once",
                config.name
            );
        }
        ensure!(
            config
                .overrides
                .iter()
                .all(|(_, value)| !matches!(value, ScalarValue::F32(v) if !v.is_finite())),
            "pipeline overrides must be finite"
        );
    }
    Ok(())
}

// Check the input rules shared by test and shader compilation: nonempty lists,
// no repeated module paths, and nonempty, unique mode names.
fn validate_input(input: &TestInput<'_>, modes: &[Mode]) -> Result<()> {
    ensure!(!input.modules.is_empty(), "no modules supplied");
    ensure!(!modes.is_empty(), "a suite needs at least one mode");
    let mut names = BTreeSet::new();
    for mode in modes {
        ensure!(
            !mode.name.is_empty() && names.insert(&mode.name),
            "mode names must be nonempty and unique: {:?}",
            mode.name
        );
    }
    let mut modules = BTreeSet::new();
    for module in &input.modules {
        ensure!(
            modules.insert(module.to_string()),
            "duplicate module {module}"
        );
    }
    Ok(())
}

// Lists references from both override fields, with explicit values before lane-count values.
fn configured_overrides(config: &Configuration) -> impl Iterator<Item = &OverrideRef> {
    config
        .overrides
        .iter()
        .map(|(reference, _)| reference)
        .chain(&config.size_overrides)
}

struct Case {
    name: String,
    arguments: Vec<Argument>,
    dispatch: [u32; 3],
    expected: Value,
    // Values from the test's `@pipeline_override` attributes, keyed as in
    // `PlannedTest::constants`.
    overrides: Vec<(String, f64)>,
    // Resources shared by this test and its setup steps, with their binding numbers.
    assigned: Assigned,
    // The test's `@setup` functions and their arguments, in the order they run.
    setup: Vec<Setup>,
    // Setting from `@metal_math`, which also applies to the setup steps.
    metal_math: Option<MetalMath>,
}

struct Setup {
    function: String,
    arguments: Vec<Argument>,
    dispatch: [u32; 3],
}

// Name of the test attribute that sets a pipeline override for one test.
const PIPELINE_OVERRIDE: &str = "pipeline_override";
// Test storage and dispatch attributes.
const BUFFER: &str = "buffer";
const BUFFER_VIEW: &str = "buffer_view";
const TEXTURE: &str = "texture";
const TEXTURE_VIEW: &str = "texture_view";
const SAMPLER: &str = "sampler";
const SETUP: &str = "setup";
const DISPATCH: &str = "dispatch";
const METAL_MATH: &str = "metal_math";
// Every attribute the harness reads and removes before validation.
const TEST_ATTRIBUTES: [&str; 10] = [
    "expects",
    PIPELINE_OVERRIDE,
    BUFFER,
    BUFFER_VIEW,
    TEXTURE,
    TEXTURE_VIEW,
    SAMPLER,
    SETUP,
    DISPATCH,
    METAL_MATH,
];
// Test shaders use group 1 for resources. The harness reserves group 0 for results.
pub(super) const TEST_GROUP: u32 = 1;

// Collect each test's attributes in source order. Keep their locations so
// errors can point to the declaration that needs fixing.
#[derive(Default)]
struct Resources {
    // Each allocation, its variable name and the attribute's source span.
    buffers: Vec<(String, TestBuffer, Span)>,
    // Each `@buffer_view`: view variable name, the `@buffer` variable whose
    // memory it shares, and attribute position in the original source.
    views: Vec<(String, String, Span)>,
    // Each `@texture` gives a variable name, format and size. Each view names
    // the new variable first and the variable with the original `@texture` second.
    textures: Vec<(String, TestTexture, Span)>,
    texture_views: Vec<(String, String, Span)>,
    samplers: Vec<(String, TestSampler, Span)>,
    // Setup functions and their independent grids, in execution order.
    setup: Vec<(String, [u32; 3], Span)>,
    dispatch: Option<[u32; 3]>,
    metal_math: Option<MetalMath>,
}

impl Resources {
    // Records a test attribute and, when needed, its source
    // position. Returns an error for invalid arguments; ignores other names.
    // Referenced variables and functions are checked later.
    fn record(
        &mut self,
        attribute: &str,
        arguments: &[ExpressionNode],
        span: Span,
        fixtures: &crate::Fixtures,
    ) -> Result<()> {
        match (attribute, arguments) {
            (BUFFER, [variable, words, fill]) => self.buffers.push((
                identifier(variable, "a storage variable")?,
                TestBuffer {
                    words: u32_literal(words).context("the word count must be a u32 literal")?,
                    init: BufferInit::Fill(
                        u32_literal(fill).context("the fill value must be a u32 literal")?,
                    ),
                },
                span,
            )),
            (BUFFER, [variable, initializer]) => self.buffers.push((
                identifier(variable, "a storage variable")?,
                buffer_data(initializer, fixtures)?,
                span,
            )),
            (BUFFER, _) => {
                bail!("expected (variable, words, fill) or (variable, initializer)")
            }
            (BUFFER_VIEW, [view, variable]) => self.views.push((
                identifier(view, "a storage variable")?,
                identifier(variable, "a storage variable with a @buffer")?,
                span,
            )),
            (BUFFER_VIEW, _) => {
                bail!(
                    "expected two arguments: a storage variable and the variable whose buffer it shares"
                )
            }
            (TEXTURE, [variable, format, size @ ..]) if (1..=3).contains(&size.len()) => {
                self.textures.push((
                    identifier(variable, "a texture variable")?,
                    test_texture(format, size)?,
                    span,
                ));
            }
            (TEXTURE, _) => {
                bail!("expected a texture variable, a format and one to three sizes")
            }
            (TEXTURE_VIEW, [view, variable]) => self.texture_views.push((
                identifier(view, "a texture variable")?,
                identifier(variable, "a texture variable with a @texture")?,
                span,
            )),
            (TEXTURE_VIEW, _) => {
                bail!(
                    "expected two arguments: a texture variable and the variable whose texture it shares"
                )
            }
            (SAMPLER, [variable, filter, address]) => {
                let filter = identifier(filter, "a filter")?;
                let address = identifier(address, "an edge rule")?;
                let sampler = TestSampler::from_names(&filter, &address).context(
                    "expected nearest or linear, then clamp_to_edge, repeat or mirror_repeat",
                )?;
                self.samplers
                    .push((identifier(variable, "a sampler variable")?, sampler, span));
            }
            (SAMPLER, _) => bail!("expected a sampler variable, a filter and an edge rule"),
            (SETUP, [function, dimensions @ ..]) => {
                let grid = if dimensions.is_empty() {
                    [1; 3]
                } else {
                    dispatch_grid(dimensions)?
                };
                self.setup
                    .push((identifier(function, "a function")?, grid, span));
            }
            (SETUP, _) => bail!("expected a function, optionally followed by X, Y and Z"),
            (DISPATCH, dimensions) => {
                ensure!(self.dispatch.is_none(), "duplicate @dispatch");
                self.dispatch = Some(dispatch_grid(dimensions)?);
            }
            (METAL_MATH, [setting]) => {
                ensure!(self.metal_math.is_none(), "duplicate @metal_math");
                let name = identifier(setting, "strict or relaxed")?;
                self.metal_math = Some(MetalMath::from_name(&name).with_context(|| {
                    format!("unknown setting `{name}`; expected strict or relaxed")
                })?);
            }
            (METAL_MATH, _) => bail!("expected one setting: strict or relaxed"),
            _ => {}
        }
        Ok(())
    }
}

// Resolve the words once, before expanding the test into workgroup sizes.
fn buffer_data(expr: &ExpressionNode, fixtures: &crate::Fixtures) -> Result<TestBuffer> {
    let WExpression::FunctionCall(call) = expr.node() else {
        bail!("expected array(...) or fixture(set.field)");
    };
    ensure!(
        call.ty.path.is_none() && call.ty.template_args.is_none(),
        "expected array(...) or fixture(set.field)"
    );
    let data: Arc<[u32]> = match call.ty.ident.to_string().as_str() {
        "array" => call
            .arguments
            .iter()
            .map(u32_literal)
            .collect::<Result<Vec<_>>>()?
            .into(),
        "fixture" => {
            let [arg] = call.arguments.as_slice() else {
                bail!("expected fixture(set.field)");
            };
            let WExpression::NamedComponent(field) = arg.node() else {
                bail!("expected fixture(set.field)");
            };
            let set = identifier(&field.base, "a fixture name")?;
            let key = field.component.to_string();
            fixtures
                .get(&set)
                .and_then(|fields| fields.get(&key))
                .with_context(|| format!("unknown fixture `{set}.{key}`"))?
                .clone()
        }
        _ => bail!("expected array(...) or fixture(set.field)"),
    };
    Ok(TestBuffer {
        words: u32::try_from(data.len()).context("buffer exceeds u32 word count")?,
        init: BufferInit::Data(data),
    })
}

// Read one positive size per axis. The shader variables determine later
// whether the GPU needs to support sampling, storage access or both.
fn test_texture(format: &ExpressionNode, size: &[ExpressionNode]) -> Result<TestTexture> {
    let name = identifier(format, "a texture format")?;
    let format = TexelFormat::from_name(&name).with_context(|| {
        format!(
            "unsupported format `{name}`; use one of {}",
            TexelFormat::names()
        )
    })?;
    let size = size
        .iter()
        .map(|axis| {
            let texels = u32_literal(axis).context("texture sizes must be u32 literals")?;
            ensure!(texels != 0, "texture sizes must be positive");
            Ok(texels)
        })
        .collect::<Result<_>>()?;
    Ok(TestTexture {
        format,
        size,
        usage: wgpu::TextureUsages::empty(),
    })
}

// Empty grids would silently skip the test or one of its setup steps.
fn dispatch_grid(args: &[ExpressionNode]) -> Result<[u32; 3]> {
    let [x, y, z] = args else {
        bail!("expected three workgroup counts (X, Y, Z)");
    };
    let count = |arg| {
        let n = u32_literal(arg).context("workgroup counts must be u32 literals")?;
        ensure!(n != 0, "workgroup counts must be positive");
        Ok(n)
    };
    Ok([count(x)?, count(y)?, count(z)?])
}

// Returns the plain name `argument` spells, or an error saying it should be
// `what`.
fn identifier(argument: &ExpressionNode, what: &str) -> Result<String> {
    let WExpression::TypeOrIdentifier(name) = argument.node() else {
        bail!("expected {what}");
    };
    ensure!(
        name.path.is_none() && name.template_args.is_none(),
        "expected {what}, named without a path; import it rather than writing a path"
    );
    Ok(name.ident.to_string())
}

// Reads an unsigned or unsuffixed integer literal, such as 64u, 64, or
// 0xffffffffu. Rejects values outside the u32 range and other expressions,
// including negative numbers and literals with an i suffix.
fn u32_literal(argument: &ExpressionNode) -> Result<u32> {
    match argument.node() {
        WExpression::Literal(LiteralExpression::U32(value)) => Ok(*value),
        WExpression::Literal(LiteralExpression::AbstractInt(value)) => {
            u32::try_from(*value).with_context(|| format!("`{value}` does not fit in a u32"))
        }
        _ => bail!("found `{argument}`; write a literal such as `64u`"),
    }
}

// A shader variable's binding number in group 1 and the resource type it expects.
struct TestBinding {
    binding: u32,
    kind: BindingKind,
}

enum BindingKind {
    // Check each view separately. Its header must fit, and the remaining words must hold
    // whole array elements.
    Storage(StorageLayout),
    Texture(TextureBinding),
    Sampler,
}

// Determine which test attribute can supply this variable, or explain
// why its type is unsupported.
fn binding_kind(module: &naga::Module, variable: &naga::GlobalVariable) -> Result<BindingKind> {
    match module.types[variable.ty].inner {
        naga::TypeInner::Image {
            dim,
            arrayed,
            class,
        } => TextureBinding::new(dim, arrayed, class)
            .map(BindingKind::Texture)
            .map_err(anyhow::Error::msg),
        naga::TypeInner::Sampler { comparison: false } => Ok(BindingKind::Sampler),
        _ => storage_layout(module, variable)
            .map(BindingKind::Storage)
            .context(
                "test bindings must be storage buffers of runtime-sized arrays with a whole-word \
                 stride, structs that end in such an array, textures or samplers without \
                 comparison",
            ),
    }
}

// Sizes in 32-bit words for a storage array or a struct ending in one.
#[derive(Clone, Copy)]
struct StorageLayout {
    // Words before the first element, including padding. Zero for a bare array.
    header: u32,
    // Words per array element, including padding between elements.
    element: u32,
    // Minimum binding size in words. Include the header, one element and any padding at the
    // end of the struct.
    least: u32,
}

impl StorageLayout {
    fn fits(self, words: u32) -> bool {
        words >= self.least && (words - self.header).is_multiple_of(self.element)
    }
}

fn storage_layout(module: &naga::Module, variable: &naga::GlobalVariable) -> Option<StorageLayout> {
    if !matches!(variable.space, naga::AddressSpace::Storage { .. }) {
        return None;
    }

    // Look for a runtime-sized array either on its own or in the last field of a struct.
    let (array, header, span) = match &module.types[variable.ty].inner {
        naga::TypeInner::Struct { members, span } => {
            let last = members.last()?;
            (last.ty, last.offset, *span)
        }
        _ => (variable.ty, 0, 0),
    };
    let naga::TypeInner::Array {
        stride,
        size: naga::ArraySize::Dynamic,
        ..
    } = module.types[array].inner
    else {
        return None;
    };

    // Naga gives byte offsets and strides including padding. Buffer fills and views use
    // 32-bit words, so both the array offset and stride must be whole words.
    (stride > 0 && stride.is_multiple_of(4) && header.is_multiple_of(4)).then_some(StorageLayout {
        header: header / 4,
        element: stride / 4,
        least: span.max(header + stride).div_ceil(4),
    })
}

// One `@pipeline_override(target, value)` attribute, before its target is
// resolved against the linked module.
struct Assignment {
    // Linked name of the override, as the attribute's first argument names it.
    target: String,
    // Literal value, checked against the override's type once it is resolved.
    value: ExpressionNode,
    // Byte span of the original @pipeline_override attribute, used to point
    // errors at the assignment that caused them.
    span: Span,
}

// Splits `@pipeline_override` arguments into the target's name and its value.
// The target must be a plain identifier and the value a scalar literal.
fn assignment_arguments(arguments: &[ExpressionNode]) -> Result<(String, ExpressionNode)> {
    let [target, value] = arguments else {
        bail!("expected two arguments: an override name and a literal value");
    };
    let WExpression::TypeOrIdentifier(name) = target.node() else {
        bail!("the first argument must name a pipeline override");
    };
    ensure!(
        name.path.is_none() && name.template_args.is_none(),
        "the first argument must name a pipeline override; import it rather than writing a path"
    );
    expectation::check_literal(value)?;
    Ok((name.ident.to_string(), value.clone()))
}

// Returns the pipeline key and numeric value for `assignment`. The target must
// be an override declared in `module`; the value must fit the override's type.
fn resolve_assignment(module: &naga::Module, assignment: &Assignment) -> Result<(String, f64)> {
    let target = pipeline_override(module, &assignment.target).with_context(|| {
        format!(
            "`{}` is not a pipeline override in the linked module",
            assignment.target
        )
    })?;
    let value = expectation::expected(
        &module.types,
        &module.types[target.ty].inner,
        &assignment.value,
    )?;
    let [value] = value.components.as_slice() else {
        bail!("pipeline overrides must have a scalar type");
    };
    Ok((target.key, pipeline_number(*value)))
}

// An override's declared type and the key used to set its GPU pipeline value.
// The key is its numeric @id, if present, or its name after linking.
struct PipelineOverride {
    key: String,
    ty: naga::Handle<naga::Type>,
}

// Looks up an override by its name after linking and returns its pipeline key and type.
fn pipeline_override(module: &naga::Module, linked: &str) -> Option<PipelineOverride> {
    let (_, target) = module
        .overrides
        .iter()
        .find(|(_, o)| o.name.as_deref() == Some(linked))?;
    Some(PipelineOverride {
        key: target
            .id
            .map_or_else(|| linked.to_owned(), |id| id.to_string()),
        ty: target.ty,
    })
}

// Converts a scalar to the numeric format used by GPU pipeline settings.
// Booleans become 0 for false and 1 for true.
fn pipeline_number(value: ScalarValue) -> f64 {
    match value {
        ScalarValue::Bool(v) => f64::from(u8::from(v)),
        ScalarValue::I32(v) => f64::from(v),
        ScalarValue::U32(v) => f64::from(v),
        ScalarValue::F32(v) => f64::from(v),
    }
}

// Result of matching one configured reference against a test module and its imports.
enum Resolution {
    // The override can be set in the compiled shader using `key`.
    // `zero` is a zero value of the required type, so a configured value must be
    // the same `ScalarValue` variant; `ty` names that type in error messages.
    Applied {
        key: String,
        zero: ScalarValue,
        ty: String,
    },
    // The declaration exists, but is unused and absent from the combined shader.
    Unused,
    // No matching declaration was found; records why the match failed.
    Unresolved(UnresolvedReason),
}

// Finds the declaration named by `reference` in the test module or its imports,
// then checks whether it remains in the combined shader. Returns an error if
// a remaining override has an unsupported type.
fn resolve_override(
    linked: &Linked,
    module: &naga::Module,
    reference: &OverrideRef,
) -> Result<Resolution> {
    let Some(declared) = linked
        .overrides
        .iter()
        .find(|o| o.module == reference.module && o.name == reference.name)
    else {
        return Ok(Resolution::Unresolved(
            if linked.modules.contains(&reference.module) {
                UnresolvedReason::NoSuchOverride
            } else {
                UnresolvedReason::ModuleNotImported
            },
        ));
    };
    let Some(target) = pipeline_override(module, &declared.linked) else {
        return Ok(Resolution::Unused);
    };
    let (_, zero, ty) = expectation::shape(&module.types, &module.types[target.ty].inner)
        .with_context(|| format!("override `{reference}` has an unsupported type"))?;
    Ok(Resolution::Applied {
        key: target.key,
        zero,
        ty,
    })
}

// Builds pipeline settings for overrides present in this shader, using the
// previously resolved references. Skips unused and unmatched references.
// Rejects explicit values of the wrong type and lane counts that cannot be
// represented by the declared numeric type.
fn configured_constants(
    config: &Configuration,
    resolved: &[(OverrideRef, Resolution)],
) -> Result<Vec<(String, f64)>> {
    let applied = |reference: &OverrideRef| {
        resolved
            .iter()
            .find_map(|(seen, resolution)| match resolution {
                Resolution::Applied { key, zero, ty } if seen == reference => {
                    Some((key, *zero, ty))
                }
                _ => None,
            })
    };
    let mut constants = Vec::new();
    for (reference, value) in &config.overrides {
        let Some((key, zero, ty)) = applied(reference) else {
            continue;
        };
        ensure!(
            std::mem::discriminant(&zero) == std::mem::discriminant(value),
            "configuration `{}` sets override `{reference}` to {value}, but it is declared as {ty}",
            config.name
        );
        constants.push((key.clone(), pipeline_number(*value)));
    }
    for reference in &config.size_overrides {
        let Some((key, zero, ty)) = applied(reference) else {
            continue;
        };
        let size = config.workgroup_size;
        let value = match zero {
            ScalarValue::U32(_) => ScalarValue::U32(size),
            ScalarValue::I32(_) => ScalarValue::I32(i32::try_from(size).with_context(|| {
                format!("workgroup size {size} does not fit override `{reference}`")
            })?),
            ScalarValue::F32(_) => {
                let value = size as f32;
                ensure!(
                    f64::from(value) == f64::from(size),
                    "workgroup size {size} does not fit override `{reference}`"
                );
                ScalarValue::F32(value)
            }
            ScalarValue::Bool(_) => bail!(
                "configuration `{}` cannot set override `{reference}` to its workgroup size: it is declared as {ty}",
                config.name
            ),
        };
        constants.push((key.clone(), pipeline_number(value)));
    }
    Ok(constants)
}

enum Argument {
    Lane,
    Context {
        ty: String,
        lane: String,
        group: Option<String>,
    },
    Builtin(&'static str),
}

// Accept entry-point input structs without depending on a particular library's
// context name or module path.
fn context_argument(ty: &naga::Type, seen: &mut HashSet<naga::BuiltIn>) -> Result<Argument> {
    let naga::TypeInner::Struct { members, .. } = &ty.inner else {
        bail!("expected a builtin context struct");
    };
    let mut lane = None;
    let mut group = None;
    for member in members {
        let Some(naga::Binding::BuiltIn(builtin)) = member.binding else {
            bail!("every context member must have a builtin attribute");
        };
        ensure!(seen.insert(builtin), "duplicate builtin input {builtin:?}");
        match builtin {
            naga::BuiltIn::LocalInvocationIndex => lane = member.name.clone(),
            naga::BuiltIn::WorkGroupId => group = member.name.clone(),
            _ => {}
        }
    }
    Ok(Argument::Context {
        group,
        ty: ty.name.clone().context("context must have a type name")?,
        lane: lane.context("context requires a local_invocation_index member")?,
    })
}

// Forward directly bound inputs alongside an optional lane or context.
fn arguments(module: &naga::Module, function: &naga::Function) -> Result<Vec<Argument>> {
    use naga::{Binding::BuiltIn, BuiltIn as B, TypeInner};
    let mut inputs = Vec::new();
    let mut seen = HashSet::new();
    for arg in &function.arguments {
        let ty = &module.types[arg.ty].inner;
        let builtin = match arg.binding {
            Some(BuiltIn(b)) => b,
            None if *ty == TypeInner::Scalar(naga::Scalar::U32) => B::LocalInvocationIndex,
            None if matches!(ty, TypeInner::Struct { .. }) => {
                inputs.push(
                    context_argument(&module.types[arg.ty], &mut seen)
                        .context("invalid test context")?,
                );
                continue;
            }
            _ => bail!("expected a u32 lane, a builtin context struct or a dispatch builtin"),
        };
        ensure!(seen.insert(builtin), "duplicate builtin input {builtin:?}");
        inputs.push(match builtin {
            B::LocalInvocationIndex => Argument::Lane,
            B::WorkGroupId => Argument::Builtin("workgroup_id"),
            B::NumWorkGroups => Argument::Builtin("num_workgroups"),
            B::GlobalInvocationId => Argument::Builtin("global_invocation_id"),
            B::LocalInvocationId => Argument::Builtin("local_invocation_id"),
            _ => bail!("unsupported dispatch builtin {builtin:?}"),
        });
    }
    Ok(inputs)
}

// Resources matched to the shader variables for one test.
#[derive(Default)]
struct Assigned {
    // Indices follow declaration order within each resource type.
    buffers: Vec<TestBuffer>,
    textures: Vec<TestTexture>,
    samplers: Vec<TestSampler>,
    // Views have distinct binding numbers but share a resource index.
    bindings: BTreeMap<u32, Resource>,
}

// Match the names in test attributes to shader variables and check that
// each binding gets at most one compatible resource. Report errors at the
// attribute that caused them. GPU allocation happens when the test runs.
fn assign_resources(
    declared: &Resources,
    variables: &BTreeMap<String, TestBinding>,
    fail: impl Fn(Span, String) -> anyhow::Error,
) -> Result<Assigned> {
    let (buffers, mut assigned) = assign_buffers(declared, variables, &fail)?;
    let textures = assign_textures(declared, variables, &mut assigned, &fail)?;

    // Samplers with identical settings still get separate bindings.
    let mut samplers = Vec::new();
    for (variable, sampler, span) in &declared.samplers {
        let binding = match variables.get(variable) {
            Some(TestBinding {
                binding,
                kind: BindingKind::Sampler,
            }) => *binding,
            _ => {
                return Err(fail(
                    *span,
                    format!("`{variable}` is not a @group({TEST_GROUP}) sampler variable"),
                ));
            }
        };
        if assigned
            .insert(binding, Resource::Sampler(samplers.len()))
            .is_some()
        {
            return Err(fail(
                *span,
                format!("`{variable}` is given a sampler twice"),
            ));
        }
        samplers.push(*sampler);
    }
    Ok(Assigned {
        buffers,
        textures,
        samplers,
        bindings: assigned,
    })
}

// Match textures and views to their bindings and collect all the GPU
// usage flags needed to create each texture.
fn assign_textures(
    declared: &Resources,
    variables: &BTreeMap<String, TestBinding>,
    assigned: &mut BTreeMap<u32, Resource>,
    fail: &impl Fn(Span, String) -> anyhow::Error,
) -> Result<Vec<TestTexture>> {
    let mut textures: Vec<TestTexture> = Vec::new();

    // Apply the same type checks to the original variable and each view.
    let mut bind = |textures: &mut [TestTexture], variable: &str, index: usize, span: Span| {
        let Some(TestBinding {
            binding,
            kind: BindingKind::Texture(kind),
        }) = variables.get(variable)
        else {
            return Err(fail(
                span,
                format!("`{variable}` is not a @group({TEST_GROUP}) texture variable"),
            ));
        };
        let texture = &mut textures[index];
        texture.usage |= kind
            .accept(texture)
            .map_err(|reason| fail(span, format!("`{variable}` {reason}")))?;
        if assigned
            .insert(*binding, Resource::Texture(index))
            .is_some()
        {
            return Err(fail(span, format!("`{variable}` is given a texture twice")));
        }
        Ok(())
    };

    // Resolve all `@texture` declarations first so views can refer to later declarations.
    for (variable, texture, span) in &declared.textures {
        textures.push(texture.clone());
        let index = textures.len() - 1;
        bind(&mut textures, variable, index, *span)?;
    }

    // Reuse the original texture's index so both variables see the same data.
    for (view, variable, span) in &declared.texture_views {
        let source = declared
            .textures
            .iter()
            .position(|(name, ..)| name == variable)
            .ok_or_else(|| {
                fail(
                    *span,
                    format!(
                        "@{TEXTURE_VIEW}({view}, {variable}): `{variable}` has no @{TEXTURE} in this test"
                    ),
                )
            })?;
        bind(&mut textures, view, source, *span)?;
    }
    Ok(textures)
}

// Match storage variables to buffers and check that each array fits
// without a partial element at the end.
fn assign_buffers(
    declared: &Resources,
    variables: &BTreeMap<String, TestBinding>,
    fail: &impl Fn(Span, String) -> anyhow::Error,
) -> Result<(Vec<TestBuffer>, BTreeMap<u32, Resource>)> {
    let binding_of = |variable: &str, words: u32, span: Span| {
        let Some(TestBinding {
            binding,
            kind: BindingKind::Storage(layout),
        }) = variables.get(variable)
        else {
            return Err(fail(
                span,
                format!("`{variable}` is not a @group({TEST_GROUP}) storage variable"),
            ));
        };
        if !layout.fits(words) {
            let StorageLayout {
                header,
                element,
                least,
            } = *layout;
            let needed = match header {
                0 => format!("a multiple of {element} words"),
                _ => format!("{header} words plus a multiple of {element}, and at least {least}"),
            };
            return Err(fail(
                span,
                format!("`{variable}` needs {needed}, got {words}"),
            ));
        }
        Ok(*binding)
    };

    // Assign each `@buffer` its own index before resolving views.
    let mut buffers = Vec::new();
    let mut assigned = BTreeMap::new();
    for (variable, buffer, span) in &declared.buffers {
        if buffer.words == 0 {
            return Err(fail(
                *span,
                format!("@{BUFFER}({variable}) needs at least one word"),
            ));
        }
        if assigned
            .insert(
                binding_of(variable, buffer.words, *span)?,
                Resource::Buffer(buffers.len()),
            )
            .is_some()
        {
            return Err(fail(*span, format!("`{variable}` is given a buffer twice")));
        }
        buffers.push(buffer.clone());
    }

    // Check the shared buffer's size against the view's element type too.
    for (view, variable, span) in &declared.views {
        let source = declared
            .buffers
            .iter()
            .position(|(name, ..)| name == variable)
            .ok_or_else(|| {
                fail(
                    *span,
                    format!(
                        "@{BUFFER_VIEW}({view}, {variable}): `{variable}` has no @{BUFFER} in this test"
                    ),
                )
            })?;
        if assigned
            .insert(
                binding_of(view, buffers[source].words, *span)?,
                Resource::Buffer(source),
            )
            .is_some()
        {
            return Err(fail(*span, format!("`{view}` is given a buffer twice")));
        }
    }
    Ok((buffers, assigned))
}

// Validate the setup function and determine its entry-point inputs.
// It must be declared in the test module itself, not be a test, and return
// nothing.
fn setup_function(
    module: &naga::Module,
    roots: &BTreeMap<String, std::ops::Range<usize>>,
    name: &str,
) -> Result<Vec<Argument>> {
    ensure!(
        roots.contains_key(name),
        "`{name}` is not a function declared in this test module"
    );
    ensure!(
        !name.starts_with("test_"),
        "`{name}` is a test; setup functions must not start with `test_`"
    );
    let (_, function) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(name))
        .with_context(|| format!("`{name}` is not in the linked module"))?;
    ensure!(
        function.result.is_none(),
        "setup functions must not return a value"
    );
    arguments(module, function)
}

// Planned tests or a compilation error for one module, plus override lookup results.
// When lookup completes, `overrides` is `Some` even if a later step fails.
// Each entry contains `None` for a matched declaration (used or unused), or
// the reason it did not match. The outer `None` means lookup did not complete.
struct ModuleOutcome {
    overrides: Option<Vec<(OverrideRef, Option<UnresolvedReason>)>>,
    result: Result<Vec<PlannedTest>>,
}

// A parsed test module with its test attributes stored separately and its
// configured override references resolved.
struct Annotated {
    linked: LinkedSource,
    module: naga::Module,
    expectations: BTreeMap<String, (ExpressionNode, Span)>,
    assignments: BTreeMap<String, Vec<Assignment>>,
    resources: BTreeMap<String, Resources>,
    resolved: Vec<(OverrideRef, Resolution)>,
}

// Prepare tests from a module already resolved with this mode's feature flags.
// Keep completed override lookups even if planning fails, so the final error
// can also identify unmatched references. No enabled tests yields an empty list.
fn compile_module(
    mut linked_module: Linked,
    module_name: &str,
    options: &CompileOptions,
    mode: &Mode,
) -> ModuleOutcome {
    let annotated = match annotate(&mut linked_module, options) {
        Ok(annotated) => annotated,
        Err(error) => {
            return ModuleOutcome {
                overrides: None,
                result: Err(error),
            };
        }
    };
    let overrides = annotated
        .resolved
        .iter()
        .map(|(reference, resolution)| {
            let unresolved = match resolution {
                Resolution::Unresolved(reason) => Some(*reason),
                Resolution::Applied { .. } | Resolution::Unused => None,
            };
            (reference.clone(), unresolved)
        })
        .collect();
    ModuleOutcome {
        overrides: Some(overrides),
        result: plan_module(&linked_module, annotated, module_name, options, mode),
    }
}

// Extracts test attributes before parsing the shader, then resolves configured
// override references against the module and its imports.
fn annotate(linked_module: &mut Linked, options: &CompileOptions) -> Result<Annotated> {
    let syntax = &mut linked_module.syntax;
    let roots = &linked_module.roots;
    let sources = &linked_module.sources;
    let mut expectations: BTreeMap<String, (ExpressionNode, Span)> = BTreeMap::new();
    let mut assignments: BTreeMap<String, Vec<Assignment>> = BTreeMap::new();
    let mut resources: BTreeMap<String, Resources> = BTreeMap::new();
    for declaration in &mut syntax.global_declarations {
        if let GlobalDeclaration::Function(function) = declaration.node_mut() {
            let name = function.ident.to_string();
            // The main module retains original names; imported functions are mangled.
            for attr in &function.attributes {
                let Attribute::Custom(custom) = attr.node() else {
                    continue;
                };
                let attribute = custom.name.as_str();
                if !TEST_ATTRIBUTES.contains(&attribute) {
                    continue;
                }
                // In this module, test attributes are allowed only on `test_` functions.
                // Imported helpers can also carry these attributes; read and remove
                // them without treating the helpers as tests of this module.
                ensure!(
                    !roots.contains_key(&name) || name.starts_with("test_"),
                    "{name}: @{attribute} is only allowed on test_ functions"
                );
                let span = attr.span();
                let args = custom.arguments.as_deref().unwrap_or_default();
                match attribute {
                    "expects" => {
                        if args.len() != 1 {
                            return Err(sources.attribute_error(
                                &name,
                                span,
                                "@expects requires exactly one expression".into(),
                            ));
                        }
                        if expectations
                            .insert(name.clone(), (args[0].clone(), span))
                            .is_some()
                        {
                            return Err(sources.attribute_error(
                                &name,
                                span,
                                "duplicate @expects".into(),
                            ));
                        }
                    }
                    PIPELINE_OVERRIDE => {
                        let (target, value) = assignment_arguments(args).map_err(|error| {
                            sources.attribute_error(
                                &name,
                                span,
                                format!("@{PIPELINE_OVERRIDE}: {error:#}"),
                            )
                        })?;
                        let assigned = assignments.entry(name.clone()).or_default();
                        if assigned.iter().any(|a| a.target == target) {
                            return Err(sources.attribute_error(
                                &name,
                                span,
                                format!("@{PIPELINE_OVERRIDE} sets `{target}` a second time"),
                            ));
                        }
                        assigned.push(Assignment {
                            target,
                            value,
                            span,
                        });
                    }
                    BUFFER | BUFFER_VIEW | TEXTURE | TEXTURE_VIEW | SAMPLER | SETUP | DISPATCH
                    | METAL_MATH => {
                        resources
                            .entry(name.clone())
                            .or_default()
                            .record(attribute, args, span, &options.fixtures)
                            .map_err(|error| {
                                sources.attribute_error(
                                    &name,
                                    span,
                                    format!("@{attribute}: {error:#}"),
                                )
                            })?;
                    }
                    _ => {}
                }
            }
            function.attributes.retain(|a| {
                !matches!(a.node(), Attribute::Custom(c) if TEST_ATTRIBUTES.contains(&c.name.as_str()))
            });
        }
    }
    let linked = LinkedSource::new(syntax);
    let module = parse_mapped(
        &linked.text,
        &SourceMapping {
            linked: &linked,
            sources,
            roots,
            harness: None,
        },
    )?;

    // Keep the bindings in the parsed signatures for harness generation.
    // Only the generated entry points can carry them in the final WGSL.
    // A setup function can remain linked when its test is disabled by @if.
    let mut stripped = false;
    for declaration in &mut syntax.global_declarations {
        if let GlobalDeclaration::Function(f) = declaration.node_mut() {
            for param in &mut f.parameters {
                param.attributes.retain(|attr| {
                    let builtin = matches!(attr.node(), Attribute::Builtin(_));
                    stripped |= builtin;
                    !builtin
                });
            }
        }
    }
    let linked = if stripped {
        LinkedSource::new(syntax)
    } else {
        linked
    };

    // Look up each distinct configured reference once for this test module.
    let mut resolved: Vec<(OverrideRef, Resolution)> = Vec::new();
    for reference in std::iter::once(&options.invocation)
        .chain(&options.workgroups)
        .flat_map(configured_overrides)
    {
        if resolved.iter().all(|(seen, _)| seen != reference) {
            let resolution = resolve_override(linked_module, &module, reference)?;
            resolved.push((reference.clone(), resolution));
        }
    }
    Ok(Annotated {
        linked,
        module,
        expectations,
        assignments,
        resources,
        resolved,
    })
}

// Discover enabled tests and prepare each for its applicable configurations,
// validating the generated shader with this mode's subgroup setting. Return
// an empty list if the module declares no enabled tests.
fn plan_module(
    linked_module: &Linked,
    annotated: Annotated,
    module_name: &str,
    options: &CompileOptions,
    mode: &Mode,
) -> Result<Vec<PlannedTest>> {
    let Annotated {
        linked,
        module,
        expectations,
        assignments,
        resources,
        resolved,
    } = annotated;
    let roots = &linked_module.roots;
    let sources = &linked_module.sources;

    // Each group 1 variable needs a unique binding number. Tests can still
    // share data between bindings with `@buffer_view` or `@texture_view`.
    let mut variables = BTreeMap::new();
    let mut bindings = BTreeSet::new();
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = &variable.binding else {
            continue;
        };
        let name = variable.name.clone().unwrap_or_default();
        ensure!(
            binding.group == TEST_GROUP,
            "`{name}`: test variables must use @group({TEST_GROUP}); group {} belongs to the test harness",
            binding.group
        );
        let kind = binding_kind(&module, variable)
            .map_err(|error| anyhow::anyhow!("`{name}`: {error}"))?;
        ensure!(
            bindings.insert(binding.binding),
            "`{name}`: @binding({}) is used twice; give each view its own binding and use @{BUFFER_VIEW} or @{TEXTURE_VIEW}",
            binding.binding
        );
        variables.insert(
            name,
            TestBinding {
                binding: binding.binding,
                kind,
            },
        );
    }
    ensure!(
        module.entry_points.is_empty(),
        "test modules cannot declare shader entry points"
    );
    let mut cases = Vec::new();
    for (_, function) in module.functions.iter() {
        let Some(name) = function
            .name
            .as_deref()
            .filter(|n| n.starts_with("test_") && roots.contains_key(*n))
        else {
            continue;
        };
        // Report an invalid signature or missing `@expects` at the test declaration.
        let test_error = |message: String| test_error(sources, roots, name, message);
        let arguments = arguments(&module, function)
            .map_err(|error| test_error(format!("{name}: invalid test signature: {error:#}")))?;
        let result = function
            .result
            .as_ref()
            .ok_or_else(|| test_error(format!("{name}: test functions must return a result")))?;
        let ty = &module.types[result.ty].inner;
        expectation::shape(&module.types, ty).map_err(|error| {
            test_error(format!("{name}: unsupported test return type: {error:#}"))
        })?;
        let (expression, expects_span) = expectations
            .get(name)
            .ok_or_else(|| test_error(format!("{name}: test functions require @expects(...)")))?;
        let expected = expectation::expected(&module.types, ty, expression).map_err(|error| {
            sources.attribute_error(
                name,
                *expects_span,
                format!("@expects: invalid expectation: {error:#}"),
            )
        })?;
        let overrides = assignments
            .get(name)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|assignment| {
                resolve_assignment(&module, assignment).map_err(|error| {
                    sources.attribute_error(
                        name,
                        assignment.span,
                        format!("@{PIPELINE_OVERRIDE}: {error:#}"),
                    )
                })
            })
            .collect::<Result<_>>()?;
        let empty = Resources::default();
        let declared = resources.get(name).unwrap_or(&empty);
        let assigned = assign_resources(declared, &variables, |span, message| {
            sources.attribute_error(name, span, format!("invalid test resources: {message}"))
        })?;
        let setup = declared
            .setup
            .iter()
            .map(|(setup, dispatch, span)| {
                setup_function(&module, roots, setup)
                    .map(|arguments| Setup {
                        function: setup.clone(),
                        arguments,
                        dispatch: *dispatch,
                    })
                    .map_err(|error| {
                        sources.attribute_error(
                            name,
                            *span,
                            format!("invalid @{SETUP}({setup}): {error:#}"),
                        )
                    })
            })
            .collect::<Result<_>>()?;
        cases.push(Case {
            name: name.into(),
            arguments,
            dispatch: declared.dispatch.unwrap_or([1; 3]),
            expected,
            overrides,
            assigned,
            setup,
            metal_math: declared.metal_math,
        });
    }
    if cases.is_empty() {
        return Ok(Vec::new());
    }
    ensure!(
        !options.workgroups.is_empty() || cases.iter().all(|c| c.arguments.is_empty()),
        "workgroup tests require at least one configuration"
    );
    // Build and validate a single shader shared by this module's tests and
    // configurations. Workgroup sizes are supplied later as override values.
    let harness = harness(&cases, &linked.text);
    let wgsl: Arc<str> = format!("{}\n{}", linked.text, harness.source).into();
    let mapping = SourceMapping {
        linked: &linked,
        sources,
        roots,
        harness: Some(&harness),
    };
    let module = parse_mapped(&wgsl, &mapping)?;
    let info = validate_mapped(&module, &wgsl, mode.enable_subgroups, &mapping)?;

    let mut tests = Vec::new();
    for (takes_lane, config) in std::iter::once((false, &options.invocation))
        .chain(options.workgroups.iter().map(|c| (true, c)))
    {
        let selected: Vec<_> = cases
            .iter()
            .zip(&harness.tests)
            .filter(|(c, _)| c.arguments.is_empty() != takes_lane)
            .collect();
        if selected.is_empty() {
            continue;
        }
        let constants = configured_constants(config, &resolved)?;
        let lanes_key = takes_lane.then(|| harness.lanes.clone());
        for (case, entry) in selected {
            // Add the test's own override values to the configuration's.
            let mut test_constants = constants.clone();
            let test_error = |message: String| test_error(sources, roots, &case.name, message);
            for (key, value) in &case.overrides {
                if constants.iter().any(|(set, _)| set == key) {
                    return Err(test_error(format!(
                        "{}: @{PIPELINE_OVERRIDE} sets `{key}`, which configuration `{}` already sets",
                        case.name, config.name
                    )));
                }
                test_constants.push((key.clone(), *value));
            }
            let mut values: naga::back::PipelineConstants =
                test_constants.iter().cloned().collect();
            if let Some(key) = &lanes_key {
                values.insert(key.clone(), f64::from(config.workgroup_size));
            }
            let specializing = |error: anyhow::Error| {
                test_error(format!(
                    "specializing {module_name}::{} [{}]: {error:#}",
                    case.name, config.name
                ))
            };

            // Specialize the test's entry point and each setup step's. Each
            // runs as its own dispatch, so the largest workgroup storage
            // any of them uses is what the device must allow.
            let (bindings, mut workgroup_storage_bytes) =
                specialize(&module, &info, &entry.entry_point, &values, &case.assigned)
                    .map_err(specializing)?;
            let mut setup = Vec::new();
            for (step, step_entry_point) in case.setup.iter().zip(&entry.setup) {
                let function = &step.function;
                let (step_bindings, bytes) =
                    specialize(&module, &info, step_entry_point, &values, &case.assigned).map_err(
                        |error| specializing(error.context(format!("setup function `{function}`"))),
                    )?;
                workgroup_storage_bytes = workgroup_storage_bytes.max(bytes);
                setup.push(Step {
                    dispatch: step.dispatch,
                    entry_point: step_entry_point.clone(),
                    bindings: step_bindings,
                });
            }
            // The generated shader indexes individual result words with u32.
            let result_words = case
                .dispatch
                .into_iter()
                .chain([config.workgroup_size, case.expected.components.len() as u32])
                .try_fold(1u32, u32::checked_mul)
                .ok_or_else(|| {
                    test_error(format!(
                        "{} [{}]: dispatch results exceed u32 indexing",
                        case.name, config.name
                    ))
                })?;
            tests.push(PlannedTest {
                dispatch: case.dispatch,
                result_words,
                id: TestId {
                    module: module_name.into(),
                    function: case.name.clone(),
                    configuration: config.name.clone(),
                },
                source_range: roots[&case.name].clone(),
                workgroup_size: config.workgroup_size,
                required: config.required,
                workgroup_storage_bytes,
                enable_subgroups: mode.enable_subgroups,
                metal_math: case.metal_math,
                expected: case.expected.clone(),
                wgsl: wgsl.clone(),
                entry_point: entry.entry_point.clone(),
                constants: test_constants,
                lanes_key: lanes_key.clone(),
                buffers: case.assigned.buffers.clone(),
                textures: case.assigned.textures.clone(),
                samplers: case.assigned.samplers.clone(),
                setup,
                bindings,
            });
        }
    }
    Ok(tests)
}

// Apply the overrides for one entry point, then return its group 1 bindings
// and workgroup memory requirement in bytes. Check for missing overrides,
// missing resources, conflicting views and unsupported sampler formats.
fn specialize(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    entry_point: &str,
    values: &naga::back::PipelineConstants,
    assigned: &Assigned,
) -> Result<(Vec<(u32, Resource)>, u64)> {
    let (specialized, specialized_info) = naga::back::pipeline_constants::process_overrides(
        module,
        info,
        Some((naga::ShaderStage::Compute, entry_point)),
        values,
    )
    .map_err(|error| match error {
        naga::back::pipeline_constants::PipelineConstantError::MissingValue(id) => {
            anyhow::anyhow!(
                "pipeline override `{id}` has no value; give the test a \
                 @{PIPELINE_OVERRIDE}(NAME, value) attribute naming it"
            )
        }
        other => other.into(),
    })?;
    let entry_index = specialized
        .entry_points
        .iter()
        .position(|entry| entry.name == entry_point)
        .context("missing specialized entry point")?;
    let usage = specialized_info.get_entry_point(entry_index);
    let used = || {
        specialized
            .global_variables
            .iter()
            .filter(|(handle, _)| !usage[*handle].is_empty())
    };

    // Check only the bindings used in this dispatch. A buffer can change from
    // read-write to read-only between steps. A writable texture can likewise
    // be sampled through another view in a later step.
    let mut bindings = Vec::new();
    let mut seen: BTreeMap<Resource, (bool, &str)> = BTreeMap::new();
    for (_, variable) in used() {
        let Some(binding) = variable.binding.as_ref().filter(|b| b.group == TEST_GROUP) else {
            continue;
        };
        let name = variable.name.as_deref().unwrap_or_default();
        let inner = &specialized.types[variable.ty].inner;
        let resource = *assigned.bindings.get(&binding.binding).with_context(|| {
            let attributes = match inner {
                naga::TypeInner::Image { .. } => format!("@{TEXTURE} or @{TEXTURE_VIEW}"),
                naga::TypeInner::Sampler { .. } => format!("@{SAMPLER}"),
                _ => format!("@{BUFFER} or @{BUFFER_VIEW}"),
            };
            format!("uses `{name}`, but the test gives it no {attributes}")
        })?;
        let access = match (variable.space, inner) {
            (naga::AddressSpace::Storage { access }, _) => access,
            (_, naga::TypeInner::Image { class, .. }) => texture::access(*class),
            _ => naga::StorageAccess::LOAD,
        };
        let writable = access.contains(naga::StorageAccess::STORE);
        if let Some((other_writable, other)) = seen.insert(resource, (writable, name)) {
            ensure!(
                matches!(resource, Resource::Texture(_)) || other_writable == writable,
                "uses one buffer through both `{other}` and `{name}`, one read-write and one \
                 read-only, which WebGPU does not allow in one dispatch; use them in separate steps"
            );
            ensure!(
                !matches!(resource, Resource::Texture(_)) || !(other_writable || writable),
                "uses one texture through both `{other}` and `{name}` while writing it, which \
                 WebGPU does not allow in one dispatch; use them in separate steps"
            );
        }
        bindings.push((binding.binding, resource));
    }

    // Even a nearest sampler requires a filterable format in niffer.
    // A direct `textureLoad` needs no sampler.
    for key in &usage.sampling_set {
        let variable = &specialized.global_variables[key.image];
        let Some(Resource::Texture(index)) = variable
            .binding
            .as_ref()
            .and_then(|binding| assigned.bindings.get(&binding.binding))
        else {
            continue;
        };
        let format = assigned.textures[*index].format;
        ensure!(
            format.is_filterable(),
            "samples `{}`, but core WebGPU cannot use {} with a sampler; read it with textureLoad",
            variable.name.as_deref().unwrap_or_default(),
            format.name
        );
    }

    // WebGPU accounts for each workgroup variable rounded up to 16 bytes.
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(specialized.to_ctx())?;
    let workgroup_storage_bytes = used()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| u64::from(layouter[variable.ty].size).div_ceil(16) * 16)
        .sum();
    Ok((bindings, workgroup_storage_bytes))
}

// Choose a prefix absent from the linked source to avoid collisions with user
// declarations, including parameters and local variables.
fn prefix(linked: &str) -> String {
    let mut prefix = "niffer_test_harness_".to_owned();
    while linked.contains(&prefix) {
        prefix.push('x');
    }
    prefix
}

// Bind each input once, including implicit inputs used only for result indexing.
// Within each workgroup, consecutive lanes occupy consecutive result records.
fn entry_parameters(
    inputs: &[Argument],
    p: &str,
    results: Option<([u32; 3], &str)>,
) -> (String, String, String) {
    let mut params = Vec::new();
    let mut args = Vec::new();
    let mut lane = None;
    let mut group = None;
    for input in inputs {
        let name = match input {
            Argument::Context {
                ty,
                lane: index,
                group: id,
            } => {
                let name = format!("{p}ctx");
                params.push(format!("{name}: {ty}"));
                lane = Some(format!("{name}.{index}"));
                if let Some(id) = id {
                    group = Some(format!("{name}.{id}"));
                }
                name
            }
            Argument::Lane => {
                let name = format!("{p}lane");
                params.push(format!("@builtin(local_invocation_index) {name}: u32"));
                lane = Some(name.clone());
                name
            }
            Argument::Builtin(builtin) => {
                let name = format!("{p}{builtin}");
                params.push(format!("@builtin({builtin}) {name}: vec3u"));
                if *builtin == "workgroup_id" {
                    group = Some(name.clone());
                }
                name
            }
        };
        args.push(name);
    }
    let Some((dispatch, size)) = results else {
        return (params.join(", "), args.join(", "), String::new());
    };
    let mut index = lane.unwrap_or_else(|| {
        params.push(format!("@builtin(local_invocation_index) {p}lane: u32"));
        format!("{p}lane")
    });
    if dispatch != [1; 3] {
        let id = group.unwrap_or_else(|| {
            params.push(format!("@builtin(workgroup_id) {p}group: vec3u"));
            format!("{p}group")
        });
        let [x, y, _] = dispatch;
        index = format!("(({id}.x + {x}u * ({id}.y + {y}u * {id}.z)) * {size} + {index})");
    }
    (params.join(", "), args.join(", "), index)
}

// Generated WGSL entry points for running tests and recording their results.
struct Harness {
    // Test code to append to the combined shader.
    source: String,
    // Generated override name for the number of GPU lanes in a workgroup.
    lanes: String,
    // Test and setup entry points, in the same order as the input cases.
    tests: Vec<HarnessEntry>,
}

// Generated entry points for one test and its setup steps.
struct HarnessEntry {
    // Test function name in the combined shader.
    test: String,
    // Name of the entry point that calls the test and stores its result.
    entry_point: String,
    // Names of setup entry points, in execution order.
    setup: Vec<String>,
    // Byte range covering these entry points in Harness::source.
    range: std::ops::Range<usize>,
}

// Generates code to run each test and its setup steps and store test results.
// Uses `linked` to avoid names already present in the shader.
fn harness(cases: &[Case], linked: &str) -> Harness {
    let p = prefix(linked);
    let lanes = format!("{p}lanes");
    let mut source = format!(
        "@group(0) @binding(0) var<storage, read_write> {p}results: array<u32>;\noverride {lanes}: u32;\n"
    );
    let mut tests = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let mut entry = HarnessEntry {
            test: case.name.clone(),
            entry_point: format!("{p}main_{index}"),
            setup: (0..case.setup.len())
                .map(|step| format!("{p}setup_{index}_{step}"))
                .collect(),
            range: source.len()..source.len(),
        };
        // Each setup step uses the same number of GPU lanes as its test:
        // the configured workgroup size, or one for a test without arguments.
        let size = if case.arguments.is_empty() {
            "1"
        } else {
            lanes.as_str()
        };
        // Each setup function runs as its own dispatch before the test.
        for (step, step_entry_point) in case.setup.iter().zip(&entry.setup) {
            let function = &step.function;
            let (parameters, argument, _) = entry_parameters(&step.arguments, &p, None);
            writeln!(
                source,
                "@compute @workgroup_size({size}) fn {step_entry_point}({parameters}) {{\n{function}({argument});\n}}",
            )
            .unwrap();
        }
        let (parameters, argument, invocation) =
            entry_parameters(&case.arguments, &p, Some((case.dispatch, size)));
        writeln!(
            source,
            "@compute @workgroup_size({size}) fn {}({parameters}) {{\nlet {p}result = {}({argument});",
            entry.entry_point, case.name
        )
        .unwrap();
        for (i, scalar) in case.expected.components.iter().enumerate() {
            let access = match case.expected.shape {
                ValueShape::Scalar => format!("{p}result"),
                ValueShape::Vector(_) | ValueShape::Array(_) => format!("{p}result[{i}]"),
                ValueShape::Matrix { rows, .. } => format!("{p}result[{}][{}]", i / rows, i % rows),
            };
            let encoded = match scalar {
                ScalarValue::Bool(_) => format!("select(0u, 1u, {access})"),
                ScalarValue::U32(_) => access,
                ScalarValue::I32(_) | ScalarValue::F32(_) => format!("bitcast<u32>({access})"),
            };
            writeln!(
                source,
                "{p}results[{invocation} * {}u + {i}u] = {encoded};",
                case.expected.components.len()
            )
            .unwrap();
        }
        source.push_str("}\n");
        entry.range.end = source.len();
        tests.push(entry);
    }
    Harness {
        source,
        lanes,
        tests,
    }
}

// Source label for error excerpts from generated WGSL.
const GENERATED_WGSL: &str = "<generated WGSL>";

/// Parses WGSL source into a module without validating it.
/// Syntax errors contain only the parser's message and notes.
pub(super) fn parse(source: &str) -> Result<naga::Module> {
    naga::front::wgsl::parse_str(source).map_err(|error| {
        let notes: String = error.notes().map(|note| format!("; {note}")).collect();
        anyhow::anyhow!("{}{notes}", error.message())
    })
}
// Parses generated WGSL and reports syntax errors with a source excerpt.
// Adds the original WESL declaration's location when it can be found.
fn parse_mapped(source: &str, mapping: &SourceMapping<'_>) -> Result<naga::Module> {
    naga::front::wgsl::parse_str(source).map_err(|error| {
        let span = error.labels().next().map(|(span, _)| span);
        mapping.error(
            span,
            None,
            error.emit_to_string_with_path(source, GENERATED_WGSL),
        )
    })
}

// Validate parsed WGSL with the requested subgroup support. Include the WGSL
// diagnostic and, where possible, the corresponding WESL declaration location.
fn validate_mapped(
    module: &naga::Module,
    wgsl: &str,
    subgroups: bool,
    mapping: &SourceMapping<'_>,
) -> Result<naga::valid::ModuleInfo> {
    validate_with_subgroups(module, subgroups).map_err(|error| {
        let span = error.spans().next().map(|(span, _)| *span);
        let entry_point = match error.as_inner() {
            naga::valid::ValidationError::EntryPoint { name, .. } => Some(name.as_str()),
            _ => None,
        };
        mapping.error(
            span,
            entry_point,
            format!(
                "Naga validation failed: {}",
                error.emit_to_string_with_path(wgsl, GENERATED_WGSL)
            ),
        )
    })
}

/// Validates a parsed shader with subgroup operations disabled. Ray queries
/// are allowed under the same rules as in [`validate_with_subgroups`].
pub(super) fn validate(module: &naga::Module) -> Result<naga::valid::ModuleInfo> {
    validate_with_subgroups(module, false).context("Naga validation failed")
}

// Keep source locations so diagnostics can point to the failing expression.
// Enable subgroup operations only when the mode requests them. All modes
// allow ray queries because Naga accepts them only in a shader that contains
// `enable wgpu_ray_query;`. An imported module can supply this directive.
fn validate_with_subgroups(
    module: &naga::Module,
    subgroups: bool,
) -> Result<naga::valid::ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
    let mut capabilities = naga::valid::Capabilities::RAY_QUERY;
    capabilities.set(naga::valid::Capabilities::SUBGROUP, subgroups);
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities).validate(module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wesl::resolver::VirtualResolver;

    #[test]
    fn linked_source_prints_like_the_translation_unit() {
        let mut resolver = VirtualResolver::new();
        resolver.add_module(
            "package::lib".parse().unwrap(),
            "struct Pair { a: u32, b: u32 }
            public fn sum(p: Pair) -> u32 { return p.a + p.b; }"
                .into(),
        );
        resolver.add_module(
            "package::root".parse().unwrap(),
            "import package::lib::{Pair, sum};
            diagnostic(off, derivative_uniformity);
            const_assert 1 < 2;
            override SIZE: u32 = 4u;
            @expects(3u) @pipeline_override(SIZE, 8u)
            fn test_sum() -> u32 { return sum(Pair(1u, 2u)); }"
                .into(),
        );
        let compiler = wesl::Compiler::new_with_resolver(
            wesl::CompileOptions {
                keep_main: true,
                ..Default::default()
            },
            &resolver,
        );
        let mut linked = link(&compiler, &"package::root".parse().unwrap()).unwrap();
        for declaration in &mut linked.syntax.global_declarations {
            if let GlobalDeclaration::Function(function) = declaration.node_mut() {
                function
                    .attributes
                    .retain(|a| !matches!(a.node(), Attribute::Custom(_)));
            }
        }

        let printed = LinkedSource::new(&linked.syntax);
        assert_eq!(printed.text, linked.syntax.to_string());
        // Keep a directive in the fixture to check the spacing after directives.
        assert!(!linked.syntax.global_directives.is_empty());
        let declarations: Vec<_> = linked
            .syntax
            .global_declarations
            .iter()
            .filter(|d| !matches!(d.node(), GlobalDeclaration::Void))
            .collect();
        assert_eq!(printed.declarations.len(), declarations.len());
        for (recorded, declaration) in printed.declarations.iter().zip(declarations) {
            assert_eq!(
                &printed.text[recorded.range.clone()],
                declaration.to_string()
            );
            assert_eq!(recorded.span, declaration.span());
        }
        let names: Vec<_> = printed
            .declarations
            .iter()
            .map(|d| d.name.as_deref())
            .collect();
        assert!(
            names.contains(&None) && names.contains(&Some("test_sum")),
            "{names:?}"
        );
    }
}
