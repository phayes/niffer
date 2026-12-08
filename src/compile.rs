use crate::{
    CompileOptions, Configuration, OverrideRef, PlannedTest, ScalarValue, TestId, TestInput,
    TestPlan, Value, ValueShape, expectation,
    plan::{Step, TestBuffer},
};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt::Write,
    sync::Arc,
};
use wesl::{
    sourcemap::SourceMap,
    syntax::{
        Attribute, DeclarationKind, Expression as WExpression, ExpressionNode, GlobalDeclaration,
        ModulePath,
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

/// The first compilation problem found in a test module or its imports.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("in test module {module}: {diagnostic}")]
pub struct ModuleError {
    /// Test module being compiled when the problem occurred, such as `package::arithmetic`.
    pub module: String,
    /// Description of the compilation problem, including details from the compiler.
    pub diagnostic: String,
}

/// An error from [`compile()`] that prevented creation of a test plan.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompileError {
    /// Invalid inputs or settings prevented compilation from starting.
    /// Contains a description of what needs to be corrected.
    #[error("{0}")]
    Invalid(String),
    /// Test modules failed to compile. Unmatched override references are
    /// included when they can be checked, to help identify possible typos.
    /// Displaying the error lists these references first, then combines
    /// identical compilation messages and names the affected modules.
    #[error("{}", self.messages().join("\n"))]
    Modules {
        /// The first compilation problem in each failing test module or its
        /// imports, in the order the test modules were supplied.
        errors: Vec<ModuleError>,
        /// Configured module paths and names with no matching shader
        /// `override` declaration in any test module or its imports. A typo
        /// can leave an override (a constant set per test run) without a value
        /// and cause compilation to fail.
        ///
        /// Included even when [`CompileOptions::allow_unresolved_overrides`]
        /// is enabled. Empty if any module failed before these references
        /// could be checked, because that module might contain a match.
        unresolved: Vec<UnresolvedOverride>,
    },
    /// The modules compiled, but these configured references matched no
    /// declaration in any test module or its imports. References appear once
    /// each, in the order first configured.
    #[error("{}", self.messages().join("\n"))]
    UnresolvedOverrides(Vec<UnresolvedOverride>),
}

impl CompileError {
    // Return the invalid-input message unchanged, or group identical module
    // problems into messages that name all affected test modules.
    pub(crate) fn messages(&self) -> Vec<String> {
        match self {
            Self::Invalid(message) => vec![message.clone()],
            // Show unmatched references first: a typo may explain a compilation error.
            Self::Modules { errors, unresolved } => unresolved
                .iter()
                .map(ToString::to_string)
                .chain(grouped_messages(
                    errors
                        .iter()
                        .map(|error| (error.module.as_str(), error.diagnostic.clone())),
                    "in test module",
                    "in test modules",
                ))
                .collect(),
            Self::UnresolvedOverrides(unresolved) => {
                unresolved.iter().map(ToString::to_string).collect()
            }
        }
    }
}

// Group identical messages and prefix each with its module or mode names,
// using the singular prefix for one name and the plural prefix for several.
// For example: `in test modules a, b: message`. Keep first-appearance order.
pub(crate) fn grouped_messages<'a>(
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

/// Compiles the requested test modules into a plan without using a GPU.
///
/// Supply sources and imports through [`TestInput::resolver`], and choose
/// workgroup sizes and features with [`CompileOptions`]. See the
/// [crate example](crate#compiling-and-running-from-rust) for setup.
///
/// # Input requirements
///
/// - Supply at least one module, with no duplicates.
/// - Each module must contain a test unless
///   [`CompileOptions::allow_modules_without_tests`] is enabled.
/// - Sources, signatures, expectations, and configurations must be valid.
///
/// # Errors
///
/// Returns [`CompileError::Invalid`] for invalid inputs or settings, and
/// [`CompileError::Modules`] for shader or test declaration errors. Module
/// errors follow input order and include the first problem found in each
/// failing module. No plan is returned if any module fails. When all modules
/// could be checked for matching declarations, the error also lists unmatched
/// override references: a typo can leave a shader constant without a value
/// and cause compilation to fail.
///
/// Returns [`CompileError::UnresolvedOverrides`] if a configured reference has
/// no matching `override` declaration in any test module or its imports under
/// the selected feature flags. Set [`CompileOptions::allow_unresolved_overrides`]
/// to record these references in the returned plan instead.
///
/// Successful compilation does not guarantee that a GPU can run the plan; use
/// [`crate::Runner::check_limits`] to check device limits before execution.
pub fn compile(input: &TestInput<'_>, options: &CompileOptions) -> Result<TestPlan, CompileError> {
    validate_options(input, options).map_err(|e| CompileError::Invalid(format!("{e:#}")))?;
    let mut compiler_options = wesl::CompileOptions {
        keep_main: true,
        ..Default::default()
    };
    for (name, &enabled) in &options.features {
        compiler_options.features.set(name, enabled);
    }
    let compiler = wesl::Compiler::new_with_resolver(compiler_options, input.resolver);

    // Combine each module with its imports. Use one thread because source
    // resolvers need not support concurrent calls.
    let linked: Vec<_> = input
        .modules
        .iter()
        .map(|path| (path.to_string(), link(&compiler, path)))
        .collect();

    // Validate each module with its imports and compile its test configurations.
    // Modules can be processed in parallel now that sources have been resolved.
    let compiled: Vec<_> = linked
        .into_par_iter()
        .map(|(name, linked)| {
            let mut overrides = None;
            let result =
                linked.and_then(|linked| compile_module(linked, &name, options, &mut overrides));
            (name, result, overrides)
        })
        .collect();

    // Preserve input order for both tests and errors. Any module failure
    // prevents returning a plan, but does not hide failures in other modules.
    let mut tests = Vec::new();
    let mut modules_without_tests = Vec::new();
    let mut errors = Vec::new();
    let mut resolutions = Vec::new();
    for (module, result, overrides) in compiled {
        resolutions.push(overrides);
        match result {
            Ok(module_tests) => {
                if module_tests.is_empty() {
                    modules_without_tests.push(module);
                }
                tests.extend(module_tests);
            }
            Err(error) => errors.push(ModuleError {
                module,
                diagnostic: format!("{error:#}"),
            }),
        }
    }

    // A reference only needs to match in one test module or its imports.
    // If any module failed before references could be checked, it might
    // contain a match, so do not report unmatched references.
    let unresolved = resolutions
        .iter()
        .map(|overrides| overrides.as_deref())
        .collect::<Option<Vec<_>>>()
        .map(unresolved_overrides)
        .unwrap_or_default();
    if !errors.is_empty() {
        return Err(CompileError::Modules { errors, unresolved });
    }
    if !unresolved.is_empty() && !options.allow_unresolved_overrides {
        return Err(CompileError::UnresolvedOverrides(unresolved));
    }
    Ok(TestPlan {
        tests,
        modules_without_tests,
        unresolved_overrides: unresolved,
    })
}

// Collect references with no match in any group, preserving first-seen order.
// Each group records `None` for a match or a reason for a failure. If a module
// was found in any group, report the missing name rather than a missing module.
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
    let root = &linked
        .modules
        .first()
        .context("missing root module")?
        .syntax;
    let roots = root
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
    let sourcemap = linked.sourcemap.as_ref().context("missing source map")?;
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
        modules: linked.modules.iter().map(|m| m.path.clone()).collect(),
        syntax: linked.syntax,
        roots,
        overrides,
    })
}

fn validate_options(input: &TestInput<'_>, options: &CompileOptions) -> Result<()> {
    ensure!(!input.modules.is_empty(), "no test modules supplied");
    let mut modules = BTreeSet::new();
    for module in &input.modules {
        ensure!(
            modules.insert(module.to_string()),
            "duplicate test module {module}"
        );
    }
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
    argument: Argument,
    expected: Value,
    // Values from the test's `@pipeline_override` attributes, keyed as in
    // `PlannedTest::constants`.
    overrides: Vec<(String, f64)>,
    // Buffers from the test's `@buffer` attributes, in declaration order.
    buffers: Vec<TestBuffer>,
    // Index into `buffers` for each `@group(1)` binding the test gives a
    // buffer, through `@buffer` or `@buffer_view`.
    assigned: BTreeMap<u32, usize>,
    // The test's `@setup` functions and their arguments, in the order they run.
    setup: Vec<(String, Argument)>,
}

// Name of the test attribute that sets a pipeline override for one test.
const PIPELINE_OVERRIDE: &str = "pipeline_override";
// Names of the test attributes that give a test storage buffers and setup
// dispatches: `@buffer(VAR, words, fill)`, `@buffer_view(VIEW, VAR)` and
// `@setup(FUNCTION)`.
const BUFFER: &str = "buffer";
const BUFFER_VIEW: &str = "buffer_view";
const SETUP: &str = "setup";
// Every attribute the harness reads and removes before validation.
const TEST_ATTRIBUTES: [&str; 5] = ["expects", PIPELINE_OVERRIDE, BUFFER, BUFFER_VIEW, SETUP];
// The bind group test storage variables use; group 0 belongs to the harness.
pub(super) const TEST_GROUP: u32 = 1;

// A test's `@buffer`, `@buffer_view` and `@setup` attributes, in source order.
#[derive(Default)]
struct Resources {
    // Storage variable, word count and fill value from each `@buffer`.
    buffers: Vec<(String, u32, u32)>,
    // View variable and the `@buffer` variable whose buffer it shares, from
    // each `@buffer_view`.
    views: Vec<(String, String)>,
    // Functions from `@setup`, in the order they run.
    setup: Vec<String>,
}

impl Resources {
    // Records one `@buffer`, `@buffer_view` or `@setup` attribute with the
    // given name and arguments. Other attribute names are ignored.
    fn record(&mut self, attribute: &str, arguments: &[ExpressionNode]) -> Result<()> {
        match (attribute, arguments) {
            (BUFFER, [variable, words, fill]) => self.buffers.push((
                identifier(variable, "a storage variable")?,
                u32_literal(words).context("the word count must be a u32 literal")?,
                u32_literal(fill).context("the fill value must be a u32 literal")?,
            )),
            (BUFFER, _) => {
                bail!("expected three arguments: a storage variable, a word count and a fill value")
            }
            (BUFFER_VIEW, [view, variable]) => self.views.push((
                identifier(view, "a storage variable")?,
                identifier(variable, "a storage variable with a @buffer")?,
            )),
            (BUFFER_VIEW, _) => {
                bail!(
                    "expected two arguments: a storage variable and the variable whose buffer it shares"
                )
            }
            (SETUP, [function]) => self.setup.push(identifier(function, "a function")?),
            (SETUP, _) => bail!("expected one argument: the function to run"),
            _ => {}
        }
        Ok(())
    }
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

// Returns the value of a `u32` literal such as `64u` or `0xffffffffu`.
fn u32_literal(argument: &ExpressionNode) -> Result<u32> {
    expectation::check_literal(argument)?;
    let value = expectation::expected(
        &naga::UniqueArena::new(),
        &naga::TypeInner::Scalar(naga::Scalar::U32),
        argument,
    )?;
    match value.components.as_slice() {
        [ScalarValue::U32(v)] => Ok(*v),
        _ => bail!("expected a u32 literal"),
    }
}

// Whether `variable` is a storage buffer holding a runtime-sized array of
// `u32` or `atomic<u32>`, the only kind of test buffer the harness creates.
fn is_word_buffer(module: &naga::Module, variable: &naga::GlobalVariable) -> bool {
    if !matches!(variable.space, naga::AddressSpace::Storage { .. }) {
        return false;
    }
    let naga::TypeInner::Array {
        base,
        size: naga::ArraySize::Dynamic,
        ..
    } = module.types[variable.ty].inner
    else {
        return false;
    };
    matches!(
        module.types[base].inner,
        naga::TypeInner::Scalar(naga::Scalar::U32) | naga::TypeInner::Atomic(naga::Scalar::U32)
    )
}

// One `@pipeline_override(target, value)` attribute, before its target is
// resolved against the linked module.
struct Assignment {
    // Linked name of the override, as the attribute's first argument names it.
    target: String,
    // Literal value, checked against the override's type once it is resolved.
    value: ExpressionNode,
    // Attribute location in the linked source, included in errors when
    // resolving the pipeline override. Keeps diagnostics tied to the
    // `@pipeline_override` attribute that supplied the assignment.
    location: String,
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
    // The override is present in the combined shader and can be set using `key`.
    // `zero` identifies its scalar type; `ty` is the WGSL type name for diagnostics.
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
    None,
    Lane,
    Context { ty: String, lane: String },
}

impl Argument {
    fn is_workgroup(&self) -> bool {
        !matches!(self, Self::None)
    }
}

// Accept entry-point input structs without depending on a particular library's
// context name or module path.
fn context_argument(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Result<Argument> {
    let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        anyhow::bail!("expected a builtin context struct");
    };
    ensure!(
        members
            .iter()
            .all(|m| matches!(m.binding, Some(naga::Binding::BuiltIn(_)))),
        "every context member must have a builtin attribute"
    );
    let lane = members
        .iter()
        .find(|m| m.binding == Some(naga::Binding::BuiltIn(naga::BuiltIn::LocalInvocationIndex)))
        .context("context requires a local_invocation_index member")?;
    Ok(Argument::Context {
        ty: module.types[ty]
            .name
            .clone()
            .context("context must have a type name")?,
        lane: lane.name.clone().context("context lane must have a name")?,
    })
}

// Returns how the harness passes the lane to `function`: nothing, a `u32`
// lane index, or a struct of builtins.
fn argument(module: &naga::Module, function: &naga::Function) -> Result<Argument> {
    match function.arguments.as_slice() {
        [] => Ok(Argument::None),
        [arg] if module.types[arg.ty].inner == naga::TypeInner::Scalar(naga::Scalar::U32) => {
            Ok(Argument::Lane)
        }
        [arg] if matches!(module.types[arg.ty].inner, naga::TypeInner::Struct { .. }) => {
            context_argument(module, arg.ty).context("invalid test context")
        }
        _ => bail!(
            "test functions take no arguments, or one `lane: u32` argument, or one builtin context struct"
        ),
    }
}

// Creates the buffers a test declares and maps each storage binding the test
// gives a buffer to its index. `storage` maps each test storage variable to
// its binding. Fails for a name that is not a storage variable, an empty
// buffer, a variable given a buffer twice, or a view of a variable with no
// `@buffer`.
fn assign_buffers(
    declared: &Resources,
    storage: &BTreeMap<String, u32>,
) -> Result<(Vec<TestBuffer>, BTreeMap<u32, usize>)> {
    let binding_of = |variable: &str| {
        storage
            .get(variable)
            .copied()
            .with_context(|| format!("`{variable}` is not a @group({TEST_GROUP}) storage variable"))
    };
    let mut buffers = Vec::new();
    let mut assigned = BTreeMap::new();
    for (variable, words, fill) in &declared.buffers {
        ensure!(*words > 0, "@{BUFFER}({variable}) needs at least one word");
        ensure!(
            assigned
                .insert(binding_of(variable)?, buffers.len())
                .is_none(),
            "`{variable}` is given a buffer twice"
        );
        buffers.push(TestBuffer {
            words: *words,
            fill: *fill,
        });
    }
    for (view, variable) in &declared.views {
        let source = declared
            .buffers
            .iter()
            .position(|(name, ..)| name == variable)
            .with_context(|| {
                format!(
                    "@{BUFFER_VIEW}({view}, {variable}): `{variable}` has no @{BUFFER} in this test"
                )
            })?;
        ensure!(
            assigned.insert(binding_of(view)?, source).is_none(),
            "`{view}` is given a buffer twice"
        );
    }
    Ok((buffers, assigned))
}

// Returns the setup function `name` and how the harness passes it the lane.
// It must be declared in the test module itself, not be a test, and return
// nothing.
fn setup_function(
    module: &naga::Module,
    roots: &BTreeMap<String, std::ops::Range<usize>>,
    name: &str,
) -> Result<(String, Argument)> {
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
    Ok((name.to_owned(), argument(module, function)?))
}

// Compiles one test module and its imports into planned tests. Records
// override matches so callers can report unmatched references even if a
// later compilation step fails. Each reference gets `None` for a match
// (including unused declarations), or a reason for no match. The outer
// `overrides` option stays `None` if compilation fails before this check finishes.
fn compile_module(
    mut linked_module: Linked,
    module_name: &str,
    options: &CompileOptions,
    overrides: &mut Option<Vec<(OverrideRef, Option<UnresolvedReason>)>>,
) -> Result<Vec<PlannedTest>> {
    let syntax = &mut linked_module.syntax;
    let roots = &linked_module.roots;
    let mut expectations: BTreeMap<String, ExpressionNode> = BTreeMap::new();
    let mut assignments: BTreeMap<String, Vec<Assignment>> = BTreeMap::new();
    let mut resources: BTreeMap<String, Resources> = BTreeMap::new();
    for declaration in &mut syntax.global_declarations {
        if let GlobalDeclaration::Function(function) = declaration.node_mut() {
            let name = function.ident.to_string();
            // The main module retains original names; imported functions are mangled.
            for attr in &function.attributes {
                if let Attribute::Custom(custom) = attr.node()
                    && [BUFFER, BUFFER_VIEW, SETUP].contains(&custom.name.as_str())
                {
                    let attribute = custom.name.as_str();
                    ensure!(
                        !roots.contains_key(&name) || name.starts_with("test_"),
                        "{name}: @{attribute} is only allowed on test_ functions"
                    );
                    resources
                        .entry(name.clone())
                        .or_default()
                        .record(attribute, custom.arguments.as_deref().unwrap_or_default())
                        .with_context(|| {
                            format!(
                                "{name}: @{attribute} at bytes {}..{}",
                                attr.span().start,
                                attr.span().end
                            )
                        })?;
                }
                if let Attribute::Custom(custom) = attr.node()
                    && custom.name == PIPELINE_OVERRIDE
                {
                    ensure!(
                        !roots.contains_key(&name) || name.starts_with("test_"),
                        "{name}: @{PIPELINE_OVERRIDE} is only allowed on test_ functions"
                    );
                    let location = format!("bytes {}..{}", attr.span().start, attr.span().end);
                    let (target, value) =
                        assignment_arguments(custom.arguments.as_deref().unwrap_or_default())
                            .with_context(|| {
                                format!("{name}: @{PIPELINE_OVERRIDE} at {location}")
                            })?;
                    let assigned = assignments.entry(name.clone()).or_default();
                    ensure!(
                        assigned.iter().all(|a| a.target != target),
                        "{name}: @{PIPELINE_OVERRIDE} at {location} sets `{target}` a second time"
                    );
                    assigned.push(Assignment {
                        target,
                        value,
                        location,
                    });
                }
                if let Attribute::Custom(custom) = attr.node()
                    && custom.name == "expects"
                {
                    ensure!(
                        !roots.contains_key(&name) || name.starts_with("test_"),
                        "{name}: @expects is only allowed on test_ functions"
                    );
                    // Imported annotated helpers may remain reachable. Consume
                    // their metadata, but do not discover them as root tests.
                    let args = custom.arguments.as_deref().unwrap_or_default();
                    ensure!(
                        args.len() == 1,
                        "{name}: @expects requires exactly one expression at bytes {}..{}",
                        attr.span().start,
                        attr.span().end
                    );
                    expectation::check_expression(&args[0]).with_context(|| {
                        format!(
                            "{name}: @expects at bytes {}..{}",
                            attr.span().start,
                            attr.span().end
                        )
                    })?;
                    ensure!(
                        expectations.insert(name.clone(), args[0].clone()).is_none(),
                        "{name}: duplicate @expects"
                    );
                }
            }
            function.attributes.retain(|a| {
                !matches!(a.node(), Attribute::Custom(c) if TEST_ATTRIBUTES.contains(&c.name.as_str()))
            });
        }
    }
    let linked = syntax.to_string();
    let module = parse(&linked)?;

    // Look up each distinct configured reference once for this test module.
    let mut resolved: Vec<(OverrideRef, Resolution)> = Vec::new();
    for reference in std::iter::once(&options.invocation)
        .chain(&options.workgroups)
        .flat_map(configured_overrides)
    {
        if resolved.iter().all(|(seen, _)| seen != reference) {
            let resolution = resolve_override(&linked_module, &module, reference)?;
            resolved.push((reference.clone(), resolution));
        }
    }
    *overrides = Some(
        resolved
            .iter()
            .map(|(reference, resolution)| {
                let unresolved = match resolution {
                    Resolution::Unresolved(reason) => Some(*reason),
                    Resolution::Applied { .. } | Resolution::Unused => None,
                };
                (reference.clone(), unresolved)
            })
            .collect(),
    );

    // Find the test storage variables. Group 0 belongs to the harness's
    // results, and each variable needs its own binding so `@buffer_view`
    // rather than a shared binding expresses two views of one buffer.
    let mut storage: BTreeMap<String, u32> = BTreeMap::new();
    let mut bindings = BTreeSet::new();
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = &variable.binding else {
            continue;
        };
        let name = variable.name.clone().unwrap_or_default();
        ensure!(
            binding.group == TEST_GROUP,
            "`{name}`: test storage variables must use @group({TEST_GROUP}); group {} belongs to the test harness",
            binding.group
        );
        ensure!(
            is_word_buffer(&module, variable),
            "`{name}`: test bindings must be storage buffers of `array<u32>` or `array<atomic<u32>>`"
        );
        ensure!(
            bindings.insert(binding.binding),
            "`{name}`: @binding({}) is used twice; give each view of a buffer its own binding and use @{BUFFER_VIEW}",
            binding.binding
        );
        storage.insert(name, binding.binding);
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
        let argument = argument(&module, function)
            .with_context(|| format!("{name}: invalid test signature"))?;
        let result = function
            .result
            .as_ref()
            .with_context(|| format!("{name}: test functions must return a result"))?;
        let ty = &module.types[result.ty].inner;
        expectation::shape(&module.types, ty)
            .with_context(|| format!("{name}: unsupported test return type"))?;
        let expression = expectations
            .get(name)
            .with_context(|| format!("{name}: test functions require @expects(...)"))?;
        let expected = expectation::expected(&module.types, ty, expression)
            .with_context(|| format!("{name}: invalid expectation"))?;
        let overrides = assignments
            .get(name)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|assignment| {
                resolve_assignment(&module, assignment).with_context(|| {
                    format!("{name}: @{PIPELINE_OVERRIDE} at {}", assignment.location)
                })
            })
            .collect::<Result<_>>()?;
        let empty = Resources::default();
        let declared = resources.get(name).unwrap_or(&empty);
        let (buffers, assigned) = assign_buffers(declared, &storage)
            .with_context(|| format!("{name}: invalid storage buffers"))?;
        let setup = declared
            .setup
            .iter()
            .map(|setup| {
                setup_function(&module, roots, setup)
                    .with_context(|| format!("{name}: invalid @{SETUP}({setup})"))
            })
            .collect::<Result<_>>()?;
        cases.push(Case {
            name: name.into(),
            argument,
            expected,
            overrides,
            buffers,
            assigned,
            setup,
        });
    }
    if cases.is_empty() && options.allow_modules_without_tests {
        return Ok(Vec::new());
    }
    ensure!(
        !cases.is_empty(),
        "test module {module_name} has no test_ functions"
    );
    ensure!(
        !options.workgroups.is_empty() || cases.iter().all(|c| !c.argument.is_workgroup()),
        "workgroup tests require at least one configuration"
    );
    let mut tests = Vec::new();
    for (takes_lane, config) in std::iter::once((false, &options.invocation))
        .chain(options.workgroups.iter().map(|c| (true, c)))
    {
        let selected: Vec<_> = cases
            .iter()
            .filter(|c| c.argument.is_workgroup() == takes_lane)
            .collect();
        if selected.is_empty() {
            continue;
        }
        let harness = harness(&selected, config.workgroup_size, &linked);
        let wgsl: Arc<str> = format!("{linked}\n{harness}").into();
        let module = parse(&wgsl)?;
        let info = validate_with_subgroups(&module, options.enable_subgroups)?;
        let constants = configured_constants(config, &resolved)?;
        for (index, case) in selected.iter().enumerate() {
            // Add the test's own override values to the configuration's.
            let mut test_constants = constants.clone();
            for (key, value) in &case.overrides {
                ensure!(
                    constants.iter().all(|(set, _)| set != key),
                    "{}: @{PIPELINE_OVERRIDE} sets `{key}`, which configuration `{}` already sets",
                    case.name,
                    config.name
                );
                test_constants.push((key.clone(), *value));
            }
            let values = test_constants.iter().cloned().collect();
            let specializing = || {
                format!(
                    "specializing {module_name}::{} [{}]",
                    case.name, config.name
                )
            };

            // Specialize the test's entry point and each setup step's. Each
            // runs as its own dispatch, so the largest workgroup storage
            // any of them uses is what the device must allow.
            let entry_point = entry_point(index, &linked);
            let (bindings, mut workgroup_storage_bytes) =
                specialize(&module, &info, &entry_point, &values, &case.assigned)
                    .with_context(specializing)?;
            let mut setup = Vec::new();
            for (step, (function, _)) in case.setup.iter().enumerate() {
                let step_entry_point = setup_entry_point(index, step, &linked);
                let (step_bindings, bytes) =
                    specialize(&module, &info, &step_entry_point, &values, &case.assigned)
                        .with_context(|| format!("setup function `{function}`"))
                        .with_context(specializing)?;
                workgroup_storage_bytes = workgroup_storage_bytes.max(bytes);
                setup.push(Step {
                    entry_point: step_entry_point,
                    bindings: step_bindings,
                });
            }
            tests.push(PlannedTest {
                id: TestId {
                    module: module_name.into(),
                    function: case.name.clone(),
                    configuration: config.name.clone(),
                },
                source_range: roots[&case.name].clone(),
                workgroup_size: config.workgroup_size,
                required: config.required,
                workgroup_storage_bytes,
                enable_subgroups: options.enable_subgroups,
                expected: case.expected.clone(),
                wgsl: wgsl.clone(),
                entry_point,
                constants: test_constants,
                buffers: case.buffers.clone(),
                setup,
                bindings,
            });
        }
    }
    Ok(tests)
}

// Specializes `module` for `entry_point` with the override `values`. Returns
// the test storage bindings the entry point uses, each paired with its buffer
// from `assigned`, and the workgroup storage it uses in bytes. Fails if an
// override has no value or the entry point uses a storage variable the test
// gives no buffer.
fn specialize(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    entry_point: &str,
    values: &naga::back::PipelineConstants,
    assigned: &BTreeMap<u32, usize>,
) -> Result<(Vec<(u32, usize)>, u64)> {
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

    // Map each storage variable the entry point uses to its buffer. The
    // harness's own results variable is in another group. WebGPU rejects a
    // dispatch that binds one buffer both read-write and read-only, so report
    // that here, naming the variables.
    let mut bindings = Vec::new();
    let mut seen: BTreeMap<usize, (bool, &str)> = BTreeMap::new();
    for (_, variable) in used() {
        let Some(binding) = variable.binding.as_ref().filter(|b| b.group == TEST_GROUP) else {
            continue;
        };
        let name = variable.name.as_deref().unwrap_or_default();
        let buffer = *assigned.get(&binding.binding).with_context(|| {
            format!("uses `{name}`, but the test gives it no @{BUFFER} or @{BUFFER_VIEW}")
        })?;
        let writable = matches!(
            variable.space,
            naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE)
        );
        if let Some((other_writable, other)) = seen.insert(buffer, (writable, name)) {
            ensure!(
                other_writable == writable,
                "uses one buffer through both `{other}` and `{name}`, one read-write and one \
                 read-only, which WebGPU does not allow in one dispatch; use them in separate steps"
            );
        }
        bindings.push((binding.binding, buffer));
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
fn entry_point(index: usize, linked: &str) -> String {
    format!("{}main_{index}", prefix(linked))
}
// Names the entry point for setup step `step` of the test at `index`.
fn setup_entry_point(index: usize, step: usize, linked: &str) -> String {
    format!("{}setup_{index}_{step}", prefix(linked))
}

// Returns the entry-point parameters that receive the lane, the argument to
// pass to a function taking `argument`, and an expression for the lane index.
// `p` is the harness's name prefix.
fn lane_parameters(argument: &Argument, p: &str) -> (String, String, String) {
    match argument {
        Argument::Context { ty, lane } => (
            format!("{p}ctx: {ty}"),
            format!("{p}ctx"),
            format!("{p}ctx.{lane}"),
        ),
        kind => (
            format!("@builtin(local_invocation_index) {p}lane: u32"),
            if matches!(kind, Argument::Lane) {
                format!("{p}lane")
            } else {
                String::new()
            },
            format!("{p}lane"),
        ),
    }
}

fn harness(cases: &[&Case], size: u32, linked: &str) -> String {
    let p = prefix(linked);
    let mut source =
        format!("@group(0) @binding(0) var<storage, read_write> {p}results: array<u32>;\n");
    for (index, case) in cases.iter().enumerate() {
        // Each setup function runs as its own dispatch before the test.
        for (step, (function, argument)) in case.setup.iter().enumerate() {
            let (parameters, argument, _) = lane_parameters(argument, &p);
            writeln!(
                source,
                "@compute @workgroup_size({size}) fn {}({parameters}) {{\n{function}({argument});\n}}",
                setup_entry_point(index, step, linked)
            )
            .unwrap();
        }
        let (parameters, argument, lane) = lane_parameters(&case.argument, &p);
        writeln!(source, "@compute @workgroup_size({size}) fn {}({parameters}) {{\nlet {p}result = {}({argument});", entry_point(index, linked), case.name).unwrap();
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
                "{p}results[{lane} * {}u + {i}u] = {encoded};",
                case.expected.components.len()
            )
            .unwrap();
        }
        source.push_str("}\n");
    }
    source
}

/// Parses WGSL, returning an annotated source diagnostic on failure.
pub(super) fn parse(source: &str) -> Result<naga::Module> {
    naga::front::wgsl::parse_str(source)
        .map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(source)))
}
/// Validates a parsed module without optional GPU capabilities.
pub(super) fn validate(module: &naga::Module) -> Result<naga::valid::ModuleInfo> {
    validate_with_subgroups(module, false)
}

fn validate_with_subgroups(
    module: &naga::Module,
    subgroups: bool,
) -> Result<naga::valid::ModuleInfo> {
    let capabilities = if subgroups {
        naga::valid::Capabilities::SUBGROUP
    } else {
        naga::valid::Capabilities::empty()
    };
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(module)
        .context("Naga validation failed")
}
