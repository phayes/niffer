use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};
use walkdir::WalkDir;
use wesl::{error::ResolveError, resolver::Resolver, syntax::ModulePath};

/// File ending used to discover WESL shaders for compilation.
const SHADER_SUFFIX: &str = ".wesl";

/// A failure to discover test files with [`TestFiles::scan`] or other shader
/// files with [`TestFiles::scan_shaders`].
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    /// No file suffix was supplied. Use a nonempty suffix such as `.test.wesl`.
    #[error("the test file suffix cannot be empty")]
    EmptySuffix,
    /// The supplied path does not identify an existing search directory.
    #[error("search directory {} not found", .0.display())]
    MissingDirectory(PathBuf),
    /// Scanning failed because a directory entry could not be read.
    #[error("could not read {}", .path.display())]
    Read {
        /// Path where scanning encountered the read failure.
        path: PathBuf,
        /// Filesystem error describing why the read failed.
        #[source]
        source: io::Error,
    },
    /// A symbolic link was encountered at the supplied path. Scanning rejects
    /// links rather than following or silently ignoring them.
    #[error("symlinks are not supported: {}", .0.display())]
    Symlink(PathBuf),
    /// A file's path relative to its search directory is not a valid WESL
    /// module name. Check directory names and the filename without its suffix.
    #[error("{} cannot be a WESL module: {reason}", .path.display())]
    InvalidModuleName {
        /// File whose relative path contains an invalid module name.
        path: PathBuf,
        /// Explanation of the invalid path component or module name.
        reason: String,
    },
    /// Two files produce the same module path. Rename one or adjust the search
    /// directories so every discovered module has a unique import path.
    #[error("{} and {} give the same module", .first.display(), .second.display())]
    DuplicateModule {
        /// Path of the first file found with this module name.
        first: PathBuf,
        /// Path of the other file with the same module name.
        second: PathBuf,
    },
    /// No matching files remained after applying the suffix and exclusion rules.
    #[error("no files ending in {suffix:?} found under {dirs:?}")]
    NoFiles {
        /// Suffix searched for, such as `.test.wesl` or `.wesl`.
        suffix: String,
        /// Directories searched without finding any matching files.
        dirs: Vec<PathBuf>,
    },
}

/// Test files discovered on disk and made available as WESL modules.
///
/// With the suffix `.test.wesl`, a file at `a/b/foo.test.wesl` relative to a
/// search directory becomes `package::a::b::foo`. Mount these files at
/// [`Self::ROOT`] in a [`wesl::resolver::Router`], and mount imported libraries
/// under their own names. Pass [`Self::modules`] to the compiler:
///
/// ```no_run
/// use niffer::{Suite, TestFiles, TestInput};
/// use niffer::wesl::resolver::{FileResolver, Router};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let files = TestFiles::scan(&["shaders"], ".test.wesl")?;
/// let modules = files.modules();
/// let mut router = Router::new();
/// router.mount_resolver("mylib".parse()?, FileResolver::new("shaders"));
/// router.mount_resolver(TestFiles::ROOT.parse()?, files);
/// let compiled = Suite::default().compile(&TestInput { resolver: &router, modules })?;
/// # Ok(())
/// # }
/// ```
///
/// Tests import library functions using the library's mounted name, for
/// example `import mylib::math::div::div_ceil;`. Inside tests, `package::`
/// refers to test modules; inside the library, it still refers to library
/// modules. Test files can therefore live beside the library sources.
#[derive(Clone, Debug)]
pub struct TestFiles {
    // Map each path below `package` to its test file on disk.
    files: BTreeMap<Vec<String>, PathBuf>,
}

impl TestFiles {
    /// Root for discovered test modules. Mount this resolver here so
    /// `package::` imports within tests resolve to other test modules.
    pub const ROOT: &str = "package";

    /// Recursively finds files ending in `suffix` in the supplied directories.
    ///
    /// Paths relative to each search directory become module names after the
    /// suffix is removed. Their components must be valid WESL identifiers.
    ///
    /// # Errors
    ///
    /// Returns an error when:
    ///
    /// - The suffix is empty or no matching files are found.
    /// - A directory is missing or an entry cannot be read.
    /// - A symbolic link is encountered.
    /// - A path is not a valid WESL module name.
    /// - Two files produce the same module name, including across search directories.
    pub fn scan(dirs: &[impl AsRef<Path>], suffix: &str) -> Result<Self, ScanError> {
        Self::scan_files(dirs, suffix, None)
    }

    /// Finds `.wesl` files recursively, excluding filenames ending in
    /// `test_suffix` (for example, `.test.wesl`). Use this to discover shaders
    /// for [`compile_modules`](crate::compile_modules).
    ///
    /// Paths are relative to each search directory: `a/b/foo.wesl` becomes
    /// `package::a::b::foo`. Mount the returned files at [`Self::ROOT`] in a
    /// [`wesl::resolver::Router`] with the imported libraries. Use a separate
    /// router for test files, which also use `package::` module paths.
    ///
    /// # Errors
    ///
    /// Returns an error if `test_suffix` is empty or no shaders remain after
    /// excluding test files. Missing directories, read failures, symbolic links,
    /// invalid module names, and duplicate module paths also fail, as in
    /// [`Self::scan`].
    pub fn scan_shaders(dirs: &[impl AsRef<Path>], test_suffix: &str) -> Result<Self, ScanError> {
        if test_suffix.is_empty() {
            return Err(ScanError::EmptySuffix);
        }
        Self::scan_files(dirs, SHADER_SUFFIX, Some(test_suffix))
    }

    // Search recursively for `suffix`, omitting files with the optional excluded
    // suffix. Build unique module paths relative to each search directory.
    fn scan_files(
        dirs: &[impl AsRef<Path>],
        suffix: &str,
        excluded: Option<&str>,
    ) -> Result<Self, ScanError> {
        if suffix.is_empty() {
            return Err(ScanError::EmptySuffix);
        }
        let mut files = BTreeMap::new();
        for dir in dirs {
            let dir = dir.as_ref();
            if !dir.is_dir() {
                return Err(ScanError::MissingDirectory(dir.to_owned()));
            }

            // Visit entries in name order for repeatable discovery and diagnostics.
            for entry in WalkDir::new(dir).follow_links(false).sort_by_file_name() {
                let entry = entry.map_err(|error| ScanError::Read {
                    path: error.path().unwrap_or(dir).to_owned(),
                    source: error.into(),
                })?;
                if entry.file_type().is_symlink() {
                    return Err(ScanError::Symlink(entry.into_path()));
                }
                let Some(stem) = entry
                    .file_name()
                    .to_str()
                    .filter(|name| excluded.is_none_or(|excluded| !name.ends_with(excluded)))
                    .and_then(|name| name.strip_suffix(suffix))
                else {
                    continue;
                };
                if !entry.file_type().is_file() {
                    continue;
                }

                // Use the path relative to this search directory, removing the test suffix.
                let relative = entry
                    .path()
                    .strip_prefix(dir)
                    .expect("walkdir yields paths below its root");
                let mut components = relative
                    .parent()
                    .into_iter()
                    .flat_map(Path::components)
                    .map(|c| c.as_os_str().to_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| ScanError::InvalidModuleName {
                        path: entry.path().to_owned(),
                        reason: "the path is not valid UTF-8".into(),
                    })?;
                components.push(stem.to_owned());
                let path = entry.into_path();
                if let Some(first) = files.insert(components, path.clone()) {
                    return Err(ScanError::DuplicateModule {
                        first,
                        second: path,
                    });
                }
            }
        }
        if files.is_empty() {
            return Err(ScanError::NoFiles {
                suffix: suffix.to_owned(),
                dirs: dirs.iter().map(|dir| dir.as_ref().to_owned()).collect(),
            });
        }

        // Validate paths during scanning so callers can retrieve modules without errors.
        for (components, path) in &files {
            module_path(components).map_err(|reason| ScanError::InvalidModuleName {
                path: path.clone(),
                reason,
            })?;
        }
        Ok(Self { files })
    }

    /// Returns full module paths sorted lexicographically by path components.
    pub fn modules(&self) -> Vec<ModulePath> {
        self.files
            .keys()
            .map(|components| module_path(components).expect("module paths are checked by scan"))
            .collect()
    }

    // Look up a path after the router has removed the mounted root prefix.
    fn file(&self, path: &ModulePath) -> Result<&PathBuf, ResolveError> {
        self.files.get(&path.components).ok_or_else(|| {
            ResolveError::ModuleNotFound(path.clone(), "no test file at this path".into())
        })
    }
}

// Convert relative file-path components to a `package::` module path.
// Check each component before parsing the full path so invalid names
// produce a diagnostic that identifies the offending component.
fn module_path(components: &[String]) -> Result<ModulePath, String> {
    for component in components {
        let mut chars = component.chars();
        let valid = chars
            .next()
            .is_some_and(|first| first.is_alphabetic() || first == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_')
            && component != "_";
        if !valid {
            return Err(format!("`{component}` is not a WESL identifier"));
        }
    }
    let path = std::iter::once(TestFiles::ROOT)
        .chain(components.iter().map(String::as_str))
        .collect::<Vec<_>>()
        .join("::");
    path.parse()
        .map_err(|e| format!("invalid module path {path}: {e}"))
}

impl Resolver for TestFiles {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, ResolveError> {
        let file = self.file(path)?;
        let source = fs::read_to_string(file)
            .map_err(|_| ResolveError::FileNotFound(file.clone(), "test file".into()))?;
        Ok(source.into())
    }

    fn display_name(&self, path: &ModulePath) -> Option<String> {
        self.file(path).ok().map(|file| file.display().to_string())
    }

    fn fs_path(&self, path: &ModulePath) -> Result<PathBuf, ResolveError> {
        self.file(path).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, TestInput, compile};
    use wesl::resolver::{FileResolver, Router};

    fn write(dir: &Path, path: &str, source: &str) {
        let path = dir.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, source).unwrap();
    }

    #[test]
    fn test_files_compile_beside_the_library_they_import() {
        let dir = tempfile::tempdir().unwrap();
        // Verify that library-local `package::` imports still resolve when mounted.
        write(
            dir.path(),
            "math/half.wesl",
            "public fn half(x: u32) -> u32 { return x / 2u; }",
        );
        write(
            dir.path(),
            "math/div.wesl",
            "import package::math::half::half; public fn quarter(x: u32) -> u32 { return half(half(x)); }",
        );
        write(
            dir.path(),
            "math/div.test.wesl",
            "import lib::math::div::quarter; @expects(2u) fn test_quarter() -> u32 { return quarter(8u); }",
        );
        write(
            dir.path(),
            "b.test.wesl",
            "@expects(1u) fn test_b() -> u32 { return 1u; }",
        );
        write(
            dir.path(),
            "a.test.wesl",
            "@expects(1u) fn test_a() -> u32 { return 1u; }",
        );
        write(dir.path(), "notes.txt", "");

        let files = TestFiles::scan(&[dir.path()], ".test.wesl").unwrap();
        let modules = files.modules();
        let names: Vec<_> = modules.iter().map(ToString::to_string).collect();
        assert_eq!(names, ["package::a", "package::b", "package::math::div"]);

        let mut router = Router::new();
        router.mount_resolver("lib".parse().unwrap(), FileResolver::new(dir.path()));
        router.mount_resolver(TestFiles::ROOT.parse().unwrap(), files);
        let plan = compile(
            &TestInput {
                resolver: &router,
                modules,
            },
            &CompileOptions::default(),
        )
        .unwrap()
        .plans
        .remove(0)
        .1;
        let functions: Vec<_> = plan
            .tests()
            .iter()
            .map(|t| t.id().function.as_str())
            .collect();
        assert_eq!(functions, ["test_a", "test_b", "test_quarter"]);
    }

    #[test]
    fn duplicate_modules_missing_dirs_and_empty_scans_fail() {
        let (one, two) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        write(one.path(), "x/y.test.wesl", "");
        write(two.path(), "x/y.test.wesl", "");
        let error = TestFiles::scan(&[one.path(), two.path()], ".test.wesl").unwrap_err();
        assert!(error.to_string().contains("same module"), "{error:#}");

        let missing = one.path().join("missing");
        assert!(TestFiles::scan(&[&missing], ".test.wesl").is_err());
        assert!(TestFiles::scan(&[one.path()], ".spec.wesl").is_err());
    }

    #[test]
    fn shader_scans_skip_test_files() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "a.wesl", "");
        write(dir.path(), "a.test.wesl", "");
        write(dir.path(), "nested/b.wesl", "");
        write(dir.path(), "nested/b.test.wesl", "");
        write(dir.path(), "notes.txt", "");
        let files = TestFiles::scan_shaders(&[dir.path()], ".test.wesl").unwrap();
        let names: Vec<_> = files.modules().iter().map(ToString::to_string).collect();
        assert_eq!(names, ["package::a", "package::nested::b"]);

        // With another test suffix, `a.test.wesl` is a shader whose stem
        // `a.test` is not a WESL identifier.
        let error = TestFiles::scan_shaders(&[dir.path()], ".spec.wesl").unwrap_err();
        assert!(
            matches!(error, ScanError::InvalidModuleName { .. }),
            "{error}"
        );
        assert!(TestFiles::scan_shaders(&[dir.path()], "").is_err());
    }

    #[test]
    fn paths_that_are_not_identifiers_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "my-dir/x.test.wesl", "");
        let error = TestFiles::scan(&[dir.path()], ".test.wesl").unwrap_err();
        assert!(format!("{error:#}").contains("my-dir"), "{error:#}");
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "real.test.wesl", "");
        std::os::unix::fs::symlink(
            dir.path().join("real.test.wesl"),
            dir.path().join("link.test.wesl"),
        )
        .unwrap();
        let error = TestFiles::scan(&[dir.path()], ".test.wesl").unwrap_err();
        assert!(error.to_string().contains("symlinks"), "{error:#}");
    }
}
