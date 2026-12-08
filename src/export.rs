use crate::{Mode, TestPlan};
use std::{
    collections::BTreeSet,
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
/// Files are saved under `dir` as
/// `<mode>/<module path>.<configuration>.wgsl`, with `::` in module paths
/// replaced by directory separators. For example, `package::math::div` with
/// configuration `workgroup_size=8` in mode `default` is saved as
/// `default/package/math/div.workgroup_size=8.wgsl`.
///
/// - Tests in the same mode, module, and configuration share one file.
/// - Each file includes compute entry points for its tests and setup steps.
/// - Pipeline override values, buffer allocation settings, and setup execution
///   order are not saved alongside the shader code.
///
/// # Destination
///
/// Missing directories are created and matching files are overwritten. Use a
/// new or empty output directory to avoid keeping files from earlier exports.
/// Avoid path separators in mode and configuration labels, which become part
/// of the file paths.
///
/// # Errors
///
/// Returns an error if a directory cannot be created or a file cannot be written.
pub fn write_wgsl(dir: &Path, plans: &[(Mode, TestPlan)]) -> Result<usize, ExportError> {
    let mut written = BTreeSet::new();
    for (mode, plan) in plans {
        for test in plan.tests() {
            let id = test.id();
            let module = id.module.replace("::", "/");
            let target = dir
                .join(&mode.name)
                .join(format!("{module}.{}.wgsl", id.configuration));
            if !written.insert(target.clone()) {
                continue;
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|source| ExportError {
                    path: parent.to_owned(),
                    source,
                })?;
            }
            fs::write(&target, test.wgsl()).map_err(|source| ExportError {
                path: target.clone(),
                source,
            })?;
        }
    }
    Ok(written.len())
}
