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
/// Each mode and test module has one file under `dir`, shared by all test
/// configurations and workgroup sizes. Module paths become directories:
/// `package::math::div` in mode `default` produces
/// `default/package/math/div.wgsl`.
///
/// Files include the shader code and entry points that run tests and setup
/// steps. To run an exported workgroup test, supply its size through the
/// generated `override`, which has no default value.
///
/// The export does not include configured override values, workgroup sizes,
/// buffer allocation settings, or setup execution order. These must be
/// supplied separately when running the shader outside niffer.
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
        for test in plan.tests() {
            let id = test.id();
            let module = id.module.replace("::", "/");
            let target = dir.join(&mode.name).join(format!("{module}.wgsl"));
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
