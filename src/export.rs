use crate::{Mode, TestPlan};
use anyhow::{Context, Result};
use std::{collections::BTreeSet, fs, path::Path};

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
pub fn write_wgsl(dir: &Path, plans: &[(Mode, TestPlan)]) -> Result<usize> {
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
                fs::create_dir_all(parent)
                    .with_context(|| format!("could not create {}", parent.display()))?;
            }
            fs::write(&target, test.wgsl())
                .with_context(|| format!("could not write {}", target.display()))?;
        }
    }
    Ok(written.len())
}
