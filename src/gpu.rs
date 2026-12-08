use super::{PlannedTest, RunError, Step, TestBuffer, TestOutcome, TestPlan, TestReport};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::sync::Arc;

/// Runs compiled tests on a GPU and returns typed results.
///
/// Use [`Self::new`] for automatic adapter selection or [`Self::from_device`]
/// to reuse an application's device. Reuse the runner across plans to avoid
/// reopening the device. See [`Self::run`] for result handling.
pub struct Runner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: Option<wgpu::AdapterInfo>,
}

impl Runner {
    /// Creates a runner from a device and its matching queue.
    ///
    /// Enable `wgpu::Features::SUBGROUP` on the device if your plans require it.
    /// This runner cannot report adapter details through [`Self::adapter_info`].
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            adapter_info: None,
        }
    }

    /// Limits enabled on this device, including caller-owned devices.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    /// Whether the execution device has subgroup support enabled.
    pub fn supports_subgroups(&self) -> bool {
        self.device.features().contains(wgpu::Features::SUBGROUP)
    }

    /// Adapter details when the runner created the device itself.
    pub fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// Checks whether the device supports the test's subgroup and resource needs.
    ///
    /// Returns an error for unsupported subgroups or exceeded dispatch, workgroup
    /// storage, test-buffer, or result-buffer limits. Includes setup dispatches.
    /// No GPU work is submitted; pipeline
    /// creation during [`Self::run`] may still reject other shader requirements.
    pub fn check_limits(&self, test: &PlannedTest) -> Result<()> {
        ensure!(
            !test.enable_subgroups || self.supports_subgroups(),
            "GPU test requires the SUBGROUP device feature"
        );
        check_test_limits(test, &self.device.limits())
    }

    /// Selects a GPU and opens a device for running tests.
    ///
    /// Uses the adapter's compute and buffer limits, and enables
    /// `wgpu::Features::SUBGROUP` when supported. To influence selection, set:
    ///
    /// - `WGPU_BACKEND`: allowed backends, for example `vulkan`, `metal`, `dx12`, or `gl`.
    /// - `WGPU_POWER_PREF`: `low` or `high` power preference.
    ///
    /// Use [`Self::from_device`] for custom adapter selection, features, or limits.
    ///
    /// # Errors
    ///
    /// Returns [`RunError`] if no suitable adapter is available or the device
    /// cannot be opened.
    pub async fn new() -> std::result::Result<Self, RunError> {
        Self::open().await.map_err(|e| RunError {
            test: None,
            completed: TestReport::default(),
            diagnostic: format!("{e:#}"),
        })
    }

    async fn open() -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env().unwrap_or_default(),
                ..Default::default()
            })
            .await
            .context("GPU tests NOT RUN: no GPU adapter available")?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: compute_limits(&adapter.limits()),
                required_features: adapter.features() & wgpu::Features::SUBGROUP,
                ..Default::default()
            })
            .await
            .context("GPU tests NOT RUN: could not open the GPU device")?;
        Ok(Self {
            device,
            queue,
            adapter_info: Some(info),
        })
    }

    /// Runs the tests in `plan` and returns their values and assertion failures.
    ///
    /// A value that differs from its expectation is an assertion failure, not
    /// an `Err`. Use [`TestReport::is_success`] to check whether all tests passed.
    /// Each test gets fresh storage buffers shared with its ordered setup steps.
    /// Private and workgroup state start fresh for each dispatch.
    ///
    /// This call blocks until execution finishes. Use a worker thread if your
    /// application needs to remain responsive.
    ///
    /// # Errors and partial results
    ///
    /// Returns [`RunError`] if execution cannot finish. Results follow plan
    /// order, and [`RunError::completed`] contains only results before the
    /// first error in that order. An absent result does not guarantee that
    /// the test was never executed.
    ///
    /// # Example
    ///
    /// Print each mismatch and return whether all tests passed:
    ///
    /// ```no_run
    /// use niffer::{Runner, RunError, TestPlan};
    ///
    /// fn check(runner: &Runner, plan: &TestPlan) -> Result<bool, RunError> {
    ///     // Return early if execution fails; otherwise inspect test failures.
    ///     let report = runner.run(plan)?;
    ///     for outcome in &report.outcomes {
    ///         for failure in &outcome.failures {
    ///             eprintln!("{:?}, lane {}, {:?}: expected {}, received {}",
    ///                 outcome.id, failure.lane, failure.component,
    ///                 failure.expected, failure.actual);
    ///         }
    ///     }
    ///     Ok(report.is_success())
    /// }
    /// ```
    pub fn run(&self, plan: &TestPlan) -> std::result::Result<TestReport, RunError> {
        // Group adjacent tests that share shader source so each batch can reuse
        // a shader module. Override values apply per pipeline, so tests with
        // different values still share a batch. Run batches in parallel.
        let batches: Vec<_> = plan
            .tests()
            .chunk_by(|a, b| Arc::ptr_eq(&a.wgsl, &b.wgsl))
            .collect();
        let results: Vec<_> = batches
            .into_par_iter()
            .map(|batch| pollster::block_on(self.run_batch(batch)))
            .collect();

        // Return results before the first error in plan order, even if later
        // batches have already finished.
        let mut report = TestReport::default();
        for (outcomes, stop) in results {
            report.outcomes.extend(outcomes);
            if let Some((test, error)) = stop {
                return Err(RunError {
                    test: Some(test.id().clone()),
                    completed: report,
                    diagnostic: format!("{error:#}"),
                });
            }
        }
        Ok(report)
    }

    // Run a batch whose tests share shader source.
    // Return outcomes in batch order, stopping before the first error. Also
    // return the affected test and its error, if any.
    async fn run_batch<'a>(
        &self,
        batch: &'a [PlannedTest],
    ) -> (Vec<TestOutcome>, Option<(&'a PlannedTest, anyhow::Error)>) {
        // Check device support and run only tests before the first limit error.
        let mut stop = None;
        let mut runnable = batch.len();
        for (index, test) in batch.iter().enumerate() {
            if let Err(error) = self.check_limits(test) {
                stop = Some((index, error));
                runnable = index;
                break;
            }
        }
        let dispatches: Vec<_> = batch[..runnable]
            .iter()
            .map(|test| Dispatch {
                entry_point: test.entry_point(),
                constants: test.constants(),
                workgroup_size: test.workgroup_size(),
                slots: test.slots(),
                buffers: &test.buffers,
                setup: &test.setup,
                bindings: &test.bindings,
            })
            .collect();

        // These tests precede any limit error, so an execution error here
        // becomes the first error in the batch.
        let mut slots = Vec::new();
        if let Some(first) = batch.first()
            && !dispatches.is_empty()
        {
            let (results, error) = self.execute(first.wgsl(), &dispatches).await;
            slots = results;
            if error.is_some() {
                stop = error;
            }
        }
        let outcomes = batch
            .iter()
            .zip(&slots)
            .map(|(test, slots)| super::report::evaluate(test, slots))
            .collect();
        (outcomes, stop.map(|(index, error)| (&batch[index], error)))
    }

    // Run each entry point in `dispatches` as one workgroup, using `wgsl`
    // and each dispatch's override values, after its setup steps. Each
    // dispatch has a separate, initially zeroed result buffer and its own
    // freshly filled storage buffers.
    //
    // Submit only dispatches before the first preparation error. Return their
    // result words in order, plus the failing dispatch's index and error.
    // A shader or submission failure returns no results and error index 0.
    async fn execute(
        &self,
        wgsl: &str,
        dispatches: &[Dispatch<'_>],
    ) -> (Vec<Vec<u32>>, Option<(usize, anyhow::Error)>) {
        // Create one shader module shared by all dispatches.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        if let Some(error) = scope.pop().await {
            return (
                Vec::new(),
                Some((0, anyhow::anyhow!("GPU rejected the test harness: {error}"))),
            );
        }

        // Prepare dispatches in parallel. Submit only those before the first
        // preparation error, preserving their input order.
        let attempts: Vec<_> = dispatches
            .par_iter()
            .map(|dispatch| pollster::block_on(self.prepare(&module, dispatch)))
            .collect();
        let mut prepared = Vec::new();
        let mut stop = None;
        for (index, attempt) in attempts.into_iter().enumerate() {
            match attempt {
                Ok(ready) => prepared.push(ready),
                Err(error) => {
                    stop = Some((index, error));
                    break;
                }
            }
        }

        match self.submit(&prepared).await {
            Ok(results) => (results, stop),
            Err(error) => (Vec::new(), Some((0, error))),
        }
    }

    // Create the GPU resources for one dispatch of `module`, applying the
    // dispatch's override values. Return an error if device limits are exceeded
    // or validation rejects the pipeline, buffers, or their bindings.
    async fn prepare(
        &self,
        module: &wgpu::ShaderModule,
        dispatch: &Dispatch<'_>,
    ) -> Result<Prepared> {
        let constants: Vec<_> = dispatch
            .constants
            .iter()
            .map(|(key, value)| (key.as_str(), *value))
            .collect();

        // Check that the workgroup and result buffer fit the device limits.
        let size = (dispatch.slots * size_of::<u32>()) as u64;
        let limits = self.device.limits();
        ensure!(
            dispatch.workgroup_size <= limits.max_compute_invocations_per_workgroup
                && dispatch.workgroup_size <= limits.max_compute_workgroup_size_x,
            "workgroup size {} exceeds device limits",
            dispatch.workgroup_size
        );
        ensure!(
            size <= limits.max_buffer_size && size <= limits.max_storage_buffer_binding_size,
            "test result buffer exceeds device limits"
        );

        for buffer in dispatch.buffers {
            let bytes = u64::from(buffer.words) * 4;
            ensure!(
                bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size,
                "test storage buffer of {bytes} bytes exceeds device limits"
            );
        }

        // Create the compute pipelines, setup steps first, and return any
        // validation error.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let create = |entry_point: &str| {
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: None,
                    module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
        };
        let setup: Vec<_> = dispatch
            .setup
            .iter()
            .map(|step| create(&step.entry_point))
            .collect();
        let pipeline = create(dispatch.entry_point);
        if let Some(error) = scope.pop().await {
            bail!("GPU rejected the test harness: {error}");
        }

        // Create the test's storage buffers, each filled with its value.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let storage: Vec<_> = dispatch
            .buffers
            .iter()
            .map(|buffer| self.filled_buffer(buffer))
            .collect::<Result<_>>()?;

        // Bind each setup step's storage buffers. A step that uses them still
        // has a group 0 in its layout, with no bindings, which needs an empty
        // bind group.
        let mut steps: Vec<_> = setup
            .into_iter()
            .zip(dispatch.setup)
            .map(|(pipeline, step)| {
                let groups = if step.bindings.is_empty() {
                    Vec::new()
                } else {
                    vec![
                        self.bind_group(&pipeline, 0, &[]),
                        self.storage_bind_group(&pipeline, &step.bindings, &storage),
                    ]
                };
                (pipeline, groups)
            })
            .collect();

        // Allocate GPU results and a buffer readable by the CPU, then bind
        // the results, and any storage buffers, to the validated pipeline.
        let results = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut groups = vec![self.bind_group(&pipeline, 0, &[results.as_entire_binding()])];
        if !dispatch.bindings.is_empty() {
            groups.push(self.storage_bind_group(&pipeline, dispatch.bindings, &storage));
        }
        if let Some(error) = scope.pop().await {
            bail!("GPU rejected the test harness: {error}");
        }
        steps.push((pipeline, groups));
        Ok(Prepared {
            steps,
            results,
            readback,
            size,
        })
    }

    // Creates a storage buffer of `buffer.words` words, each set to
    // `buffer.fill`. Fails if the new buffer's memory cannot be written.
    fn filled_buffer(&self, buffer: &TestBuffer) -> Result<wgpu::Buffer> {
        let created = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(buffer.words) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        let contents: Vec<u8> =
            std::iter::repeat_n(buffer.fill.to_le_bytes(), buffer.words as usize)
                .flatten()
                .collect();
        created
            .slice(..)
            .get_mapped_range_mut()?
            .copy_from_slice(&contents);
        created.unmap();
        Ok(created)
    }

    // Creates a bind group for `group` of `pipeline`'s automatic layout, with
    // `resources` at bindings 0, 1, and so on.
    fn bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        group: u32,
        resources: &[wgpu::BindingResource<'_>],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: resource.clone(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(group),
            entries: &entries,
        })
    }

    // Creates the test storage bind group for `pipeline`: each binding in
    // `bindings` gets the buffer in `storage` at its paired index.
    fn storage_bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bindings: &[(u32, usize)],
        storage: &[wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: storage[buffer].as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(super::compile::TEST_GROUP),
            entries: &entries,
        })
    }

    // Submit one workgroup per prepared pipeline, after its setup steps, and
    // wait for the results. Return each dispatch's result words in input
    // order, or an error if the device rejects the commands, or waiting for
    // the GPU or reading a buffer fails. Empty input returns no results.
    async fn submit(&self, prepared: &[Prepared]) -> Result<Vec<Vec<u32>>> {
        if prepared.is_empty() {
            return Ok(Vec::new());
        }

        // Record the GPU work and copy its results into CPU-readable buffers.
        // Report commands the device rejects as an error rather than a panic.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            // Each test's setup steps run first, as separate dispatches, so
            // later steps and the test see their storage writes.
            for ready in prepared {
                for (pipeline, groups) in &ready.steps {
                    pass.set_pipeline(pipeline);
                    for (index, group) in groups.iter().enumerate() {
                        pass.set_bind_group(index as u32, group, &[]);
                    }
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
        for ready in prepared {
            encoder.copy_buffer_to_buffer(&ready.results, 0, &ready.readback, 0, ready.size);
        }
        let submission = self.queue.submit([encoder.finish()]);
        if let Some(error) = scope.pop().await {
            bail!("GPU rejected the test commands: {error}");
        }

        // Request CPU access to every result buffer, then wait for this
        // submission and all buffer access requests to finish.
        let (sender, receiver) = std::sync::mpsc::channel();
        for ready in prepared {
            let sender = sender.clone();
            ready
                .readback
                .map_async(wgpu::MapMode::Read, .., move |result| {
                    let _ = sender.send(result);
                });
        }
        drop(sender);
        self.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        })?;
        for _ in prepared {
            receiver.recv()??;
        }

        // Read each result as a 32-bit word; report evaluation interprets
        // these bits using the test's expected type.
        prepared
            .iter()
            .map(|ready| {
                let bytes = ready.readback.get_mapped_range(..)?;
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&chunk| u32::from_le_bytes(chunk))
                    .collect())
            })
            .collect()
    }
}

// Describes one shader entry point to run as a single workgroup.
struct Dispatch<'a> {
    // Name of the compute function to run in the supplied shader.
    entry_point: &'a str,
    // Pipeline override values for this entry point, keyed by name or `@id`.
    constants: &'a [(String, f64)],
    // Total number of lanes in the workgroup, used to check device limits.
    workgroup_size: u32,
    // Number of 32-bit words to allocate for all lanes' results.
    slots: usize,
    // Storage buffers to create fresh for this dispatch and its setup steps.
    buffers: &'a [TestBuffer],
    // Entry points to run first, in order, each with its storage bindings.
    setup: &'a [Step],
    // The entry point's own storage bindings, as indices into `buffers`.
    bindings: &'a [(u32, usize)],
}

// Holds the pipelines and buffers needed to submit one test and read its results.
struct Prepared {
    // Each dispatch's pipeline and bind groups, indexed by group: the setup
    // steps in order, then the test entry point.
    steps: Vec<(wgpu::ComputePipeline, Vec<wgpu::BindGroup>)>,
    results: wgpu::Buffer,
    readback: wgpu::Buffer,
    // Size in bytes of both `results` and `readback`.
    size: u64,
}

// Request only the capabilities the runner uses, preserving defaults elsewhere.
fn compute_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_compute_invocations_per_workgroup: adapter.max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x: adapter.max_compute_workgroup_size_x,
        max_compute_workgroup_storage_size: adapter.max_compute_workgroup_storage_size,
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..Default::default()
    }
}

fn check_test_limits(test: &PlannedTest, limits: &wgpu::Limits) -> Result<()> {
    ensure!(
        test.workgroup_size() <= limits.max_compute_invocations_per_workgroup
            && test.workgroup_size() <= limits.max_compute_workgroup_size_x,
        "workgroup size {} exceeds device limits",
        test.workgroup_size()
    );
    ensure!(
        test.workgroup_storage_bytes() <= u64::from(limits.max_compute_workgroup_storage_size),
        "workgroup storage requires {} bytes, device supports {}",
        test.workgroup_storage_bytes(),
        limits.max_compute_workgroup_storage_size
    );
    let bytes = u64::try_from(test.slots())?
        .checked_mul(4)
        .context("test result buffer size overflow")?;
    ensure!(
        bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size,
        "test result buffer requires {bytes} bytes, exceeding device limits"
    );
    for bytes in test.storage_buffer_bytes() {
        ensure!(
            bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size,
            "test storage buffer requires {bytes} bytes, exceeding device limits"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resource_test() -> PlannedTest {
        use super::super::{CompileOptions, Configuration, TestInput};
        let mut resolver = wesl::resolver::VirtualResolver::new();
        let path = "package::resources".parse().unwrap();
        resolver.add_module(
            path,
            r#"
            override count: u32 = 1u;
            var<workgroup> first: array<u32, count>;
            var<workgroup> second: array<u32, count>;
            var<workgroup> unused: array<u32, 100000>;
            @expects(vec2u(1u, 2u))
            fn test_scratch(lane: u32) -> vec2u {
                first[lane] = 1u;
                second[lane] = 2u;
                workgroupBarrier();
                return vec2u(first[lane], second[lane]);
            }
        "#
            .to_owned()
            .into(),
        );
        let mut config = Configuration::new("large", 257);
        config.constants.insert("count".into(), 257.0);
        let plan = super::super::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec!["package::resources".parse().unwrap()],
            },
            &CompileOptions {
                workgroups: vec![config],
                ..Default::default()
            },
        )
        .unwrap();
        plan.tests()[0].clone()
    }

    #[test]
    fn specialized_scratch_and_result_limits_are_checked_without_a_gpu() {
        let test = resource_test();
        // Each live array is independently rounded to the WebGPU 16-byte unit;
        // dead globals do not contribute, and override sizes are resolved.
        assert_eq!(test.workgroup_storage_bytes(), 2080);
        let mut limits = wgpu::Limits {
            max_compute_invocations_per_workgroup: 257,
            max_compute_workgroup_size_x: 257,
            max_compute_workgroup_storage_size: 2080,
            max_buffer_size: 2056,
            max_storage_buffer_binding_size: 2056,
            ..Default::default()
        };
        check_test_limits(&test, &limits).unwrap();
        limits.max_compute_workgroup_storage_size = 2079;
        assert!(
            check_test_limits(&test, &limits)
                .unwrap_err()
                .to_string()
                .contains("workgroup storage")
        );
        limits.max_compute_workgroup_storage_size = 2080;
        limits.max_buffer_size = 2055;
        assert!(
            check_test_limits(&test, &limits)
                .unwrap_err()
                .to_string()
                .contains("result buffer")
        );
        limits.max_buffer_size = 2056;
        limits.max_storage_buffer_binding_size = 2055;
        assert!(
            check_test_limits(&test, &limits)
                .unwrap_err()
                .to_string()
                .contains("result buffer")
        );
        limits.max_storage_buffer_binding_size = 2056;
        limits.max_compute_workgroup_size_x = 256;
        assert!(
            check_test_limits(&test, &limits)
                .unwrap_err()
                .to_string()
                .contains("workgroup size")
        );
        limits.max_compute_workgroup_size_x = 257;
        limits.max_compute_invocations_per_workgroup = 256;
        assert!(
            check_test_limits(&test, &limits)
                .unwrap_err()
                .to_string()
                .contains("workgroup size")
        );
    }

    #[test]
    fn setup_storage_and_buffer_sizes_are_checked_without_a_gpu() {
        use super::super::{CompileOptions, TestInput};
        let mut resolver = wesl::resolver::VirtualResolver::new();
        resolver.add_module(
            "package::storage".parse().unwrap(),
            r#"
            @group(1) @binding(0) var<storage, read_write> table: array<u32>;
            var<workgroup> small: array<u32, 4>;
            var<workgroup> large: array<u32, 64>;
            fn fill(lane: u32) { large[lane] = lane; workgroupBarrier(); table[lane] = large[0]; }
            @buffer(table, 1000u, 0u) @setup(fill)
            @expects(0u)
            fn test_after_fill(lane: u32) -> u32 { small[lane] = table[lane]; return small[lane]; }
        "#
            .to_owned()
            .into(),
        );
        let plan = super::super::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec!["package::storage".parse().unwrap()],
            },
            &CompileOptions::default(),
        )
        .unwrap();
        let test = &plan.tests()[0];
        // The setup step's 256-byte array, not the test's 16-byte one, sets
        // the requirement, since each step is its own dispatch.
        assert_eq!(test.workgroup_storage_bytes(), 256);
        assert_eq!(test.storage_buffer_bytes(), vec![4000]);
        let mut limits = wgpu::Limits {
            max_compute_workgroup_storage_size: 256,
            max_buffer_size: 4000,
            max_storage_buffer_binding_size: 4000,
            ..Default::default()
        };
        check_test_limits(test, &limits).unwrap();
        limits.max_compute_workgroup_storage_size = 255;
        assert!(
            check_test_limits(test, &limits)
                .unwrap_err()
                .to_string()
                .contains("workgroup storage")
        );
        limits.max_compute_workgroup_storage_size = 256;
        limits.max_storage_buffer_binding_size = 3999;
        assert!(
            check_test_limits(test, &limits)
                .unwrap_err()
                .to_string()
                .contains("storage buffer")
        );
        limits.max_storage_buffer_binding_size = 4000;
        limits.max_buffer_size = 3999;
        assert!(
            check_test_limits(test, &limits)
                .unwrap_err()
                .to_string()
                .contains("storage buffer")
        );
    }

    #[test]
    fn device_request_enables_adapter_compute_resources() {
        let adapter = wgpu::Limits {
            max_compute_invocations_per_workgroup: 1024,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroup_storage_size: 32768,
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 29,
            ..Default::default()
        };
        // Every copied field differs from its default, so a dropped copy fails.
        let defaults = wgpu::Limits::default();
        assert_ne!(adapter.max_buffer_size, defaults.max_buffer_size);
        assert_ne!(
            adapter.max_storage_buffer_binding_size,
            defaults.max_storage_buffer_binding_size
        );
        let requested = compute_limits(&adapter);
        assert_eq!(requested.max_compute_invocations_per_workgroup, 1024);
        assert_eq!(requested.max_compute_workgroup_size_x, 1024);
        assert_eq!(requested.max_compute_workgroup_storage_size, 32768);
        assert_eq!(requested.max_buffer_size, adapter.max_buffer_size);
        assert_eq!(
            requested.max_storage_buffer_binding_size,
            adapter.max_storage_buffer_binding_size
        );
    }

    // Check that every lane receives the reduction result in 2D and 3D
    // workgroups, using the runner's usual execution and result-reading code.
    #[test]
    fn dimensional_reduction_runs_on_every_lane() {
        // Add the linear lane indices into a shared total. After all lanes
        // reach the barrier, each writes the same total to its output slot.
        let wgsl = r#"
            override WORKGROUP_SIZE_X: u32;
            override WORKGROUP_SIZE_Y: u32;
            override WORKGROUP_SIZE_Z: u32;
            @group(0) @binding(0) var<storage, read_write> sums: array<u32>;
            var<workgroup> total: atomic<u32>;

            @compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
            fn main(@builtin(local_invocation_index) index: u32) {
                atomicAdd(&total, index);
                workgroupBarrier();
                sums[index] = atomicLoad(&total);
            }
        "#;
        pollster::block_on(async {
            let runner = Runner::new().await.unwrap();
            for (x, y, z) in [(1, 1, 1), (3, 7, 1), (2, 3, 5), (8, 4, 1)] {
                let constants: Vec<_> = [
                    ("WORKGROUP_SIZE_X", x),
                    ("WORKGROUP_SIZE_Y", y),
                    ("WORKGROUP_SIZE_Z", z),
                ]
                .into_iter()
                .map(|(name, value)| (name.to_owned(), f64::from(value)))
                .collect();
                let size = x * y * z;
                let dispatch = Dispatch {
                    entry_point: "main",
                    constants: &constants,
                    workgroup_size: size,
                    slots: size as usize,
                    buffers: &[],
                    setup: &[],
                    bindings: &[],
                };
                let (results, error) = runner.execute(wgsl, &[dispatch]).await;
                assert!(error.is_none(), "{:?}", error.map(|(_, e)| e));
                assert_eq!(results, vec![vec![size * (size - 1) / 2; size as usize]]);
            }
        });
    }
}
