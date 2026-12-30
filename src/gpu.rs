use crate::{
    PlannedTest, SkipReason, Status, TestOutcome, TestPlan, TestReport,
    plan::{BufferInit, MetalMath, Resource, TestBuffer},
    texture::{TestSampler, TestTexture},
};
use anyhow::{Result, bail};
use rayon::prelude::*;
use std::sync::Arc;

/// A failure to select a GPU or open it for testing with [`Runner::new`].
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    /// No suitable GPU was available with the requested backend settings.
    #[error("no GPU adapter available")]
    NoAdapter(#[source] wgpu::RequestAdapterError),
    /// A GPU was found, but it could not be opened for testing.
    #[error("could not open the GPU device")]
    OpenDevice(#[source] wgpu::RequestDeviceError),
}

/// A device requirement that a test does not meet, reported by [`Runner::check_limits`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LimitError {
    /// The test needs operations that let groups of GPU lanes cooperate, but
    /// `wgpu::Features::SUBGROUP` is not enabled on the device.
    #[error("GPU test requires the SUBGROUP device feature")]
    MissingSubgroups,
    /// The test runs more lanes (parallel invocations) than the device allows in one workgroup.
    #[error("workgroup size {size} exceeds device limits")]
    WorkgroupSize {
        /// Number of lanes requested by the test.
        size: u32,
    },
    /// A test or setup dispatch exceeds the per-axis workgroup limit.
    #[error(
        "dispatch {dispatch:?} exceeds the device limit of {supported} workgroups per dimension"
    )]
    Dispatch {
        /// Workgroup counts along X, Y and Z.
        dispatch: [u32; 3],
        /// Largest supported count on any one axis.
        supported: u32,
    },
    /// The test or a setup step needs more memory shared between lanes than the device allows.
    #[error("workgroup storage requires {required} bytes, device supports {supported}")]
    WorkgroupStorage {
        /// Largest shared-memory requirement among the test and its setup steps, in bytes.
        required: u64,
        /// Maximum shared memory per workgroup supported by the device, in bytes.
        supported: u32,
    },
    /// The combined results from all lanes need a buffer larger than the device allows.
    #[error("test result buffer requires {bytes} bytes, exceeding device limits")]
    ResultBuffer {
        /// Required result buffer size, in bytes.
        bytes: u64,
    },
    /// A storage buffer declared with `@buffer` exceeds the device
    /// limit for a buffer or storage binding.
    #[error("test storage buffer requires {bytes} bytes, exceeding device limits")]
    StorageBuffer {
        /// Required storage buffer size, in bytes.
        bytes: u64,
    },
    /// The requested width, height or depth exceeds the device limit for this texture.
    #[error("test texture size {size:?} exceeds the device limit of {supported} texels per axis")]
    TextureSize {
        /// Requested width, height and depth in texels, omitting unused dimensions.
        size: Vec<u32>,
        /// Maximum texels per axis for this kind of texture (1D, 2D or 3D).
        supported: u32,
    },
}

/// Runs compiled tests on a GPU and returns typed results.
///
/// Use [`Self::new`] for automatic adapter selection or [`Self::from_device`]
/// to reuse an application's device. Reuse the runner across plans to avoid
/// reopening the device. See [`Self::run`] for result handling.
pub struct Runner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: Option<wgpu::AdapterInfo>,
    metal_strict_math: bool,
}

impl Runner {
    /// Sets the default for tests and setup steps on Metal. Pass `true` to
    /// preserve the order of floating-point operations and use precise math
    /// functions. The default is `false` (relaxed).
    ///
    /// A test's [`@metal_math`](PlannedTest::metal_math) attribute overrides
    /// this default for the test and its setup steps. Other GPU backends
    /// ignore both settings and still run the test.
    #[must_use]
    pub fn with_metal_strict_math(mut self, enabled: bool) -> Self {
        self.metal_strict_math = enabled;
        self
    }

    /// Creates a runner from a device and its matching queue.
    ///
    /// Enable `wgpu::Features::SUBGROUP` on the device if your plans require it.
    /// [`Self::adapter_info`] returns `None` for this runner.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            metal_strict_math: false,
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

    /// Checks whether the test's known requirements fit this device.
    ///
    /// Checks subgroup support, lane count, dispatch dimensions, workgroup memory (including
    /// setup steps), and storage and result buffer sizes without running GPU work.
    /// [`Self::run`] also validates the shader and creates its GPU resources;
    /// either step may fail after this check passes.
    ///
    /// # Errors
    ///
    /// Returns [`LimitError`] for the first unsupported feature or exceeded limit.
    pub fn check_limits(&self, test: &PlannedTest) -> Result<(), LimitError> {
        check_test(test, &self.device.limits(), self.supports_subgroups())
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
    /// This call waits for GPU selection and device creation to finish or fail.
    /// Use a worker thread if your application needs to remain responsive.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::NoAdapter`] if no suitable GPU is available, or
    /// [`DeviceError::OpenDevice`] if the selected GPU cannot be opened.
    pub fn new() -> Result<Self, DeviceError> {
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, DeviceError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env().unwrap_or_default(),
                ..Default::default()
            })
            .await
            .map_err(DeviceError::NoAdapter)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: compute_limits(&adapter.limits()),
                required_features: adapter.features() & wgpu::Features::SUBGROUP,
                ..Default::default()
            })
            .await
            .map_err(DeviceError::OpenDevice)?;
        Ok(Self {
            device,
            queue,
            metal_strict_math: false,
            adapter_info: Some(info),
        })
    }

    /// Attempts every test in `plan` and returns one outcome per test, in plan order.
    /// Execution errors are recorded in the report.
    ///
    /// Each [`TestOutcome::status`] says what happened to that test:
    ///
    /// - [`Status::Passed`] or [`Status::Failed`]: the test ran. A value that
    ///   differs from its expectation is a failure.
    /// - [`Status::Errored`]: setup, execution, or reading results failed.
    ///   This includes required configurations that exceed checked device
    ///   limits. Other tests are still attempted. Errors in shared GPU work
    ///   are reported on each affected test; filtered tests remain skipped.
    /// - [`Status::Skipped`]: the test was not run. This happens when the
    ///   device does not have subgroup support enabled for the test, or when
    ///   an optional configuration exceeds a resource limit checked before execution.
    ///
    /// Use [`TestReport::is_success`] to check that nothing failed or errored.
    /// Each test gets fresh storage buffers shared with its ordered setup steps.
    /// Private and workgroup state start fresh for each dispatch.
    ///
    /// This call blocks until execution finishes. Use a worker thread if your
    /// application needs to remain responsive.
    ///
    /// # Example
    ///
    /// Print mismatches with their lane and component positions, and print execution
    /// errors. Return `true` if no test failed or errored; skipped tests are allowed:
    ///
    /// ```no_run
    /// use niffer::{Runner, Status, TestPlan};
    ///
    /// fn check(runner: &Runner, plan: &TestPlan) -> bool {
    ///     let report = runner.run(plan);
    ///     for outcome in &report.outcomes {
    ///         match &outcome.status {
    ///             Status::Failed { failures, .. } => {
    ///                 for failure in failures {
    ///                     eprintln!("{:?}, group {:?}, lane {}, {:?}: expected {}, received {}",
    ///                         outcome.id, failure.workgroup, failure.lane,
    ///                         outcome.expected.shape.component(failure.index),
    ///                         failure.expected, failure.actual);
    ///                 }
    ///             }
    ///             Status::Errored { diagnostic } => {
    ///                 eprintln!("{:?}: {diagnostic}", outcome.id);
    ///             }
    ///             Status::Passed { .. } | Status::Skipped(_) => {}
    ///         }
    ///     }
    ///     report.is_success()
    /// }
    /// ```
    pub fn run(&self, plan: &TestPlan) -> TestReport {
        self.run_selected(plan, |_| true)
    }

    /// Runs the tests in `plan` for which `select` returns true. The report
    /// still has one outcome per test in plan order; tests left out have the
    /// status [`Status::Skipped`] with [`SkipReason::Filtered`].
    ///
    /// See [`Self::run`] for the other statuses.
    pub fn run_selected(
        &self,
        plan: &TestPlan,
        select: impl Fn(&PlannedTest) -> bool + Sync,
    ) -> TestReport {
        // Group adjacent tests that share shader source so each batch can reuse
        // a shader module. Override values apply per pipeline, so tests with
        // different values still share a batch. Run batches in parallel.
        let batches: Vec<_> = plan
            .tests()
            .chunk_by(|a, b| Arc::ptr_eq(&a.wgsl, &b.wgsl))
            .collect();
        let outcomes: Vec<_> = batches
            .into_par_iter()
            .map(|batch| self.run_batch(batch, &select))
            .collect();
        TestReport {
            outcomes: outcomes.into_iter().flatten().collect(),
        }
    }

    // Run the selected tests of a batch whose tests share shader source.
    // Return one outcome per test, in batch order.
    fn run_batch(
        &self,
        batch: &[PlannedTest],
        select: &(impl Fn(&PlannedTest) -> bool + Sync),
    ) -> Vec<TestOutcome> {
        // Record skips and errors from filtering and device checks before
        // allocating GPU resources.
        let limits = self.device.limits();
        let subgroups = self.supports_subgroups();
        let settled: Vec<Option<Status>> = batch
            .iter()
            .map(|test| {
                if select(test) {
                    preflight(test, &limits, subgroups)
                } else {
                    Some(Status::Skipped(SkipReason::Filtered))
                }
            })
            .collect();

        // Execute tests that passed the checks together. If none remain,
        // there is no need to create a shader module.
        let ready: Vec<_> = batch
            .iter()
            .zip(&settled)
            .filter(|(_, status)| status.is_none())
            .map(|(test, _)| test)
            .collect();
        let mut results = match ready.first() {
            Some(first) => self.execute(first.wgsl(), &ready),
            None => Vec::new(),
        }
        .into_iter();

        // Combine skips and errors from the initial checks with execution results,
        // keeping one outcome per test in the original batch order.
        batch
            .iter()
            .zip(settled)
            .map(|(test, status)| {
                let status = status.unwrap_or_else(|| {
                    match results.next().expect("one result per dispatched test") {
                        Ok(slots) => crate::report::evaluate(test, &slots),
                        Err(diagnostic) => Status::Errored { diagnostic },
                    }
                });
                crate::report::outcome(test, status)
            })
            .collect()
    }

    // Run tests that passed `preflight`, using their shared shader source.
    // Each test runs after its setup steps, with its own override values
    // and fresh buffers. Return result words or an error for each test,
    // in input order. A preparation error affects only that test; errors
    // in shared GPU work are returned for every affected test.
    fn execute(&self, wgsl: &str, tests: &[&PlannedTest]) -> Vec<DispatchResult> {
        // Create one shader module shared by all tests.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        if let Some(error) = pop_error(scope) {
            let diagnostic = format!("GPU rejected the test harness: {error}");
            return tests.iter().map(|_| Err(diagnostic.clone())).collect();
        }

        // Prepare tests in parallel, then submit those that are ready.
        let attempts: Vec<_> = tests
            .par_iter()
            .map(|test| self.prepare(&module, test))
            .collect();
        let prepared: Vec<_> = attempts.iter().flatten().collect();
        let mut submitted = self
            .submit(&prepared)
            .map(Vec::into_iter)
            .map_err(|error| format!("{error:#}"));

        // Pair each test with its own preparation error, or with the
        // outcome of the shared submission.
        attempts
            .iter()
            .map(|attempt| match (attempt, &mut submitted) {
                (Err(error), _) => Err(format!("{error:#}")),
                (Ok(_), Err(diagnostic)) => Err(diagnostic.clone()),
                (Ok(_), Ok(words)) => Ok(words.next().expect("one result per submitted dispatch")),
            })
            .collect()
    }

    // Prepare pipelines and fresh buffers for the test and its setup steps,
    // applying the test's override values. Report resource creation or
    // validation failures before submitting the test to the GPU.
    fn prepare(&self, module: &wgpu::ShaderModule, test: &PlannedTest) -> Result<Prepared> {
        let lanes = test
            .lanes_key
            .as_deref()
            .map(|key| (key, f64::from(test.workgroup_size)));
        let constants: Vec<_> = test
            .constants
            .iter()
            .map(|(key, value)| (key.as_str(), *value))
            .chain(lanes)
            .collect();
        let metal_strict_math = test
            .metal_math
            .map_or(self.metal_strict_math, |math| math == MetalMath::Strict);
        let size = test.result_bytes();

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
                        metal_strict_math,
                        ..Default::default()
                    },
                    cache: None,
                })
        };
        let setup: Vec<_> = test
            .setup
            .iter()
            .map(|step| create(&step.entry_point))
            .collect();
        let pipeline = create(&test.entry_point);
        if let Some(error) = pop_error(scope) {
            bail!("GPU rejected the test harness: {error}");
        }

        // Create resources once per run so the test sees what its setup steps write.
        // Catch failed allocations too, so one oversized test can't stop the others.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let resources = TestResources {
            buffers: test
                .buffers
                .iter()
                .map(|buffer| self.filled_buffer(buffer))
                .collect::<Result<_>>()?,
            textures: test
                .textures
                .iter()
                .map(|texture| self.zeroed_texture(texture))
                .collect(),
            samplers: test
                .samplers
                .iter()
                .map(|sampler| self.sampler(sampler))
                .collect(),
        };

        // Setup steps write no results. When a step uses group 1, its pipeline
        // still needs an empty group 0 in the slot reserved for results.
        let mut steps: Vec<_> = setup
            .into_iter()
            .zip(&test.setup)
            .map(|(pipeline, step)| {
                let groups = if step.bindings.is_empty() {
                    Vec::new()
                } else {
                    vec![
                        self.bind_group(&pipeline, 0, &[]),
                        self.resource_bind_group(&pipeline, &step.bindings, &resources),
                    ]
                };
                PreparedStep {
                    pipeline,
                    groups,
                    dispatch: step.dispatch,
                }
            })
            .collect();

        // The shader writes results to group 0. A separate buffer lets the CPU
        // read them back. Group 1 holds the resources the test uses.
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
        if !test.bindings.is_empty() {
            groups.push(self.resource_bind_group(&pipeline, &test.bindings, &resources));
        }
        let out_of_memory = pop_error(memory_scope);
        let rejected = pop_error(scope);
        if let Some(error) = out_of_memory {
            bail!("the GPU ran out of memory for the test's buffers and textures: {error}");
        }
        if let Some(error) = rejected {
            bail!("GPU rejected the test harness: {error}");
        }
        steps.push(PreparedStep {
            pipeline,
            groups,
            dispatch: test.dispatch,
        });
        Ok(Prepared {
            steps,
            results,
            readback,
            size,
        })
    }

    // Write little-endian words into a fresh allocation for each run.
    fn filled_buffer(&self, buffer: &TestBuffer) -> Result<wgpu::Buffer> {
        let created = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(buffer.words) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        {
            let mut mapped = created.slice(..).get_mapped_range_mut()?;
            match &buffer.init {
                BufferInit::Fill(value) => {
                    mapped.copy_from_slice(&value.to_le_bytes().repeat(buffer.words as usize))
                }
                BufferInit::Data(data) => {
                    for (i, word) in data.iter().enumerate() {
                        mapped
                            .slice(4 * i..4 * i + 4)
                            .copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
        created.unmap();
        Ok(created)
    }

    // Return a view of the entire new texture. Each texel reads as zero
    // until a setup step or the test writes to it.
    fn zeroed_texture(&self, texture: &TestTexture) -> wgpu::TextureView {
        self.device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: texture.extent(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: texture.dimension(),
                format: texture.format.wgpu,
                usage: texture.usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    }

    fn sampler(&self, sampler: &TestSampler) -> wgpu::Sampler {
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: sampler.address,
            address_mode_v: sampler.address,
            address_mode_w: sampler.address,
            mag_filter: sampler.filter,
            min_filter: sampler.filter,
            ..Default::default()
        })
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

    // Build group 1 for one dispatch. Look up each resource by its index
    // and bind it at the number declared in the shader.
    fn resource_bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bindings: &[(u32, Resource)],
        resources: &TestResources,
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, resource)| wgpu::BindGroupEntry {
                binding,
                resource: match resource {
                    Resource::Buffer(i) => resources.buffers[i].as_entire_binding(),
                    Resource::Texture(i) => {
                        wgpu::BindingResource::TextureView(&resources.textures[i])
                    }
                    Resource::Sampler(i) => wgpu::BindingResource::Sampler(&resources.samplers[i]),
                },
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(crate::compile::TEST_GROUP),
            entries: &entries,
        })
    }

    // Submit each test after its setup steps and wait for the results.
    // Return each test's result words in input
    // order, or an error if the device rejects the commands, or waiting for
    // the GPU or reading a buffer fails. Empty input returns no results.
    fn submit(&self, prepared: &[&Prepared]) -> Result<Vec<Vec<u32>>> {
        if prepared.is_empty() {
            return Ok(Vec::new());
        }

        // Record the GPU work and copy its results into CPU-readable buffers.
        // Report commands the device rejects as an error.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            // Each test's setup steps run first, as separate dispatches, so
            // later steps and the test see their storage writes.
            for ready in prepared {
                for step in &ready.steps {
                    pass.set_pipeline(&step.pipeline);
                    for (index, group) in step.groups.iter().enumerate() {
                        pass.set_bind_group(index as u32, group, &[]);
                    }
                    let [x, y, z] = step.dispatch;
                    pass.dispatch_workgroups(x, y, z);
                }
            }
        }
        for ready in prepared {
            encoder.copy_buffer_to_buffer(&ready.results, 0, &ready.readback, 0, ready.size);
        }
        let submission = self.queue.submit([encoder.finish()]);
        if let Some(error) = pop_error(scope) {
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

// One test's raw 32-bit result words, or a diagnostic explaining why
// preparing, running, or reading the test failed.
type DispatchResult = std::result::Result<Vec<u32>, String>;

// Close a validation error scope and return any error it captured.
// This waits for the error report. Wait for GPU completion separately.
// Create and close the scope on the same thread.
fn pop_error(scope: wgpu::ErrorScopeGuard) -> Option<wgpu::Error> {
    pollster::block_on(scope.pop())
}

// Holds the pipelines and buffers needed to submit one test and read its results.
struct Prepared {
    // Each dispatch's pipeline and bind groups, indexed by group: the setup
    // steps in order, then the test entry point.
    steps: Vec<PreparedStep>,
    results: wgpu::Buffer,
    readback: wgpu::Buffer,
    // Size in bytes of both `results` and `readback`.
    size: u64,
}

// One set of GPU resources per test run. Setup steps and the test use the
// same indices so that writes remain visible across steps.
struct TestResources {
    buffers: Vec<wgpu::Buffer>,
    textures: Vec<wgpu::TextureView>,
    samplers: Vec<wgpu::Sampler>,
}

struct PreparedStep {
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
    dispatch: [u32; 3],
}

// Request only the capabilities the runner uses, preserving defaults elsewhere.
fn compute_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_compute_invocations_per_workgroup: adapter.max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x: adapter.max_compute_workgroup_size_x,
        max_compute_workgroups_per_dimension: adapter.max_compute_workgroups_per_dimension,
        max_compute_workgroup_storage_size: adapter.max_compute_workgroup_storage_size,
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..Default::default()
    }
}

// Checks subgroup support and known resource requirements before GPU setup.
// Returns None to attempt execution; later GPU validation can still fail.
// Missing subgroups always skip the test. Exceeded limits skip optional
// configurations and error on required configurations.
fn preflight(test: &PlannedTest, limits: &wgpu::Limits, subgroups: bool) -> Option<Status> {
    Some(match check_test(test, limits, subgroups).err()? {
        LimitError::MissingSubgroups => {
            Status::Skipped(SkipReason::MissingFeature("SUBGROUP".into()))
        }
        exceeded if test.is_required() => Status::Errored {
            diagnostic: exceeded.to_string(),
        },
        exceeded => Status::Skipped(SkipReason::DeviceLimit(exceeded)),
    })
}

// Check subgroup support before resource limits so a missing feature
// takes precedence when choosing the test outcome.
fn check_test(
    test: &PlannedTest,
    limits: &wgpu::Limits,
    subgroups: bool,
) -> Result<(), LimitError> {
    if test.enable_subgroups && !subgroups {
        return Err(LimitError::MissingSubgroups);
    }
    check_test_limits(test, limits)
}

// Return the first exceeded limit for lane count, shared workgroup memory,
// or buffer size. The recorded memory requirement includes setup steps.
// Each buffer must fit both the allocation and storage-binding limits.
fn check_test_limits(test: &PlannedTest, limits: &wgpu::Limits) -> Result<(), LimitError> {
    let fits_buffer =
        |bytes| bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size;
    let size = test.workgroup_size();
    if size > limits.max_compute_invocations_per_workgroup
        || size > limits.max_compute_workgroup_size_x
    {
        return Err(LimitError::WorkgroupSize { size });
    }
    let supported = limits.max_compute_workgroups_per_dimension;
    for dispatch in test.setup_dispatches().chain([test.dispatch()]) {
        if dispatch.iter().any(|&count| count > supported) {
            return Err(LimitError::Dispatch {
                dispatch,
                supported,
            });
        }
    }
    let supported = limits.max_compute_workgroup_storage_size;
    if test.workgroup_storage_bytes() > u64::from(supported) {
        return Err(LimitError::WorkgroupStorage {
            required: test.workgroup_storage_bytes(),
            supported,
        });
    }
    let bytes = test.result_bytes();
    if !fits_buffer(bytes) {
        return Err(LimitError::ResultBuffer { bytes });
    }
    if let Some(bytes) = test
        .storage_buffer_bytes()
        .into_iter()
        .find(|&bytes| !fits_buffer(bytes))
    {
        return Err(LimitError::StorageBuffer { bytes });
    }
    for texture in &test.textures {
        let supported = match texture.dimension() {
            wgpu::TextureDimension::D1 => limits.max_texture_dimension_1d,
            wgpu::TextureDimension::D2 => limits.max_texture_dimension_2d,
            wgpu::TextureDimension::D3 => limits.max_texture_dimension_3d,
        };
        if texture.size.iter().any(|&texels| texels > supported) {
            return Err(LimitError::TextureSize {
                size: texture.size.clone(),
                supported,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resource_test() -> PlannedTest {
        use crate::{CompileOptions, Configuration, TestInput};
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
        config.overrides.push((
            "package::resources::count".parse().unwrap(),
            crate::ScalarValue::U32(257),
        ));
        let plan = crate::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec!["package::resources".parse().unwrap()],
            },
            &CompileOptions {
                workgroups: vec![config],
                ..Default::default()
            },
        )
        .unwrap()
        .plans
        .remove(0)
        .1;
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
    fn unsupported_tests_are_skipped_when_optional_and_errors_when_required() {
        let mut test = resource_test();
        let enough = wgpu::Limits {
            max_compute_invocations_per_workgroup: 257,
            max_compute_workgroup_size_x: 257,
            max_compute_workgroup_storage_size: 2080,
            ..Default::default()
        };
        let short = wgpu::Limits {
            max_compute_workgroup_storage_size: 2079,
            ..enough.clone()
        };
        assert_eq!(preflight(&test, &enough, false), None);

        // Exceeding the workgroup memory limit is an error when required.
        assert!(test.is_required());
        let Some(Status::Errored { diagnostic }) = preflight(&test, &short, false) else {
            panic!("a required test over a limit must be an error");
        };
        assert!(diagnostic.contains("workgroup storage"), "{diagnostic}");

        // Making the configuration optional turns the limit error into a skip.
        // The skip reason identifies the same limit and displays the same message.
        test.required = false;
        assert_eq!(preflight(&test, &enough, false), None);
        let Some(Status::Skipped(SkipReason::DeviceLimit(error))) = preflight(&test, &short, false)
        else {
            panic!("an optional test over a limit must be skipped");
        };
        assert_eq!(
            error,
            LimitError::WorkgroupStorage {
                required: 2080,
                supported: 2079
            }
        );
        assert_eq!(error.to_string(), diagnostic);

        // Missing subgroup support skips the test whether or not it is required.
        test.enable_subgroups = true;
        assert_eq!(preflight(&test, &enough, true), None);
        for required in [true, false] {
            test.required = required;
            assert_eq!(
                preflight(&test, &enough, false),
                Some(Status::Skipped(SkipReason::MissingFeature(
                    "SUBGROUP".into()
                )))
            );
        }
    }

    #[test]
    fn texture_sizes_are_checked_against_their_own_dimension_limit() {
        let mut test = resource_test();
        let limits = wgpu::Limits {
            max_compute_invocations_per_workgroup: 257,
            max_compute_workgroup_size_x: 257,
            max_texture_dimension_1d: 10,
            max_texture_dimension_2d: 20,
            max_texture_dimension_3d: 5,
            ..Default::default()
        };
        for (largest, supported) in [(vec![10], 10), (vec![1, 20], 20), (vec![1, 1, 5], 5)] {
            // Check the last axis at the limit and again one texel over it.
            let mut size = largest.clone();
            for extra in [0, 1] {
                *size.last_mut().unwrap() += extra;
                test.textures = vec![TestTexture {
                    format: crate::texture::TexelFormat::from_name("r32float").unwrap(),
                    size: size.clone(),
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                }];
                let expected = match extra {
                    0 => Ok(()),
                    _ => Err(LimitError::TextureSize {
                        size: size.clone(),
                        supported,
                    }),
                };
                assert_eq!(check_test_limits(&test, &limits), expected);
            }
        }
    }

    #[test]
    fn setup_storage_and_buffer_sizes_are_checked_without_a_gpu() {
        use crate::{CompileOptions, TestInput};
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
        let plan = crate::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec!["package::storage".parse().unwrap()],
            },
            &CompileOptions::default(),
        )
        .unwrap()
        .plans
        .remove(0)
        .1;
        let test = &plan.tests()[0];
        // The setup step's 256-byte array sets the requirement because it is
        // the largest array across the separate dispatches.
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
    fn grid_limits_cover_setup_and_test_and_only_the_test_returns_results() {
        use crate::{CompileOptions, Configuration, TestInput};
        let mut resolver = wesl::resolver::VirtualResolver::new();
        let path = "package::grid".parse::<wesl::syntax::ModulePath>().unwrap();
        resolver.add_module(
            path.clone(),
            r#"
            fn fill() {}
            @setup(fill, 1, 5, 1) @dispatch(2, 1, 3)
            @expects(vec2u()) fn test_grid(lane: u32) -> vec2u { return vec2u(); }
            @dispatch(1, 1, 6)
            @expects(0u) fn test_large(lane: u32) -> u32 { return 0u; }
        "#
            .into(),
        );
        let suite = crate::compile(
            &TestInput {
                resolver: &resolver,
                modules: vec![path],
            },
            &CompileOptions {
                workgroups: vec![Configuration::new("four", 4)],
                ..Default::default()
            },
        )
        .unwrap();
        let find = |name| {
            suite.plans[0]
                .1
                .tests()
                .iter()
                .find(|t| t.id().function == name)
                .unwrap()
        };
        let mut test = find("test_grid").clone();
        let mut limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 4,
            ..Default::default()
        };
        let error = LimitError::Dispatch {
            dispatch: [1, 5, 1],
            supported: 4,
        };
        assert_eq!(check_test_limits(&test, &limits), Err(error.clone()));
        assert!(matches!(
            preflight(&test, &limits, false),
            Some(Status::Errored { .. })
        ));
        test.required = false;
        assert_eq!(
            preflight(&test, &limits, false),
            Some(Status::Skipped(SkipReason::DeviceLimit(error)))
        );
        limits.max_compute_workgroups_per_dimension = 5;
        assert_eq!(
            check_test_limits(find("test_large"), &limits),
            Err(LimitError::Dispatch {
                dispatch: [1, 1, 6],
                supported: 5
            })
        );
        // Six groups of four lanes, two words per lane.
        limits.max_buffer_size = 192;
        check_test_limits(&test, &limits).unwrap();
        limits.max_buffer_size = 191;
        assert_eq!(
            check_test_limits(&test, &limits),
            Err(LimitError::ResultBuffer { bytes: 192 })
        );
    }

    #[test]
    fn device_request_enables_adapter_compute_resources() {
        let adapter = wgpu::Limits {
            max_compute_invocations_per_workgroup: 1024,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroups_per_dimension: 100_000,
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
        assert_eq!(requested.max_compute_workgroups_per_dimension, 100_000);
        assert_eq!(requested.max_compute_workgroup_storage_size, 32768);
        assert_eq!(requested.max_buffer_size, adapter.max_buffer_size);
        assert_eq!(
            requested.max_storage_buffer_binding_size,
            adapter.max_storage_buffer_binding_size
        );
    }
}
