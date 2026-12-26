# niffer examples

A small WESL library with tests stored next to its sources. Each `NAME.wesl`
module has a matching `NAME.test.wesl` file that tests it.

Run the examples from this directory:

```sh
niffer check   # compile every test; no GPU needed
niffer test    # run every test on the GPU
```

| Module | What the tests show |
| --- | --- |
| [math/int](shaders/math/int.test.wesl) | Scalar, vector, and array return values, and helper functions |
| [math/float](shaders/math/float.test.wesl) | Matrices, floating-point tolerances, and tests limited to one mode with `@if` |
| [workgroup/scan](shaders/workgroup/scan.test.wesl) | Tests that run on every lane, workgroup memory, and the workgroup size override |
| [storage/histogram](shaders/storage/histogram.test.wesl) | Storage buffers, buffer views, setup steps, and multiple workgroups |
| [texture/blur](shaders/texture/blur.test.wesl) | 3D textures, storage textures, texture views, and samplers |

[niffer.toml](niffer.toml) sets the library name `examples`, the workgroup
sizes, and two modes. The `precise` and `fast` modes select between two
versions of `length2` in [math/float](shaders/math/float.wesl) using the
`fast_math` feature. [context.wesl](shaders/context.wesl) declares the
`WORKGROUP_SIZE` override that niffer sets for each run.
