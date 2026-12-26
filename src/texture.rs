use naga::{ImageClass, ImageDimension, ScalarKind, StorageAccess, StorageFormat};

// Use the same variant name for naga's shader format and wgpu's GPU format.
macro_rules! texel_formats {
    ($($name:literal $variant:ident)*) => {
        &[$(TexelFormat {
            name: $name,
            naga: StorageFormat::$variant,
            wgpu: wgpu::TextureFormat::$variant,
        }),*]
    };
}

// Formats accepted by `@texture` and by storage texture variables.
const FORMATS: &[TexelFormat] = texel_formats! {
    "rgba8unorm" Rgba8Unorm
    "rgba8snorm" Rgba8Snorm
    "rgba8uint" Rgba8Uint
    "rgba8sint" Rgba8Sint
    "rgba16uint" Rgba16Uint
    "rgba16sint" Rgba16Sint
    "rgba16float" Rgba16Float
    "r32uint" R32Uint
    "r32sint" R32Sint
    "r32float" R32Float
    "rg32uint" Rg32Uint
    "rg32sint" Rg32Sint
    "rg32float" Rg32Float
    "rgba32uint" Rgba32Uint
    "rgba32sint" Rgba32Sint
    "rgba32float" Rgba32Float
};

// A texel is one element of a texture. Its format determines how many
// channels it stores and how to interpret the bits in each channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TexelFormat {
    pub(crate) name: &'static str,
    naga: StorageFormat,
    pub(crate) wgpu: wgpu::TextureFormat,
}

impl TexelFormat {
    // Matches the format in `@texture` against the supported WGSL names.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        FORMATS.iter().find(|format| format.name == name).copied()
    }

    // Formats the list of alternatives shown for an unknown format.
    pub(crate) fn names() -> String {
        let names: Vec<_> = FORMATS.iter().map(|format| format.name).collect();
        names.join(", ")
    }

    // Component type to use in a sampled texture declaration, such as `texture_2d<f32>`.
    fn kind(self) -> ScalarKind {
        naga::Scalar::from(self.naga).kind
    }

    // Tests allow samplers for normalized 8-bit and 16-bit float formats.
    pub(crate) fn is_filterable(self) -> bool {
        self.kind() == ScalarKind::Float && !self.name.contains("32")
    }

    // Only single-channel 32-bit formats support `read_write` in tests.
    fn is_read_write(self) -> bool {
        self.name.starts_with("r32")
    }
}

// Describes one `@texture`. Each run starts with zeroes, even when
// another test uses the same shader variable.
#[derive(Clone, Debug)]
pub(crate) struct TestTexture {
    pub(crate) format: TexelFormat,
    // Width, optional height and optional depth, measured in texels.
    pub(crate) size: Vec<u32>,
    // All uses of this texture, including those added by `@texture_view`.
    pub(crate) usage: wgpu::TextureUsages,
}

impl TestTexture {
    pub(crate) fn dimension(&self) -> wgpu::TextureDimension {
        match self.size.len() {
            1 => wgpu::TextureDimension::D1,
            2 => wgpu::TextureDimension::D2,
            _ => wgpu::TextureDimension::D3,
        }
    }

    pub(crate) fn extent(&self) -> wgpu::Extent3d {
        let axis = |i| self.size.get(i).copied().unwrap_or(1);
        wgpu::Extent3d {
            width: axis(0),
            height: axis(1),
            depth_or_array_layers: axis(2),
        }
    }
}

// The filter selects or blends nearby texels. The address mode handles
// coordinates outside the texture.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TestSampler {
    pub(crate) filter: wgpu::FilterMode,
    pub(crate) address: wgpu::AddressMode,
}

impl TestSampler {
    // Parse both settings from `@sampler`. An unknown setting invalidates the pair.
    pub(crate) fn from_names(filter: &str, address: &str) -> Option<Self> {
        Some(Self {
            filter: match filter {
                "nearest" => wgpu::FilterMode::Nearest,
                "linear" => wgpu::FilterMode::Linear,
                _ => return None,
            },
            address: match address {
                "clamp_to_edge" => wgpu::AddressMode::ClampToEdge,
                "repeat" => wgpu::AddressMode::Repeat,
                "mirror_repeat" => wgpu::AddressMode::MirrorRepeat,
                _ => return None,
            },
        })
    }

    // Filter name for the exported test manifest.
    pub(crate) fn filter_name(self) -> &'static str {
        match self.filter {
            wgpu::FilterMode::Nearest => "nearest",
            wgpu::FilterMode::Linear => "linear",
        }
    }

    // WebGPU uses hyphens where the shader attribute uses underscores.
    pub(crate) fn address_name(self) -> &'static str {
        match self.address {
            wgpu::AddressMode::Repeat => "repeat",
            wgpu::AddressMode::MirrorRepeat => "mirror-repeat",
            // Tests cannot request `ClampToBorder` through `@sampler`.
            wgpu::AddressMode::ClampToEdge | wgpu::AddressMode::ClampToBorder => "clamp-to-edge",
        }
    }
}

// The dimensions and type a shader variable requires of its texture.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureBinding {
    axes: usize,
    class: ImageClass,
}

impl TextureBinding {
    // Check the shader declaration before matching it to a test's `@texture`.
    pub(crate) fn new(
        dim: ImageDimension,
        arrayed: bool,
        class: ImageClass,
    ) -> Result<Self, String> {
        let axes = match dim {
            ImageDimension::D1 => 1,
            ImageDimension::D2 => 2,
            ImageDimension::D3 => 3,
            ImageDimension::Cube => return Err("cube textures are not supported".into()),
        };
        if arrayed {
            return Err("texture arrays are not supported".into());
        }

        match class {
            ImageClass::Sampled { multi: false, .. } => {}
            ImageClass::Storage { format, access } => {
                let Some(format) = FORMATS.iter().find(|known| known.naga == format) else {
                    return Err(format!(
                        "storage textures must use one of these formats: {}",
                        TexelFormat::names()
                    ));
                };
                if access.contains(StorageAccess::ATOMIC) {
                    return Err("atomic textures are not supported".into());
                }
                if access.contains(StorageAccess::LOAD | StorageAccess::STORE)
                    && !format.is_read_write()
                {
                    return Err(format!(
                        "read_write access needs r32float, r32uint or r32sint, not {}",
                        format.name
                    ));
                }
            }
            _ => {
                return Err("depth, multisampled and external textures are not supported".into());
            }
        }
        Ok(Self { axes, class })
    }

    // Check the number of axes and return the GPU usage this variable needs.
    // Storage variables require the exact format. Sampled variables only
    // specify the type of each component.
    pub(crate) fn accept(self, texture: &TestTexture) -> Result<wgpu::TextureUsages, String> {
        let found = texture.size.len();
        if found != self.axes {
            return Err(format!(
                "is a {}D texture, but the test gives {found} sizes",
                self.axes
            ));
        }
        let format = texture.format;
        match self.class {
            ImageClass::Storage {
                format: declared, ..
            } if declared == format.naga => Ok(wgpu::TextureUsages::STORAGE_BINDING),
            ImageClass::Sampled { kind, .. } if kind == format.kind() => {
                Ok(wgpu::TextureUsages::TEXTURE_BINDING)
            }
            _ => Err(format!("has a type that does not match {}", format.name)),
        }
    }
}

// Sampled textures are read-only. For storage textures, the declared access
// mode determines whether another view can be used in the same dispatch.
pub(crate) fn access(class: ImageClass) -> StorageAccess {
    match class {
        ImageClass::Storage { access, .. } => access,
        _ => StorageAccess::LOAD,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Check the full lists so adding a format cannot silently enable sampling
    // or read_write access for it.
    #[test]
    fn filterable_and_read_write_formats_match_the_webgpu_tables() {
        let names = |keep: fn(TexelFormat) -> bool| -> Vec<_> {
            FORMATS
                .iter()
                .filter(|format| keep(**format))
                .map(|format| format.name)
                .collect()
        };
        assert_eq!(
            names(TexelFormat::is_filterable),
            ["rgba8unorm", "rgba8snorm", "rgba16float"]
        );
        assert_eq!(
            names(TexelFormat::is_read_write),
            ["r32uint", "r32sint", "r32float"]
        );
    }
}
