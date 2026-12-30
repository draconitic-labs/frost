//! Compile and validate the Vulkan kernels without a local SDK or a runtime shader compiler.
use naga::{back::spv, front::wgsl, valid};
use std::{env, fs, path::PathBuf};

fn compile(name: &str, source: &str, wave: bool) {
    let module = wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let mut caps = valid::Capabilities::PUSH_CONSTANT;
    let mut options = spv::Options::default();
    if wave {
        caps |= valid::Capabilities::SUBGROUP;
        options.lang_version = (1, 3);
    }
    let info = valid::Validator::new(valid::ValidationFlags::all(), caps)
        .validate(&module)
        .unwrap();
    let words = spv::write_vec(&module, &info, &options, None).unwrap();
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(name),
        bytes,
    )
    .unwrap();
}

fn main() {
    for file in ["experts", "reduce", "wave64"] {
        println!("cargo:rerun-if-changed=kernels/{file}.wgsl");
    }
    let experts = include_str!("kernels/experts.wgsl");
    compile(
        "experts.spv",
        &format!("{}\n{experts}", include_str!("kernels/reduce.wgsl")),
        false,
    );
    // Subgroup invocation IDs need not be assigned in workgroup order.
    let lanes = experts.replace(
        "@builtin(local_invocation_index)",
        "@builtin(subgroup_invocation_id)",
    );
    compile(
        "wave64.spv",
        &format!("{}\n{lanes}", include_str!("kernels/wave64.wgsl")),
        true,
    );
}
