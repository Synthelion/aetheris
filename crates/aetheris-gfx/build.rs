use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[(&str, &str)] = &[
    ("sky_transmittance.comp", "sky_transmittance.comp.spv"),
    ("sky_multiscatter.comp", "sky_multiscatter.comp.spv"),
    ("sky_view.comp", "sky_view.comp.spv"),
    ("sky_aerial.comp", "sky_aerial.comp.spv"),
    ("sky_pass.vert", "sky_pass.vert.spv"),
    ("sky_pass.frag", "sky_pass.frag.spv"),
    ("voxel.vert", "voxel.vert.spv"),
    ("voxel.frag", "voxel.frag.spv"),
    ("tonemap.vert", "tonemap.vert.spv"),
    ("tonemap.frag", "tonemap.frag.spv"),
    ("egui.vert", "egui.vert.spv"),
    ("egui.frag", "egui.frag.spv"),
    ("hiz_downsample.comp", "hiz_downsample.comp.spv"),
    ("cull_indirect.comp", "cull_indirect.comp.spv"),
    ("shadow_csm.vert", "shadow_csm.vert.spv"),
    ("gbuffer.vert", "gbuffer.vert.spv"),
    ("gbuffer.frag", "gbuffer.frag.spv"),
    ("gtao.comp", "gtao.comp.spv"),
    ("voxel_gi_propagate.comp", "voxel_gi_propagate.comp.spv"),
    ("deferred_lit.comp", "deferred_lit.comp.spv"),
    ("volumetric_clouds.comp", "volumetric_clouds.comp.spv"),
    ("froxel_fog.comp", "froxel_fog.comp.spv"),
    ("water.vert", "water.vert.spv"),
    ("water.frag", "water.frag.spv"),
    ("taa.comp", "taa.comp.spv"),
    ("bloom_downsample.comp", "bloom_downsample.comp.spv"),
    ("bloom_upsample.comp", "bloom_upsample.comp.spv"),
    ("auto_exposure.comp", "auto_exposure.comp.spv"),
];

fn find_glslc() -> PathBuf {
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    if let Ok(custom) = env::var("GLSLC") {
        let p = PathBuf::from(custom.trim());
        if !p.as_os_str().is_empty() {
            return p;
        }
    }

    let bin_name = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return cand;
            }
        }
    }

    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let cand = Path::new(sdk.trim()).join("bin").join(bin_name);
        if cand.is_file() {
            return cand;
        }
    }

    let unix_fallback = Path::new("/usr/bin/glslc");
    if unix_fallback.is_file() {
        return unix_fallback.to_path_buf();
    }

    panic!(
        "Could not find `glslc` shader compiler. Install `shaderc` or the Vulkan SDK, or set GLSLC=/path/to/glslc."
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("atmosphere_common.glsl").display()
    );

    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("block_uv.glsl").display()
    );
    let compiler = find_glslc();

    for &(src_name, out_name) in SHADERS {
        let src_path = shader_dir.join(src_name);
        let out_path = out_dir.join(out_name);
        println!("cargo:rerun-if-changed={}", src_path.display());

        let output = Command::new(&compiler)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&src_path)
            .arg("-o")
            .arg(&out_path)
            .output()
            .unwrap_or_else(|e| {
                panic!(
                    "Failed to invoke glslc ({}) for {src_name}: {e}",
                    compiler.display()
                )
            });

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!("glslc failed compiling {src_name}:\n{stderr}");
        }
    }
}
