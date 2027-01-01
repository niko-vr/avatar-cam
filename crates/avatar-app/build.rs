//! Embed the application icon into the Windows executable.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let icon = Path::new(&manifest).join("../../assets/icon.ico");
    println!("cargo:rerun-if-changed={}", icon.display());
    if !icon.exists() {
        println!("cargo:warning=assets/icon.ico not found; building without an icon");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let out = Path::new(&out_dir);
    let rc_path = out.join("avatar_app.rc");
    let obj_path = out.join("avatar_app_icon.o");
    // windres treats backslashes in resource paths as escape sequences; use forward slashes.
    let rc = format!("1 ICON \"{}\"\n", icon.display().to_string().replace('\\', "/"));
    std::fs::write(&rc_path, rc).expect("write rc");

    // Prefer a windres next to rustc/cargo (MSYS/MinGW toolchains), fall back to PATH.
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let exe = dir.join("windres.exe");
            if exe.exists() {
                candidates.push(exe.display().to_string());
            }
        }
    }
    candidates.push("windres".to_string());

    let mut ok = false;
    for tool in &candidates {
        let result = Command::new(tool)
            .args([
                "--input",
                rc_path.to_str().unwrap_or_default(),
                "--output",
                obj_path.to_str().unwrap_or_default(),
                "--output-format",
                "coff",
            ])
            .status();
        if let Ok(status) = result {
            if status.success() {
                ok = true;
                break;
            }
        }
    }
    if ok {
        println!("cargo:rustc-link-arg={}", obj_path.display());
    } else {
        println!("cargo:warning=windres not found or failed; building without an icon");
    }
}
