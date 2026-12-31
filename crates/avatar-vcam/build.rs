fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "macos" {
        return;
    }
    println!("cargo:rerun-if-changed=src/macos_vcam.m");
    cc::Build::new()
        .file("src/macos_vcam.m")
        .flag("-fobjc-arc")
        .compile("avatar_macos_vcam");
    println!("cargo:rustc-link-lib=framework=CoreMediaIO");
    println!("cargo:rustc-link-lib=framework=CoreMedia");
    println!("cargo:rustc-link-lib=framework=CoreVideo");
    println!("cargo:rustc-link-lib=framework=CoreFoundation");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
