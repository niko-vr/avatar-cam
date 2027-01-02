//! Asset directory discovery and avatar listing.

use std::path::{Path, PathBuf};

/// Locate the `assets` directory (models, runtime library, bundled avatars).
pub fn assets_dir() -> PathBuf {
    if let Ok(p) = std::env::var("AVATAR_CAM_ASSETS") {
        let p = PathBuf::from(p);
        if p.join("models").is_dir() {
            return p;
        }
    }
    let mut candidates = vec![PathBuf::from("assets")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("assets"));
            candidates.push(dir.join("../Resources/assets"));
            candidates.push(dir.join("../../assets"));
            candidates.push(dir.join("../../../assets"));
        }
    }
    for c in &candidates {
        if c.join("models").is_dir() {
            return c.clone();
        }
    }
    PathBuf::from("assets")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvatarKind {
    TwoD,
    Vrm,
}

#[derive(Clone, Debug)]
pub struct AvatarEntry {
    pub name: String,
    pub path: PathBuf,
    pub kind: AvatarKind,
}

impl AvatarEntry {
    /// Stable identifier used in the settings file.
    pub fn id(&self) -> String {
        self.path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
    }
}

/// List bundled and user avatars: directories with `avatar.json` and `*.vrm` files.
pub fn list_avatars(assets: &Path) -> Vec<AvatarEntry> {
    let mut out = Vec::new();
    let dir = assets.join("avatars");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return out;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        if path.is_dir() && path.join("avatar.json").is_file() {
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            out.push(AvatarEntry {
                name: format!("2D: {name}"),
                path,
                kind: AvatarKind::TwoD,
            });
        } else if path.extension().map(|x| x.eq_ignore_ascii_case("vrm")).unwrap_or(false) {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            out.push(AvatarEntry {
                name: format!("VRM: {name}"),
                path,
                kind: AvatarKind::Vrm,
            });
        }
    }
    out
}
