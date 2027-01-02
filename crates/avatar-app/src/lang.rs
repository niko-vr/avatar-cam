//! Interface language: English or Russian.

use std::sync::atomic::{AtomicBool, Ordering};

static RUSSIAN: AtomicBool = AtomicBool::new(false);

/// Apply the saved choice (`"en"` or `"ru"`); anything else follows the system.
/// `AVATAR_CAM_LANG` overrides both.
pub fn init(saved: &str) {
    let forced = std::env::var("AVATAR_CAM_LANG").ok();
    let russian = match forced.as_deref().unwrap_or(saved) {
        "ru" => true,
        "en" => false,
        _ => system_is_russian(),
    };
    set_russian(russian);
}

pub fn set_russian(on: bool) {
    RUSSIAN.store(on, Ordering::Relaxed);
}

pub fn is_russian() -> bool {
    RUSSIAN.load(Ordering::Relaxed)
}

/// Pick the text for the current language.
pub fn tr(en: &'static str, ru: &'static str) -> &'static str {
    if is_russian() { ru } else { en }
}

fn system_is_russian() -> bool {
    #[cfg(windows)]
    {
        const LANG_RUSSIAN: u16 = 0x19;
        let id = unsafe { windows_sys::Win32::Globalization::GetUserDefaultUILanguage() };
        id & 0x3ff == LANG_RUSSIAN
    }
    #[cfg(target_os = "macos")]
    {
        macos_is_russian()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if locale_is_russian(std::env::var(key).ok().as_deref()) {
                return true;
            }
            if let Ok(value) = std::env::var(key) {
                let value = value.to_ascii_lowercase();
                if !value.is_empty() && value != "c" && value != "posix" {
                    return false;
                }
            }
        }
        false
    }
}

#[cfg(not(windows))]
fn locale_is_russian(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.to_ascii_lowercase().starts_with("ru"))
}

#[cfg(target_os = "macos")]
fn macos_is_russian() -> bool {
    // Prefer the macOS language list. A terminal LANG is often English even on a Russian Mac.
    if let Ok(out) = std::process::Command::new("defaults")
        .args(["read", "-g", "AppleLanguages"])
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let token = line.trim().trim_matches(|c| c == '"' || c == ',' || c == '(' || c == ')');
            if token.is_empty() {
                continue;
            }
            return locale_is_russian(Some(token));
        }
    }
    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if locale_is_russian(std::env::var(key).ok().as_deref()) {
            return true;
        }
    }
    false
}
