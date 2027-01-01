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
    #[cfg(not(windows))]
    {
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(value) = std::env::var(key) {
                let value = value.to_ascii_lowercase();
                if value.starts_with("ru") {
                    return true;
                }
                if !value.is_empty() && value != "c" && value != "posix" {
                    return false;
                }
            }
        }
        false
    }
}
