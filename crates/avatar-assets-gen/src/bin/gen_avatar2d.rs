//! Generates the bundled layered 2D avatar ("Mika") as PNG layers + avatar.json.
//!
//! usage: gen_avatar2d <output_dir>

use anyhow::{Context, Result};
use resvg::tiny_skia;
use resvg::usvg;
use std::path::Path;

const W: u32 = 1280;
const H: u32 = 720;

fn main() -> Result<()> {
    let out = std::env::args().nth(1).unwrap_or_else(|| "assets/avatars/mika".into());
    let dir = Path::new(&out);
    std::fs::create_dir_all(dir)?;

    let layers: Vec<(&str, &str, String)> = vec![
        ("hair_back", "hair_back.png", hair_back()),
        ("body", "body.png", body()),
        ("face", "face.png", face()),
        ("hair_front", "hair_front.png", hair_front()),
        ("eyes_open", "eyes_open.png", eyes_open()),
        ("eyes_closed", "eyes_closed.png", eyes_closed()),
        ("mouth_neutral", "mouth_neutral.png", mouth("neutral")),
        ("mouth_a", "mouth_a.png", mouth("a")),
        ("mouth_i", "mouth_i.png", mouth("i")),
        ("mouth_u", "mouth_u.png", mouth("u")),
        ("mouth_e", "mouth_e.png", mouth("e")),
        ("mouth_o", "mouth_o.png", mouth("o")),
        ("emotion_happy", "emotion_happy.png", emotion("happy")),
        ("emotion_angry", "emotion_angry.png", emotion("angry")),
        ("emotion_sad", "emotion_sad.png", emotion("sad")),
        ("emotion_surprised", "emotion_surprised.png", emotion("surprised")),
        ("emotion_relaxed", "emotion_relaxed.png", emotion("relaxed")),
    ];
    for (_, file, svg) in &layers {
        render_svg(svg, &dir.join(file)).with_context(|| format!("render {file}"))?;
    }

    let json = r##"{
  "name": "Mika",
  "size": [1280, 720],
  "head_pivot": [640, 380],
  "layers": [
    {"id": "hair_back", "file": "hair_back.png", "parallax": 0.15, "sway": 0.35},
    {"id": "body", "file": "body.png", "parallax": 0.08, "sway": 0.10},
    {"id": "face", "file": "face.png", "parallax": 0.55, "sway": 0.45},
    {"id": "hair_front", "file": "hair_front.png", "parallax": 0.60, "sway": 0.50},
    {"id": "eyes_open", "file": "eyes_open.png", "parallax": 0.62, "sway": 0.50, "blink": "open"},
    {"id": "eyes_closed", "file": "eyes_closed.png", "parallax": 0.62, "sway": 0.50, "blink": "closed"},
    {"id": "mouth_neutral", "file": "mouth_neutral.png", "parallax": 0.62, "sway": 0.50, "mouth": "neutral"},
    {"id": "mouth_a", "file": "mouth_a.png", "parallax": 0.62, "sway": 0.50, "mouth": "a"},
    {"id": "mouth_i", "file": "mouth_i.png", "parallax": 0.62, "sway": 0.50, "mouth": "i"},
    {"id": "mouth_u", "file": "mouth_u.png", "parallax": 0.62, "sway": 0.50, "mouth": "u"},
    {"id": "mouth_e", "file": "mouth_e.png", "parallax": 0.62, "sway": 0.50, "mouth": "e"},
    {"id": "mouth_o", "file": "mouth_o.png", "parallax": 0.62, "sway": 0.50, "mouth": "o"},
    {"id": "emotion_happy", "file": "emotion_happy.png", "parallax": 0.62, "sway": 0.50, "emotion": "happy"},
    {"id": "emotion_angry", "file": "emotion_angry.png", "parallax": 0.62, "sway": 0.50, "emotion": "angry"},
    {"id": "emotion_sad", "file": "emotion_sad.png", "parallax": 0.62, "sway": 0.50, "emotion": "sad"},
    {"id": "emotion_surprised", "file": "emotion_surprised.png", "parallax": 0.62, "sway": 0.50, "emotion": "surprised"},
    {"id": "emotion_relaxed", "file": "emotion_relaxed.png", "parallax": 0.62, "sway": 0.50, "emotion": "relaxed"}
  ]
}"##;
    std::fs::write(dir.join("avatar.json"), json)?;
    println!("wrote {} layers to {}", layers.len(), dir.display());
    Ok(())
}

fn render_svg(svg: &str, path: &Path) -> Result<()> {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg, &opt, &usvg::Resolvers::default())?;
    let mut pixmap = tiny_skia::Pixmap::new(W, H).context("create pixmap")?;
    resvg::render(&tree, tiny_skia::Transform::identity(), &mut pixmap.as_mut());
    pixmap.save_png(path)?;
    Ok(())
}

fn svg(body: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{body}</svg>"##
    )
}

const SKIN: &str = "#ffe3d0";
const SKIN_SHADE: &str = "#f5c4ad";
const LINE: &str = "#8a4a3a";
const HAIR: &str = "#6b4a3a";
const HAIR_LIGHT: &str = "#8a6250";

fn hair_back() -> String {
    svg(r##"
<path d="M 470 260 C 430 420 440 600 480 720 L 800 720 C 840 600 850 420 810 260 C 780 200 700 170 640 170 C 580 170 500 200 470 260 Z" fill="#6b4a3a" stroke="#4a3028" stroke-width="5"/>
<path d="M 480 420 C 470 520 480 620 500 720" fill="none" stroke="#8a6250" stroke-width="6" opacity="0.6"/>
<path d="M 800 420 C 810 520 800 620 780 720" fill="none" stroke="#8a6250" stroke-width="6" opacity="0.6"/>
"##)
}

fn body() -> String {
    svg(r##"
<path d="M 610 420 L 610 500 C 560 510 480 530 440 580 C 410 620 400 680 400 720 L 880 720 C 880 680 870 620 840 580 C 800 530 720 510 670 500 L 670 420 Z" fill="#ffe3d0" stroke="#8a4a3a" stroke-width="5"/>
<path d="M 440 580 C 480 540 560 520 610 512 L 610 470 L 670 470 L 670 512 C 720 520 800 540 840 580 C 870 620 880 680 880 720 L 400 720 C 400 680 410 620 440 580 Z" fill="#5b7fd6" stroke="#3a5699" stroke-width="5"/>
<path d="M 610 470 L 640 530 L 670 470" fill="none" stroke="#3a5699" stroke-width="5"/>
<path d="M 640 530 L 640 720" stroke="#3a5699" stroke-width="4" opacity="0.7"/>
<circle cx="640" cy="560" r="6" fill="#ffd45e" stroke="#b08a2a" stroke-width="2"/>
<circle cx="640" cy="610" r="6" fill="#ffd45e" stroke="#b08a2a" stroke-width="2"/>
"##)
}

fn face() -> String {
    svg(r##"
<ellipse cx="640" cy="300" rx="132" ry="152" fill="#ffe3d0" stroke="#8a4a3a" stroke-width="5"/>
<path d="M 520 330 C 530 380 560 420 600 440" fill="none" stroke="#f5c4ad" stroke-width="4" opacity="0.5"/>
<path d="M 760 330 C 750 380 720 420 680 440" fill="none" stroke="#f5c4ad" stroke-width="4" opacity="0.5"/>
<ellipse cx="560" cy="350" rx="26" ry="14" fill="#ff9aa2" opacity="0.45"/>
<ellipse cx="720" cy="350" rx="26" ry="14" fill="#ff9aa2" opacity="0.45"/>
"##)
}

fn hair_front() -> String {
    svg(r##"
<path d="M 505 280 C 500 200 560 150 640 150 C 720 150 780 200 775 280 C 760 240 730 215 700 205 C 690 240 670 260 650 268 C 655 240 650 215 640 200 C 620 230 590 255 560 265 C 565 240 560 220 550 205 C 535 225 515 250 505 280 Z" fill="#6b4a3a" stroke="#4a3028" stroke-width="5"/>
<path d="M 560 190 C 590 170 620 165 650 168" fill="none" stroke="#8a6250" stroke-width="5" opacity="0.7"/>
<path d="M 700 190 C 720 200 740 220 750 245" fill="none" stroke="#8a6250" stroke-width="5" opacity="0.7"/>
"##)
}

fn eyes_open() -> String {
    svg(r##"
<g>
  <ellipse cx="585" cy="305" rx="34" ry="40" fill="#ffffff" stroke="#4a3028" stroke-width="4"/>
  <circle cx="590" cy="308" r="24" fill="#7a4a2a"/>
  <circle cx="590" cy="308" r="12" fill="#2a1a12"/>
  <circle cx="582" cy="298" r="7" fill="#ffffff"/>
  <circle cx="598" cy="318" r="3" fill="#ffffff" opacity="0.8"/>
  <path d="M 550 285 C 570 262 600 262 620 285" fill="none" stroke="#3a241c" stroke-width="7" stroke-linecap="round"/>
  <path d="M 552 280 L 545 272" stroke="#3a241c" stroke-width="5" stroke-linecap="round"/>
</g>
<g>
  <ellipse cx="695" cy="305" rx="34" ry="40" fill="#ffffff" stroke="#4a3028" stroke-width="4"/>
  <circle cx="690" cy="308" r="24" fill="#7a4a2a"/>
  <circle cx="690" cy="308" r="12" fill="#2a1a12"/>
  <circle cx="682" cy="298" r="7" fill="#ffffff"/>
  <circle cx="698" cy="318" r="3" fill="#ffffff" opacity="0.8"/>
  <path d="M 660 285 C 680 262 710 262 730 285" fill="none" stroke="#3a241c" stroke-width="7" stroke-linecap="round"/>
  <path d="M 728 280 L 735 272" stroke="#3a241c" stroke-width="5" stroke-linecap="round"/>
</g>
<path d="M 552 262 C 570 250 600 250 618 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
<path d="M 662 262 C 680 250 710 250 728 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
"##)
}

fn eyes_closed() -> String {
    svg(r##"
<path d="M 552 302 C 570 322 600 322 618 302" fill="none" stroke="#3a241c" stroke-width="7" stroke-linecap="round"/>
<path d="M 662 302 C 680 322 710 322 728 302" fill="none" stroke="#3a241c" stroke-width="7" stroke-linecap="round"/>
<path d="M 552 262 C 570 250 600 250 618 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
<path d="M 662 262 C 680 250 710 250 728 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
"##)
}

fn mouth(kind: &str) -> String {
    let body = match kind {
        "neutral" => r##"<path d="M 622 378 C 632 386 648 386 658 378" fill="none" stroke="#8a3a3a" stroke-width="5" stroke-linecap="round"/>"##,
        "a" => r##"<ellipse cx="640" cy="382" rx="24" ry="28" fill="#8a2a2a" stroke="#5a1a1a" stroke-width="4"/><ellipse cx="640" cy="396" rx="14" ry="10" fill="#e06a6a"/>"##,
        "i" => r##"<ellipse cx="640" cy="380" rx="30" ry="11" fill="#8a2a2a" stroke="#5a1a1a" stroke-width="4"/><path d="M 616 380 L 664 380" stroke="#ffffff" stroke-width="5"/>"##,
        "u" => r##"<ellipse cx="640" cy="382" rx="13" ry="15" fill="#8a2a2a" stroke="#5a1a1a" stroke-width="4"/>"##,
        "e" => r##"<ellipse cx="640" cy="380" rx="24" ry="15" fill="#8a2a2a" stroke="#5a1a1a" stroke-width="4"/><path d="M 620 380 L 660 380" stroke="#ffffff" stroke-width="4"/>"##,
        "o" => r##"<ellipse cx="640" cy="382" rx="17" ry="21" fill="#8a2a2a" stroke="#5a1a1a" stroke-width="4"/>"##,
        _ => "",
    };
    svg(body)
}

fn emotion(kind: &str) -> String {
    let body = match kind {
        "happy" => r##"
<ellipse cx="560" cy="350" rx="34" ry="18" fill="#ff8a9a" opacity="0.55"/>
<ellipse cx="720" cy="350" rx="34" ry="18" fill="#ff8a9a" opacity="0.55"/>
<path d="M 760 180 L 770 160 L 780 180 L 800 190 L 780 200 L 770 220 L 760 200 L 740 190 Z" fill="#ffe066" stroke="#d4a017" stroke-width="3"/>
<path d="M 500 200 L 507 186 L 514 200 L 528 207 L 514 214 L 507 228 L 500 214 L 486 207 Z" fill="#ffe066" stroke="#d4a017" stroke-width="3"/>
"##,
        "angry" => r##"
<path d="M 770 180 C 780 195 795 195 805 180 C 800 200 780 205 770 180 Z" fill="#e04a4a" stroke="#8a1a1a" stroke-width="3"/>
<path d="M 790 160 C 800 175 815 175 825 160 C 820 180 800 185 790 160 Z" fill="#e04a4a" stroke="#8a1a1a" stroke-width="3"/>
<path d="M 552 262 C 570 250 600 250 618 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
<path d="M 662 262 C 680 250 710 250 728 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
"##,
        "sad" => r##"
<path d="M 570 330 C 566 350 566 365 572 375 C 578 365 578 350 570 330 Z" fill="#7ac8ff" stroke="#3a8ac8" stroke-width="2"/>
<path d="M 710 330 C 706 350 706 365 712 375 C 718 365 718 350 710 330 Z" fill="#7ac8ff" stroke="#3a8ac8" stroke-width="2"/>
<path d="M 622 390 C 632 380 648 380 658 390" fill="none" stroke="#8a3a3a" stroke-width="5" stroke-linecap="round"/>
"##,
        "surprised" => r##"
<path d="M 790 170 C 782 190 782 205 790 212 C 798 205 798 190 790 170 Z" fill="#7ac8ff" stroke="#3a8ac8" stroke-width="3"/>
<path d="M 552 262 C 570 244 600 244 618 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
<path d="M 662 262 C 680 244 710 244 728 262" fill="none" stroke="#5a3a2a" stroke-width="5" stroke-linecap="round"/>
"##,
        "relaxed" => r##"
<ellipse cx="560" cy="350" rx="30" ry="15" fill="#ff9aa2" opacity="0.4"/>
<ellipse cx="720" cy="350" rx="30" ry="15" fill="#ff9aa2" opacity="0.4"/>
"##,
        _ => "",
    };
    svg(body)
}
