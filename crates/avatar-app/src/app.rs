//! Desktop window. Components and theme come from `shadcn-egui`.

use crate::assets::{AvatarEntry, assets_dir, list_avatars};
use crate::engine::{Command, Engine, spawn_thumbnails};
use crate::lang::{self, tr};
use crate::tracking::{Phase, TrackingHandle, TrackingOptions};
use avatar_core::config::{AppConfig, parse_hex_color};
use avatar_core::motion::MotionState;
use avatar_render::Background;
use avatar_tracker::camera::{CameraEntry, list_cameras};
use avatar_tracker::mic::list_microphones;
use eframe::egui::{self, Align, Align2, Color32, CornerRadius, FontId, Layout, Rect, RichText, Sense, Stroke, StrokeKind, Ui, vec2};
use shadcn_egui::components::badge::{Badge, BadgeVariant};
use shadcn_egui::components::button::{Button, ButtonSize, ButtonVariant};
use shadcn_egui::components::select::Select;
use shadcn_egui::components::spinner::Spinner;
use shadcn_egui::components::switch::Switch;
use shadcn_egui::components::tabs::Tabs;
use shadcn_egui::icons::lucide;
use shadcn_egui::{BaseColor, Preset, StyleName, ThemeColor, theme};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

fn vcam_toggle_label() -> (&'static str, &'static str) {
    if cfg!(target_os = "linux") {
        ("Send to virtual camera", "Выводить в виртуальную камеру")
    } else {
        ("Send to OBS Virtual Camera", "Выводить в OBS Virtual Camera")
    }
}

fn vcam_on_label() -> (&'static str, &'static str) {
    if cfg!(target_os = "linux") {
        ("Virtual camera is on", "Виртуальная камера работает")
    } else {
        ("OBS Virtual Camera is on", "OBS Virtual Camera работает")
    }
}

const SIDEBAR: f32 = 340.0;
const THUMB_PX: u32 = 192;
const THUMB_BG: [u8; 3] = [38, 38, 44];
const CHROMA: [u8; 3] = [0, 177, 64];
const BACKGROUNDS: [&str; 3] = ["color", "chroma", "image"];
const SWATCHES: [[u8; 3]; 7] = [
    [27, 34, 51],
    [24, 24, 27],
    [74, 52, 104],
    [30, 84, 92],
    [112, 62, 48],
    [222, 206, 178],
    [240, 240, 242],
];

pub struct AvatarApp {
    config: AppConfig,
    assets: PathBuf,
    avatars: Vec<AvatarEntry>,
    cameras: Vec<CameraEntry>,
    mics: Vec<String>,
    motion: Arc<Mutex<MotionState>>,
    engine: Engine,
    tracking: Option<TrackingHandle>,
    /// Workers of the previous run that may still be releasing the camera.
    retired: Option<JoinHandle<()>>,
    thumbs: HashMap<PathBuf, egui::TextureHandle>,
    thumbs_rx: Receiver<(PathBuf, Vec<u8>)>,
    logo: egui::TextureHandle,
    stage: Option<egui::TextureHandle>,
    stage_seq: u64,
    camera: Option<egui::TextureHandle>,
    landmarks: Vec<[f32; 2]>,
    error: Option<String>,
}

impl AvatarApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> anyhow::Result<Self> {
        let ctx = &cc.egui_ctx;
        ctx.set_theme(egui::Theme::Dark);
        Preset::default()
            .style(StyleName::Vega)
            .base_color(BaseColor::Zinc)
            .theme_color(ThemeColor::Amber)
            .apply(ctx);

        let assets = assets_dir();
        let config = AppConfig::load();
        lang::init(&config.language);
        let avatars = all_avatars(&assets);
        let motion = Arc::new(Mutex::new(MotionState::default()));
        let wake = ctx.clone();
        let engine = Engine::start(
            (config.output_width, config.output_height),
            config.fps,
            motion.clone(),
            move || wake.request_repaint(),
        )?;
        let wake = ctx.clone();
        let thumbs_rx = spawn_thumbnails(avatars.clone(), THUMB_PX, THUMB_BG, move || wake.request_repaint());
        let logo = image::load_from_memory(include_bytes!("../../../assets/icon.png"))?.to_rgba8();
        let logo = egui::ColorImage::from_rgba_unmultiplied(
            [logo.width() as usize, logo.height() as usize],
            logo.as_raw(),
        );
        let mut app = Self {
            assets,
            cameras: list_cameras().unwrap_or_default(),
            mics: list_microphones(),
            motion,
            engine,
            tracking: None,
            retired: None,
            thumbs: HashMap::new(),
            thumbs_rx,
            logo: ctx.load_texture("logo", logo, egui::TextureOptions::LINEAR),
            stage: None,
            stage_seq: 0,
            camera: None,
            landmarks: Vec::new(),
            error: None,
            avatars,
            config,
        };
        app.apply_background();
        // On from the start: a site that finds the virtual camera silent falls back to the real one.
        app.engine.send(Command::VirtualCamera(app.config.use_vcam));
        if let Some(a) = app.avatars.iter().find(|a| a.id() == app.config.avatar).or(app.avatars.first()).cloned() {
            app.config.avatar = a.id();
            app.engine.send(Command::Avatar(a));
        }
        Ok(app)
    }

    fn color(&self) -> [u8; 3] {
        parse_hex_color(&self.config.background_color)
            .map(|c| c.map(|v| (v * 255.0).round() as u8))
            .unwrap_or(SWATCHES[0])
    }

    fn apply_background(&self) {
        let bg = match (self.config.background.as_str(), &self.config.background_image) {
            ("chroma", _) => Background::Color(CHROMA),
            ("image", Some(p)) => Background::Image(p.into()),
            _ => Background::Color(self.color()),
        };
        self.engine.send(Command::Background(bg));
    }

    fn save(&mut self) {
        if let Err(e) = self.config.save() {
            self.error = Some(format!("{}{e}", tr("Settings were not saved: ", "Настройки не сохранились: ")));
        }
    }

    fn start(&mut self) {
        self.error = None;
        let options = TrackingOptions {
            camera_index: self.config.camera_index,
            microphone: self.config.microphone.clone(),
            track_body: self.config.track_body,
            follow_position: self.config.follow_position,
            lip_sync: self.config.lip_sync,
            mirror: self.config.mirror_motion,
        };
        match TrackingHandle::start(self.assets.clone(), options, self.motion.clone(), self.retired.take()) {
            Ok(h) => {
                self.tracking = Some(h);
            }
            Err(e) => self.error = Some(format!("{}{e}", tr("Tracking did not start: ", "Трекинг не запустился: "))),
        }
    }

    fn stop(&mut self) {
        if let Some(h) = self.tracking.take() {
            self.retired = h.stop();
        }
        self.camera = None;
        self.landmarks.clear();
    }

    /// Apply settings that need the workers to be started again.
    fn restart(&mut self) {
        self.save();
        if let Some(h) = self.tracking.take() {
            self.retired = h.stop();
            self.start();
        }
    }

    fn select_avatar(&mut self, entry: &AvatarEntry) {
        self.error = None;
        self.config.avatar = entry.id();
        self.engine.send(Command::Avatar(entry.clone()));
        self.save();
    }

    /// Copy a VRM into the user folder so that it stays in the list after an update.
    fn import(&mut self, ctx: &egui::Context, path: &Path) {
        let dir = AppConfig::config_dir().join("avatars");
        let Some(name) = path.file_name() else { return };
        let target = dir.join(name);
        let copied = std::fs::create_dir_all(&dir).and_then(|_| std::fs::copy(path, &target));
        if let Err(e) = copied {
            self.error = Some(format!("{}{e}", tr("The file was not copied: ", "Файл не скопировался: ")));
            return;
        }
        self.avatars = all_avatars(&self.assets);
        self.thumbs.remove(&target);
        if let Some(a) = self.avatars.iter().find(|a| a.path == target).cloned() {
            let wake = ctx.clone();
            self.thumbs_rx = spawn_thumbnails(
                self.avatars.iter().filter(|a| !self.thumbs.contains_key(&a.path)).cloned().collect(),
                THUMB_PX,
                THUMB_BG,
                move || wake.request_repaint(),
            );
            self.select_avatar(&a);
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let linear = egui::TextureOptions::LINEAR;
        while let Ok((path, rgba)) = self.thumbs_rx.try_recv() {
            let n = THUMB_PX as usize;
            let img = egui::ColorImage::from_rgba_unmultiplied([n, n], &rgba);
            self.thumbs.insert(path, ctx.load_texture("thumb", img, linear));
        }
        if let Some((seq, rgba)) = self.engine.frame_after(self.stage_seq) {
            self.stage_seq = seq;
            let (w, h) = self.engine.size;
            let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            match &mut self.stage {
                Some(t) => t.set(img, linear),
                None => self.stage = Some(ctx.load_texture("stage", img, linear)),
            }
        }
        if let Some(p) = self.tracking.as_ref().and_then(|t| t.take_preview()) {
            let img = egui::ColorImage::from_rgba_unmultiplied([p.width as usize, p.height as usize], &p.rgba);
            match &mut self.camera {
                Some(t) => t.set(img, linear),
                None => self.camera = Some(ctx.load_texture("camera", img, linear)),
            }
            self.landmarks = p.landmarks;
        }
        if let Some(e) = self.engine.take_error() {
            self.error = Some(e);
        }
        if let Some(Phase::Failed(e)) = self.tracking.as_ref().map(|t| t.phase()) {
            self.stop();
            self.error = Some(e);
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(p) = dropped.filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("vrm"))) {
            self.import(ctx, &p);
        }
    }

    fn sidebar(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
        ui.horizontal(|ui| {
            ui.add(egui::Image::new(&self.logo).fit_to_exact_size(vec2(36.0, 36.0)));
            ui.label(RichText::new("Avatar Cam").size(19.0).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(12.0);
                // Named in the language it switches to, so it can be found from either one.
                let other = Button::new(tr("Русский", "English")).variant(ButtonVariant::Ghost).size(ButtonSize::Sm);
                if ui.add(other.icon(lucide::LANGUAGES)).clicked() {
                    lang::set_russian(!lang::is_russian());
                    self.config.language = tr("en", "ru").into();
                    self.save();
                }
            });
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.set_width(SIDEBAR - 40.0);
            self.avatar_grid(ui);
            ui.add_space(14.0);
            self.devices(ui);
            ui.add_space(14.0);
            self.motion_settings(ui);
            ui.add_space(14.0);
            self.background(ui);
            ui.add_space(12.0);
        });
    }

    fn avatar_grid(&mut self, ui: &mut Ui) {
        section(ui, tr("Avatar", "Аватар"));
        let t = theme(ui.ctx());
        let p = t.palette();
        let gap = 8.0;
        let side = (ui.available_width() - gap * 2.0) / 3.0;
        let mut picked = None;
        let mut add = false;
        let total = self.avatars.len() + 1;
        for row in 0..total.div_ceil(3) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for i in row * 3..((row + 1) * 3).min(total) {
                    let (rect, response) = ui.allocate_exact_size(vec2(side, side + 22.0), Sense::click());
                    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
                    let tile = Rect::from_min_size(rect.min, vec2(side, side));
                    let round = CornerRadius::same(10);
                    let painter = ui.painter();
                    let entry = self.avatars.get(i);
                    let selected = entry.is_some_and(|a| a.id() == self.config.avatar);
                    painter.rect_filled(tile, round, Color32::from_rgb(THUMB_BG[0], THUMB_BG[1], THUMB_BG[2]));
                    let label = match entry {
                        Some(a) => {
                            if let Some(tex) = self.thumbs.get(&a.path) {
                                egui::Image::new(tex).corner_radius(round).paint_at(ui, tile);
                            }
                            if response.clicked() {
                                picked = Some(a.clone());
                            }
                            title(&a.id())
                        }
                        None => {
                            painter.text(tile.center(), Align2::CENTER_CENTER, "+", FontId::proportional(30.0), p.muted_foreground);
                            add = response.clicked();
                            tr("Your .vrm", "Свой .vrm").into()
                        }
                    };
                    let stroke = if selected {
                        Stroke::new(2.0, p.primary)
                    } else if response.hovered() || response.has_focus() {
                        Stroke::new(1.5, p.muted_foreground)
                    } else {
                        Stroke::new(1.0, p.border)
                    };
                    let painter = ui.painter();
                    painter.rect_stroke(tile, round, stroke, StrokeKind::Inside);
                    painter.with_clip_rect(rect).text(
                        egui::pos2(rect.center().x, tile.bottom() + 12.0),
                        Align2::CENTER_CENTER,
                        &label,
                        FontId::proportional(12.5),
                        if selected { p.foreground } else { p.muted_foreground },
                    );
                    response.widget_info(|| {
                        egui::WidgetInfo::selected(egui::Role::Button, true, selected, &label)
                    });
                }
            });
        }
        if let Some(a) = picked {
            self.select_avatar(&a);
        }
        if add {
            if let Some(path) = rfd::FileDialog::new().add_filter("VRM", &["vrm"]).pick_file() {
                let ctx = ui.ctx().clone();
                self.import(&ctx, &path);
            }
        }
    }

    fn devices(&mut self, ui: &mut Ui) {
        let width = ui.available_width();
        let label = section(ui, tr("Camera", "Камера"));
        let names: Vec<&str> = self.cameras.iter().map(|c| c.name.as_str()).collect();
        let mut index = self
            .cameras
            .iter()
            .position(|c| c.index == self.config.camera_index)
            .unwrap_or(0);
        if names.is_empty() {
            ui.label(tr("No camera found. Connect one and restart the app.", "Камера не найдена. Подключи её и перезапусти программу."));
        } else if ui.add(Select::new("camera", &mut index, &names).width(width)).labelled_by(label).changed() {
            self.config.camera_index = self.cameras[index].index;
            self.restart();
        }
        ui.add_space(6.0);
        let label = section(ui, tr("Microphone", "Микрофон"));
        let mut names = vec![tr("System default", "Системный по умолчанию")];
        names.extend(self.mics.iter().map(String::as_str));
        let mut index = self
            .config
            .microphone
            .as_ref()
            .and_then(|m| self.mics.iter().position(|x| x == m))
            .map_or(0, |i| i + 1);
        if ui.add(Select::new("mic", &mut index, &names).width(width)).labelled_by(label).changed() {
            self.config.microphone = index.checked_sub(1).map(|i| self.mics[i].clone());
            self.restart();
        }
    }

    fn motion_settings(&mut self, ui: &mut Ui) {
        section(ui, tr("Movement", "Движение"));
        if toggle(ui, tr("Lip sync from voice", "Губы по голосу"), &mut self.config.lip_sync) {
            self.restart();
        }
        if toggle(ui, tr("Move the whole body", "Двигаться всем телом"), &mut self.config.follow_position) {
            self.save();
            if let Some(h) = &self.tracking {
                h.set_follow_position(self.config.follow_position);
            }
        }
        if toggle(ui, tr("Shoulders and arms", "Плечи и руки"), &mut self.config.track_body) {
            self.restart();
        }
        if toggle(ui, tr("Mirror my movement", "Двигаться как в зеркале"), &mut self.config.mirror_motion) {
            self.save();
            if let Some(h) = &self.tracking {
                h.set_mirror(self.config.mirror_motion);
            }
        }
        if toggle(ui, tr(vcam_toggle_label().0, vcam_toggle_label().1), &mut self.config.use_vcam) {
            self.save();
            self.engine.send(Command::VirtualCamera(self.config.use_vcam));
        }
    }

    fn background(&mut self, ui: &mut Ui) {
        section(ui, tr("Background", "Фон"));
        let width = ui.available_width();
        let mut mode = BACKGROUNDS.iter().position(|b| *b == self.config.background).unwrap_or(0);
        let mut changed = ui
            .add(Tabs::new(&mut mode, &[tr("Color", "Цвет"), tr("Green screen", "Хромакей"), tr("Image", "Картинка")]).width(width))
            .changed();
        self.config.background = BACKGROUNDS[mode].into();
        ui.add_space(4.0);
        match mode {
            0 => {
                let p = theme(ui.ctx()).palette().clone();
                let mut color = self.color();
                ui.horizontal(|ui| {
                    for c in SWATCHES {
                        let (rect, r) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::click());
                        let r = r.on_hover_cursor(egui::CursorIcon::PointingHand);
                        let fill = Color32::from_rgb(c[0], c[1], c[2]);
                        let stroke = if c == color { Stroke::new(2.0, p.primary) } else { Stroke::new(1.0, p.border) };
                        ui.painter().rect(rect, 8.0, fill, stroke, StrokeKind::Inside);
                        if r.clicked() {
                            color = c;
                            changed = true;
                        }
                    }
                    changed |= ui.color_edit_button_srgb(&mut color).on_hover_text(tr("Another color", "Другой цвет")).changed();
                });
                self.config.background_color = format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2]);
            }
            2 => {
                let name = self
                    .config
                    .background_image
                    .as_ref()
                    .and_then(|p| Path::new(p).file_name())
                    .map(|n| n.to_string_lossy().to_string());
                let label = name.unwrap_or_else(|| tr("Choose an image", "Выбрать картинку").into());
                if ui.add(Button::new(label).variant(ButtonVariant::Outline).icon(lucide::IMAGE)).clicked() {
                    let file = rfd::FileDialog::new()
                        .add_filter(tr("Image", "Картинка"), &["png", "jpg", "jpeg"])
                        .pick_file();
                    if let Some(p) = file {
                        self.config.background_image = Some(p.to_string_lossy().to_string());
                        changed = true;
                    }
                }
            }
            _ => {}
        }
        if changed {
            self.apply_background();
            self.save();
        }
    }

    fn stage(&mut self, ui: &mut Ui) {
        let t = theme(ui.ctx());
        let p = t.palette();
        let bar = 64.0;
        let area = ui.available_rect_before_wrap();
        let room = vec2(area.width(), area.height() - bar);
        let (w, h) = (self.engine.size.0 as f32, self.engine.size.1 as f32);
        let scale = (room.x / w).min(room.y / h).max(0.05);
        let size = vec2(w * scale, h * scale);
        let rect = Rect::from_center_size(area.min + room / 2.0, size);
        let round = CornerRadius::same(14);
        ui.painter().rect_filled(rect, round, p.card);
        if let Some(tex) = &self.stage {
            egui::Image::new(tex).corner_radius(round).paint_at(ui, rect);
        }
        ui.painter().rect_stroke(rect, round, Stroke::new(1.0, p.border), StrokeKind::Outside);

        if let Some(cam) = &self.camera {
            let cw = (rect.width() * 0.22).clamp(120.0, 240.0);
            let s = cam.resolution_vec2();
            let cr = Rect::from_min_size(
                rect.max - vec2(cw + 14.0, cw * s.y / s.x + 14.0),
                vec2(cw, cw * s.y / s.x),
            );
            egui::Image::new(cam).corner_radius(CornerRadius::same(10)).paint_at(ui, cr);
            let painter = ui.painter().with_clip_rect(cr);
            for l in self.landmarks.iter().step_by(2) {
                painter.circle_filled(cr.min + vec2(l[0] * cr.width(), l[1] * cr.height()), 0.9, p.primary);
            }
            ui.painter().rect_stroke(cr, 10.0, Stroke::new(1.5, p.border), StrokeKind::Outside);
        }

        let bottom = Rect::from_min_max(egui::pos2(area.min.x, area.max.y - bar + 14.0), area.max);
        ui.scope_builder(egui::UiBuilder::new().max_rect(bottom).layout(Layout::right_to_left(Align::Center)), |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            self.controls(ui);
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| self.status(ui));
        });
    }

    fn controls(&mut self, ui: &mut Ui) {
        if self.tracking.is_some() {
            let stop = Button::new(tr("Stop", "Остановить")).variant(ButtonVariant::Secondary).size(ButtonSize::Lg);
            if ui.add(stop.icon(lucide::SQUARE)).clicked() {
                self.stop();
                return;
            }
            let again = Button::new(tr("Recalibrate", "Откалибровать")).variant(ButtonVariant::Outline).size(ButtonSize::Lg);
            let hint = tr("Look straight at the camera with a calm face, then press", "Посмотри прямо в камеру со спокойным лицом и нажми");
            if ui.add(again.icon(lucide::LOCATE_FIXED)).on_hover_text(hint).clicked() {
                if let Some(h) = &self.tracking {
                    h.recalibrate();
                }
            }
        } else {
            let start = Button::new(tr("Start avatar", "Включить аватара")).size(ButtonSize::Lg).icon(lucide::PLAY);
            if ui.add_enabled(!self.cameras.is_empty(), start).clicked() {
                self.start();
            }
        }
    }

    fn status(&mut self, ui: &mut Ui) {
        let p = theme(ui.ctx()).palette().clone();
        if let Some(e) = &self.error {
            ui.add(egui::Label::new(RichText::new(e).color(p.destructive)).wrap());
            return;
        }
        let Some(h) = &self.tracking else {
            ui.label(RichText::new(tr("Press “Start avatar” and look straight at the camera", "Нажми «Включить аватара» и смотри прямо в камеру")).color(p.muted_foreground));
            return;
        };
        if h.phase() == Phase::Starting {
            ui.add(Spinner::new().size(18.0));
            ui.label(tr("Starting the camera", "Запускаю камеру"));
            return;
        }
        let face = self.motion.lock().unwrap().face_found;
        if !face {
            ui.add(Badge::new(tr("No face in view", "Лица не видно")).variant(BadgeVariant::Destructive));
        } else if h.calibrating() {
            ui.add(Badge::new(tr("Calibrating: look straight", "Калибровка: смотри прямо")).variant(BadgeVariant::Default));
        } else {
            ui.add(Badge::new(format!("{}, {} {}", tr("Face", "Лицо"), h.face_fps(), tr("fps", "к/с"))).variant(BadgeVariant::Secondary));
        }
        if self.engine.vcam_on() {
            ui.add(Badge::new(tr(vcam_on_label().0, vcam_on_label().1)).variant(BadgeVariant::Secondary));
        }
    }
}

impl eframe::App for AvatarApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        let p = theme(&ctx).palette().clone();
        egui::Panel::left("sidebar")
            .resizable(false)
            .show_separator_line(false)
            .exact_size(SIDEBAR)
            .frame(egui::Frame::new().fill(p.card).inner_margin(egui::Margin { left: 18, right: 10, top: 16, bottom: 0 }))
            .show(ui, |ui| self.sidebar(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.background).inner_margin(egui::Margin { left: 20, right: 20, top: 20, bottom: 14 }))
            .show(ui, |ui| self.stage(ui));
    }

    fn on_exit(&mut self) {
        self.stop();
        self.save();
        self.engine.shutdown();
    }
}

fn section(ui: &mut Ui, text: &str) -> egui::Id {
    ui.label(RichText::new(text).size(14.0).strong()).id
}

/// Label on the left, switch on the right; returns true when changed.
fn toggle(ui: &mut Ui, text: &str, value: &mut bool) -> bool {
    ui.horizontal(|ui| {
        let label = ui.label(text).id;
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add_space(4.0);
            ui.add(Switch::new(value)).labelled_by(label).changed()
        })
        .inner
    })
    .inner
}

fn title(id: &str) -> String {
    match id {
        "niko" => tr("Niko", "Нико").into(),
        "twm" => "TWM".into(),
        "expie" => "Expie".into(),
        "mika" => "Mika (2D)".into(),
        "VRM1_Constraint_Twist_Sample" => tr("VRM sample", "Пример VRM").into(),
        other => other.chars().take(14).collect(),
    }
}

/// Bundled avatars followed by the ones the user added.
fn all_avatars(assets: &Path) -> Vec<AvatarEntry> {
    let mut list = list_avatars(assets);
    list.sort_by_key(|a| {
        ["niko", "twm", "expie", "mika"]
            .iter()
            .position(|n| *n == a.id())
            .unwrap_or(9)
    });
    list.extend(list_avatars(&AppConfig::config_dir()));
    list
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Draw the window without showing it.
    /// `AVATAR_CAM_SHOTS=<dir> cargo test --release -p avatar-app -- --ignored`
    /// Set `AVATAR_CAM_IDLE_ONLY=1` to leave the camera off.
    #[test]
    #[ignore = "needs a GPU, a camera and the asset folder"]
    fn window_screenshots() {
        let out = PathBuf::from(std::env::var("AVATAR_CAM_SHOTS").expect("AVATAR_CAM_SHOTS"));
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1240.0, 780.0])
            .with_max_steps(100_000)
            .wgpu()
            .build_eframe(|cc| AvatarApp::new(cc).unwrap());
        let settle = |h: &mut egui_kittest::Harness<'_, AvatarApp>, frames: usize| {
            for i in 0..frames {
                std::thread::sleep(Duration::from_millis(50));
                h.step();
                // Texture uploads pile up until something is drawn.
                if i % 8 == 0 {
                    h.render().unwrap();
                }
            }
        };
        settle(&mut harness, 80);
        harness.render().unwrap().save(out.join("idle.png")).unwrap();
        if std::env::var_os("AVATAR_CAM_IDLE_ONLY").is_some() {
            harness.state_mut().engine.shutdown();
            return;
        }
        harness.state_mut().config.use_vcam = false;
        harness.state_mut().start();
        settle(&mut harness, 160);
        println!("phase: {:?}, error: {:?}", harness.state().tracking.as_ref().map(|t| t.phase()), harness.state().error);
        harness.render().unwrap().save(out.join("running.png")).unwrap();
        harness.state_mut().stop();
        harness.state_mut().engine.shutdown();
    }
}
