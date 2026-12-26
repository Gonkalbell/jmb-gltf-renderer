//! Since I mostly want to do my own rendering, very little actually happens in the top level `App` struct. Instead,
//! most of the rendering logic actually happens in `renderer.rs`

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, RwLock};

use eframe::{
    egui::{self, RichText, Widget},
    egui_wgpu::{CallbackTrait, RenderState},
};
use puffin::profile_function;
use reqwest::Url;
use serde::Deserialize;

use crate::{
    ASSETS_BASE_URL,
    asset::{self, Asset, LoadStatus},
    camera::ArcBallCamera,
    skybox::Skybox,
};

#[derive(Debug, Deserialize)]
pub struct ModelLinkInfo {
    label: String,
    name: String,
    #[serde(rename = "screenshot")]
    _screenshot: String,
    tags: Vec<String>,
    variants: HashMap<String, String>,
}

pub struct RendererApp {
    camera: ArcBallCamera,

    skybox: Skybox,

    asset: Arc<RwLock<Option<Asset>>>,

    asset_list: Arc<RwLock<Vec<ModelLinkInfo>>>,

    tag_filter: BTreeSet<String>,

    load_status: Arc<Mutex<LoadStatus>>,

    egui_ctx: egui::Context,
}

impl RendererApp {
    /// Called once before the first frame. `startup_asset` replaces the default asset, if given.
    pub fn new(cc: &eframe::CreationContext<'_>, startup_asset: Option<Url>) -> Self {
        let load_status = Arc::new(Mutex::new(LoadStatus::Idle));
        let asset_list = Arc::new(RwLock::new(Vec::new()));
        {
            let asset_list = asset_list.clone();
            let load_status = load_status.clone();
            let egui_ctx = cc.egui_ctx.clone();
            crate::spawn(async move {
                let url = Url::parse(ASSETS_BASE_URL)
                    .unwrap()
                    .join("model-index.json")
                    .unwrap();
                let assets = async {
                    let response = reqwest::get(url).await?.error_for_status()?;
                    anyhow::Ok(response.json::<Vec<ModelLinkInfo>>().await?)
                }
                .await;
                match assets {
                    Ok(assets) => {
                        if let Ok(mut writer) = asset_list.write() {
                            *writer = assets;
                        };
                    }
                    Err(e) => {
                        let message = format!("failed to load model index: {e:#}");
                        log::error!("{message}");
                        if let Ok(mut load_status) = load_status.lock() {
                            *load_status = LoadStatus::Failed(message);
                        }
                    }
                }
                egui_ctx.request_repaint();
            });
        }

        // Initialize the renderer
        let wgpu_render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("WGPU is not properly initialized");

        let RenderState {
            device,
            queue,
            target_format,
            ..
        } = wgpu_render_state.clone();

        let camera = ArcBallCamera::new(&device);
        let skybox = Skybox::new(&device, &queue, target_format);

        let app = Self {
            camera,
            skybox,
            asset: Arc::new(RwLock::new(None)),
            asset_list,
            tag_filter: BTreeSet::from(["core".to_owned()]),
            load_status,
            egui_ctx: cc.egui_ctx.clone(),
        };

        const DEFAULT_ASSET: &str = "AntiqueCamera/glTF-Binary/AntiqueCamera.glb";
        let startup_url = startup_asset.unwrap_or_else(|| {
            Url::parse(ASSETS_BASE_URL)
                .unwrap()
                .join(DEFAULT_ASSET)
                .unwrap()
        });
        app.start_loading(wgpu_render_state, startup_url);

        app
    }

    /// Loads asset at `url` in the background. Replace the current asset if loading succeeds, and keep the old asset if it fails
    fn start_loading(&self, render_state: &RenderState, url: Url) {
        let asset = self.asset.clone();
        let load_status = self.load_status.clone();
        let egui_ctx = self.egui_ctx.clone();
        let RenderState {
            device,
            queue,
            target_format,
            ..
        } = render_state.clone();
        crate::spawn(async move {
            match asset::load_asset(
                url.clone(),
                &device,
                &queue,
                target_format,
                load_status.clone(),
            )
            .await
            {
                Ok(loaded_asset) => {
                    if let Ok(mut writer) = asset.write() {
                        *writer = Some(loaded_asset);
                    };
                }
                Err(e) => {
                    let message = format!("failed to load {url}: {e:#}");
                    log::error!("{message}");
                    if let Ok(mut load_status) = load_status.lock() {
                        *load_status = LoadStatus::Failed(message);
                    }
                }
            }
            egui_ctx.request_repaint();
        });
    }

    fn show_info_menu(&self, render_state: &eframe::egui_wgpu::RenderState, ui: &mut egui::Ui) {
        if let Ok(Some(asset)) = self.asset.read().as_deref() {
            ui.menu_button("Asset", |ui| {
                ui.label(asset.info());
            });
        }
        ui.menu_button("Adapter", |ui| {
            let info = render_state.adapter.get_info();
            ui.label(format!("name: {}", info.name));
            ui.label(format!("backend: {}", info.backend));
            ui.label(format!("driver: {}", info.driver));
            ui.label(format!("driver info: {}", info.driver_info));
            ui.label(format!("type: {:?}", info.device_type));
            ui.menu_button("Features", |ui| {
                let adapter_features = render_state.adapter.features();
                let device_features = render_state.device.features();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if adapter_features.is_empty() {
                        ui.label("(none)");
                    }
                    for (name, feature) in adapter_features.iter_names() {
                        // Bold italic marks the features the device actually enabled.
                        let text = RichText::new(name).monospace();
                        if device_features.contains(feature) {
                            ui.label(text.strong().italics());
                        } else {
                            ui.label(text);
                        }
                    }
                });
            });
        });
        ui.menu_button("Counters", |ui| {
            let counters = render_state.device.get_internal_counters().hal;
            ui.label(format!("buffers: {}", counters.buffers.read()));
            ui.label(format!("textures: {}", counters.textures.read()));
            ui.label(format!("texture_views: {}", counters.texture_views.read()));
            ui.label(format!("bind_groups: {}", counters.bind_groups.read()));
            ui.label(format!(
                "bind_group_layouts: {}",
                counters.bind_group_layouts.read()
            ));
            ui.label(format!(
                "render_pipelines: {}",
                counters.render_pipelines.read()
            ));
            ui.label(format!(
                "compute_pipelines: {}",
                counters.compute_pipelines.read()
            ));
            ui.label(format!(
                "pipeline_layouts: {}",
                counters.pipeline_layouts.read()
            ));
            ui.label(format!("samplers: {}", counters.samplers.read()));
            ui.label(format!(
                "command_encoders: {}",
                counters.command_encoders.read()
            ));
            ui.label(format!(
                "shader_modules: {}",
                counters.shader_modules.read()
            ));
            ui.label(format!("query_sets: {}", counters.query_sets.read()));
            ui.label(format!("fences: {}", counters.fences.read()));
            ui.label(format!("buffer_memory: {}", counters.buffer_memory.read()));
            ui.label(format!(
                "texture_memory: {}",
                counters.texture_memory.read()
            ));
            ui.label(format!(
                "acceleration_structure_memory: {}",
                counters.acceleration_structure_memory.read()
            ));
            ui.label(format!(
                "memory_allocations: {}",
                counters.memory_allocations.read()
            ));
        });

        if let Some(report) = render_state.device.generate_allocator_report() {
            ui.menu_button("Allocation Report", |ui| {
                for (i, block) in report.blocks.iter().enumerate() {
                    ui.menu_button(format!("block {}: {}", i, block.size), |ui| {
                        let mut sorted_allocations =
                            report.allocations[block.allocations.clone()].to_owned();
                        sorted_allocations.sort_by_key(|a| a.offset);
                        for allocation in sorted_allocations.iter() {
                            ui.label(
                                RichText::new(format!(
                                    "{:08X}-{:08X} {}",
                                    allocation.offset,
                                    allocation.offset + allocation.size,
                                    allocation.name
                                ))
                                .monospace(),
                            );
                        }
                    });
                }
                ui.label(format!(
                    "total_allocated_bytes: {}",
                    report.total_allocated_bytes
                ));
                ui.label(format!(
                    "total_allocated_bytes: {}",
                    report.total_reserved_bytes
                ));
            });
        }
    }

    fn show_scene_menu(
        &mut self,
        render_state: &eframe::egui_wgpu::RenderState,
        ui: &mut egui::Ui,
    ) {
        if let Ok(asset_list) = self.asset_list.read().as_deref()
            && !asset_list.is_empty()
        {
            let all_tags: BTreeSet<&str> = asset_list
                .iter()
                .flat_map(|model| model.tags.iter().map(String::as_str))
                .collect();
            ui.horizontal_wrapped(|ui| {
                for tag in all_tags {
                    let mut selected = self.tag_filter.contains(tag);
                    if ui.toggle_value(&mut selected, tag).changed() {
                        if selected {
                            self.tag_filter.insert(tag.to_owned());
                        } else {
                            self.tag_filter.remove(tag);
                        }
                    }
                }
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                let visible_models = asset_list
                    .iter()
                    .filter(|model| model.tags.iter().any(|tag| self.tag_filter.contains(tag)));
                for model in visible_models {
                    ui.menu_button(&model.label, |ui| {
                        for (variant, file) in &model.variants {
                            if ui.button(variant).clicked() {
                                let url = Url::parse(ASSETS_BASE_URL)
                                    .unwrap()
                                    .join(&format!("{}/{}/{}", model.name, variant, file))
                                    .unwrap();
                                self.start_loading(render_state, url);

                                // The Asset menu ignores clicks inside it so the tag toggles stay usable, so close it here.
                                ui.close();
                            }
                        }
                    });
                }
            });
        }
    }
}

impl eframe::App for RendererApp {
    /// Called when the UI is being composed. This is where all rendering happens.
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        profile_function!();
        let render_state = frame
            .wgpu_render_state()
            .expect("WGPU is not properly initialized");

        egui::Panel::top("top_panel").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                egui::containers::menu::MenuButton::new("Asset")
                    .config(
                        // Change the closing behavior so clicking a button doesn't close the menu
                        egui::containers::menu::MenuConfig::new()
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                    )
                    .ui(ui, |ui| {
                        self.show_scene_menu(render_state, ui);
                    });

                ui.menu_button("Camera", |ui| self.camera.params.run_ui(ui));

                ui.menu_button("Info", |ui| {
                    self.show_info_menu(render_state, ui);
                });
            });
        });

        // show a loading popup with at snapshot of the loading status
        let load_status = self
            .load_status
            .try_lock()
            .map(|load_status| load_status.clone())
            .unwrap_or(LoadStatus::Idle);
        if !matches!(load_status, LoadStatus::Idle) {
            egui::Window::new("Load status")
                .title_bar(false)
                .resizable(false)
                .collapsible(false)
                .anchor(egui::Align2::RIGHT_BOTTOM, -ui.spacing().item_spacing)
                .max_width(ui.ctx().content_rect().width() * 0.4)
                .show(ui.ctx(), |ui| match &load_status {
                    LoadStatus::Idle => {}
                    LoadStatus::Loading { loaded, total } => {
                        egui::ProgressBar::new(*loaded as f32 / *total as f32)
                            .text(format!("loading {loaded} / {total}"))
                            .animate(true)
                            .ui(ui);
                    }
                    LoadStatus::Failed(message) => {
                        let error_color = ui.visuals().error_fg_color;
                        ui.colored_label(error_color, message);
                        // Only clear the error it showed: a load may have started since the snapshot.
                        if ui.button("Dismiss").clicked()
                            && let Ok(mut current) = self.load_status.lock()
                            && matches!(*current, LoadStatus::Failed(_))
                        {
                            *current = LoadStatus::Idle;
                        }
                    }
                });
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(path) = ui.ctx().input(|input| {
            input
                .raw
                .dropped_files
                .first()
                .map(|file| file.path().to_owned())
        }) {
            match Url::from_file_path(&path) {
                Ok(url) => self.start_loading(render_state, url),
                Err(()) => {
                    let message = format!("can't turn {} into a file URL", path.display());
                    log::error!("{message}");
                    if let Ok(mut load_status) = self.load_status.lock() {
                        *load_status = LoadStatus::Failed(message);
                    }
                }
            }
        }

        let response = egui::CentralPanel::default()
            .show(ui, |ui| {
                ui.painter()
                    .add(eframe::egui_wgpu::Callback::new_paint_callback(
                        ui.viewport_rect(),
                        RenderCallback {
                            camera: self.camera.clone(),
                            skybox: self.skybox.clone(),
                            asset: self.asset.clone(),
                        },
                    ));
            })
            .response;

        let ctx = ui.ctx();
        if !ctx.egui_wants_keyboard_input()
            && (!ctx.egui_wants_pointer_input() || response.hovered())
        {
            ctx.input(|input| {
                self.camera.params.update(input);
            });
        }
    }
}

// TODO: While `eframe` does handle a lot of the boilerplate for me, it wasn't really meant for a situation where I am
// mostly doing my own custom rendering. The main challenge is that the only way to do custom rendering is through a
// struct that implements `CallbackTrait`, which I have several nitpicks with:
//   - I don't have direct access to the `wgpu::Surface` or `wgpu::SurfaceTexture`. The `render` function uses the same
//     `wgpu::RenderPass` that the rest of egui uses to render to the surface, but I can't make multiple
//     `wgpu::RenderPass`s that all target the `wgpu::SurfaceTexture`
//   - `CustomCallback` must be recreated every frame. In fact `new_paint_callback` allocates a new Arc every frame.
// If any of these become a deal breaker, I may consider just using `winit` and `egui` directly. .
struct RenderCallback {
    camera: ArcBallCamera,

    skybox: Skybox,

    asset: Arc<RwLock<Option<Asset>>>,
}

impl CallbackTrait for RenderCallback {
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &eframe::egui_wgpu::CallbackResources,
    ) {
        profile_function!();

        self.camera.bgroup.set(render_pass);

        if let Ok(Some(asset)) = self.asset.read().as_deref() {
            asset.render(render_pass);
        }

        self.skybox.render(render_pass);
    }

    fn prepare(
        &self,
        _device: &eframe::wgpu::Device,
        queue: &eframe::wgpu::Queue,
        _screen_descriptor: &eframe::egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut eframe::wgpu::CommandEncoder,
        _callback_resources: &mut eframe::egui_wgpu::CallbackResources,
    ) -> Vec<eframe::wgpu::CommandBuffer> {
        profile_function!();
        self.camera.update_buffer(queue);
        Vec::new()
    }
}
