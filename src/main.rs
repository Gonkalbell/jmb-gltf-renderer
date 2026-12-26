#![warn(clippy::all, rust_2018_idioms)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")] // hide console window on Windows in release

// When compiling natively:
#[cfg(not(target_arch = "wasm32"))]
#[tokio::main]
async fn main() -> eframe::Result {
    use eframe::egui;

    env_logger::init(); // Log to stderr (if you run with `RUST_LOG=debug`).

    // An optional argument names an asset to open instead of the default: a local path or a URL.
    let startup_asset = std::env::args().nth(1).and_then(|arg| {
        let url = match std::fs::canonicalize(&arg) {
            Ok(path) => reqwest::Url::from_file_path(path).ok(),
            Err(_) => reqwest::Url::parse(&arg).ok(),
        };
        if url.is_none() {
            log::error!("{arg:?} is neither an existing file nor a URL");
        }
        url
    });

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_icon(
            // NOTE: Adding an icon is optional
            eframe::icon_data::from_png_bytes(&include_bytes!("../assets/icon-256.png")[..])
                .expect("Failed to load icon"),
        ),
        wgpu_options: Default::default(),
        depth_buffer: 32,
        ..Default::default()
    };
    eframe::run_native(
        "eframe template",
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(jmb_gltf_renderer::RendererApp::new(
                cc,
                startup_asset,
            )))
        }),
    )
}

// When compiling to web using trunk:
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    // Redirect `log` message to `console.log` and friends:
    eframe::WebLogger::init(log::LevelFilter::Debug).ok();

    let web_options = eframe::WebOptions {
        wgpu_options: Default::default(),
        depth_buffer: 32,
        ..Default::default()
    };

    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("No window")
            .document()
            .expect("No document");

        let canvas = document
            .get_element_by_id("the_canvas_id")
            .expect("Failed to find the_canvas_id")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("the_canvas_id was not a HtmlCanvasElement");

        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(jmb_gltf_renderer::RendererApp::new(cc, None)))),
            )
            .await;

        // Remove the loading text and spinner:
        if let Some(loading_text) = document.get_element_by_id("loading_text") {
            match start_result {
                Ok(_) => {
                    loading_text.remove();
                }
                Err(e) => {
                    loading_text.set_inner_html(
                        "<p> The app has crashed. See the developer console for details. </p>",
                    );
                    panic!("Failed to start eframe: {e:?}");
                }
            }
        }
    });
}
