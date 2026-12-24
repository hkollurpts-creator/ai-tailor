//! Lightweight Axum web server providing a browser upload UI for AI Tailor.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::{
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use serde::Serialize;

use crate::suit::SuitFit;
use crate::tailor::{run_demo, AiTailor};
use crate::units::parse_height_to_cm;

const INDEX_HTML: &str = include_str!("../static/index.html");

#[derive(Clone)]
struct AppState {
    tailor: Arc<Mutex<Option<AiTailor>>>,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

/// Starts the local web server on `http://127.0.0.1:<port>`.
pub async fn serve(
    port: u16,
    seg_model: PathBuf,
    pose_model: PathBuf,
    seg_size: u32,
) -> Result<()> {
    let loaded_tailor = if seg_model.exists() && pose_model.exists() {
        match AiTailor::load(&seg_model, &pose_model, (seg_size, seg_size)) {
            Ok(t) => {
                println!("Loaded ONNX models from {} and {}", seg_model.display(), pose_model.display());
                Some(t)
            }
            Err(err) => {
                eprintln!("Warning: failed to load ONNX models ({err:#}). Demo mode still works.");
                None
            }
        }
    } else {
        println!(
            "Note: ONNX models not found at {} / {}. Demo mode is active in the web UI.",
            seg_model.display(),
            pose_model.display()
        );
        None
    };

    let state = AppState {
        tailor: Arc::new(Mutex::new(loaded_tailor)),
    };

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/api/measure", post(measure_handler))
        // Allow up to 25 MB multipart uploads for high-resolution phone photos.
        .layer(DefaultBodyLimit::max(25 * 1024 * 1024))
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    println!("AI Tailor Web UI running at http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn measure_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    let mut front_bytes: Option<Vec<u8>> = None;
    let mut side_bytes: Option<Vec<u8>> = None;
    let mut height_str: Option<String> = None;
    let mut fit = SuitFit::Tailored;
    let mut demo = false;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "front" => {
                if let Ok(bytes) = field.bytes().await {
                    if !bytes.is_empty() {
                        front_bytes = Some(bytes.to_vec());
                    }
                }
            }
            "side" => {
                if let Ok(bytes) = field.bytes().await {
                    if !bytes.is_empty() {
                        side_bytes = Some(bytes.to_vec());
                    }
                }
            }
            "height" => {
                if let Ok(text) = field.text().await {
                    height_str = Some(text);
                }
            }
            "fit" => {
                if let Ok(text) = field.text().await {
                    fit = match text.trim().to_lowercase().as_str() {
                        "slim" => SuitFit::Slim,
                        "classic" => SuitFit::Classic,
                        "relaxed" => SuitFit::Relaxed,
                        _ => SuitFit::Tailored,
                    };
                }
            }
            "demo" => {
                if let Ok(text) = field.text().await {
                    demo = text.trim().eq_ignore_ascii_case("true");
                }
            }
            _ => {}
        }
    }

    let Some(height_raw) = height_str else {
        return json_error(StatusCode::BAD_REQUEST, "height is required");
    };
    let height_cm = match parse_height_to_cm(&height_raw) {
        Ok(cm) => cm,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, &e.to_string()),
    };

    if demo {
        return match run_demo(height_cm, fit) {
            Ok((m, _)) => (StatusCode::OK, Json(m)).into_response(),
            Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        };
    }

    let (Some(front), Some(side)) = (front_bytes, side_bytes) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "both front and side photos are required (or enable Demo mode)",
        );
    };

    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let front_img = image::load_from_memory(&front)?;
        let side_img = image::load_from_memory(&side)?;

        let mut guard = state
            .tailor
            .lock()
            .map_err(|_| anyhow::anyhow!("tailor model lock poisoned"))?;
        let tailor = guard.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "ONNX models are not loaded in ./models/. Place rmbg-1.4.onnx and yolov8n-pose.onnx in models/ or enable Demo mode."
            )
        })?;
        let (measurements, _features) =
            tailor.measure_from_images(&front_img, &side_img, height_cm, fit)?;
        Ok(measurements)
    })
    .await;

    match result {
        Ok(Ok(measurements)) => (StatusCode::OK, Json(measurements)).into_response(),
        Ok(Err(e)) => json_error(StatusCode::BAD_REQUEST, &e.to_string()),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn json_error(status: StatusCode, msg: &str) -> axum::response::Response {
    (
        status,
        Json(ErrorResponse {
            error: msg.to_string(),
        }),
    )
        .into_response()
}
