#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use std::{io::{BufRead, BufReader}, net::TcpStream, path::PathBuf, process::{Child, Command, Stdio}, sync::Mutex, time::Duration};
use tauri::{AppHandle, Emitter, Manager, State};

struct Backend(Mutex<Option<Child>>);

fn hide(cmd: &mut Command) {
    #[cfg(windows)]
    { use std::os::windows::process::CommandExt; cmd.creation_flags(0x08000000); }
}

/// Run a command, streaming stdout+stderr lines to the UI as "setup-log" events.
fn run_logged(app: &AppHandle, mut cmd: Command) -> Result<(), String> {
    hide(&mut cmd);
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("cannot start {:?}: {e}", cmd.get_program()))?;
    let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let a = app.clone();
    let t = std::thread::spawn(move || { for l in BufReader::new(err).lines().flatten() { let _ = a.emit("setup-log", l); } });
    for l in BufReader::new(out).lines().flatten() { let _ = app.emit("setup-log", l); }
    let _ = t.join();
    let st = child.wait().map_err(|e| e.to_string())?;
    if st.success() { Ok(()) } else { Err(format!("command failed: {st}")) }
}

fn up() -> bool { TcpStream::connect_timeout(&"127.0.0.1:8765".parse().unwrap(), Duration::from_millis(300)).is_ok() }

/// Creates a private Python venv with `uv` (first run), installs requirements + PyTorch, then starts the FastAPI engine.
#[tauri::command(async)]
fn ensure_backend(app: AppHandle, state: State<Backend>, cuda: String) -> Result<(), String> {
    if up() { return Ok(()); }               // dev mode: engine already running
    let res = app.path().resource_dir().map_err(|e| e.to_string())?;
    let data: PathBuf = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&data).map_err(|e| e.to_string())?;
    let uv = if cfg!(windows) { res.join("binaries").join("uv.exe") } else { PathBuf::from("uv") };
    let venv = data.join("venv");
    let py = if cfg!(windows) { venv.join("Scripts").join("python.exe") } else { venv.join("bin").join("python") };

    let tag = match cuda.as_str() {
        "auto" => { let mut c = Command::new("nvidia-smi"); hide(&mut c); if c.output().map(|o| o.status.success()).unwrap_or(false) { "cu124" } else { "cpu" } }
        "cpu" => "cpu", t => t,
    }.to_string();
    let ver = app.package_info().version.to_string();   // new release => requirements are re-checked
    let marker = data.join(format!("installed-{tag}-{ver}.ok"));
    if !marker.exists() {
        let _ = app.emit("setup-log", format!("Setting up Python engine (PyTorch: {tag}) ..."));
        if !py.exists() { let mut c = Command::new(&uv); c.args(["venv", venv.to_str().unwrap(), "--python", "3.11"]); run_logged(&app, c)?; }
        let mut c = Command::new(&uv);
        c.args(["pip", "install", "--python", py.to_str().unwrap(), "torch", "torchvision", "--index-url", format!("https://download.pytorch.org/whl/{tag}").as_str()]); run_logged(&app, c)?;
        let mut c = Command::new(&uv);
        c.args(["pip", "install", "--python", py.to_str().unwrap(), "-r", res.join("requirements.txt").to_str().unwrap()]); run_logged(&app, c)?;
        std::fs::write(&marker, "ok").map_err(|e| e.to_string())?;
    }
    let mut c = Command::new(&py);
    c.args(["-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8765"])
        .current_dir(&res).env("AIRS_DATA", &data).env("HF_HOME", data.join("hf")).env("PYTHONUNBUFFERED", "1");
    hide(&mut c);
    let child = c.stdout(Stdio::null()).stderr(Stdio::null()).spawn().map_err(|e| e.to_string())?;
    *state.0.lock().unwrap() = Some(child);
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .manage(Backend(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![ensure_backend])
        .build(tauri::generate_context!())
        .expect("error while building app")
        .run(|app, ev| {
            if let tauri::RunEvent::Exit = ev {
                if let Some(mut c) = app.state::<Backend>().0.lock().unwrap().take() { let _ = c.kill(); }
            }
        });
}
