import argparse
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request

import uvicorn


def _find_available_port(preferred: int, host: str = "127.0.0.1", tries: int = 20) -> int:
    for offset in range(tries):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _wait_for_server(url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/state", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _launch_app_window_fallback(url: str) -> bool:
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, f"--app={url}", "--window-size=980,620"])
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drishti Desktop App — Indian Plate ALPR & Car/Person Detection"
    )
    parser.add_argument(
        "--source",
        default="",
        help="Optional video/image/folder path (defaults to .\\samples), webcam index (0), or RTSP URL",
    )
    parser.add_argument(
        "--mode",
        choices=["alpr", "carperson", "combined"],
        default="alpr",
        help="Detection mode: alpr (plates+OCR), carperson, or combined",
    )
    parser.add_argument("--port", type=int, default=8000, help="Preferred local port (default 8000)")
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run as a background HTTP server only without opening the native desktop window",
    )
    args = parser.parse_args()

    source = args.source.strip()
    if source and not (source.isdigit() or source.startswith(("rtsp://", "http://", "https://"))):
        # a file or folder: accept just its name (e.g. tt3.mp4 or tt3) if it is in samples/
        from web.server import find_media

        found = find_media(source)
        if found is None:
            from detector import config

            samples = sorted(p.name for p in (config.PROJECT_DIR / "samples").glob("*") if p.is_file())
            print(f"Could not find '{source}'.")
            print("Looked in this folder, the project folder and samples/.")
            if samples:
                print("Files in samples/: " + ", ".join(samples))
            raise SystemExit(1)
        print(f"Will play: {found}")
        source = str(found)
    if source:
        os.environ["DRISHTI_SOURCE"] = source

    chosen_port = _find_available_port(args.port)
    url = f"http://127.0.0.1:{chosen_port}"

    from web.server import app, engine

    engine.update_settings({"pipeline_mode": args.mode})

    if args.web:
        print(f"Starting Drishti server at {url}")
        uvicorn.run(app, host="127.0.0.1", port=chosen_port, log_level="info")
        return

    config = uvicorn.Config(app, host="127.0.0.1", port=chosen_port, log_level="warning")
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not _wait_for_server(url):
        print(f"Server failed to start on {url}")
        server.should_exit = True
        return

    try:
        import webview

        print(f"Opening Drishti desktop window ({url})...")
        webview.create_window(
            "Drishti · Vehicle & Plate Recognition",
            url,
            width=980,
            height=620,
            min_size=(820, 520),
            background_color="#06080d",
        )
        webview.start()
        engine.shutdown()
        server.should_exit = True
        server_thread.join(timeout=2.0)
        os._exit(0)
    except Exception as exc:
        print(f"Native webview unavailable ({exc}); opening standalone app window...")
        if not _launch_app_window_fallback(url):
            print(f"Open {url} in your browser. Press Ctrl+C to stop.")
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    main()
