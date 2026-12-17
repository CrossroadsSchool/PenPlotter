import argparse
import threading
import webbrowser

import uvicorn

from . import models


def main():
    ap = argparse.ArgumentParser(description="Portrait Plotter GUI")
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to reach the GUI from another machine (e.g. a Pi)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-download", action="store_true",
                    help="don't fetch missing models (falls back to weaker detection/cut-out)")
    a = ap.parse_args()
    if not a.no_download:
        missing = models.ensure_all()
        if missing:
            print("Continuing without: " + ", ".join(missing) +
                  " (weaker face detection / background removal until they are downloaded).")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    uvicorn.run("portrait_plotter.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
