"""Preview the website locally: python3 website/run.py [--port 8000]

Builds computed/07-results_budgets.json first if it is missing or outdated.
"""

import argparse
import functools
import http.server
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "computed/01-results_raw.jsonl"
BUDGETS = ROOT / "computed/07-results_budgets.json"
EXPORT = ROOT / "scripts/07-website_budgets.py"


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Always revalidate, so that edits show up on a normal reload.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def update_budgets():
    if not RAW.exists():
        state = "using the existing visualization data" if BUDGETS.exists() else "visualizations will be unavailable"
        print(f"{RAW.relative_to(ROOT)} not found; {state}.")
        return
    if BUDGETS.exists() and BUDGETS.stat().st_mtime >= max(RAW.stat().st_mtime, EXPORT.stat().st_mtime):
        return
    print(f"Building {BUDGETS.relative_to(ROOT)}...", flush=True)
    if subprocess.run([sys.executable, str(EXPORT)]).returncode != 0:
        print("Building the visualization data failed (see above); visualizations may be outdated or unavailable.", file=sys.stderr)


def port_number(text):
    port = int(text)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return port


def main():
    parser = argparse.ArgumentParser(description="Preview the website locally.")
    parser.add_argument("--port", type=port_number, default=8000, help="Port to serve on (default: %(default)s).")
    args = parser.parse_args()

    # Bind before building so that a busy port fails immediately. Loopback only: not reachable from other machines.
    handler = functools.partial(Handler, directory=str(ROOT))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as error:
        parser.error(f"cannot use port {args.port} ({error.strerror}); try another one with --port")
    with server:
        update_budgets()
        print(f"Website: http://localhost:{args.port}/website/ (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
