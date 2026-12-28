"""Run the built UI and REST service in one local process."""

import os, threading, time, webbrowser
from urllib.request import urlopen
import uvicorn


def launch(address):
    for _ in range(60):
        try:
            with urlopen(address + "/api/health", timeout=0.5) as r:
                if r.status == 200:
                    webbrowser.open(address)
                    return
        except OSError:
            time.sleep(0.25)


if __name__ == "__main__":
    port = int(os.getenv("SWIMAI_PORT", "8000"))
    address = f"http://127.0.0.1:{port}"
    print("SwimAI is starting at", address, flush=True)
    threading.Thread(target=launch, args=(address,), daemon=True).start()
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port)
