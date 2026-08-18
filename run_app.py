"""
Launcher used ONLY for building the standalone .exe.
Boots the Streamlit server programmatically and opens the browser,
so the end user never types a command or installs Python/pip packages.
"""
import os
import sys
import threading
import webbrowser


def _open_browser():
    import time
    time.sleep(2.5)
    webbrowser.open("http://localhost:8501")


def main():
    # Running from inside a PyInstaller bundle
    if getattr(sys, "frozen", False):
        base_dir = sys._MEIPASS
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    app_path = os.path.join(base_dir, "app.py")

    os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    threading.Thread(target=_open_browser, daemon=True).start()

    from streamlit.web import cli as stcli
    sys.argv = [
        "streamlit", "run", app_path,
        "--global.developmentMode=false",
        "--server.headless=true",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()