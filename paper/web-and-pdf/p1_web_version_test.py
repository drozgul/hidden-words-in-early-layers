"""Paper 1: tests the web version in Chrome (without a window): all picture cards, the numbers of the sections, the contents, the
example at the top, and the widths from 340 to 1700 pixels. The tests themselves are in p1_web_version_test.html.

Run it with:  <python> -I scripts/p1_web_version_test.py "<folder of the web version>"      (about 30 seconds)
"""
import http.server
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE, FOLDER = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(sys.argv[1])
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


class Files(http.server.SimpleHTTPRequestHandler):
    """The files of the page. /slow?24 answers after 24 seconds; Chrome waits for it, and the tests run with a real clock."""

    def __init__(self, *a):
        super().__init__(*a, directory=FOLDER)

    def do_GET(self):
        if self.path.startswith("/slow?"):
            time.sleep(float(self.path.split("?")[1]))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            super().do_GET()

    def translate_path(self, path):
        if path.startswith("/p1_web_version_test.html"):
            return os.path.join(HERE, "p1_web_version_test.html")
        return super().translate_path(path)

    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
threading.Thread(target=server.serve_forever, daemon=True).start()
profile = tempfile.mkdtemp()
r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}", "--window-size=1500,1000", "--dump-dom",
                    f"http://127.0.0.1:{server.server_address[1]}/p1_web_version_test.html"], capture_output=True, text=True, timeout=55)
shutil.rmtree(profile, ignore_errors=True)
text = re.search(r'<pre id="r">(.*?)END</pre>', r.stdout, re.S)
print(text.group(1).replace("&gt;", ">").strip() if text else "no result")
raise SystemExit(0 if text and "PROBLEMS: 0" in text.group(1) else 1)
