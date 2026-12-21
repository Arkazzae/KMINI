# Installer page

The page writes the KMINI-1 firmware and weights to an ESP8266 over USB with [esptool-js](https://github.com/espressif/esptool-js), then sends the board requests over Web Serial. It takes the firmware from this repository's release and the weights from Hugging Face, and checks the size and SHA-256 of both before it writes anything. Before writing it reads the whole flash twice and asks you to save the backup.

Build and test it from the repository root, with Python 3.9+ and Node.js 20+. Put `kmini1.bin` from Hugging Face in the images folder.

```sh
npm ci --prefix web --ignore-scripts --no-audit --no-fund
python3 -B web/site.py site
mkdir images && cp site/kmini-1-esp8266.bin kmini1.bin images/
KMINI_IMAGES=images node --test web/tests/*.mjs
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open http://127.0.0.1:8000/ in Chrome or Edge. The tests use simulated flash and a simulated port, and open no real ones.
