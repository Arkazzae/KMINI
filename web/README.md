# KMINI on GitHub Pages

[Open the installer](https://arkazzae.github.io/KMINI/) · [Board instructions](../docs/#install-and-test-over-usb) · [Preprint](../paper/)

The page installs KMINI 2.4M (released as KMINI-1) on an ESP8266EX over USB with [esptool-js](https://github.com/espressif/esptool-js), then sends requests over Web Serial. It takes the firmware from this repository's release and the weights from Hugging Face, and checks the size and SHA-256 of both. It reads the whole flash twice and verifies a saved backup before allowing a write.

Build and test it from the repository root, with Python 3.9+ and Node.js 20+. Put `kmini1.bin` from Hugging Face in the images folder.

```sh
npm ci --prefix web --ignore-scripts --no-audit --no-fund
python3 -B web/site.py site
mkdir images && cp site/kmini-1-esp8266.bin kmini1.bin images/
KMINI_IMAGES=images node --test web/tests/*.mjs
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open http://127.0.0.1:8000/ in Chrome or Edge. The tests use simulated flash and a simulated port, and open no real ones.

The [Pages workflow](../.github/workflows/pages.yml) publishes the built directory after the installer tests and paper checks pass on main. The builder copies the reviewed KMINI 2.4M paper, packages the LaTeX source and generates the SVG plot from [domains.csv](../paper/domains.csv). The production bundle includes the firmware. Weights are fetched by the browser only when checking a board.
