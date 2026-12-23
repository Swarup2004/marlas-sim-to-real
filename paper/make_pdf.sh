#!/bin/bash
# paper.html -> paper.pdf with Google Chrome (Mac)
cd "$(dirname "$0")"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --allow-file-access-from-files \
  --no-pdf-header-footer --print-to-pdf=paper.pdf "file://$PWD/paper.html" 2> /dev/null
