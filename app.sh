#!/bin/bash
# Run the web app for testing digit recognition
# Usage: ./app.sh [--debug]

python -c "from src.web.app import main; main()" "$@"
