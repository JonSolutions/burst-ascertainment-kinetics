#!/bin/sh
set -eu
cp /solution/recover.py /app/recover.py
chmod 644 /app/recover.py
python /app/recover.py /app/data/observations.json /tmp/reference-smoke.json
