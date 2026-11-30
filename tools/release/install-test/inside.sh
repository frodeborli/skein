#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# inside.sh <device>: the install test inside a clean container (run.sh starts it): the packages a user installs, PIE, ext-buffers from
# Packagist, ext-skein and skein/std from this tree (path repositories: as from Packagist, but the release candidate), then a model generating
# tokens.
# Every command is echoed: docs/install.md records them.
set -e
dev=$1
x() { echo "+ $*"; "$@"; }
export DEBIAN_FRONTEND=noninteractive
x apt-get update -qq
x apt-get install -y -qq build-essential cmake curl unzip git pkg-config php8.3-cli php8.3-dev php8.3-mbstring php8.3-intl composer $EXTRA_PACKAGES >/dev/null
x cp /work/pie.phar /usr/local/bin/pie && chmod +x /usr/local/bin/pie
x pie --version
if [ -n "$BUFFERS_PATH" ]; then   # (run.sh's BUFFERS_SRC: ext-buffers not on Packagist yet)
	x pie repository:add path /work/src/ext-buffers
	x pie install 'frodeborli/ext-buffers:*@dev'
else
	x pie install frodeborli/ext-buffers:0.2.0-beta2
fi
x pie repository:add path /work/src/skein
x pie install 'skein/ext-skein:*@dev' $PIE_OPTIONS
x php --ri skein | head -8
x ls -la "$(php-config --extension-dir)/skein" "$(php-config --extension-dir)/skein/plugins"
x mkdir -p /app && cd /app
cat > composer.json <<'JSON'
{
    "repositories": [{"type": "path", "url": "/work/src/skein/bindings/php/skein-std", "options": {"symlink": false}}],
    "require": {"skein/std": "*@dev"}
}
JSON
x composer install --no-interaction --no-progress
x cp /work/generate.php .
if [ -n "$HOST_RUN" ]; then
	# (the device is not reachable in the container: the installed extensions and the app to /work/out, run.sh runs them on the host)
	e=$(php-config --extension-dir); rm -rf /work/out && mkdir -p /work/out
	x cp -a "$e/buffers.so" "$e/skein.so" "$e/skein" /app /work/out/ && chmod -R a+rX /work/out
	exit 0
fi
x flock /work/gpu.lock php -d memory_limit=-1 generate.php /model "$dev" 24
