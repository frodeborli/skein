#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# tools/release/install-test/mac.sh <work dir> <src dir> <model dir>: the install test on macOS (Apple Silicon, Metal), without
# touching the machine's own PHP: a PHP 8.3 of its own in <work dir>/php (the oldest PHP supported; its extension directory there). PIE and
# Composer run on Homebrew's PHP (they need openssl, which that PHP lacks here): PIE builds and installs for the PHP 8.3 (--with-php-config),
# Composer installs skein/std for it (the extensions are that PHP's: --ignore-platform-req for them). <src dir>: the libskein tree (a path
# repository; ext-buffers from Packagist). Needs CMake on PATH, Homebrew's php, autoconf, bison, re2c, pkgconf, oniguruma. Every command
# is echoed.
set -e
W=$1; SRC=$2; MODEL=$3
PHPV=8.3.37; PHPSHA=0237af84478b7a7649d3964153f1b8653d622550b846f56d63062de683fb86bb
PIE_SHA256=81041b276f4e23dfdfa6dc941e5745f9adec824a1bcf6141e226181ef43f519e
x() { echo "+ $*"; "$@"; }
eval "$(/opt/homebrew/bin/brew shellenv)"
mkdir -p "$W/bin" && cd "$W"
export PATH="$W/bin:$PATH"
# (PIE's and Composer's state in the work directory, fresh each run: by default PIE keeps it in ~/.pie, Composer in ~/Library/Caches)
rm -rf "$W/pie-home" "$W/composer-home"
export PIE_WORKING_DIRECTORY="$W/pie-home" COMPOSER_HOME="$W/composer-home" COMPOSER_CACHE_DIR="$W/composer-home/cache"
P="$W/php/bin/php"; HP=/opt/homebrew/bin/php; CFG="--with-php-config=$W/php/bin/php-config"
if [ ! -x "$W/php/bin/php" ]; then
	x curl -fsSL -o php.tar.xz "https://www.php.net/distributions/php-$PHPV.tar.xz"
	[ "$(shasum -a 256 php.tar.xz | cut -d' ' -f1)" = "$PHPSHA" ] || { echo "php.tar.xz: wrong sha256"; exit 1; }
	rm -rf php-src && mkdir php-src && tar -xJf php.tar.xz -C php-src --strip-components=1
	(cd php-src && x ./configure --prefix="$W/php" --with-config-file-path="$W/php/etc" --with-config-file-scan-dir="$W/php/etc/conf.d" \
		--disable-all --enable-cli --enable-mbstring --enable-phar --enable-filter --enable-ctype --enable-tokenizer \
		ONIG_CFLAGS="-I$(brew --prefix oniguruma)/include" ONIG_LIBS="-L$(brew --prefix oniguruma)/lib -lonig" > ../php-configure.log 2>&1 \
		&& x make -j"$(sysctl -n hw.ncpu)" > ../php-build.log 2>&1 && x make install > ../php-install.log 2>&1)
	mkdir -p "$W/php/etc/conf.d"
fi
x "$P" -v
x curl -fsSL -o bin/pie https://github.com/php/pie/releases/download/1.6.0/pie.phar
[ "$(shasum -a 256 bin/pie | cut -d' ' -f1)" = "$PIE_SHA256" ] || { echo "pie.phar: wrong sha256"; exit 1; }
x curl -fsSL -o bin/composer https://getcomposer.org/download/latest-stable/composer.phar
chmod +x bin/pie bin/composer
x "$HP" bin/pie install $CFG frodeborli/ext-buffers:0.2.0-beta1
x "$HP" bin/pie repository:add $CFG path "$SRC"
x "$HP" bin/pie install $CFG 'skein/ext-skein:*@dev'
x "$P" --ri skein
x ls -la "$("$W/php/bin/php-config" --extension-dir)/skein" "$("$W/php/bin/php-config" --extension-dir)/skein/plugins"
rm -rf app && mkdir app && cd app
cat > composer.json <<JSON
{
    "repositories": [{"type": "path", "url": "$SRC/bindings/php/skein-std", "options": {"symlink": false}}],
    "require": {"skein/std": "*@dev"}
}
JSON
x "$HP" ../bin/composer install --no-interaction --no-progress --ignore-platform-req=ext-skein --ignore-platform-req=ext-buffers
x cp "$SRC/tools/release/install-test/generate.php" .
x "$P" -d memory_limit=-1 generate.php "$MODEL" ggml-metal:0 24
