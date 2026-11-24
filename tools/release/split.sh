#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/release/split.sh <target> [ref] [tag]
#   Publishes bindings/php/skein-std as the root of its own repository (Packagist skein/std, https://github.com/frodeborli/skein-std):
#   `git subtree split` makes a branch whose history is every commit that touched bindings/php/skein-std, rewritten with that directory
#   as the root (the same commits give the same hashes on every run, so later splits fast-forward the target).
#   <target>: the repository to publish to (a remote name or a URL). [ref]: what to split (default HEAD). [tag]: a release tag (e.g.
#   0.1.0-beta1, no v prefix) to put on the split commit.
#   It never pushes: it makes the local branch skein-std-split (and the tag std-<tag> on it, when given) and prints the commands to run.
set -e
target=${1:?usage: tools/release/split.sh <target> [ref] [tag]}
ref=${2:-HEAD}
tag=${3:-}
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
prefix=bindings/php/skein-std
[ -f "$prefix/composer.json" ] || { echo "no $prefix/composer.json at $ref" >&2; exit 1; }
[ -z "$(git status --porcelain -- "$prefix")" ] || echo "note: $prefix has uncommitted changes; the split is of $ref, without them" >&2
split=$(git subtree split --prefix="$prefix" "$ref" 2>/dev/null)
[ -n "$split" ] || { echo "git subtree split failed" >&2; exit 1; }
git branch -f skein-std-split "$split" >/dev/null
for f in composer.json LICENSE-MIT LICENSE-APACHE README.md src; do
	git cat-file -e "$split:$f" 2>/dev/null || { echo "the split lacks $f at its root" >&2; exit 1; }
done
name=$(git show "$split:composer.json" | php -r 'echo json_decode(stream_get_contents(STDIN), true)["name"];')
echo "split $ref ($(git rev-parse --short "$ref")) -> $split ($(git rev-list --count "$split") commits), package $name, local branch skein-std-split"
if [ -n "$tag" ]; then
	git tag -f "std-$tag" "$split" >/dev/null
	echo "local tag std-$tag on $split"
fi
echo
echo "To publish (not run):"
echo "  git push $target skein-std-split:main"
[ -n "$tag" ] && echo "  git push $target std-$tag:refs/tags/$tag"
exit 0
