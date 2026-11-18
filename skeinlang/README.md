# SkeinLang (draft)

The language is described in [LANGUAGE.md](LANGUAGE.md) (version 1, a draft). This folder holds:

- `skein.cpeg`: the grammar, for [charm/parsing](https://github.com/charm-php/parsing) 0.3.0, written so that its portable targets build
  the same tree as PHP does.
- `examples/`: example scripts.
- `test.php`: the gate. Every example must parse, and four parsers must give identical trees: PHP's compiled parser and the C, JavaScript
  and Python ones generated from `skein.cpeg`. They must also give identical errors for three broken inputs.
- `generate.php`: writes the generated parsers (`skein.c`/`skein.h`, `skein.cjs`, `skein.py`).
- `sexpr.php`: prints a parse tree compactly.

The generated parsers are build products and are not kept here. Whenever `skein.cpeg` changes, regenerate them with the same
charm/parsing release. charm/parsing's output exception says its generated parsers may be used under any terms.

    CHARM_PARSING=<checkout of charm/parsing 0.3.0 with composer install done> php skeinlang/test.php     # needs gcc, node, python3
    CHARM_PARSING=... php skeinlang/generate.php <out dir>
