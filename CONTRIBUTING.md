# Contributing

Bug reports and feature requests: [GitHub issues](https://github.com/frodeborli/skein/issues) (the templates ask for what is needed to
reproduce). [AGENTS.md](AGENTS.md) maps the PHP API by task and lists the known traps and gaps; [STATUS.md](STATUS.md) says what works,
measured.

## Rules

- **Every bug fix comes with a regression test** that fails without the fix and passes with it: a phpt in `bindings/php/tests/` (backend-specific
  ones in `tests/ggml/`, `tests/pjrt/`), a case in `bindings/php/skein-std/tests/`, or a C test in `tests/`. Say in the test what went wrong.
- New behaviour comes with a test, and public API with a docblock (in `bindings/php/skein.stub.php` for the extension) that says what it does,
  its units and shapes, and its errors.
- Results must not depend on the device unless the API says so (numerics policies, `deterministic`); defaults must not be tuned to one GPU.
- PHP 8.3 is the oldest PHP supported: code and tests must run on it.
- Every first-party source file starts with `SPDX-License-Identifier: MIT OR Apache-2.0` (`php tools/spdx.php` checks).

## Build and test

```sh
tools/build.sh build                 # libskein, plugins, ext-buffers, ext-skein (README-PHP.md: Install; CMAKE_ARGS for the ggml plugin)
tools/test.sh build                  # CTest and the extension's phpt
tools/run-phpt-ggml.sh "$(command -v php)" build                     # the ggml phpt
(cd bindings/php/skein-std && BUILD=../../../build sh tests/run.sh)    # skein-std
```

## Licence

Contributions are dual-licensed MIT OR Apache-2.0, as the project, without further terms. Sign off each commit (`git commit -s`) to certify
the [Developer Certificate of Origin](https://developercertificate.org/).
