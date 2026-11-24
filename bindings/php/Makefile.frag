# SPDX-License-Identifier: MIT OR Apache-2.0
# (built from source, config.m4) make install also puts libskein, ggml and the ggml plugin in <extension_dir>/skein/
install-modules: install-skein-native

install-skein-native:
	@echo "Installing libskein, ggml and the ggml plugin: $(INSTALL_ROOT)$(EXTENSION_DIR)/skein/"
	@$(mkinstalldirs) $(INSTALL_ROOT)$(EXTENSION_DIR)/skein/plugins
	@cp -P $(SKEIN_NATIVE)/lib/lib* $(INSTALL_ROOT)$(EXTENSION_DIR)/skein/
	@cp $(SKEIN_NATIVE)/lib/plugins/* $(INSTALL_ROOT)$(EXTENSION_DIR)/skein/plugins/
