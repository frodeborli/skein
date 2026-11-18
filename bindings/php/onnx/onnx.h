// SPDX-License-Identifier: MIT OR Apache-2.0
/* php-skein's ONNX part: Skein\onnx\ (libskein's importer and writer). */
#ifndef PS_ONNX_H
#define PS_ONNX_H

int bo_dtype_from_onnx(int onnx_type);
bool bo_parse_node_public(const uint8_t *p, size_t n, zval *out);   /* parse.c: a NodeProto as the importer's array */
void ps_onnx_minit(void);
void ps_onnx_mshutdown(void);

#endif
