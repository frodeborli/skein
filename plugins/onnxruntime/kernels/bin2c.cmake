# cmake -DIN=<file> -DOUT=<file.c> -DNAME=<symbol> -P bin2c.cmake: the bytes of IN as a C array
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" n)
math(EXPR bytes "${n} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," arr "${hex}")
file(WRITE "${OUT}" "/* generated from ${IN} */\nconst unsigned char ${NAME}[] __attribute__((aligned(16))) = {${arr}};\nconst unsigned long ${NAME}_size = ${bytes};\n")
