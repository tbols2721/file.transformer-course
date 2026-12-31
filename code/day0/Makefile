CC = gcc
CFLAGS = -O2 -Wall -Wextra
OUT = work/day0/c
$(OUT)/add: code/day0/use_add.c code/day0/add.c code/day0/add.h
	mkdir -p $(OUT)
	$(CC) $(CFLAGS) code/day0/use_add.c code/day0/add.c -o $@
.PHONY: show
show: ; @echo "target: $(OUT)/add"
