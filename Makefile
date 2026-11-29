UNAME_S := $(shell uname -s)

NASM = nasm
CC = gcc

ifeq ($(UNAME_S),Darwin)
    NASM_FLAGS = -f macho64 --prefix _
    LD_FLAGS = -dynamiclib
    TARGET = octovec/liboctovec.dylib
else
    NASM_FLAGS = -f elf64
    LD_FLAGS = -shared -z noexecstack
    TARGET = octovec/liboctovec.so
endif

SRCS = $(wildcard src/*.asm)
OBJS = $(SRCS:.asm=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(LD_FLAGS) -o $@ $^

src/%.o: src/%.asm include/octovec.inc
	$(NASM) $(NASM_FLAGS) -I include/ $< -o $@

clean:
	rm -f src/*.o octovec/*.so octovec/*.dylib

.PHONY: all clean
