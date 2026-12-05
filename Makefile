ifeq ($(origin CC),default)
CC = gcc
endif
AR ?= ar
CFLAGS ?= -O2 -Wall -Wextra
CPPFLAGS += -Iinclude
LDLIBS += -lm
ifeq ($(OPENMP),1)
CFLAGS += -fopenmp
LDLIBS += -fopenmp
endif

ifeq ($(OS),Windows_NT)
EXE = .exe
ifneq ($(findstring windows-msvc,$(shell $(CC) -dumpmachine)),)
TARGET = --target=$(shell gcc -dumpmachine)
endif
endif

SIMD ?= auto
ifeq ($(SIMD),scalar)
CPPFLAGS += -DML_DISABLE_SIMD
else ifeq ($(SIMD),avx2)
CPPFLAGS += -DML_REQUIRE_X86_DISPATCH
else ifneq ($(SIMD),auto)
$(error SIMD must be auto, scalar or avx2)
endif

LIB = build/libmlframe.a
OBJECTS = $(patsubst src/%.c,build/%.o,$(wildcard src/*.c))
EXAMPLES = $(patsubst examples/%.c,build/%$(EXE),$(wildcard examples/*.c))
TESTS = $(wildcard tests/*.c)
MOONS = $(wildcard examples/moons/*.c)

.PHONY: all test examples clean
all: $(LIB)

build:
	mkdir -p build

build/%.o: src/%.c | build
	$(CC) $(TARGET) $(CPPFLAGS) $(CFLAGS) -std=c11 -MMD -MP -c $< -o $@

$(LIB): $(OBJECTS)
	$(AR) rcs $@ $^

build/tests$(EXE): $(TESTS) $(MOONS) $(wildcard tests/*.h include/*.h examples/*.h examples/moons/*.h) $(LIB)
	$(CC) $(TARGET) $(CPPFLAGS) $(CFLAGS) -std=c11 $(TESTS) $(MOONS) $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

test: build/tests$(EXE) build/xor$(EXE) build/moons$(EXE)
	./$<
	./build/xor$(EXE) > build/xor-loss.txt
	awk -f tests/xor.awk build/xor-loss.txt
	./build/moons$(EXE) --seed 7 --epochs 100 --checkpoints 2 --out build/moons-a > /dev/null
	./build/moons$(EXE) --seed 7 --epochs 100 --checkpoints 2 --out build/moons-b > /dev/null
	awk -f tests/layers.awk build/moons-a/metrics.json build/moons-b/metrics.json
	awk -f tests/arena.awk build/moons-a/metrics.json build/moons-b/metrics.json
	./build/moons$(EXE) --sweep 4:9 --epochs 100 > build/sweep-a.csv
	./build/moons$(EXE) --sweep 4:9 --epochs 100 > build/sweep-b.csv
	cmp build/sweep-a.csv build/sweep-b.csv
	awk -f tests/sweep.awk build/moons-a/metrics.json build/sweep-a.csv

examples: $(EXAMPLES)

build/moons$(EXE): examples/moons.c $(MOONS) $(wildcard examples/moons/*.h examples/*.h include/*.h) $(LIB)
	$(CC) $(TARGET) $(CPPFLAGS) $(CFLAGS) -std=c11 examples/moons.c $(MOONS) $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

build/%$(EXE): examples/%.c $(wildcard examples/*.h include/*.h) $(LIB)
	$(CC) $(TARGET) $(CPPFLAGS) $(CFLAGS) -std=c11 $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf build

-include $(OBJECTS:.o=.d)
