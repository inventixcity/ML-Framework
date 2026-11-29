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
endif

LIB = build/libmlframe.a
OBJECTS = $(patsubst src/%.c,build/%.o,$(wildcard src/*.c))
EXAMPLES = $(patsubst examples/%.c,build/%$(EXE),$(wildcard examples/*.c))
TESTS = $(wildcard tests/*.c)

.PHONY: all test examples clean
all: $(LIB)

build:
	mkdir -p build

build/%.o: src/%.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -MMD -MP -c $< -o $@

$(LIB): $(OBJECTS)
	$(AR) rcs $@ $^

build/tests$(EXE): $(TESTS) $(wildcard tests/*.h include/*.h) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(TESTS) $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

test: build/tests$(EXE)
	./$<

examples: $(EXAMPLES)

build/%$(EXE): examples/%.c $(wildcard examples/*.h include/*.h) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf build

-include $(OBJECTS:.o=.d)
