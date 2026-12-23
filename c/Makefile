CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror
ROOT := $(abspath ..)
TARGET_DIR := $(ROOT)/target/release
BUILD_DIR := build

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    RPATH_FLAG := -Wl,-rpath,$(TARGET_DIR)
else
    RPATH_FLAG := -Wl,-rpath,$(TARGET_DIR)
endif

.PHONY: all lib test clean

all: lib

lib:
	cd $(ROOT) && cargo build -p nthwise-c --release

test: lib
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -Iinclude tests/test_c_api.c -L$(TARGET_DIR) -lnthwise_c -lm $(RPATH_FLAG) -o $(BUILD_DIR)/test_c_api
	./$(BUILD_DIR)/test_c_api

clean:
	rm -rf $(BUILD_DIR)
