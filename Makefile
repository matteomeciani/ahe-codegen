# == Directories ==
SRC_DIR = src
BUILD_DIR = build
OBJ_DIR = $(BUILD_DIR)/obj
DATA_DIR = data
OUTPUT_DIR = out
INC_DIR = include

# == Compilers ==
# ITK from Homebrew is built against libc++, so the verifier must be linked
# with clang++ on macOS (Homebrew's g++ links libstdc++ and fails).
CC = gcc
ifeq ($(shell uname -s),Darwin)
CXX = clang++
else
CXX = g++
endif

# Apple PMU cycle counters need root. Use `make run-bench SUDO=sudo` to get
# true core cycles; without it the benchmark falls back to timer estimates.
SUDO ?=

PYTHON ?= python3
AHE_GEN = PYTHONPATH=$(SRC_DIR) $(PYTHON) -m generate_ahe

# == Platform detection ==
UNAME_S := $(shell uname -s)

.DEFAULT_GOAL := all

# == Common flags ==
CFLAGS = -O3 -fno-tree-vectorize -ffast-math -march=native -Wall -Wextra -std=c11 -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L -I$(INC_DIR)
CXXFLAGS = -O3 -march=native -Wall -Wextra -std=c++17 -I$(INC_DIR)
CFLAGS_EXTRA ?=
CXXFLAGS_EXTRA ?=
CFLAGS += $(CFLAGS_EXTRA)
CXXFLAGS += $(CXXFLAGS_EXTRA)

# == Intops counting ==
INTOP_COUNT ?= 0
ifeq ($(INTOP_COUNT),1)
CFLAGS += -DINTOP_COUNTING
PERF_VS_INPUT_INTOP_FLAG = --intop-count
else
PERF_VS_INPUT_INTOP_FLAG =
endif

# == Benchmark-local correctness checks ==
BENCH_ENABLE_CORRECTNESS ?= 0
BENCH_VERIFY_N ?=
BENCH_VERIFY_M ?=
BENCH_VERIFY_R ?=
BENCH_VERIFY_G ?=
BENCH_RANDOM_TESTS ?=

ifeq ($(BENCH_ENABLE_CORRECTNESS),1)
CFLAGS += -DAHE_ENABLE_BENCH_CORRECTNESS=1
endif
ifneq ($(strip $(BENCH_VERIFY_N)),)
CFLAGS += -DVERIFY_N=$(BENCH_VERIFY_N)
endif
ifneq ($(strip $(BENCH_VERIFY_M)),)
CFLAGS += -DVERIFY_M=$(BENCH_VERIFY_M)
endif
ifneq ($(strip $(BENCH_VERIFY_R)),)
CFLAGS += -DVERIFY_R=$(BENCH_VERIFY_R)
endif
ifneq ($(strip $(BENCH_VERIFY_G)),)
CFLAGS += -DVERIFY_G=$(BENCH_VERIFY_G)
endif
ifneq ($(strip $(BENCH_RANDOM_TESTS)),)
CFLAGS += -DNUM_RANDOM_TESTS=$(BENCH_RANDOM_TESTS)
endif

# Flag files: recompile whenever these variables change between invocations.
INTOP_FLAG_FILE       = $(OBJ_DIR)/.intop_count
GEN_KERNEL_FLAG_FILE  = $(OBJ_DIR)/.use_generated_kernel
FORCE:
$(INTOP_FLAG_FILE): FORCE
	@mkdir -p $(dir $@)
	@printf '%s' '$(INTOP_COUNT)' | cmp -s - $@ 2>/dev/null || printf '%s' '$(INTOP_COUNT)' > $@
$(GEN_KERNEL_FLAG_FILE): FORCE
	@mkdir -p $(dir $@)
	@printf '%s' '$(AHE_USE_GENERATED_KERNEL)|$(AHE_GEN_PROGRESSION_SUITE)|$(AHE_GEN_KLEVEL_SUITE)|$(AHE_EXPERIMENTAL_SUITE)' | cmp -s - $@ 2>/dev/null || printf '%s' '$(AHE_USE_GENERATED_KERNEL)|$(AHE_GEN_PROGRESSION_SUITE)|$(AHE_GEN_KLEVEL_SUITE)|$(AHE_EXPERIMENTAL_SUITE)' > $@

# == libpng settings ==
# Ubuntu: uses pkg-config.
# macOS: uses Homebrew.
ifeq ($(UNAME_S),Darwin)
LIBPNG_PREFIX ?= $(shell brew --prefix libpng 2>/dev/null)
LIBPNG_INCL ?= -I$(LIBPNG_PREFIX)/include
LIBPNG_LIBS ?= -L$(LIBPNG_PREFIX)/lib -lpng
else
LIBPNG_INCL ?= $(shell pkg-config --cflags libpng 2>/dev/null)
LIBPNG_LIBS ?= $(shell pkg-config --libs libpng 2>/dev/null)
endif

# == ITK settings, only needed for verify ==
ifeq ($(UNAME_S),Darwin)
ITK_PREFIX ?= $(shell brew --prefix itk 2>/dev/null)
EIGEN_PREFIX ?= $(shell brew --prefix eigen 2>/dev/null)
ITK_LIB_DIR ?= $(ITK_PREFIX)/lib
else
ITK_PREFIX ?= /usr
EIGEN_PREFIX ?= /usr
ITK_LIB_DIR ?= /usr/lib/x86_64-linux-gnu
endif

DETECTED_ITK_VERSION := $(shell ls -d $(ITK_PREFIX)/include/ITK-* 2>/dev/null | sed 's|.*/ITK-||' | tail -n 1)
ITK_VERSION ?= $(DETECTED_ITK_VERSION)

ifeq ($(ITK_VERSION),)
ITK_VERSION := 5.4
endif

ITK_INCL = -I$(ITK_PREFIX)/include/ITK-$(ITK_VERSION) \
		   -I$(EIGEN_PREFIX)/include/eigen3

ITK_LIBS = -L$(ITK_LIB_DIR) \
		   -lITKCommon-$(ITK_VERSION) \
		   -lITKIOImageBase-$(ITK_VERSION) \
		   -lITKTransform-$(ITK_VERSION) \
		   -lITKStatistics-$(ITK_VERSION) \
		   -lITKIOPNG-$(ITK_VERSION) \
		   -lITKIOJPEG-$(ITK_VERSION) \
		   -lITKMetaIO-$(ITK_VERSION) \
		   -litkvnl_algo-$(ITK_VERSION) \
		   -litkvnl-$(ITK_VERSION) \
		   -litkv3p_netlib-$(ITK_VERSION) \
		   -litksys-$(ITK_VERSION)

# == Generated AHE kernels ==
AHE_USE_GENERATED_KERNEL ?= 1
AHE_GENERATED_SUITE_HEADER = $(INC_DIR)/ahe_generated_suite.h
# Normal benchmark builds one generated implementation: the auto grid selected
# by generate_ahe. Progression and experimental branches remain available
# through explicit opt-in flags, but no longer clutter default timing runs.
AHE_GENERATED_SRCS = \
	$(SRC_DIR)/ahe_gen_auto_avx.c

# Opt-in report progression suite for the measured G=256 cell.
AHE_GEN_PROGRESSION_SUITE ?= 0
ifeq ($(AHE_GEN_PROGRESSION_SUITE),1)
AHE_GENERATED_SRCS += \
	$(SRC_DIR)/ahe_gen_row_avx.c \
	$(SRC_DIR)/ahe_gen_row_fused_sym_avx.c \
	$(SRC_DIR)/ahe_gen_row_fused_sym_stride288_avx.c \
	$(SRC_DIR)/ahe_gen_row_fused_sym_mask_stride288_avx.c
endif

# Opt-in optimisation experiments (default off).
AHE_OPT_SUITE ?= 0
ifeq ($(AHE_OPT_SUITE),1)
AHE_GENERATED_SRCS += \
	$(SRC_DIR)/ahe_gen_opt_u8_pf8_avx.c \
	$(SRC_DIR)/ahe_gen_opt_u8_pf16_avx.c
endif

# Opt-in experimental / k-level suite (default off).
AHE_EXPERIMENTAL_SUITE ?= 0
AHE_GEN_KLEVEL_SUITE ?= 0
ifeq ($(AHE_EXPERIMENTAL_SUITE),1)
AHE_GEN_KLEVEL_SUITE := 1
endif
ifeq ($(AHE_GEN_KLEVEL_SUITE),1)
AHE_GENERATED_SRCS += \
	$(SRC_DIR)/ahe_gen_row_bucket_k3.c \
	$(SRC_DIR)/ahe_gen_row_nc_bucket_k2.c \
	$(SRC_DIR)/ahe_gen_row_nc_bucket_k3.c \
	$(SRC_DIR)/ahe_gen_row_nc_bucket_k4.c \
	$(SRC_DIR)/ahe_gen_row_bucket_tiled.c
endif
AHE_GEN_N ?= $(BENCH_IMAGE_SIZE)
AHE_GEN_M ?= $(BENCH_IMAGE_SIZE)
AHE_GEN_R ?= $(AHE_R)
AHE_GEN_G ?= $(AHE_G)
AHE_GEN_RESTRICT ?= 1
AHE_GEN_BUCKET_LOG2 ?=
AHE_GEN_ROW_BUCKET_RANK_AVX ?= 1
AHE_GEN_ROW_BUCKET_LUT_RANK_AVX ?= $(AHE_GEN_ROW_BUCKET_RANK_AVX)

ifneq ($(strip $(AHE_GEN_BUCKET_LOG2)),)
AHE_GEN_BUCKET_ARG = --bucket-log2 $(AHE_GEN_BUCKET_LOG2)
else
AHE_GEN_BUCKET_ARG =
endif

ifeq ($(AHE_USE_GENERATED_KERNEL),1)
CFLAGS += -DAHE_USE_GENERATED_KERNEL=1 \
	-DAHE_GENERATED_N=$(AHE_GEN_N) \
	-DAHE_GENERATED_M=$(AHE_GEN_M) \
	-DAHE_GENERATED_R=$(AHE_GEN_R) \
	-DAHE_GENERATED_G=$(AHE_GEN_G)
ifeq ($(AHE_GEN_KLEVEL_SUITE),1)
CFLAGS += -DAHE_GEN_KLEVEL_SUITE=1
endif
ifeq ($(AHE_GEN_PROGRESSION_SUITE),1)
CFLAGS += -DAHE_GEN_PROGRESSION_SUITE=1
endif
ifeq ($(AHE_OPT_SUITE),1)
CFLAGS += -DAHE_OPT_SUITE=1
endif
endif

# == Headers ==
HEADER_FILES = $(wildcard $(INC_DIR)/*.h)
INTERNAL_HEADER_FILES = $(wildcard $(SRC_DIR)/*.h)
ifeq ($(AHE_USE_GENERATED_KERNEL),1)
HEADER_FILES += $(AHE_GENERATED_SUITE_HEADER)
endif

# == Sources ==
CORE_SRCS = $(SRC_DIR)/ahe.c
ifeq ($(AHE_USE_GENERATED_KERNEL),1)
CORE_SRCS += $(AHE_GENERATED_SRCS)
endif
CORE_OBJS = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(CORE_SRCS))

BENCH_SRC = $(SRC_DIR)/benchmark.c
BENCH_OBJ = $(OBJ_DIR)/benchmark.o

VERIFY_SRC = $(SRC_DIR)/itk_verify.cpp
VERIFY_OBJ = $(OBJ_DIR)/itk_verify.o

ROOFLINE_SCRIPT      = scripts/roofline.py
PERF_PLOTS_SCRIPT    = scripts/performance_plots.py
PERF_VS_INPUT_SCRIPT = scripts/perf_vs_input.py

# == Targets ==
BENCH_TARGET = $(BUILD_DIR)/benchmark
VERIFY_TARGET = $(BUILD_DIR)/verify

# == Default build ==
# Default does NOT build ITK.
all: $(BENCH_TARGET)

bench: $(BENCH_TARGET)

verify: $(VERIFY_TARGET)

$(BENCH_TARGET): $(CORE_OBJS) $(BENCH_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $^ $(LIBPNG_LIBS) -lm

$(VERIFY_TARGET): $(CORE_OBJS) $(VERIFY_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(ITK_LIBS) $(LIBPNG_LIBS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(HEADER_FILES) $(INTERNAL_HEADER_FILES) $(INTOP_FLAG_FILE) $(GEN_KERNEL_FLAG_FILE)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(LIBPNG_INCL) -c $< -o $@

ifeq ($(AHE_USE_GENERATED_KERNEL),1)
# Every generated kernel variant is one generate_ahe invocation. The table maps
# the variant name (file src/ahe_gen_<name>.c, C symbol ahe_gen_<name>) to its
# generator flags; size, radius, gray levels, restrict and output path are
# added by the single pattern rule below.
GEN_SCAN       = --cdf-strategy scan --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FUSED_SYM  = $(GEN_SCAN) --fused-rank symmetric
GEN_FUSED_MASK = $(GEN_SCAN) --fused-rank symmetric_masked

GEN_FLAGS_auto_avx                                         = --auto-select --colhist-min-bits 8 --winhist-min-bits 8
GEN_FLAGS_row_avx                                          = $(GEN_SCAN)
GEN_FLAGS_row_avx_lut                                      = --cdf-strategy scan --rl-scan 1 --rank-avx 1 --use-lut 1
GEN_FLAGS_row_fused_left_avx                               = --cdf-strategy scan --rl-scan 0 --rank-avx 1 --use-lut 0 --fused-rank left
GEN_FLAGS_row_fused_sym_avx                                = $(GEN_FUSED_SYM)
GEN_FLAGS_row_fused_sym_stride272_avx                      = $(GEN_FUSED_SYM) --colhist-stride 272
GEN_FLAGS_row_fused_sym_stride288_avx                      = $(GEN_FUSED_SYM) --colhist-stride 288
GEN_FLAGS_row_fused_sym_stride288_unroll4_avx              = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 4
GEN_FLAGS_row_fused_sym_stride288_unroll8_avx              = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 8
GEN_FLAGS_row_fused_sym_stride288_skip_avx                 = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-skip-equal 1
GEN_FLAGS_row_fused_sym_stride288_skip_unroll4_avx         = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 4 --vertical-skip-equal 1
GEN_FLAGS_row_fused_sym_stride288_skip_unroll8_avx         = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 8 --vertical-skip-equal 1
GEN_FLAGS_row_fused_sym_stride288_separate_avx             = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-style separate
GEN_FLAGS_row_fused_sym_stride288_separate_unroll4_avx     = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-style separate --vertical-unroll 4
GEN_FLAGS_row_fused_sym_stride288_separate_unroll8_avx     = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-style separate --vertical-unroll 8
GEN_FLAGS_opt_u8_pf8_avx                                   = $(GEN_FUSED_MASK) --colhist-min-bits 8 --vertical-unroll 8 --vertical-prefetch 8
GEN_FLAGS_opt_u8_pf16_avx                                  = $(GEN_FUSED_MASK) --colhist-min-bits 8 --vertical-unroll 8 --vertical-prefetch 16
GEN_FLAGS_row_fused_sym_mask_stride288_avx                 = $(GEN_FUSED_MASK) --colhist-stride 288
GEN_FLAGS_row_fused_sym_mask_stride288_unroll4_avx         = $(GEN_FUSED_MASK) --colhist-stride 288 --vertical-unroll 4
GEN_FLAGS_row_fused_sym_mask_stride288_unroll8_avx         = $(GEN_FUSED_MASK) --colhist-stride 288 --vertical-unroll 8
GEN_FLAGS_row_fused_sym_mask_stride288_separate_avx        = $(GEN_FUSED_MASK) --colhist-stride 288 --vertical-style separate
GEN_FLAGS_row_fused_sym_mask_stride288_separate_unroll4_avx = $(GEN_FUSED_MASK) --colhist-stride 288 --vertical-style separate --vertical-unroll 4
GEN_FLAGS_row_fused_sym_mask_stride288_separate_unroll8_avx = $(GEN_FUSED_MASK) --colhist-stride 288 --vertical-style separate --vertical-unroll 8
GEN_FLAGS_row_fused_sym_stride304_avx                      = $(GEN_FUSED_SYM) --colhist-stride 304
GEN_FLAGS_row_fused_sym_stride320_avx                      = $(GEN_FUSED_SYM) --colhist-stride 320
GEN_FLAGS_row_fused_sym_unroll4_avx                        = $(GEN_FUSED_SYM) --vertical-unroll 4
GEN_FLAGS_row_fused_sym_unroll8_avx                        = $(GEN_FUSED_SYM) --vertical-unroll 8
GEN_FLAGS_row_fused_sym_unroll16_avx                       = $(GEN_FUSED_SYM) --vertical-unroll 16
GEN_FLAGS_row_fused_sym_stride288_unroll16_avx             = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 16
GEN_FLAGS_row_fused_sym_stride288_unroll16_pf16_avx        = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 16 --vertical-prefetch 16
GEN_FLAGS_row_fused_sym_stride288_unroll16_pf32_avx        = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 16 --vertical-prefetch 32
GEN_FLAGS_row_fused_sym_stride288_unroll16_pf64_avx        = $(GEN_FUSED_SYM) --colhist-stride 288 --vertical-unroll 16 --vertical-prefetch 64
GEN_FLAGS_row_fused_sym_u8col_avx                          = $(GEN_FUSED_SYM) --colhist-min-bits 8
GEN_FLAGS_row_bucket_avx                                   = --cdf-strategy bucketed --rl-scan 1 --rank-avx $(AHE_GEN_ROW_BUCKET_RANK_AVX) --use-lut 0
GEN_FLAGS_row_bucket_avx_lut                               = --cdf-strategy bucketed --rl-scan 1 --rank-avx $(AHE_GEN_ROW_BUCKET_LUT_RANK_AVX) --use-lut 1
GEN_FLAGS_row_bucket_k3                                    = --cdf-strategy bucketed --bucket-levels 3 --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FLAGS_row_nc_bucket_k2                                 = --cdf-strategy bucketed --bucket-levels 2 --use-colhist 0 --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FLAGS_row_nc_bucket_k3                                 = --cdf-strategy bucketed --bucket-levels 3 --use-colhist 0 --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FLAGS_row_nc_bucket_k4                                 = --cdf-strategy bucketed --bucket-levels 4 --use-colhist 0 --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FLAGS_row_bucket_tiled                                 = --cdf-strategy bucketed --col-tile 0 --rl-scan 1 --rank-avx 1 --use-lut 0
GEN_FLAGS_col_avx                                          = --kernel-kind col_zigzag --cdf-strategy scan --rl-scan 1 --rank-avx 1 --use-lut 0 --k-block 1
GEN_FLAGS_col_avx_lut                                      = --kernel-kind col_zigzag --cdf-strategy scan --rl-scan 1 --rank-avx 1 --use-lut 1 --k-block 1
GEN_FLAGS_col_bucket_avx                                   = --kernel-kind col_zigzag --cdf-strategy bucketed --rl-scan 1 --rank-avx 1 --use-lut 0 --k-block 1
GEN_FLAGS_col_bucket_avx_lut                               = --kernel-kind col_zigzag --cdf-strategy bucketed --rl-scan 1 --rank-avx 1 --use-lut 1 --k-block 1

# Variants that pick their bucket size themselves (no --bucket-log2).
GEN_NO_BUCKET_ARG = opt_u8_pf8_avx opt_u8_pf16_avx row_bucket_k3 row_nc_bucket_k2 row_nc_bucket_k3 row_nc_bucket_k4 row_bucket_tiled

$(SRC_DIR)/ahe_gen_%.c: $(SRC_DIR)/generate_ahe Makefile FORCE
	$(if $(GEN_FLAGS_$*),,$(error No generator flags for variant '$*'; add GEN_FLAGS_$* to the Makefile))
	@mkdir -p $(SRC_DIR) $(OBJ_DIR)
	$(AHE_GEN) \
		--n $(AHE_GEN_N) \
		--m $(AHE_GEN_M) \
		--r $(AHE_GEN_R) \
		--g $(AHE_GEN_G) \
		$(GEN_FLAGS_$*) \
		--restrict $(AHE_GEN_RESTRICT) \
		--kernel-name ahe_gen_$* \
		--out $@ \
		$(if $(filter $*,$(GEN_NO_BUCKET_ARG)),,$(AHE_GEN_BUCKET_ARG))

# Keep generated sources after the build (they are intermediates of %.o).
.PRECIOUS: $(SRC_DIR)/ahe_gen_%.c
endif

$(OBJ_DIR)/itk_verify.o: $(SRC_DIR)/itk_verify.cpp $(HEADER_FILES)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(ITK_INCL) $(LIBPNG_INCL) -c $< -o $@

# == Data generation ==
PATTERNS_DIR = $(DATA_DIR)/patterns
PHOTOS_DIR = $(DATA_DIR)/photos
BENCH_DIR = $(DATA_DIR)/bench
CROPS_DIR = $(DATA_DIR)/crops
CROPS_DOUBLING_DIR = $(DATA_DIR)/crops_doubling
DATA_GEN_SCRIPT = scripts/gen_data.py
BENCH_IMAGE_SIZE ?= 10000
BENCH_NUM_RUNS ?= 1
BENCH_NUM_WARMUP_RUNS ?= 0
SCALING_MIN      ?= 256
SCALING_MAX      ?= 4096
BENCH_IMAGE = $(BENCH_DIR)/natural_$(BENCH_IMAGE_SIZE)x$(BENCH_IMAGE_SIZE).png

# == Parameters ==
BASELINE_FILE ?= $(BENCH_IMAGE)
AHE_R ?= 5
AHE_G ?= 256
ITK_INPUT ?=
RANDOM_ROWS ?= 128
RANDOM_COLS ?= 128
RANDOM_SEED ?= 0
RANDOM_CASES ?= 1
ROOFLINE_MACHINE ?= intel
ROOFLINE_USE_HARDCODED ?= 0
ifeq ($(ROOFLINE_USE_HARDCODED),1)
ROOFLINE_HARDCODED_FLAG = --use-hardcoded
else
ROOFLINE_HARDCODED_FLAG =
endif
PERF_PLOTS_IMPL ?= Baseline Row-by-Row
PERF_PLOTS_DIRS ?= $(CROPS_DOUBLING_DIR)

# If ITK_INPUT is empty, run random verification.
# If ITK_INPUT is set, run image-file verification.
ifeq ($(strip $(ITK_INPUT)),)
RUN_ITK_ARGS = --random $(RANDOM_ROWS) $(RANDOM_COLS) $(OUTPUT_DIR) $(AHE_R) $(AHE_G) $(RANDOM_SEED) $(RANDOM_CASES)
RUN_ITK_MODE = random
else
RUN_ITK_ARGS = $(ITK_INPUT) $(OUTPUT_DIR) $(AHE_R) $(AHE_G)
RUN_ITK_MODE = image
endif

run-bench: $(BENCH_TARGET) $(BASELINE_FILE)
	$(SUDO) ./$(BENCH_TARGET) $(BASELINE_FILE) $(AHE_R) $(AHE_G) $(BENCH_NUM_RUNS) $(BENCH_NUM_WARMUP_RUNS)

# Generate everything under data/{patterns,photos,bench} — scaling sweep excluded (slow)
data:
	$(PYTHON) $(DATA_GEN_SCRIPT) --bench-size $(BENCH_IMAGE_SIZE) --no-scaling

data-force:
	$(PYTHON) $(DATA_GEN_SCRIPT) --force --bench-size $(BENCH_IMAGE_SIZE) --no-scaling

data-single:
	$(PYTHON) $(DATA_GEN_SCRIPT) --bench-size $(BENCH_IMAGE_SIZE) \
		--no-patterns --no-photos --no-crops --no-scaling --aspects 1x1

data-single-force:
	$(PYTHON) $(DATA_GEN_SCRIPT) --force --bench-size $(BENCH_IMAGE_SIZE) \
		--no-patterns --no-photos --no-crops --no-scaling --aspects 1x1

data-clean:
	rm -rf $(PATTERNS_DIR) $(PHOTOS_DIR) $(BENCH_DIR) $(CROPS_DIR)

# Generate the aspect-ratio / size-scaling sweep images (21 natural images, slow download)
data-scaling:
	$(PYTHON) $(DATA_GEN_SCRIPT) \
		--no-patterns --no-photos --no-bench --no-crops \
		--bench-size $(BENCH_IMAGE_SIZE) \
		--scaling-min $(SCALING_MIN) --scaling-max $(SCALING_MAX)

data-scaling-force:
	$(PYTHON) $(DATA_GEN_SCRIPT) --force \
		--no-patterns --no-photos --no-bench --no-crops \
		--bench-size $(BENCH_IMAGE_SIZE) \
		--scaling-min $(SCALING_MIN) --scaling-max $(SCALING_MAX)

# Auto-generate the benchmark image on demand (e.g. via run-bench)
$(BENCH_IMAGE): $(DATA_GEN_SCRIPT)
	@echo "Target image $(BENCH_IMAGE) not found or script updated. Generating..."
	$(PYTHON) $(DATA_GEN_SCRIPT) --no-patterns --no-photos --no-crops --no-scaling \
		--aspects 1x1 --bench-size $(BENCH_IMAGE_SIZE)

# == Benchmark scenarios =====================================================
# Variables and targets live in scenarios.mk. See `make list-scenarios`.
include scenarios.mk

run-itk: $(VERIFY_TARGET) | $(OUTPUT_DIR)
	@echo "Running ITK verification in $(RUN_ITK_MODE) mode"
	./$(VERIFY_TARGET) $(RUN_ITK_ARGS)

run-single: BENCH_IMAGE_SIZE = 10000
run-single: $(VERIFY_TARGET) $(BENCH_TARGET) $(BENCH_IMAGE) | $(OUTPUT_DIR)
	@echo "Running ITK verification on the last registered implementation using $(BENCH_IMAGE)"
	./$(VERIFY_TARGET) $(BENCH_IMAGE) $(OUTPUT_DIR) $(AHE_R) $(AHE_G) --no-save --last-only
	@echo "Running benchmark on representative image $(BENCH_IMAGE)"
	$(SUDO) ./$(BENCH_TARGET) $(BENCH_IMAGE) $(AHE_R) $(AHE_G) $(BENCH_NUM_RUNS) $(BENCH_NUM_WARMUP_RUNS)

run-both: run-bench run-itk

run-roofline: $(BENCH_TARGET) | $(OUTPUT_DIR)
	$(SUDO) $(PYTHON) $(ROOFLINE_SCRIPT) $(AHE_R) $(AHE_G) \
		--machine $(ROOFLINE_MACHINE) \
		--image-size $(BENCH_IMAGE_SIZE) \
		$(ROOFLINE_HARDCODED_FLAG)

run-performance-plots: $(BENCH_TARGET) | $(OUTPUT_DIR)
	$(SUDO) $(PYTHON) $(PERF_PLOTS_SCRIPT) $(AHE_R) $(AHE_G) \
		--machine $(ROOFLINE_MACHINE) \
		--impl "$(PERF_PLOTS_IMPL)" \
		--data-dirs $(PERF_PLOTS_DIRS) \
		--out-dir $(OUTPUT_DIR)

run-perf-vs-input: $(BENCH_TARGET) | $(OUTPUT_DIR)
	$(SUDO) $(PYTHON) $(PERF_VS_INPUT_SCRIPT) $(AHE_R) $(AHE_G) \
		--machine $(ROOFLINE_MACHINE) \
		--image-size $(BENCH_IMAGE_SIZE) \
		--out-dir $(OUTPUT_DIR) \
		$(PERF_VS_INPUT_INTOP_FLAG)

$(OUTPUT_DIR):
	@mkdir -p $(OUTPUT_DIR)

clean:
	@if [ -d "$(BUILD_DIR)" ]; then \
		find $(BUILD_DIR) -mindepth 1 ! -name '.gitkeep' -exec rm -rf {} +; \
	fi
	@echo "Skipping cleanup of $(OUTPUT_DIR) (preserving files in out/)"

help:
	@echo "Usage:"
	@echo "  make              - Build benchmark executable"
	@echo "  make run-single   - ITK-verify, then benchmark, the representative image"
	@echo "  make run-bench    - Run performance benchmark on one image"
	@echo "  make run-itk      - Run ITK verification on random pixels"
	@echo "  make run-itk ITK_INPUT=<path> - Run ITK verification on one image"
	@echo "  make run-both     - Run benchmark and ITK verification"
	@echo "  make run-roofline          - Run benchmark and generate roofline plot"
	@echo "  make run-perf-vs-input     - Generate Plot 2: performance vs. input image"
	@echo "  make run-performance-plots - Generate perf-vs-area and perf-vs-N plots"
	@echo "  make data              - Generate patterns, photos, and the $(BENCH_IMAGE_SIZE)x$(BENCH_IMAGE_SIZE) benchmark image"
	@echo "  make data-single       - Generate only the representative $(BENCH_IMAGE_SIZE)x$(BENCH_IMAGE_SIZE) benchmark image"
	@echo "  make data-force        - Regenerate data even if files exist"
	@echo "  make data-single-force - Regenerate only the representative benchmark image"
	@echo "  make data-scaling      - Generate aspect-ratio scaling sweep (21 natural images, 256..16384, slow)"
	@echo "  make data-scaling-force - Regenerate scaling images even if files exist"
	@echo "  make data-clean        - Remove generated data subdirectories"
	@echo "  make clean        - Clean build and output directories"
	@echo ""
	@echo "Scenarios (defined in scenarios.mk; needs 'make data' first):"
	@echo "  make run-bench-scenario <name>      - Run benchmark on a scenario"
	@echo "  make run-bench-scenario-<name>      - Same, dashed form"
	@echo "  make run-itk-scenario <name>        - Run ITK verify on a scenario"
	@echo "  make run-itk-scenario-<name>        - Same, dashed form"
	@echo "  make scenarios                      - Run all bench scenarios"
	@echo "  make list-scenarios                 - Print image lists for every scenario"
	@echo ""
	@echo "  Apple PMU cycle counts need root: make run-bench SUDO=sudo"
	@echo ""
	@echo "Common variables:"
	@echo "  BASELINE_FILE=<path>     Input image for run-bench (default: $(BENCH_IMAGE))"
	@echo "  BENCH_IMAGE_SIZE=<N>     Side length of generated benchmark image (default: 10000)"
	@echo "  BENCH_NUM_RUNS=<N>       Measured benchmark runs (default: 1)"
	@echo "  BENCH_NUM_WARMUP_RUNS=<N> Warmup runs before timing (default: 0)"
	@echo "  BENCH_ENABLE_CORRECTNESS=1 Enable benchmark-local random correctness checks"
	@echo "  BENCH_VERIFY_N/M/R/G=<N>   Override benchmark-local correctness parameters"
	@echo "  BENCH_RANDOM_TESTS=<N>     Override benchmark-local random test count"
	@echo "  SCALING_MIN=<N>          Smallest square side for scaling sweep (default: 256)"
	@echo "  SCALING_MAX=<N>          Largest square side for scaling sweep (default: 4096)"
	@echo "  ITK_INPUT=<path>      	  Optional input image for run-itk image mode"
	@echo "  AHE_R=<radius>        	  AHE radius"
	@echo "  AHE_G=<levels>           Gray levels, usually 256"
	@echo "  AHE_USE_GENERATED_KERNEL=0 Disable generated-kernel benchmark entries"
	@echo "  AHE_GEN_N=<rows>          Rows baked into generated kernels (default: BENCH_IMAGE_SIZE)"
	@echo "  AHE_GEN_M=<cols>          Columns baked into generated kernels (default: BENCH_IMAGE_SIZE)"
	@echo "  AHE_GEN_R=<radius>        Radius baked into generated kernels (default: AHE_R)"
	@echo "  AHE_GEN_G=<levels>        Gray levels baked into generated kernels (default: AHE_G)"
	@echo "  AHE_GEN_PROGRESSION_SUITE=1 Build report progression generated variants"
	@echo "  AHE_EXPERIMENTAL_SUITE=1    Build experimental generated variants"
	@echo "  AHE_GEN_BUCKET_LOG2=<N>   Optional bucket size log2 for generated bucketed variants"
	@echo "  RANDOM_ROWS=<rows>       Random verification image rows"
	@echo "  RANDOM_COLS=<cols>       Random verification image columns"
	@echo "  RANDOM_SEED=<seed>       Random verification seed"
	@echo "  RANDOM_CASES=<cases>     Number of random images to verify"
	@echo "  ROOFLINE_MACHINE=<apple|intel>  Hardware profile for run-roofline"
	@echo "  PERF_PLOTS_IMPL=<name>          Impl name to plot (default: 'Baseline Row-by-Row')"
	@echo "  PERF_PLOTS_DIRS=<dirs>          Space-separated dirs to scan for PNGs"
	@echo ""
	@echo "  INTOP_COUNT=1                   Enable integer operation counting (run with make INTOP_COUNT=1)"
	@echo "  ROOFLINE_USE_HARDCODED=1        Use the hardcoded cycle counts in scripts/roofline.py instead of benchmarking"
	@echo "  SUDO=sudo                       Run benchmarks as root (Apple PMU cycle counters)"

.PHONY: FORCE all bench verify run-single run-bench run-itk run-both run-roofline \
	        run-perf-vs-input run-performance-plots \
	        data data-force data-single data-single-force data-scaling data-scaling-force data-clean clean help
