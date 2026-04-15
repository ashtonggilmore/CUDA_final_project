# ================================================================
# Makefile — CS 3000 GPU Matrix Multiplication
#
# Target GPU:  NVIDIA RTX 4060 (Ada Lovelace, sm_89)
# CUDA ver:    12.6  (installed)
#
# Architecture guide:
#   sm_89  → RTX 4060 / 4070 / 4080 / 4090  (CUDA 11.8+)
#   sm_86  → RTX 3060 / 3070 / 3080 / 3090  (CUDA 11.0+)
#   sm_75  → RTX 2060 / 2070 / 2080         (CUDA 10.0+)
# ================================================================

NVCC      = nvcc
ARCH      = -arch=sm_89
NVCCFLAGS = $(ARCH) -O2 --use_fast_math -Xcompiler "-O2"

# Debug build:  make DEBUG=1
ifdef DEBUG
    NVCCFLAGS += -G -g
    NVCCFLAGS := $(filter-out -O2 --use_fast_math,$(NVCCFLAGS))
else
    NVCCFLAGS += -lineinfo
endif

# Detect OS for target name and clean command
ifeq ($(OS),Windows_NT)
    TARGET = matrix_mul.exe
    RM_CMD = del /Q
else
    TARGET = matrix_mul
    RM_CMD = rm -f
endif

SRC = matrix_mul.cu

.PHONY: all run clean debug

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<
	@echo ""
	@echo "  Build successful → ./$(TARGET)"
	@echo ""

run: all
	./$(TARGET)

debug:
	$(MAKE) DEBUG=1

clean:
	$(RM_CMD) $(TARGET) 2>nul || true
	$(RM_CMD) *.exp *.lib 2>nul || true
