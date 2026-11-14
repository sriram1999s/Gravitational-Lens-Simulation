NVCC  ?= nvcc
FLAGS ?= -O2 -std=c++14 -Xcompiler -fopenmp
SRCS   = main.cu trace.cu masses.cu ply_loader.cpp
HDRS   = common.cuh physics.cuh preview.cuh trace.cuh masses.cuh ply_loader.hpp

lens: $(SRCS) $(HDRS)
	$(NVCC) $(FLAGS) $(SRCS) -o lens

ifeq ($(PREVIEW),0)
FLAGS += -DLENS_PREVIEW=0
endif

clean:
	rm -f lens out.ppm
