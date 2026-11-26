NVCC  ?= nvcc
FLAGS ?= -O2 -std=c++14 -Xcompiler -fopenmp
SRCS   = main.cu trace.cu masses.cu ply_loader.cpp
HDRS   = common.cuh physics.cuh preview.cuh trace.cuh masses.cuh ply_loader.hpp

lens: $(SRCS) $(HDRS)
	$(NVCC) $(FLAGS) $(SRCS) -o lens

ifeq ($(PREVIEW),0)
FLAGS += -DLENS_PREVIEW=0
endif

# make MPI=1 -> hybrid MPI + OpenMP + CUDA build (host code compiled through the MPI wrapper)
MPICXX ?= mpicxx
ifeq ($(MPI),1)
FLAGS += -ccbin $(MPICXX) -DUSE_MPI
endif

clean:
	rm -f lens out.ppm
