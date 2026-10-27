NVCC  ?= nvcc
FLAGS ?= -O2 -std=c++14
SRCS   = main.cu trace.cu masses.cu
HDRS   = common.cuh physics.cuh preview.cuh trace.cuh masses.cuh

lens: $(SRCS) $(HDRS)
	$(NVCC) $(FLAGS) $(SRCS) -o lens

ifeq ($(PREVIEW),0)
FLAGS += -DLENS_PREVIEW=0
endif

clean:
	rm -f lens out.ppm
