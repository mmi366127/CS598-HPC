# module load openmpi/5.0.1-gcc-13.3.0
MPICC  ?= mpicc
CFLAGS  = -std=gnu99 -O3 -march=native -Wall -Wextra
MSG     = msg_mpi.c msg.h

all: poisson_serial poisson_mpi

poisson_serial: serial_main.c poisson.c poisson.h coarse.c coarse.h problem.h $(MSG)
	$(MPICC) $(CFLAGS) -o $@ serial_main.c poisson.c coarse.c msg_mpi.c -lm

poisson_mpi: dist_main.c dist.c dist.h coarse.c coarse.h problem.h $(MSG)
	$(MPICC) $(CFLAGS) -o $@ dist_main.c dist.c coarse.c msg_mpi.c -lm

clean:
	rm -f poisson_serial poisson_mpi

.PHONY: all clean
