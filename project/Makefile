# module load openmpi/5.0.1-gcc-13.3.0
MPICC  ?= mpicc
CFLAGS  = -std=gnu99 -O3 -march=native -Wall -Wextra
MSG     = msg_mpi.c msg.h

all: pcg_serial pcg_mpi bench_bw

pcg_serial: pcg_serial.c pcg.c mg.c mg.h pcg.h cases.h $(MSG)
	$(MPICC) $(CFLAGS) -o $@ pcg_serial.c pcg.c mg.c msg_mpi.c -lm

pcg_mpi: pcg_mpi_main.c pcg_mpi.c pcg_mpi.h mg_mpi.c mg_mpi.h mg.c mg.h pcg.c pcg.h cases.h $(MSG)
	$(MPICC) $(CFLAGS) -o $@ pcg_mpi_main.c pcg_mpi.c mg_mpi.c mg.c pcg.c msg_mpi.c -lm

bench_bw: bench_bw.c $(MSG)
	$(MPICC) -std=gnu99 -O3 -march=native -ffast-math -Wall -o $@ bench_bw.c msg_mpi.c -lm

clean:
	rm -f pcg_serial pcg_mpi bench_bw

.PHONY: all clean
