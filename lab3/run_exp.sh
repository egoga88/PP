#!/bin/bash
#SBATCH --job-name=matmul_test
#SBATCH --output=results.log
#SBATCH --error=error.log
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:20:00


module load intel/mpi4
export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi.so

SIZES=(200 400 800 1200 1600 2000)
PROCS=(1 2 4 8 16)

echo "Начало тестов..."
for N in "${SIZES[@]}"; do
    for P in "${PROCS[@]}"; do
        mpirun -np $P ./mpi_matmul $N ./
    done
done
echo "Все тесты завершены!"
