#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <iomanip>

class Matrix {
public:
    size_t _size;
    std::vector<long long> _mat;

    Matrix() : _size(0) {}
    Matrix(size_t size) : _size(size), _mat(size * size, 0) {}

    inline long long& at(size_t i, size_t j) { return _mat[i * _size + j]; }
    inline long long at(size_t i, size_t j) const { return _mat[i * _size + j]; }

    static Matrix GenerateMatrix(size_t size, int min_val, int max_val) {
        Matrix result(size);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> dist(min_val, max_val);
        for (size_t i = 0; i < size * size; i++) {
            result._mat[i] = dist(gen);
        }
        return result;
    }
};

bool FileExists(const std::string& fileName) {
    std::ifstream f(fileName.c_str());
    return f.good();
}

void SaveMatrixOnly(const Matrix& matrix, const std::string& fileName) {
    std::ofstream file(fileName);
    size_t size = matrix._size;
    file << size << "\n";
    for (size_t i = 0; i < size; i++) {
        for (size_t j = 0; j < size; j++) {
            file << matrix.at(i, j) << (j + 1 == size ? "" : " ");
        }
        file << "\n";
    }
}

Matrix LoadMatrix(const std::string& fileName) {
    std::ifstream file(fileName);
    if (!file.is_open()) {
        std::cerr << "Ошибка чтения файла: " << fileName << std::endl;
        return Matrix(0);
    }
    size_t size = 0;
    file >> size;
    Matrix matrix(size);
    for (size_t i = 0; i < size * size; i++) {
        file >> matrix._mat[i];
    }
    return matrix;
}

void SaveResultAndMetrics(const Matrix& matrix, const std::string& fileName, double seconds, int num_procs) {
    std::ofstream file(fileName);
    size_t size = matrix._size;
    file << size << "\n";
    for (size_t i = 0; i < size; i++) {
        for (size_t j = 0; j < size; j++) {
            file << matrix.at(i, j) << (j + 1 == size ? "" : " ");
        }
        file << "\n";
    }

    size_t elements = size * size;
    unsigned long long operations = 2ULL * size * size * size;
    double memory_mb = (3.0 * elements * sizeof(long long)) / (1024.0 * 1024.0);
    double gops = (seconds > 0) ? (operations / (seconds * 1e9)) : 0.0;

    file << "\n--- Характеристики вычислений (MPI) ---\n";
    file << "Количество MPI-процессов (ядер): " << num_procs << "\n";
    file << "Размерность матриц: " << size << "x" << size << "\n";
    file << "Объем задачи (элементов в матрице): " << elements << "\n";
    file << "Объем вычислений (операций): " << operations << "\n";
    file << "Затраченная память (общая): " << std::fixed << std::setprecision(2) << memory_mb << " МБ\n";
    file << "Время выполнения: " << std::fixed << std::setprecision(6) << seconds << " сек\n";
    file << "Производительность: " << std::fixed << std::setprecision(3) << gops << " GOPS\n";
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0, num_procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    size_t N = (argc > 1) ? std::stoull(argv[1]) : 800;
    std::string PATH = (argc > 2) ? argv[2] : "./";

    std::string fileA = PATH + "matrixA_" + std::to_string(N) + ".txt";
    std::string fileB = PATH + "matrixB_" + std::to_string(N) + ".txt";
    std::string fileOut = PATH + "outline_" + std::to_string(N) + "_p" + std::to_string(num_procs) + ".txt";

    Matrix A, B, C;

    if (rank == 0) {
        if (!FileExists(fileA) || !FileExists(fileB)) {
            SaveMatrixOnly(Matrix::GenerateMatrix(N, -10, 10), fileA);
            SaveMatrixOnly(Matrix::GenerateMatrix(N, -10, 10), fileB);
        }
        A = LoadMatrix(fileA);
        B = LoadMatrix(fileB);
        if (A._size == 0 || B._size == 0 || A._size != B._size) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        N = A._size;
        C = Matrix(N);
    }

    unsigned long long n_ull = N;
    MPI_Bcast(&n_ull, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    N = static_cast<size_t>(n_ull);

    if (rank != 0) {
        B = Matrix(N);
    }

    std::vector<int> sendcounts(num_procs);
    std::vector<int> displs(num_procs);
    size_t base_rows = N / num_procs;
    size_t rem_rows = N % num_procs;
    size_t offset = 0;

    for (int p = 0; p < num_procs; ++p) {
        size_t rows = base_rows + (static_cast<size_t>(p) < rem_rows ? 1 : 0);
        sendcounts[p] = static_cast<int>(rows * N);
        displs[p] = static_cast<int>(offset * N);
        offset += rows;
    }

    size_t local_rows = sendcounts[rank] / N;
    std::vector<long long> local_A(local_rows * N);
    std::vector<long long> local_C(local_rows * N, 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    MPI_Bcast(B._mat.data(), static_cast<int>(N * N), MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    MPI_Scatterv(rank == 0 ? A._mat.data() : nullptr, sendcounts.data(), displs.data(), MPI_LONG_LONG,
                 local_A.data(), sendcounts[rank], MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    for (size_t i = 0; i < local_rows; ++i) {
        for (size_t k = 0; k < N; ++k) {
            long long temp = local_A[i * N + k];
            for (size_t j = 0; j < N; ++j) {
                local_C[i * N + j] += temp * B._mat[k * N + j];
            }
        }
    }

    MPI_Gatherv(local_C.data(), sendcounts[rank], MPI_LONG_LONG,
                rank == 0 ? C._mat.data() : nullptr, sendcounts.data(), displs.data(), MPI_LONG_LONG,
                0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();
    double elapsed = end_time - start_time;

    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        SaveResultAndMetrics(C, fileOut, max_elapsed, num_procs);
        std::cout << "N=" << N << ", Procs=" << num_procs 
                  << ", Time=" << std::fixed << std::setprecision(6) << max_elapsed << " s\n";
    }

    MPI_Finalize();
    return 0;
}
