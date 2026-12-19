#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <chrono>
#include <iomanip>
#include <cuda_runtime.h>

namespace fs = std::filesystem;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "Ошибка CUDA в " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(err) << "\n"; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__global__ void matrixMulKernel(const long long* A, const long long* B, long long* C, size_t size) {
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size) {
        long long sum = 0;
        for (size_t k = 0; k < size; ++k) {
            sum += A[row * size + k] * B[k * size + col];
        }
        C[row * size + col] = sum;
    }
}

class Matrix {
public:
    size_t _size;
    std::vector<long long> _mat;

    Matrix() : _size(0) {}
    Matrix(size_t size) : _size(size), _mat(size * size, 0) {}

    long long& at(size_t i, size_t j) { return _mat[i * _size + j]; }
    const long long& at(size_t i, size_t j) const { return _mat[i * _size + j]; }
    Matrix operator*(const Matrix& other) const {
        if (_size != other._size) {
            std::cerr << "Матрицы несовместимы\n";
            return Matrix(0);
        }
        Matrix result(_size);
        for (size_t i = 0; i < _size; i++) {
            for (size_t k = 0; k < _size; k++) {
                for (size_t j = 0; j < _size; j++) {
                    result.at(i, j) += at(i, k) * other.at(k, j);
                }
            }
        }
        return result;
    }
    Matrix MultiplyCUDA(const Matrix& other, int blockSize, double& kernelSeconds) const {
        if (_size != other._size) {
            std::cerr << "Матрицы несовместимы\n";
            return Matrix(0);
        }

        Matrix result(_size);
        size_t bytes = _size * _size * sizeof(long long);

        long long *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));

        CUDA_CHECK(cudaMemcpy(d_A, _mat.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, other._mat.data(), bytes, cudaMemcpyHostToDevice));

        dim3 dimBlock(blockSize, blockSize);
        dim3 dimGrid((_size + dimBlock.x - 1) / dimBlock.x,
                     (_size + dimBlock.y - 1) / dimBlock.y);

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        matrixMulKernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, _size);
        CUDA_CHECK(cudaEventRecord(stop));

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        kernelSeconds = milliseconds / 1000.0;

        CUDA_CHECK(cudaMemcpy(result._mat.data(), d_C, bytes, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));

        return result;
    }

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

void SaveMatrixOnly(const Matrix& matrix, const fs::path& filePath) {
    std::ofstream file(filePath);
    file << matrix._size << "\n";
    for (size_t i = 0; i < matrix._size; i++) {
        for (size_t j = 0; j < matrix._size; j++) {
            file << matrix.at(i, j) << (j + 1 == matrix._size ? "" : " ");
        }
        file << "\n";
    }
}

Matrix LoadMatrix(const fs::path& filePath) {
    std::ifstream file(filePath);
    if (!file.is_open()) {
        std::cerr << "Ошибка чтения файла: " << filePath << "\n";
        return Matrix(0);
    }
    size_t size = 0;
    file >> size;
    Matrix matrix(size);
    for (size_t i = 0; i < size; i++) {
        for (size_t j = 0; j < size; j++) {
            file >> matrix.at(i, j);
        }
    }
    return matrix;
}

void SaveResultAndMetrics(const Matrix& matrix, const fs::path& filePath, double kernelSeconds, double totalSeconds, int blockSize) {
    std::ofstream file(filePath);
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
    double gops_kernel = (kernelSeconds > 0) ? (operations / (kernelSeconds * 1e9)) : 0.0;
    double gops_total = (totalSeconds > 0) ? (operations / (totalSeconds * 1e9)) : 0.0;

    size_t gridDimX = (size + blockSize - 1) / blockSize;
    size_t totalThreads = (gridDimX * blockSize) * (gridDimX * blockSize);

    file << "\n--- Характеристики вычислений (CUDA) ---\n";
    file << "Конфигурация блока: " << blockSize << "x" << blockSize << " (" << blockSize * blockSize << " потоков в блоке)\n";
    file << "Конфигурация сетки: " << gridDimX << "x" << gridDimX << " (всего потоков: " << totalThreads << ")\n";
    file << "Размерность матриц: " << size << "x" << size << "\n";
    file << "Объем задачи (элементов в матрице): " << elements << "\n";
    file << "Объем вычислений (операций): " << operations << "\n";
    file << "Затраченная память GPU: " << std::fixed << std::setprecision(2) << memory_mb << " МБ\n";
    file << "Время работы ядра GPU (без копирования): " << std::fixed << std::setprecision(6) << kernelSeconds << " сек\n";
    file << "Общее время (с выделением и копированием памяти): " << std::fixed << std::setprecision(6) << totalSeconds << " сек\n";
    file << "Производительность (чистая GPU): " << std::fixed << std::setprecision(3) << gops_kernel << " GOPS\n";
    file << "Производительность (с учетом PCIe): " << std::fixed << std::setprecision(3) << gops_total << " GOPS\n";
}

fs::path FindProjectRoot() {
    fs::path current = fs::current_path();
    while (current.has_parent_path() && current != current.root_path()) {
        if (fs::exists(current / "CMakeLists.txt")) {
            return current;
        }
        current = current.parent_path();
    }
    return fs::current_path();
}

int main(int argc, char* argv[]) {
    setlocale(LC_ALL, "Russian");

    fs::path dataDir = (argc > 1) ? fs::path(argv[1]) : FindProjectRoot();
    size_t matrixSize = (argc > 2) ? std::stoull(argv[2]) : 500;
    int blockSize = (argc > 3) ? std::stoi(argv[3]) : 16; 

    if (blockSize * blockSize > 1024) {
        std::cerr << "Ошибка: размер блока " << blockSize << "x" << blockSize << " превышает лимит в 1024 потока!\n";
        return 1;
    }

    fs::path fileA = dataDir / "matrixA.txt";
    fs::path fileB = dataDir / "matrixB.txt";
    fs::path fileOut = dataDir / "outline.txt";

    bool needGenerate = !fs::exists(fileA) || !fs::exists(fileB);
    if (!needGenerate) {
        std::ifstream checkFile(fileA);
        size_t existingSize = 0;
        checkFile >> existingSize;
        if (existingSize != matrixSize) needGenerate = true;
    }

    if (needGenerate) {
        std::cout << "Генерация матриц размером " << matrixSize << "x" << matrixSize << "...\n";
        SaveMatrixOnly(Matrix::GenerateMatrix(matrixSize, -10, 10), fileA);
        SaveMatrixOnly(Matrix::GenerateMatrix(matrixSize, -10, 10), fileB);
    }

    Matrix A = LoadMatrix(fileA);
    Matrix B = LoadMatrix(fileB);

    if (A._size == 0 || B._size == 0) return 1;

    double kernelSeconds = 0.0;
    auto startTotal = std::chrono::high_resolution_clock::now();
    Matrix result = A.MultiplyCUDA(B, blockSize, kernelSeconds);
    auto endTotal = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> totalElapsed = endTotal - startTotal;

    SaveResultAndMetrics(result, fileOut, kernelSeconds, totalElapsed.count(), blockSize);

    std::cout << "Матрица: " << matrixSize << "x" << matrixSize
              << " | Блок: " << blockSize << "x" << blockSize
              << " | Ядро GPU: " << std::fixed << std::setprecision(6) << kernelSeconds << " сек"
              << " | Всего: " << totalElapsed.count() << " сек\n";

    return 0;
}
