#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <chrono>
#include <iomanip>
#include <omp.h>


namespace fs = std::filesystem;

class Matrix {
public:
	size_t _size;
	std::vector<std::vector<long long>> _mat;

	Matrix() : _size(0) {}
	Matrix(size_t size) : _size(size), _mat(size, std::vector<long long>(size, 0)) {}

	Matrix operator*(const Matrix& other) const {
		if (_size != other._size) {
			std::cerr << "Матрицы несовместимы\n";
			return Matrix(0);
		}
		Matrix result(_size);

		for (size_t i = 0; i < _size; i++) {
			for (size_t k = 0; k < _size; k++) {
				for (size_t j = 0; j < _size; j++) {
					result._mat[i][j] += _mat[i][k] * other._mat[k][j];
				}
			}
		}
		return result;
	}
	Matrix MultiplyParallel(const Matrix& other, int numThreads) const {
		if (_size != other._size) {
			std::cerr << "Матрицы несовместимы\n";
			return Matrix(0);
		}
    	Matrix result(_size);
		omp_set_num_threads(numThreads);
		#pragma omp parallel for schedule(static)
		for (long long i = 0; i < static_cast<long long>(_size); i++) {
			for (size_t k = 0; k < _size; k++) {
				for (size_t j = 0; j < _size; j++) {
					result._mat[i][j] += _mat[i][k] * other._mat[k][j];
				}
			}
		}
		return result;
	}


	static Matrix GenerateMatrix(size_t size, int min_val, int max_val) {
		Matrix result(size);
		std::random_device rd;
		std::mt19937 gen(rd());
		std::uniform_int_distribution<int> dist(min_val, max_val);
		for (size_t i = 0; i < size; i++) {
			for (size_t j = 0; j < size; j++) {
				result._mat[i][j] = dist(gen);
			}
		}
		return result;
	}
};

void SaveMatrixOnly(const Matrix& matrix, const fs::path& filePath) {
	std::ofstream file(filePath);
	file << matrix._size << "\n";
	for (size_t i = 0; i < matrix._size; i++) {
		for (size_t j = 0; j < matrix._size; j++) {
			file << matrix._mat[i][j] << (j + 1 == matrix._size ? "" : " ");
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
			file >> matrix._mat[i][j];
		}
	}
	return matrix;
}

void SaveResultAndMetrics(const Matrix& matrix, const fs::path& filePath, double seconds,  int numThreads) {
	std::ofstream file(filePath);
	size_t size = matrix._size;

	file << size << "\n";
	for (size_t i = 0; i < size; i++) {
		for (size_t j = 0; j < size; j++) {
			file << matrix._mat[i][j] << (j + 1 == size ? "" : " ");
		}
		file << "\n";
	}

	size_t elements = size * size;
	unsigned long long operations = 2ULL * size * size * size;
	double memory_mb = (3.0 * elements * sizeof(long long)) / (1024.0 * 1024.0);
	double gops = (seconds > 0) ? (operations / (seconds * 1e9)) : 0.0;

	file << "\n--- Характеристики вычислений ---\n";
    file << "Количество потоков: " << numThreads << "\n";
    file << "Размерность матриц: " << size << "x" << size << "\n";
	file << "Объем задачи (элементов в матрице): " << elements << "\n";
	file << "Объем вычислений (операций): " << operations << "\n";
	file << "Затраченная память: " << std::fixed << std::setprecision(2) << memory_mb << " МБ\n";
	file << "Время выполнения: " << std::fixed << std::setprecision(6) << seconds << " сек\n";
	file << "Производительность: " << std::fixed << std::setprecision(3) << gops << " GOPS\n";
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
	int numThreads = (argc > 3) ? std::stoi(argv[3]) : omp_get_max_threads();


	fs::path fileA = dataDir / "matrixA.txt";
	fs::path fileB = dataDir / "matrixB.txt";
	fs::path fileOut = dataDir / "outline.txt";

	if (!fs::exists(fileA) || !fs::exists(fileB)) {
		std::cout << "Генерация матриц размером " << matrixSize << "x" << matrixSize << "...\n";
		SaveMatrixOnly(Matrix::GenerateMatrix(matrixSize, -10, 10), fileA);
		SaveMatrixOnly(Matrix::GenerateMatrix(matrixSize, -10, 10), fileB);
	}

	Matrix A = LoadMatrix(fileA);
	Matrix B = LoadMatrix(fileB);

	if (A._size == 0 || B._size == 0) return 1;

	auto start = std::chrono::high_resolution_clock::now();
	Matrix result = A.MultiplyParallel(B, numThreads);
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> elapsed = end - start;

	SaveResultAndMetrics(result, fileOut, elapsed.count(), numThreads);

	std::cout << "Готово! Файлы сохранены в: " << fs::absolute(dataDir) << "\n";
	return 0;
}
