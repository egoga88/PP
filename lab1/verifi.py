import numpy as np
import subprocess
import os
import glob
import argparse

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def find_executable(base_dir):
    root_exes = glob.glob(os.path.join(base_dir, "*.exe"))
    if root_exes:
        return root_exes[0]
    search_pattern = os.path.join(base_dir, "**", "*.exe")
    exes = glob.glob(search_pattern, recursive=True)
    exes = [e for e in exes if "CMakeFiles" not in e and "venv" not in e]
    
    if not exes:
        return None
    release_exes = [e for e in exes if "release" in e.lower()]
    return release_exes[0] if release_exes else exes[0]


def load_matrix_and_metrics(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        size = int(f.readline().strip())
        data = np.loadtxt(f, dtype=np.int64, max_rows=size)
        metrics = f.read().strip()
    return data.reshape((size, size)), metrics

def check_and_clean_old_matrices(data_dir, target_size):
    """Удаляет старые файлы матриц, если их размер отличается от запрошенного."""
    for filename in ("matrixA.txt", "matrixB.txt", "outline.txt"):
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    existing_size = int(f.readline().strip())
                if existing_size != target_size:
                    os.remove(filepath)
            except (ValueError, OSError):
                os.remove(filepath)

def main():
    parser = argparse.ArgumentParser(description="Запуск и верификация умножения матриц")
    parser.add_argument(
        "size",
        nargs="?",
        type=int,
        default=500,
        help="Размер квадратных матриц N (по умолчанию: 500)"
    )
    args = parser.parse_args()
    matrix_size = args.size

    if matrix_size <= 0:
        print("Ошибка: размер матрицы должен быть положительным числом.")
        return

    check_and_clean_old_matrices(DATA_DIR, matrix_size)
    cpp_exe = find_executable(DATA_DIR)

    if cpp_exe and os.path.exists(cpp_exe):
        print(f"Найден бинарник: {os.path.relpath(cpp_exe, DATA_DIR)}")
        print(f"Запуск C++ программы для матриц {matrix_size}x{matrix_size}...")
        subprocess.run([cpp_exe, DATA_DIR, str(matrix_size)], check=True)
    else:
        print("Исполняемый файл в папке out/ не найден. Проверяем существующие файлы...")

    file_a = os.path.join(DATA_DIR, "matrixA.txt")
    file_b = os.path.join(DATA_DIR, "matrixB.txt")
    file_out = os.path.join(DATA_DIR, "outline.txt")

    if not all(os.path.exists(f) for f in (file_a, file_b, file_out)):
        print("Ошибка: не найдены файлы матриц! Сначала скомпилируйте C++ проект.")
        return

    print("Загрузка матриц для верификации...")
    A, _ = load_matrix_and_metrics(file_a)
    B, _ = load_matrix_and_metrics(file_b)
    C_cpp, metrics = load_matrix_and_metrics(file_out)

    if metrics:
        print(f"\n{metrics}\n" + "-" * 40)

    C_numpy = np.matmul(A, B)

    if np.array_equal(C_cpp, C_numpy):
        print(f"ВЕРИФИКАЦИЯ ПРОЙДЕНА: все {C_cpp.size} элементов совпали идеально!")
    else:
        diff = np.abs(C_cpp - C_numpy)
        errors = np.count_nonzero(diff)
        print(f"ОШИБКА ВЕРИФИКАЦИИ: не совпало элементов: {errors} из {C_cpp.size}")
        print(f"Максимальная разница: {np.max(diff)}")

if __name__ == "__main__":
    main()
