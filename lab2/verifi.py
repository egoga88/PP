import numpy as np
import os

def load_matrix_and_metrics(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        size = int(f.readline().strip())
        data = np.loadtxt(f, dtype=np.int64, max_rows=size)
        metrics = f.read().strip()
    return data.reshape((size, size)), metrics

def compute_reference(file_a, file_b):
    A, _ = load_matrix_and_metrics(file_a)
    B, _ = load_matrix_and_metrics(file_b)
    return np.matmul(A, B)

def verify_result(file_out, reference_matrix):
    C_cpp, metrics = load_matrix_and_metrics(file_out)
    is_valid = np.array_equal(C_cpp, reference_matrix)
    return is_valid, metrics, C_cpp

if __name__ == "__main__":
    data_dir = os.path.dirname(os.path.abspath(__file__))
    file_a = os.path.join(data_dir, "matrixA.txt")
    file_b = os.path.join(data_dir, "matrixB.txt")
    file_out = os.path.join(data_dir, "outline.txt")

    if not all(os.path.exists(f) for f in (file_a, file_b, file_out)):
        print("Ошибка: файлы матриц не найдены.")
    else:
        C_ref = compute_reference(file_a, file_b)
        is_valid, metrics, C_cpp = verify_result(file_out, C_ref)
        if metrics:
            print(f"{metrics}\n" + "-" * 40)
        if is_valid:
            print(f"ВЕРИФИКАЦИЯ ПРОЙДЕНА: все {C_cpp.size} элементов совпали!")
        else:
            diff = np.abs(C_cpp - C_ref)
            print(f"ОШИБКА: не совпало {np.count_nonzero(diff)} элементов.")
