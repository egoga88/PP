import os
import re
import numpy as np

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

def parse_metrics(metrics_text):
    """Извлекает числовые характеристики из текстового блока outline.txt (без 'x')."""
    parsed = {
        "grid_size": 0,
        "total_threads": 0,
        "operations": 0,
        "memory_mb": 0.0,
        "kernel_sec": 0.0,
        "total_sec": 0.0,
        "gops_kernel": 0.0,
        "gops_total": 0.0,
    }

    patterns = {
        "grid_size": r"Конфигурация сетки:\s*(\d+)x\d+",
        "total_threads": r"всего потоков:\s*(\d+)",
        "operations": r"Объем вычислений \(операций\):\s*(\d+)",
        "memory_mb": r"Затраченная память GPU:\s*([\d.]+)",
        "kernel_sec": r"Время работы ядра GPU \(без копирования\):\s*([\d.]+)",
        "total_sec": r"Общее время \(с выделением и копированием памяти\):\s*([\d.]+)",
        "gops_kernel": r"Производительность \(чистая GPU\):\s*([\d.]+)",
        "gops_total": r"Производительность \(с учетом PCIe\):\s*([\d.]+)",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, metrics_text)
        if match:
            val = match.group(1)
            if key in ("grid_size", "total_threads", "operations"):
                parsed[key] = int(val)
            else:
                parsed[key] = float(val)

    return parsed
