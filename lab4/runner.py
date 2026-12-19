import os
import subprocess
import numpy as np
from verify import compute_reference, parse_metrics, verify_result


def run_experiments(data_dir, exe_path, matrix_sizes, block_sizes):
    """Запускает серию CUDA-тестов, выполняет верификацию и возвращает список метрик."""
    if not os.path.exists(exe_path):
        raise FileNotFoundError(
            f"Исполняемый файл {exe_path} не найден. Сначала скомпилируйте main.cu!"
        )

    file_a = os.path.join(data_dir, "matrixA.txt")
    file_b = os.path.join(data_dir, "matrixB.txt")
    file_out = os.path.join(data_dir, "outline.txt")

    results_rows = []

    header = (
        f"{'Размер':<8} | {'Блок':<6} | {'Сетка':<6} | "
        f"{'Ядро (с)':<10} | {'Всего (с)':<10} | {'GOPS (ядро)':<12} | {'Статус'}"
    )
    print(header)
    print("-" * len(header))

    for size in matrix_sizes:
        for f in (file_a, file_b, file_out):
            if os.path.exists(f):
                os.remove(f)

        C_ref = None

        for block in block_sizes:
            proc = subprocess.run(
                [exe_path, data_dir, str(size), str(block)],
                capture_output=True,
                text=True,
            )

            if proc.returncode != 0:
                print(f"Ошибка запуска (size={size}, block={block}): {proc.stderr}")
                continue

            if C_ref is None:
                C_ref = compute_reference(file_a, file_b)

            is_valid, metrics_text, C_cpp = verify_result(file_out, C_ref)
            metrics = parse_metrics(metrics_text)

            status_str = (
                "PASS"
                if is_valid
                else f"FAIL ({np.count_nonzero(C_cpp != C_ref)} расхождений)"
            )

            print(
                f"{size:<8} | {block:<6} | {metrics['grid_size']:<6} | "
                f"{metrics['kernel_sec']:<10.6f} | {metrics['total_sec']:<10.6f} | "
                f"{metrics['gops_kernel']:<12.3f} | {status_str}"
            )

            results_rows.append({
                "Matrix_Size": size,
                "Block_Size": block,
                "Threads_Per_Block": block * block,
                "Grid_Size": metrics["grid_size"],
                "Total_GPU_Threads": metrics["total_threads"],
                "Operations": metrics["operations"],
                "GPU_Memory_MB": metrics["memory_mb"],
                "Kernel_Time_sec": metrics["kernel_sec"],
                "Total_Time_sec": metrics["total_sec"],
                "GOPS_Kernel": metrics["gops_kernel"],
                "GOPS_Total": metrics["gops_total"],
                "Verification": status_str,
            })

        print("-" * len(header))

    return results_rows
