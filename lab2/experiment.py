import matplotlib.pyplot as plt
import subprocess
import os
import glob
import re
import csv
from verifi import load_matrix_and_metrics, compute_reference, verify_result

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

SIZES = [200, 400, 800, 1200, 1600, 2000]
THREADS = [1, 2, 4, 8]
REPEATS = 3

def find_executable(base_dir):
    root_exes = glob.glob(os.path.join(base_dir, "*.exe"))
    if root_exes:
        return root_exes[0]
    search_pattern = os.path.join(base_dir, "**", "*.exe")
    exes = [e for e in glob.glob(search_pattern, recursive=True) if "CMakeFiles" not in e and "venv" not in e]
    if not exes:
        return None
    release_exes = [e for e in exes if "release" in e.lower()]
    return release_exes[0] if release_exes else exes[0]

def parse_time(metrics_text):
    match = re.search(r"Время выполнения:\s*([0-9.]+)", metrics_text)
    if not match:
        raise ValueError("Не удалось найти время выполнения в outline.txt")
    return float(match.group(1))

def clean_files():
    for filename in ("matrixA.txt", "matrixB.txt", "outline.txt"):
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            os.remove(filepath)

def plot_results(results, out_image):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for p in THREADS:
        subset = [r for r in results if r["threads"] == p]
        sizes = [r["size"] for r in subset]
        times = [r["time"] for r in subset]
        speedups = [r["speedup"] for r in subset]
        efficiencies = [r["efficiency"] for r in subset]

        axes[0].plot(sizes, times, marker="o", label=f"{p} поток(ов)")
        axes[1].plot(sizes, speedups, marker="o", label=f"{p} поток(ов)")
        axes[2].plot(sizes, efficiencies, marker="o", label=f"{p} поток(ов)")

    axes[0].set_title("Время выполнения T(N)")
    axes[0].set_xlabel("Размер матрицы N")
    axes[0].set_ylabel("Время, сек")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_title("Ускорение S = T₁ / Tₚ")
    axes[1].set_xlabel("Размер матрицы N")
    axes[1].set_ylabel("Ускорение (раз)")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].set_title("Эффективность E = S / p")
    axes[2].set_xlabel("Размер матрицы N")
    axes[2].set_ylabel("Эффективность, %")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_image, dpi=150)
    print(f"\nГрафики сохранены в файл: {out_image}")

def main():
    cpp_exe = find_executable(DATA_DIR)
    if not cpp_exe:
        print("Ошибка: скомпилированный .exe не найден! Сначала соберите main.cpp.")
        return

    print(f"Используется бинарник: {os.path.relpath(cpp_exe, DATA_DIR)}")
    print(f"Размеры: {SIZES} | Потоки: {THREADS} | Повторов: {REPEATS}\n")

    results = []
    file_a = os.path.join(DATA_DIR, "matrixA.txt")
    file_b = os.path.join(DATA_DIR, "matrixB.txt")
    file_out = os.path.join(DATA_DIR, "outline.txt")

    for size in SIZES:
        print(f"=== Тестирование матриц {size}x{size} ===")
        clean_files()
        C_ref = None
        t1_avg = 0.0

        for p in THREADS:
            run_times = []
            status = "FAIL"

            for r in range(REPEATS):
                subprocess.run(
                    [cpp_exe, DATA_DIR, str(size), str(p)],
                    stdout=subprocess.DEVNULL,
                    check=True
                )

                if r == REPEATS - 1:
                    if C_ref is None:
                        C_ref = compute_reference(file_a, file_b)
                    is_valid, metrics, _ = verify_result(file_out, C_ref)
                    status = "PASS" if is_valid else "FAIL"
                else:
                    _, metrics = load_matrix_and_metrics(file_out)

                run_times.append(parse_time(metrics))

            avg_time = sum(run_times) / len(run_times)
            if p == 1:
                t1_avg = avg_time

            speedup = t1_avg / avg_time if avg_time > 0 else 0.0
            efficiency = (speedup / p) * 100.0

            print(
                f"Потоков: {p:2d} | Время: {avg_time:8.5f} с | "
                f"Ускорение: {speedup:5.2f}x | Эффективность: {efficiency:5.1f}% | {status}"
            )

            results.append({
                "size": size,
                "threads": p,
                "time": round(avg_time, 6),
                "speedup": round(speedup, 3),
                "efficiency": round(efficiency, 2),
                "status": status
            })

    csv_path = os.path.join(DATA_DIR, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["size", "threads", "time", "speedup", "efficiency", "status"], delimiter=";")
        writer.writeheader()
        writer.writerows(results)
    print(f"\nТаблица результатов сохранена в: {csv_path}")

    plot_results(results, os.path.join(DATA_DIR, "metrics.png"))

if __name__ == "__main__":
    main()
