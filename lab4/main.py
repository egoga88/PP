import os
import subprocess
from report import generate_charts, save_csv_report
from runner import run_experiments


def main():
    data_dir = (
        os.path.dirname(os.path.abspath(__file__))
        if "__file__" in locals()
        else os.getcwd()
    )
    cu_source = os.path.join(data_dir, "main.cu")
    exe_name = "cuda_lab.exe" if os.name == "nt" else "cuda_lab"
    exe_path = os.path.join(data_dir, exe_name)

    csv_report_path = os.path.join(data_dir, "cuda_report.csv")
    charts_img_path = os.path.join(data_dir, "cuda_charts.png")

    matrix_sizes = [200, 400, 800, 1200, 1600, 2000]
    block_sizes = [8, 16, 32]

    if not os.path.exists(exe_path):
        print("Компиляция main.cu...")
        compile_proc = subprocess.run(
            ["nvcc", "-O3", "-std=c++17", cu_source, "-o", exe_path],
            capture_output=True,
            text=True,
        )
        if compile_proc.returncode != 0:
            print(f"Ошибка компиляции:\n{compile_proc.stderr}")
            return
        print("Компиляция успешно завершена.\n")

    print("=== Этап 1: Запуск экспериментов и верификация ===")
    results = run_experiments(data_dir, exe_path, matrix_sizes, block_sizes)
    print("\n=== Этап 2: Генерация отчета и графиков ===")
    if save_csv_report(results, csv_report_path):
        generate_charts(csv_report_path, charts_img_path)

    print("\nВсе этапы успешно выполнены!")


if __name__ == "__main__":
    main()
