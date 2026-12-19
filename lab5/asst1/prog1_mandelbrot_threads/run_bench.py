import csv
import os
import re
import subprocess
import matplotlib.pyplot as plt
import pandas as pd

def run_mandelbrot(exe_path, threads, view, mode="interleaved", print_threads=False):
    env = os.environ.copy()
    env["MANDELBROT_MODE"] = mode
    env["MANDELBROT_PRINT_THREADS"] = "1" if print_threads else "0"

    proc = subprocess.run(
        [exe_path, "-t", str(threads), "--view", str(view)],
        capture_output=True,
        text=True,
        env=env,
    )
    out = proc.stdout

    serial_match = re.search(r"\[mandelbrot serial\]:\s*\[([\d.]+)\]\s*ms", out)
    thread_match = re.search(r"\[mandelbrot thread\]:\s*\[([\d.]+)\]\s*ms", out)
    speedup_match = re.search(r"\(([\d.]+)x speedup from", out)

    serial_ms = float(serial_match.group(1)) if serial_match else 0.0
    thread_ms = float(thread_match.group(1)) if thread_match else 0.0
    speedup = float(speedup_match.group(1)) if speedup_match else 0.0

    return serial_ms, thread_ms, speedup, out

def main():
    is_windows = os.name == "nt"
    exe_path = "mandelbrot.exe" if is_windows else "./mandelbrot"

    if not os.path.exists(exe_path):
        print("Компиляция программы...")
        if is_windows:
            subprocess.run(
                [
                    "g++", "-O3", "-std=c++11", "-I../common",
                    "main.cpp", "mandelbrotSerial.cpp", "mandelbrotThread.cpp",
                    "../common/ppm.cpp", "-o", "mandelbrot.exe"
                ],
                check=True,
            )
        else:
            subprocess.run(["make"], check=True)

    thread_counts = [2, 3, 4, 5, 6, 7, 8, 16]
    views = [1, 2]
    modes = ["block", "interleaved"]

    rows = []

    print(f"{'View':<6} | {'Метод':<12} | {'Потоки':<7} | {'Serial (мс)':<12} | {'Thread (мс)':<12} | {'Ускорение'}")
    print("-" * 70)

    for view in views:
        for mode in modes:
            for t in thread_counts:
                serial_ms, thread_ms, speedup, _ = run_mandelbrot(exe_path, t, view, mode)
                print(f"{view:<6} | {mode:<12} | {t:<7} | {serial_ms:<12.2f} | {thread_ms:<12.2f} | {speedup:.2f}x")
                rows.append({
                    "View": view,
                    "Method": mode,
                    "Threads": t,
                    "Serial_ms": serial_ms,
                    "Thread_ms": thread_ms,
                    "Speedup": speedup,
                })
        print("-" * 70)

    print("\n=== Замер времени каждого потока при 3 потоках (View 1, метод block) ===")
    _, _, _, raw_out = run_mandelbrot(exe_path, 3, 1, mode="block", print_threads=True)
    for line in raw_out.splitlines():
        if "[Thread" in line:
            print(line)

    csv_path = "mandelbrot_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nТаблица сохранена в {csv_path}")

    df = pd.DataFrame(rows)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Ускорение генерации множества Мандельброта (std::thread)", fontsize=14, fontweight="bold")

    for idx, view in enumerate(views):
        ax = axes[idx]
        sub_block = df[(df["View"] == view) & (df["Method"] == "block")].sort_values("Threads")
        sub_inter = df[(df["View"] == view) & (df["Method"] == "interleaved")].sort_values("Threads")

        ax.plot(sub_block["Threads"], sub_block["Speedup"], marker="o", linewidth=2, label="Блочное деление (Пункт 2)")
        ax.plot(sub_inter["Threads"], sub_inter["Speedup"], marker="s", linewidth=2, label="Чересстрочное деление (Пункт 4)")
        ax.plot([2, 8], [2, 8], linestyle="--", color="gray", alpha=0.6, label="Идеальное линейное ускорение")

        ax.set_title(f"View {view}", fontsize=12)
        ax.set_xlabel("Количество потоков", fontsize=10)
        ax.set_ylabel("Ускорение (Speedup, x)", fontsize=10)
        ax.set_xticks(thread_counts)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig("metrics_mandelbrot.png", dpi=300)
    print("Графики сохранены в metrics_mandelbrot.png")

if __name__ == "__main__":
    main()
