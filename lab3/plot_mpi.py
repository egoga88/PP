import matplotlib.pyplot as plt
import os
import re
import csv
from collections import defaultdict

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(DATA_DIR, "results.log")

def parse_log(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Файл не найден: {filepath}")
    grouped_times = defaultdict(list)
    pattern = re.compile(r"N=(\d+),\s*Procs=(\d+),\s*Time=([0-9.]+)")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                n = int(match.group(1))
                p = int(match.group(2))
                t = float(match.group(3))
                grouped_times[(n, p)].append(t)

    if not grouped_times:
        raise ValueError("В файле results.log не найдено строк формата 'N=..., Procs=..., Time=... s'")

    raw_data = []
    for (n, p), times in sorted(grouped_times.items()):
        avg_time = sum(times) / len(times)
        raw_data.append((n, p, avg_time))

    return raw_data

def main():
    raw_data = parse_log(LOG_FILE)
    procs_list = sorted(list({p for _, p, _ in raw_data}))

    results = []
    t1_map = {n: t for n, p, t in raw_data if p == 1}

    for n, p, t in raw_data:
        if n not in t1_map:
            raise ValueError(f"Отсутствует базовый замер на 1 ядре (Procs=1) для N={n}")
        speedup = t1_map[n] / t
        efficiency = (speedup / p) * 100.0
        results.append({
            "size": n,
            "procs": p,
            "time": round(t, 6),
            "speedup": round(speedup, 3),
            "efficiency": round(efficiency, 2)
        })
    csv_path = os.path.join(DATA_DIR, "results_mpi.csv")
    fieldnames = [
        "Размер матрицы (N)",
        "Количество ядер (p)",
        "Время выполнения, с",
        "Ускорение (Sp)",
        "Эффективность (Ep), %"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        for r in results:
            writer.writerow({
                "Размер матрицы (N)": r["size"],
                "Количество ядер (p)": r["procs"],
                "Время выполнения, с": str(r["time"]).replace(".", ","),
                "Ускорение (Sp)": str(r["speedup"]).replace(".", ","),
                "Эффективность (Ep), %": str(r["efficiency"]).replace(".", ",")
            })
    print(f"Таблица сохранена: {csv_path}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for p in procs_list:
        subset = [r for r in results if r["procs"] == p]
        sizes = [r["size"] for r in subset]
        times = [r["time"] for r in subset]
        speedups = [r["speedup"] for r in subset]
        efficiencies = [r["efficiency"] for r in subset]

        axes[0].plot(sizes, times, marker="o", label=f"{p} яд.")
        axes[1].plot(sizes, speedups, marker="o", label=f"{p} яд.")
        axes[2].plot(sizes, efficiencies, marker="o", label=f"{p} яд.")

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

    out_image = os.path.join(DATA_DIR, "metrics_mpi.png")
    plt.tight_layout()
    plt.savefig(out_image, dpi=150)
    print(f"Графики сохранены: {out_image}")

if __name__ == "__main__":
    main()
