import csv
import os
import matplotlib.pyplot as plt
import pandas as pd


def save_csv_report(results_rows, csv_path):
    """Сохраняет список словарей с результатами в CSV-файл."""
    if not results_rows:
        print("Нет данных для сохранения в CSV.")
        return False

    fieldnames = list(results_rows[0].keys())
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(results_rows)

    print(f"CSV-отчет сохранен: {csv_path}")
    return True


def generate_charts(csv_path, output_img):
    """Строит 4 аналитических графика по данным из CSV-отчета."""
    if not os.path.exists(csv_path):
        print(f"Ошибка: файл {csv_path} не найден.")
        return False

    df = pd.read_csv(csv_path, sep=";")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(
        "Анализ производительности умножения матриц на GPU (CUDA)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    block_configs = sorted(
        df["Block_Config"].unique(), key=lambda x: int(x.split("x")[0])
    )
    markers = ["o", "s", "^", "D"]


    ax1 = axes[0, 0]
    for idx, b_cfg in enumerate(block_configs):
        sub = df[df["Block_Config"] == b_cfg].sort_values("N")
        ax1.plot(
            sub["N"],
            sub["Kernel_Time_sec"],
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=f"Блок {b_cfg}",
        )
    ax1.set_title("1. Время выполнения ядра GPU (без PCIe)", fontsize=12)
    ax1.set_xlabel("Размерность матрицы (N)", fontsize=10)
    ax1.set_ylabel("Время (сек)", fontsize=10)
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.7)

   
    ax2 = axes[0, 1]
    for idx, b_cfg in enumerate(block_configs):
        sub = df[df["Block_Config"] == b_cfg].sort_values("N")
        ax2.plot(
            sub["N"],
            sub["GOPS_Kernel"],
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=f"Блок {b_cfg}",
        )
    ax2.set_title("2. Производительность ядра GPU (GOPS)", fontsize=12)
    ax2.set_xlabel("Размерность матрицы (N)", fontsize=10)
    ax2.set_ylabel("Производительность (GOPS)", fontsize=10)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.7)

  
    ax3 = axes[1, 0]
    target_block = "16x16" if "16x16" in block_configs else block_configs[0]
    sub_best = df[df["Block_Config"] == target_block].sort_values("N")

    x_indexes = range(len(sub_best))
    width = 0.35

    ax3.bar(
        [i - width / 2 for i in x_indexes],
        sub_best["Kernel_Time_sec"],
        width=width,
        label="Только ядро GPU",
        color="#2b5c8f",
    )
    ax3.bar(
        [i + width / 2 for i in x_indexes],
        sub_best["Total_Time_sec"],
        width=width,
        label="Всего (ядро + cudaMalloc/cudaMemcpy)",
        color="#d95f02",
    )

    ax3.set_title(
        f"3. Влияние копирования памяти (блок {target_block})", fontsize=12
    )
    ax3.set_xlabel("Размер матрицы", fontsize=10)
    ax3.set_ylabel("Время (сек)", fontsize=10)
    ax3.set_xticks(list(x_indexes))
    ax3.set_xticklabels(sub_best["Matrix_Size"])
    ax3.legend()
    ax3.grid(True, axis="y", linestyle="--", alpha=0.7)

    ax4 = axes[1, 1]
    largest_sizes = sorted(df["N"].unique())[-3:]
    for idx, n_val in enumerate(largest_sizes):
        sub_n = df[df["N"] == n_val].sort_values("Threads_Per_Block")
        ax4.plot(
            sub_n["Block_Config"],
            sub_n["GOPS_Kernel"],
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=f"Матрица {n_val}x{n_val}",
        )
    ax4.set_title("4. Влияние размера блока на производительность", fontsize=12)
    ax4.set_xlabel("Конфигурация блока (потоков по X и Y)", fontsize=10)
    ax4.set_ylabel("Производительность (GOPS)", fontsize=10)
    ax4.legend()
    ax4.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig(output_img, dpi=300)
    plt.close(fig)
    print(f"Графики сохранены: {output_img}")
    return True
