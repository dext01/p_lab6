import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

# --- Chart 1: CPU-one vs CPU-multi ---
labels_cpu = ['128x128', '256x256', '512x512']
onecore  = [1.555, 22.856, 334.010]
multi    = [1.380, 20.281, 294.424]

x = np.arange(len(labels_cpu))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - w/2, onecore, w, label='CPU-onecore', color='steelblue')
ax.bar(x + w/2, multi,   w, label='CPU-multicore', color='darkorange')
ax.set_title('Сравнение времени работы CPU-onecore и CPU-multicore')
ax.set_xlabel('Размер сетки')
ax.set_ylabel('Время выполнения (с)')
ax.set_xticks(x)
ax.set_xticklabels(labels_cpu)
ax.legend()
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig('chart_cpu.png', dpi=150)
plt.close()
print("chart_cpu.png saved")

# --- Chart 2: GPU optimization stages (512x512, 1000 iters) ---
stages = ['Этап 1\n(loop seq)', 'Этап 2\n(gang/vector)', 'Этап 3\n(c=100)']
times_opt = [44.062, 0.223, 0.189]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(stages, times_opt, color=['tomato', 'steelblue', 'seagreen'])
ax.set_title('Этапы оптимизации GPU (512x512, 1000 итераций)')
ax.set_ylabel('Время выполнения (с)')
ax.grid(axis='y', alpha=0.4)
for bar, t in zip(bars, times_opt):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{t:.3f}s', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('chart_opt.png', dpi=150)
plt.close()
print("chart_opt.png saved")

# --- Chart 3: CPU-one vs CPU-multi vs GPU (all sizes) ---
labels_all = ['128x128', '256x256', '512x512']
t_one  = [1.555,  22.856,  334.010]
t_mul  = [1.380,  20.281,  294.424]
t_gpu  = [0.786,   2.389,    8.771]

x = np.arange(len(labels_all))
w = 0.26
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w,   t_one, w, label='CPU-onecore',  color='steelblue')
ax.bar(x,       t_mul, w, label='CPU-multicore', color='darkorange')
ax.bar(x + w,   t_gpu, w, label='GPU (opt.)',    color='seagreen')
ax.set_title('Сравнение CPU-onecore, CPU-multicore и GPU')
ax.set_xlabel('Размер сетки')
ax.set_ylabel('Время выполнения (с)')
ax.set_xticks(x)
ax.set_xticklabels(labels_all)
ax.legend()
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig('chart_final.png', dpi=150)
plt.close()
print("chart_final.png saved")
