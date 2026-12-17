import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .data import LENGTHS, REFERENCE_LENGTH, THRESHOLD, order_for, sample
from .experiment import K_VALUES
from .metrics import intervals
from .report import values


def example(figdir):
    x, y, alarms = sample(0)
    idx = order_for(10)[:400]
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(x[idx], color="#34495e", lw=1)
    for a, b in intervals(y[idx]):
        ax.axvspan(a - 0.5, b - 0.5, color="#f2cb8c", alpha=0.7)
    hits = np.flatnonzero(alarms["threshold"][idx])
    ax.scatter(hits, x[idx][hits], marker="x", color="#ae421d", zorder=3)
    ax.axhline(THRESHOLD, ls="--", color="#54616b")
    ax.set(xlabel="Номер точки", ylabel="Показание датчика", xlim=(0, 400))
    fig.tight_layout()
    fig.savefig(figdir / "example.png", dpi=200)
    plt.close(fig)


def chart(figdir, x, series, xlabel, filename):
    fig, ax = plt.subplots(figsize=(10, 3.85), layout='constrained')
    for label, color, marker, data in series:
        a = np.array(data)
        lo, hi = np.percentile(a, [10, 90], axis=1)
        ax.fill_between(x, lo, hi, color=color, alpha=0.16, lw=0)
        ax.plot(x, a.mean(axis=1), color=color, marker=marker, lw=2.5,
                ms=7, ls='--' if marker=='s' else '-', label=label)
    if filename == 'length':
        ax.set_xscale('log')
    ax.set_xticks(x, labels=[str(i) for i in x])
    ax.set_ylim(-0.035, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel('F1', fontsize=15, rotation=0, labelpad=19)
    ax.tick_params(labelsize=12, length=0, pad=6)
    ax.grid(axis='y', color='#D5DCE1', lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False, fontsize=13, borderaxespad=0)
    fig.savefig(figdir / (filename+'.png'), dpi=200)
    plt.close(fig)



def render(rows, figdir):
    figdir.mkdir(parents=True, exist_ok=True)
    example(figdir)
    blue, rust = '#16537D', '#AE481E'

    chart(figdir, LENGTHS, [
        ('С корректировкой PA', blue, 'o', [values(rows, 'random', L, 0) for L in LENGTHS]),
        ('Без корректировки', rust, 's', [values(rows, 'random', L, 100) for L in LENGTHS])
    ], 'Длина сбоя L, точек (логарифмическая шкала)', 'length')
    chart(figdir, list(K_VALUES), [
        ('Пороговый детектор', blue, 'o', [values(rows, 'threshold', REFERENCE_LENGTH, k) for k in K_VALUES]),
        ('Случайный детектор', rust, 's', [values(rows, 'random', REFERENCE_LENGTH, k) for k in K_VALUES])
    ], 'Порог покрытия K, %', 'coverage')
