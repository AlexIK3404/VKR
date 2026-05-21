# Author: Alexander Konyaev (alexkonyaev6@gmail.com)
# 1. Основной эксперимент

!pip install -q tensorflow # для MNIST

# ============================================================
# Импорт библиотек
# ============================================================
import os
import json
import time
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from numba import cuda
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ============================================================
# 1. КОНФИГУРАЦИЯ ЭКСПЕРИМЕНТА
# ============================================================

@dataclass
class Config:
    """
    Общая конфигурация baseline-экспериментов.

    Здесь собраны:
    - параметры датасетов;
    - параметры сети;
    - параметры нейрона Ижикевича;
    - параметры STDP;
    - параметры обучения;
    - параметры сохранения результатов.
    """
    DATASET: str = 'iris'           # 'iris' или 'mnist'

    # Ограничение размера MNIST для ускорения экспериментов
    MNIST_SUBSET: int = 1000
    MNIST_TEST_SUBSET: int = 200

    # Размер скрытого слоя
    N_HID: int = 100
    N_HID_MNIST: int = 400

    # Параметры популяционного кодирования для Iris
    N_PER_FEAT_IRIS: int = 8
    SIGMA_SCALE: float = 1.5

    # Временные параметры симуляции
    MAX_RATE: float = 100.0
    T_SIM: float = 100.0  # мс

    # Параметры нейрона Ижикевича
    A_IZ: float = 0.02
    B_IZ: float = 0.2
    C_IZ: float = -65.0
    D_IZ: float = 8.0
    V_TH: float = 30.0

    # Синаптическая динамика
    TAU_SYN: float = 5.0
    SCALE_IH: float = 5.0
    SCALE_HO: float = 5.0

    # Параметры STDP
    TAU_PRE: float = 20.0
    TAU_POST: float = 20.0
    AP: float = 0.02
    AM: float = 0.025

    # Разреженность связей
    CONN_P: float = 0.4
    CONN_P_MNIST: float = 0.1

    # Параметры обучения
    LR_INIT: float = 0.03
    N_STDP_EP: int = 5
    N_SUP_EP: int = 20
    N_STDP_EP_MNIST: int = 2
    N_SUP_EP_MNIST: int = 10

    # Размер батча
    BATCH_SIZE: int = 16
    BATCH_SIZE_MNIST: int = 64

    # Повторность экспериментов
    SEED: int = 42
    N_RUNS: int = 2

    # Путь для сохранения результатов
    RESULTS_DIR: str = 'results'

cfg = Config()
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

# ============================================================
# 2. ИНФОРМАЦИЯ О ЗАПУСКЕ
# ============================================================

def print_experiment_header(config: Config) -> None:
    """Печатает краткую сводку по текущему запуску."""
    print("=" * 70)
    print("  SNN Classification – GPU-ускоренная версия")
    print(f"  GPU: {cuda.get_current_device().name}")
    print(f"  Датасет: {config.DATASET.upper()}")
    print(f"  Прогонов на эксперимент: {config.N_RUNS}")
    print("=" * 70)

print_experiment_header(cfg)

# ============================================================
# 3. СОХРАНЕНИЕ И ЗАГРУЗКА РЕЗУЛЬТАТОВ
# ============================================================

def build_result_config(config: Config) -> Dict:
    """Формирует компактное описание конфигурации для сохранения в JSON."""
    is_iris = config.DATASET == 'iris'
    return {
        'dataset': config.DATASET,
        'n_hid': config.N_HID if is_iris else config.N_HID_MNIST,
        'n_runs': config.N_RUNS,
        'n_stdp_ep': config.N_STDP_EP if is_iris else config.N_STDP_EP_MNIST,
        'n_sup_ep': config.N_SUP_EP if is_iris else config.N_SUP_EP_MNIST,
        't_sim': config.T_SIM,
        'max_rate': config.MAX_RATE,
        'ap': config.AP,
        'am': config.AM,
        'lr_init': config.LR_INIT,
        'conn_p': config.CONN_P if is_iris else config.CONN_P_MNIST,
        'seed': config.SEED,
    }

def save_results(results: List[Dict], config: Config, filename: Optional[str] = None) -> str:
    """
    Сохраняет результаты экспериментов в JSON.
    """
    if filename is None:
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(
            config.RESULTS_DIR,
            f'results_{config.DATASET}_{timestamp}.json'
        )

    payload = {
        'config': build_result_config(config),
        'results': results,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Результаты сохранены: {filename}")
    return filename

def load_results(filenames):
    """
    Загружает один или несколько JSON-файлов с результатами и,
    если необходимо, объединяет результаты по ключу (method, dt).

    Это удобно, если часть экспериментов была выполнена в разные дни
    или разными сериями запусков.
    """
    from collections import defaultdict

    if isinstance(filenames, str):
        filenames = [filenames]

    all_results = []
    configs = []

    for fn in filenames:
        with open(fn, 'r', encoding='utf-8') as f:
            data = json.load(f)

        configs.append(data['config'])
        all_results.extend(data['results'])
        print(f"  Загружен: {fn} ({len(data['results'])} записей)")

    grouped = defaultdict(list)
    for record in all_results:
        grouped[(record['method'], record['dt'])].append(record)

    merged = []
    for (method, dt), runs in grouped.items():
        all_test = []
        all_train = []
        all_times = []
        all_h_spikes = []
        all_o_spikes = []
        all_curves = []

        for r in runs:
            if 'test_accuracy_all' in r:
                all_test.extend(r['test_accuracy_all'])
            else:
                all_test.append(r['test_accuracy'])

            all_train.append(r['final_train_accuracy'])
            all_times.append(r['train_time'])
            all_h_spikes.append(r['avg_hidden_spikes'])
            all_o_spikes.append(r['avg_output_spikes'])

            if 'train_accuracies' in r and len(r['train_accuracies']) > 0:
                all_curves.append(r['train_accuracies'])

        if all_curves:
            max_len = max(len(curve) for curve in all_curves)
            padded = [curve + [curve[-1]] * (max_len - len(curve)) for curve in all_curves]
            mean_curve = np.mean(padded, axis=0).tolist()
            std_curve = np.std(padded, axis=0).tolist()
        else:
            mean_curve = []
            std_curve = []

        merged.append({
            'method': method,
            'dt': dt,
            'test_accuracy': float(np.mean(all_test)),
            'test_accuracy_std': float(np.std(all_test)),
            'test_accuracy_all': [float(x) for x in all_test],
            'final_train_accuracy': float(np.mean(all_train)),
            'final_train_accuracy_std': float(np.std(all_train)),
            'train_accuracies': mean_curve,
            'train_accuracies_std': std_curve,
            'train_time': float(np.mean(all_times)),
            'avg_hidden_spikes': float(np.mean(all_h_spikes)),
            'avg_output_spikes': float(np.mean(all_o_spikes)),
            'n_runs': len(all_test),
        })

    print(f"\n  Итого: {len(merged)} уникальных комбинаций (метод, dt)")
    print(f"  Конфиги: {[c['dataset'] for c in configs]}")

    return merged, configs[0]

# ============================================================
# 4. ЗАГРУЗКА ДАННЫХ
# ============================================================

def load_dataset(dataset_name: str):
    """
    Загружает выбранный датасет и возвращает:
    X_train, X_test, y_train, y_test, n_features, n_classes, encoding_type

    encoding_type:
    - 'gaussian' для Iris;
    - 'poisson' для MNIST.
    """
    if dataset_name == 'iris':
        print("\nЗагрузка датасета Iris...")

        iris = load_iris()
        X = MinMaxScaler().fit_transform(iris.data)
        y = iris.target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=cfg.SEED,
            stratify=y
        )

        print("  Признаков: 4, Классов: 3")
        print(f"  Обучение: {len(X_train)}, Тест: {len(X_test)}")

        return X_train, X_test, y_train, y_test, 4, 3, 'gaussian'

    if dataset_name == 'mnist':
        print("\nЗагрузка датасета MNIST...")

        from tensorflow.keras.datasets import mnist

        (X_train, y_train), (X_test, y_test) = mnist.load_data()

        # Переводим 28x28 в вектор длины 784
        X_train = X_train.reshape(len(X_train), -1).astype(np.float64) / 255.0
        X_test = X_test.reshape(len(X_test), -1).astype(np.float64) / 255.0
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)

        if cfg.MNIST_SUBSET is not None:
            idx = np.random.RandomState(cfg.SEED).permutation(len(X_train))[:cfg.MNIST_SUBSET]
            X_train, y_train = X_train[idx], y_train[idx]

        if cfg.MNIST_TEST_SUBSET is not None:
            idx = np.random.RandomState(cfg.SEED).permutation(len(X_test))[:cfg.MNIST_TEST_SUBSET]
            X_test, y_test = X_test[idx], y_test[idx]

        print("  Признаков: 784, Классов: 10")
        print(f"  Обучение: {len(X_train)}, Тест: {len(X_test)}")

        return X_train, X_test, y_train, y_test, 784, 10, 'poisson'

    raise ValueError(f"Неизвестный датасет: {dataset_name}")

# ============================================================
# 5. КОДИРОВАНИЕ ВХОДНЫХ ДАННЫХ
# ============================================================

class GaussianEncoder:
    """
    Популяционное гауссово кодирование для Iris.

    Каждый входной признак представляется группой нейронов,
    каждый из которых имеет свой центр чувствительности.
    """
    def __init__(self, n_features: int, n_per_feat: int, max_rate: float):
        self.n_features = n_features
        self.n_per_feat = n_per_feat
        self.n_input = n_features * n_per_feat
        self.max_rate = max_rate
        self.centers = np.linspace(0, 1, n_per_feat)
        self.sigma = cfg.SIGMA_SCALE / (n_per_feat - 1)

    def encode(self, samples: np.ndarray) -> np.ndarray:
        B = samples.shape[0]
        rates = np.zeros((B, self.n_input), dtype=np.float64)

        for f in range(self.n_features):
            for k in range(self.n_per_feat):
                idx = f * self.n_per_feat + k
                diff = samples[:, f] - self.centers[k]
                rates[:, idx] = self.max_rate * np.exp(-0.5 * (diff / self.sigma) ** 2)

        return rates

class PoissonEncoder:
    """
    Простое частотное кодирование:
    интенсивность входа прямо масштабируется в частоту генерации спайков.
    """
    def __init__(self, n_features: int, max_rate: float):
        self.n_features = n_features
        self.n_input = n_features
        self.max_rate = max_rate

    def encode(self, samples: np.ndarray) -> np.ndarray:
        return samples * self.max_rate

def generate_spikes(rates: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    """
    Генерирует входные spike-train по вероятностной модели.

    Для каждого временного шага вероятность спайка:
        p = rate * dt / 1000

    Здесь rate в Гц, dt в мс.
    """
    B, n_input = rates.shape
    prob = rates[:, None, :] * dt / 1000.0
    rand = np.random.rand(B, n_steps, n_input)
    return (rand < prob).astype(np.float64)

# ============================================================
# 6. КОНСТАНТЫ МОДЕЛИ ДЛЯ CUDA
# ============================================================

A_IZ = cfg.A_IZ
B_IZ = cfg.B_IZ
C_IZ = cfg.C_IZ
D_IZ = cfg.D_IZ
V_TH = cfg.V_TH
TAU_SYN = cfg.TAU_SYN
SCALE_IH = cfg.SCALE_IH
SCALE_HO = cfg.SCALE_HO

# ============================================================
# CUDA-ЯДРА BASELINE-СТЕНДА
# Все ядра реализуют динамику скрытого слоя SNN
# для разных численных методов интегрирования.
#
# Общая схема работы каждого ядра:
# 1. Для каждого нейрона скрытого слоя суммируется входной ток I_syn.
# 2. Выполняется шаг интегрирования уравнений Ижикевича.
# 3. Проверяется численная устойчивость.
# 4. При достижении порога генерируется спайк и выполняется reset.
# 5. Синаптический ток экспоненциально затухает.
# ============================================================

@cuda.jit
def kernel_hidden_euler(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: явный метод Эйлера.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)

    for step in range(n_steps):
        # 1. Накопление входного синаптического тока
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        # 2. Явный шаг Эйлера
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + I_syn
        du = A_IZ * (B_IZ * v - u)

        v = v + dt * dv
        u = u + dt * du

        # 3. Численная защита от NaN / переполнения
        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        # 4. Генерация спайка и reset
        if v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        # 5. Затухание синаптического тока
        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_semi(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: полуявный метод Эйлера.
    Сначала обновляется v, затем u использует уже v_(n+1).
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        v_new = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_syn)
        u_new = u + dt * (A_IZ * (B_IZ * v_new - u))

        v = v_new
        u = u_new

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        if v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_semi_implicit(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: полунеявный метод Эйлера.
    Для u используется аналитическая формула, v уточняется одной подстановкой.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)
    denom_u = 1.0 + dt * A_IZ

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        u_new = (u + dt * A_IZ * B_IZ * v) / denom_u

        v_new = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u_new + I_syn)
        v_new = v + dt * (0.04 * v_new * v_new + 5.0 * v_new + 140.0 - u_new + I_syn)

        v = v_new
        u = u_new

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        if v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_implicit(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: неявный метод Эйлера.
    Система для (v_{n+1}, u_{n+1}) решается методом Ньютона.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        v_new = v
        u_new = u

        for _ in range(20):
            F1 = v_new - v - dt * (0.04 * v_new * v_new + 5.0 * v_new + 140.0 - u_new + I_syn)
            F2 = u_new - u - dt * A_IZ * (B_IZ * v_new - u_new)

            norm_F = math.sqrt(F1 * F1 + F2 * F2)
            if norm_F < 1e-10:
                break

            J11 = 1.0 - dt * (0.08 * v_new + 5.0)
            J12 = dt
            J21 = -dt * A_IZ * B_IZ
            J22 = 1.0 + dt * A_IZ

            det_J = J11 * J22 - J12 * J21
            if abs(det_J) < 1e-30:
                break

            inv_det = 1.0 / det_J
            v_new += -inv_det * (J22 * F1 - J12 * F2)
            u_new += -inv_det * (-J21 * F1 + J11 * F2)

        v = v_new
        u = u_new

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        if v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_midpoint(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: классический метод средней точки.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)
    half_dt = 0.5 * dt

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_syn)
        u_mid = u + half_dt * (A_IZ * (B_IZ * v - u))

        spike_mid = False
        if v_mid >= V_TH:
            v_mid = C_IZ
            u_mid = u_mid + D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_syn
        du2 = A_IZ * (B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + half_dt * dv2
            u = u_mid + half_dt * du2
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0
        else:
            v = v + dt * dv2
            u = u + dt * du2

        if (not spike_mid) and v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_midpoint_semi(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: полуявный метод средней точки.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)
    half_dt = 0.5 * dt

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_syn)
        u_mid = u + half_dt * (A_IZ * (B_IZ * v_mid - u))

        spike_mid = False
        if v_mid >= V_TH:
            v_mid = C_IZ
            u_mid = u_mid + D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_syn
        du2 = A_IZ * (B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + half_dt * dv2
            u = u_mid + half_dt * du2
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0
        else:
            v = v + dt * dv2
            u = u + dt * du2

        if (not spike_mid) and v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_hidden_midpoint_semi_implicit(inp_spikes, W_ih, mask_ih, dt, n_steps, h_counts, h_spike_log):
    """
    Скрытый слой: полунеявный метод средней точки.
    """
    tid = cuda.grid(1)

    B = inp_spikes.shape[0]
    n_hid = W_ih.shape[1]
    n_inp = W_ih.shape[0]

    if tid >= B * n_hid:
        return

    batch_idx = tid // n_hid
    neuron_idx = tid % n_hid

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)
    half_dt = 0.5 * dt
    denom_u_half = 1.0 + half_dt * A_IZ

    for step in range(n_steps):
        for i in range(n_inp):
            if mask_ih[i, neuron_idx] > 0.5 and inp_spikes[batch_idx, step, i] > 0.5:
                I_syn += W_ih[i, neuron_idx] * SCALE_IH

        u_mid = (u + half_dt * A_IZ * B_IZ * v) / denom_u_half

        v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u_mid + I_syn)
        v_mid = v + half_dt * (0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_syn)

        spike_mid = False
        if v_mid >= V_TH:
            v_mid = C_IZ
            u_mid = u_mid + D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_syn
        du2 = A_IZ * (B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + half_dt * dv2
            u = u_mid + half_dt * du2
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0
        else:
            v = v + dt * dv2
            u = u + dt * du2

        if (not spike_mid) and v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1
            h_spike_log[batch_idx, step, neuron_idx] = 1.0

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        I_syn *= d_syn

    h_counts[batch_idx, neuron_idx] = spike_count

@cuda.jit
def kernel_output(h_spike_log, W_ho, dt, n_steps, o_counts):
    """
    Выходной слой baseline-сети.
    Для него используется единая схема интегрирования
    на основе явного Эйлера.
    """
    tid = cuda.grid(1)

    B = h_spike_log.shape[0]
    n_hid = W_ho.shape[0]
    n_out = W_ho.shape[1]

    if tid >= B * n_out:
        return

    batch_idx = tid // n_out
    neuron_idx = tid % n_out

    v = C_IZ
    u = B_IZ * C_IZ
    I_syn = 0.0
    spike_count = 0

    d_syn = math.exp(-dt / TAU_SYN)

    for step in range(n_steps):
        for j in range(n_hid):
            if h_spike_log[batch_idx, step, j] > 0.5:
                I_syn += W_ho[j, neuron_idx] * SCALE_HO

        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + I_syn
        du = A_IZ * (B_IZ * v - u)

        v = v + dt * dv
        u = u + dt * du

        if v != v or v > 500.0 or v < -500.0:
            v = C_IZ
            u = B_IZ * C_IZ

        if v >= V_TH:
            v = C_IZ
            u = u + D_IZ
            spike_count += 1

        I_syn *= d_syn

    o_counts[batch_idx, neuron_idx] = spike_count

# ============================================================
# 7. РЕЕСТР ЧИСЛЕННЫХ МЕТОДОВ
# ============================================================

KERNELS = {
    'Явный Эйлер': kernel_hidden_euler,
    'Полуявный Эйлер': kernel_hidden_semi,
    'Полунеявный Эйлер': kernel_hidden_semi_implicit,
    'Неявный Эйлер': kernel_hidden_implicit,
    'Средняя точка': kernel_hidden_midpoint,
    'Полуявная ср. точка': kernel_hidden_midpoint_semi,
    'Полунеявная ср. точка': kernel_hidden_midpoint_semi_implicit,
}

METHOD_GROUPS = {
    'Семейство Эйлера': [
        'Явный Эйлер',
        'Полуявный Эйлер',
        'Полунеявный Эйлер',
        'Неявный Эйлер',
    ],
    'Семейство средней точки': [
        'Средняя точка',
        'Полуявная ср. точка',
        'Полунеявная ср. точка',
    ],
}

colors = {
    'Явный Эйлер': '#e74c3c',
    'Полуявный Эйлер': '#3498db',
    'Полунеявный Эйлер': '#9b59b6',
    'Неявный Эйлер': '#e67e22',
    'Средняя точка': '#2ecc71',
    'Полуявная ср. точка': '#1abc9c',
    'Полунеявная ср. точка': '#16a085',
}

short_names = {
    'Явный Эйлер': 'EE',
    'Полуявный Эйлер': 'SE',
    'Полунеявный Эйлер': 'SIE',
    'Неявный Эйлер': 'IE',
    'Средняя точка': 'MP',
    'Полуявная ср. точка': 'SEMP',
    'Полунеявная ср. точка': 'SIMP',
}

# ============================================================
# 8. STDP
# ============================================================

def apply_stdp(inp_spikes, h_spike_log, W_ih, mask, dt, n_inp, n_hid):
    """
    Упрощенная реализация STDP.

    Обновление выполняется по среднему spike-train в батче.
    Это делает обучение менее шумным и позволяет использовать
    одно и то же правило как для Iris, так и для MNIST.
    """
    _, n_steps, _ = inp_spikes.shape

    d_pre = np.exp(-dt / cfg.TAU_PRE)
    d_post = np.exp(-dt / cfg.TAU_POST)

    inp_mean = np.mean(inp_spikes, axis=0)
    h_mean = np.mean(h_spike_log, axis=0)

    tr_pre = np.zeros(n_inp)
    tr_post = np.zeros(n_hid)

    for step in range(n_steps):
        tr_pre *= d_pre
        tr_post *= d_post

        pre_active = inp_mean[step] > 0.01
        post_active = h_mean[step] > 0.01

        if np.any(post_active):
            idx_h = np.where(post_active)[0]
            tr_post[idx_h] -= cfg.AM
            W_ih[:, idx_h] += (tr_pre[:, None] * (1 - W_ih[:, idx_h])) * mask[:, idx_h]

        if np.any(pre_active):
            idx_i = np.where(pre_active)[0]
            tr_pre[idx_i] += cfg.AP
            W_ih[idx_i] += (tr_post * W_ih[idx_i]) * mask[idx_i]

    np.clip(W_ih, 0.0, 0.95, out=W_ih)
    W_ih[~mask] = 0

# ============================================================
# 9. ВСПОМОГАТЕЛЬНЫЕ GPU-ФУНКЦИИ
# ============================================================

def prepare_batch_spikes(X_batch, encoder, dt_ms, n_steps):
    """
    Кодирует batch объектов в частоты и затем генерирует spike-train.
    """
    rates = encoder.encode(X_batch)
    inp_spikes = generate_spikes(rates, dt_ms, n_steps)
    return inp_spikes

def run_hidden_layer(method_name, inp_spikes, W_ih, mask_float, n_hid, dt_ms, n_steps):
    """
    Запускает скрытый слой на GPU и возвращает:
    - h_counts: число спайков скрытых нейронов;
    - h_log: полный журнал спайков скрытого слоя.
    """
    threads_per_block = 256
    batch_size = inp_spikes.shape[0]

    d_inp = cuda.to_device(inp_spikes)
    d_W = cuda.to_device(W_ih.astype(np.float64))
    d_m = cuda.to_device(mask_float)

    d_hc = cuda.device_array((batch_size, n_hid), dtype=np.float64)
    d_hl = cuda.to_device(np.zeros((batch_size, n_steps, n_hid), dtype=np.float64))

    blocks = (batch_size * n_hid + threads_per_block - 1) // threads_per_block
    KERNELS[method_name][blocks, threads_per_block](
        d_inp, d_W, d_m, dt_ms, n_steps, d_hc, d_hl
    )
    cuda.synchronize()

    return d_hc.copy_to_host(), d_hl.copy_to_host()

def run_output_layer(h_log, W_ho, n_out, dt_ms, n_steps):
    """
    Запускает выходной слой на GPU и возвращает число спайков выходных нейронов.
    """
    threads_per_block = 256
    batch_size = h_log.shape[0]
    n_hid = W_ho.shape[0]

    d_hl = cuda.to_device(h_log.astype(np.float64))
    d_Who = cuda.to_device(W_ho.astype(np.float64))
    d_oc = cuda.device_array((batch_size, n_out), dtype=np.float64)

    blocks = (batch_size * n_out + threads_per_block - 1) // threads_per_block
    kernel_output[blocks, threads_per_block](d_hl, d_Who, dt_ms, n_steps, d_oc)
    cuda.synchronize()

    return d_oc.copy_to_host()

def predict_from_output_counts(output_counts: np.ndarray) -> np.ndarray:
    """
    Преобразует counts выходных нейронов в предсказанные классы.
    Если спайков нет вообще, возвращается -1.
    """
    preds = []
    for counts in output_counts:
        pred = int(np.argmax(counts)) if np.sum(counts) > 0 else -1
        preds.append(pred)
    return np.array(preds, dtype=np.int32)

# ============================================================
# 10. ОДИН ПРОГОН BASELINE-ЭКСПЕРИМЕНТА
# ============================================================

def run_experiment(method_name, dt_ms,
                   X_train, y_train, X_test, y_test,
                   encoder, n_hid, n_out, conn_p,
                   n_stdp_ep, n_sup_ep, batch_size,
                   seed=42, return_model=False):
    """
    Выполняет один полный прогон baseline-эксперимента:

    1. Инициализирует веса сети.
    2. Выполняет предварительное обучение скрытого слоя по STDP.
    3. Обучает выходной слой по меткам классов.
    4. Оценивает качество на тестовой выборке.

    Параметр return_model=True используется, если после обучения
    нужно визуализировать динамику нейронов или границы решений.
    """
    np.random.seed(seed)

    n_inp = encoder.n_input
    n_steps = max(1, int(cfg.T_SIM / dt_ms))

    # Разреженная матрица входных связей
    mask = np.random.rand(n_inp, n_hid) < conn_p
    mask_float = mask.astype(np.float64)

    # Инициализация весов
    W_ih = np.where(mask, np.random.rand(n_inp, n_hid) * 0.4 + 0.3, 0.0)
    W_ho = np.random.rand(n_hid, n_out) * 0.3 + 0.2

    start_time = time.time()

    # --------------------------------------------------------
    # ЭТАП 1. Предобучение скрытого слоя по STDP
    # --------------------------------------------------------
    for epoch in range(n_stdp_ep):
        perm = np.random.permutation(len(X_train))

        for start in range(0, len(perm), batch_size):
            batch_idx = perm[start:start + batch_size]

            inp_spikes = prepare_batch_spikes(X_train[batch_idx], encoder, dt_ms, n_steps)
            h_counts, h_log = run_hidden_layer(
                method_name, inp_spikes, W_ih, mask_float, n_hid, dt_ms, n_steps
            )

            apply_stdp(inp_spikes, h_log, W_ih, mask, dt_ms, n_inp, n_hid)

    # --------------------------------------------------------
    # ЭТАП 2. Обучение выходного слоя
    # --------------------------------------------------------
    train_accuracies = []

    for epoch in range(n_sup_ep):
        correct = 0

        # Плавное уменьшение learning rate по эпохам
        lr = cfg.LR_INIT * max(0.3, 1.0 - 0.5 * epoch / n_sup_ep)

        perm = np.random.permutation(len(X_train))

        for start in range(0, len(perm), batch_size):
            batch_idx = perm[start:start + batch_size]
            batch_labels = y_train[batch_idx]

            inp_spikes = prepare_batch_spikes(X_train[batch_idx], encoder, dt_ms, n_steps)
            h_counts, h_log = run_hidden_layer(
                method_name, inp_spikes, W_ih, mask_float, n_hid, dt_ms, n_steps
            )
            o_counts = run_output_layer(h_log, W_ho, n_out, dt_ms, n_steps)

            # STDP продолжается и на supervised-этапе
            apply_stdp(inp_spikes, h_log, W_ih, mask, dt_ms, n_inp, n_hid)

            # Обновление выходного слоя
            for b in range(len(batch_idx)):
                label = batch_labels[b]
                hs = h_counts[b]
                os_ = o_counts[b]

                pred = int(np.argmax(os_)) if np.sum(os_) > 0 else -1
                if pred == label:
                    correct += 1

                if np.sum(hs) > 0:
                    h_act = hs / (np.max(hs) + 1e-8)

                    target = np.zeros(n_out)
                    target[label] = 1.0

                    if np.sum(os_) > 0:
                        actual = os_ / np.sum(os_)
                    else:
                        actual = np.ones(n_out) / n_out

                    W_ho += lr * np.outer(h_act, target - actual)

            np.clip(W_ho, 0.01, 3.0, out=W_ho)

        train_accuracies.append(correct / len(X_train))

    train_time = time.time() - start_time

    # --------------------------------------------------------
    # ЭТАП 3. Оценка на тесте
    # --------------------------------------------------------
    correct = 0
    total_h = 0.0
    total_o = 0.0

    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        X_batch = X_test[start:end]
        y_batch = y_test[start:end]

        inp_spikes = prepare_batch_spikes(X_batch, encoder, dt_ms, n_steps)
        h_counts, h_log = run_hidden_layer(
            method_name, inp_spikes, W_ih, mask_float, n_hid, dt_ms, n_steps
        )
        o_counts = run_output_layer(h_log, W_ho, n_out, dt_ms, n_steps)

        preds = predict_from_output_counts(o_counts)

        correct += np.sum(preds == y_batch)
        total_h += np.sum(h_counts)
        total_o += np.sum(o_counts)

    result = {
        'method': method_name,
        'dt': dt_ms,
        'test_accuracy': correct / len(X_test),
        'train_accuracies': train_accuracies,
        'final_train_accuracy': train_accuracies[-1],
        'train_time': train_time,
        'avg_hidden_spikes': total_h / len(X_test),
        'avg_output_spikes': total_o / len(X_test),
    }

    if return_model:
        result['_W_ih'] = W_ih
        result['_W_ho'] = W_ho
        result['_mask'] = mask

    return result

# ============================================================
# 11. УСРЕДНЕНИЕ ПО НЕСКОЛЬКИМ ПРОГОНАМ
# ============================================================

def run_experiment_averaged(method_name, dt_ms,
                            X_train, y_train, X_test, y_test,
                            encoder, n_hid, n_out, conn_p,
                            n_stdp_ep, n_sup_ep, batch_size,
                            n_runs=5, base_seed=42):
    """
    Запускает один и тот же эксперимент несколько раз с разными seed,
    затем усредняет метрики.

    Это нужно, потому что:
    - веса и маска связей инициализируются случайно;
    - входные spike-train генерируются случайно;
    - качество одной конкретной реализации может быть нестабильным.
    """
    all_test = []
    all_train = []
    all_times = []
    all_h_spikes = []
    all_o_spikes = []
    all_curves = []

    for run in range(n_runs):
        # Лучше использовать контролируемую серию seed, а не чисто случайные значения
        seed = base_seed + run * 1000

        res = run_experiment(
            method_name=method_name,
            dt_ms=dt_ms,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            encoder=encoder,
            n_hid=n_hid,
            n_out=n_out,
            conn_p=conn_p,
            n_stdp_ep=n_stdp_ep,
            n_sup_ep=n_sup_ep,
            batch_size=batch_size,
            seed=seed
        )

        all_test.append(res['test_accuracy'])
        all_train.append(res['final_train_accuracy'])
        all_times.append(res['train_time'])
        all_h_spikes.append(res['avg_hidden_spikes'])
        all_o_spikes.append(res['avg_output_spikes'])
        all_curves.append(res['train_accuracies'])

    max_len = max(len(curve) for curve in all_curves)
    padded = [curve + [curve[-1]] * (max_len - len(curve)) for curve in all_curves]

    return {
        'method': method_name,
        'dt': dt_ms,
        'test_accuracy': float(np.mean(all_test)),
        'test_accuracy_std': float(np.std(all_test)),
        'test_accuracy_all': [float(x) for x in all_test],
        'final_train_accuracy': float(np.mean(all_train)),
        'final_train_accuracy_std': float(np.std(all_train)),
        'train_accuracies': np.mean(padded, axis=0).tolist(),
        'train_accuracies_std': np.std(padded, axis=0).tolist(),
        'train_time': float(np.mean(all_times)),
        'avg_hidden_spikes': float(np.mean(all_h_spikes)),
        'avg_output_spikes': float(np.mean(all_o_spikes)),
        'n_runs': len(all_test),
    }
# ============================================================
# 12. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ============================================================

def get_result(results, method, dt):
    """Возвращает результат по методу и dt."""
    return next((r for r in results if r['method'] == method and r['dt'] == dt), None)

def plot_all(results, dataset_name, dt_values, methods, n_runs=None):
    """Строит все графики по результатам (из файла или из памяти)."""
    if n_runs is None:
        n_runs = results[0].get('n_runs', 1)

    # --- 1. Точность по каждому dt ---
    n_dt = len(dt_values)
    fig, axes = plt.subplots(1, n_dt, figsize=(5 * n_dt, 6), sharey=True)
    if n_dt == 1:
        axes = [axes]

    for ax_idx, dt_val in enumerate(dt_values):
        ax = axes[ax_idx]
        names = []
        accs = []
        stds = []
        cols = []

        for m in methods:
            r = get_result(results, m, dt_val)
            if r:
                names.append(short_names[m])
                accs.append(r['test_accuracy'])
                stds.append(r.get('test_accuracy_std', 0))
                cols.append(colors[m])

        bars = ax.bar(range(len(names)), accs, yerr=stds, capsize=3,
                      color=cols, edgecolor='black', linewidth=0.5)

        for bar, acc, std in zip(bars, accs, stds):
            y_pos = bar.get_height() + std + 0.01 if std > 0 else bar.get_height() + 0.01
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f'{acc:.2f}',
                    ha='center', fontsize=7, fontweight='bold')

        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
        ax.set_title(f'dt = {dt_val} мс', fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.grid(True, axis='y', alpha=0.3)

        if ax_idx == 0:
            ax.set_ylabel('Точность на тесте', fontsize=12)

    plt.suptitle(f'Точность ({n_runs} прогонов) – {dataset_name.upper()}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'fig_accuracy_by_dt_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.show()

    # --- 2. По группам ---
    n_groups = len(METHOD_GROUPS)
    fig, axes = plt.subplots(1, n_groups, figsize=(8 * n_groups, 6), sharey=True)
    if n_groups == 1:
        axes = [axes]

    for g_idx, (group_name, group_methods) in enumerate(METHOD_GROUPS.items()):
        ax = axes[g_idx]
        x = np.arange(len(dt_values))
        gm = [m for m in group_methods if m in methods]
        width = 0.8 / max(len(gm), 1)

        for m_idx, method in enumerate(gm):
            accs = []
            stds = []
            for d in dt_values:
                r = get_result(results, method, d)
                accs.append(r['test_accuracy'] if r else 0)
                stds.append(r.get('test_accuracy_std', 0) if r else 0)

            offset = (m_idx - len(gm) / 2 + 0.5) * width
            ax.bar(x + offset, accs, width, yerr=stds, capsize=2,
                   color=colors[method], label=short_names[method],
                   edgecolor='black', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([f'{d}' for d in dt_values])
        ax.set_xlabel('dt (мс)', fontsize=11)
        ax.set_title(group_name, fontsize=13)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(True, axis='y', alpha=0.3)

        if g_idx == 0:
            ax.set_ylabel('Точность на тесте', fontsize=12)

    plt.suptitle(f'По семействам ({n_runs} прогонов) – {dataset_name.upper()}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'fig_accuracy_groups_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.show()

    # --- 3. Время обучения (логарифмическая шкала) ---
    fig, axes = plt.subplots(1, n_groups, figsize=(7 * n_groups, 5), sharey=True)
    if n_groups == 1:
        axes = [axes]

    for g_idx, (group_name, group_methods) in enumerate(METHOD_GROUPS.items()):
        ax = axes[g_idx]
        gm = [m for m in group_methods if m in methods]

        for method in gm:
            times = [get_result(results, method, d)['train_time'] if get_result(results, method, d) else 0
                     for d in dt_values]
            ax.plot(dt_values, times, 'o-', color=colors[method], label=short_names[method],
                    linewidth=2, markersize=8)

        ax.set_xlabel('dt (мс)', fontsize=12)
        ax.set_title(group_name, fontsize=13)
        ax.legend(fontsize=10)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, which='both')

        if g_idx == 0:
            ax.set_ylabel('Время обучения (с, лог.)', fontsize=12)

    plt.suptitle(f'Вычислительная стоимость – {dataset_name.upper()}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'fig_time_groups_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.show()

    # --- 4. Кривые обучения с полосой std ---
    for group_name, group_methods in METHOD_GROUPS.items():
        gm = [m for m in group_methods if m in methods]
        if not gm:
            continue

        fig, axes = plt.subplots(1, len(gm), figsize=(4.5 * len(gm), 4), sharey=True)
        if len(gm) == 1:
            axes = [axes]

        for i, method in enumerate(gm):
            best_dt = max(dt_values, key=lambda d: (
                get_result(results, method, d)['test_accuracy'] if get_result(results, method, d) else 0))
            res = get_result(results, method, best_dt)
            ax = axes[i]

            if res and res.get('train_accuracies'):
                epochs = range(1, len(res['train_accuracies']) + 1)
                mean = np.array(res['train_accuracies'])
                std = np.array(res.get('train_accuracies_std', [0] * len(mean)))

                ax.plot(epochs, mean, color=colors[method], linewidth=1.5)
                if np.any(std > 0):
                    ax.fill_between(epochs, mean - std, np.minimum(mean + std, 1.0),
                                     color=colors[method], alpha=0.2)

                test_str = f'{res["test_accuracy"]:.2f}'
                if res.get('test_accuracy_std', 0) > 0:
                    test_str += f' ±{res["test_accuracy_std"]:.2f}'

                ax.set_title(f'{short_names[method]}\ndt={best_dt}мс, test={test_str}',
                             fontsize=9)
                ax.set_xlabel('Эпоха', fontsize=10)
                if i == 0:
                    ax.set_ylabel('Точность', fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 1.0)

        plt.suptitle(f'{group_name} – кривые обучения', fontsize=13, y=1.02)
        plt.tight_layout()
        safe = group_name.replace(' ', '_').replace('.', '')
        plt.savefig(f'fig_curves_{safe}_{dataset_name}.png', dpi=150, bbox_inches='tight')
        plt.show()

    # --- 5. Тепловая карта (диапазон 0.6–1.0) ---
    active_methods = [m for m in methods if any(get_result(results, m, d) for d in dt_values)]
    fig, ax = plt.subplots(figsize=(len(dt_values) + 4, len(active_methods) * 0.7 + 2))

    heatmap_data = np.zeros((len(active_methods), len(dt_values)))
    for i, method in enumerate(active_methods):
        for j, dt_val in enumerate(dt_values):
            r = get_result(results, method, dt_val)
            heatmap_data[i, j] = r['test_accuracy'] if r else np.nan

    im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0.6, vmax=1.0)

    for i in range(len(active_methods)):
        for j in range(len(dt_values)):
            r = get_result(results, active_methods[i], dt_values[j])
            if r:
                mean = r['test_accuracy']
                std = r.get('test_accuracy_std', 0)
                text_color = 'white' if mean < 0.7 else 'black'
                label = f'{mean:.2f}\n±{std:.2f}' if std > 0 else f'{mean:.2f}'
                ax.text(j, i, label, ha='center', va='center',
                        fontsize=8, fontweight='bold', color=text_color)

    ax.set_xticks(range(len(dt_values)))
    ax.set_xticklabels([f'{d}' for d in dt_values])
    ax.set_yticks(range(len(active_methods)))
    ax.set_yticklabels([short_names[m] for m in active_methods])
    ax.set_xlabel('dt (мс)', fontsize=12)
    ax.set_ylabel('Метод', fontsize=12)
    ax.set_title(f'Тепловая карта точности (0.6–1.0) – {dataset_name.upper()}', fontsize=14)

    # Разделитель между семействами
    euler_count = len([m for m in METHOD_GROUPS.get('Семейство Эйлера', []) if m in active_methods])
    if euler_count > 0 and euler_count < len(active_methods):
        ax.axhline(y=euler_count - 0.5, color='white', linewidth=3)

    plt.colorbar(im, ax=ax, label='Точность')
    plt.tight_layout()
    plt.savefig(f'fig_heatmap_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_neuron_dynamics(method_name, dt_ms, encoder, W_ih, mask, X_data, y_data, n_hid, n_classes, top_k=3):
    """
    Визуализирует динамику top_k самых активных скрытых нейронов для одного образца каждого класса.
    """
    n_inp = W_ih.shape[0]
    n_steps = max(1, int(cfg.T_SIM / dt_ms))
    d_syn_val = np.exp(-dt_ms / cfg.TAU_SYN)

    fig, axes = plt.subplots(n_classes, top_k, figsize=(5 * top_k, 3 * n_classes), sharex=True)
    if n_classes == 1:
        axes = axes[np.newaxis, :]
    if top_k == 1:
        axes = axes[:, np.newaxis]

    for cls in range(n_classes):
        cls_idx = np.where(y_data == cls)[0]
        if len(cls_idx) == 0:
            continue

        sample = X_data[cls_idx[0]]
        rates = encoder.encode(sample.reshape(1, -1))
        inp_spikes = generate_spikes(rates, dt_ms, n_steps)

        spike_counts = np.zeros(n_hid)
        all_v = np.zeros((n_hid, n_steps))

        for nrn in range(n_hid):
            v = cfg.C_IZ
            u = cfg.B_IZ * cfg.C_IZ
            I_syn = 0.0

            for step in range(n_steps):
                for i in range(n_inp):
                    if mask[i, nrn] and inp_spikes[0, step, i] > 0.5:
                        I_syn += W_ih[i, nrn] * cfg.SCALE_IH

                dv = 0.04 * v * v + 5.0 * v + 140.0 - u + I_syn
                du = cfg.A_IZ * (cfg.B_IZ * v - u)

                v = v + dt_ms * dv
                u = u + dt_ms * du

                if v >= cfg.V_TH:
                    v = cfg.C_IZ
                    u = u + cfg.D_IZ
                    spike_counts[nrn] += 1

                all_v[nrn, step] = v
                I_syn *= d_syn_val

        top_neurons = np.argsort(spike_counts)[-top_k:][::-1]
        t = np.arange(n_steps) * dt_ms

        for k, nrn_idx in enumerate(top_neurons):
            ax = axes[cls, k]
            ax.plot(t, all_v[nrn_idx], color=colors.get(method_name, '#333'), linewidth=0.6)
            ax.axhline(y=cfg.V_TH, color='red', linestyle='--', alpha=0.3, linewidth=0.5)
            ax.set_ylim(-80, 40)

            if cls == 0:
                ax.set_title(f'Нейрон #{nrn_idx}\n({int(spike_counts[nrn_idx])} сп.)', fontsize=9)
            else:
                ax.set_title(f'#{nrn_idx} ({int(spike_counts[nrn_idx])} сп.)', fontsize=9)

            if k == 0:
                ax.set_ylabel(f'Класс {cls}\nv (мВ)', fontsize=9)
            if cls == n_classes - 1:
                ax.set_xlabel('t (мс)', fontsize=9)

            ax.grid(True, alpha=0.2)

    plt.suptitle(f'{method_name}, dt={dt_ms}мс – top-{top_k} активных нейронов по классам',
                 fontsize=13, y=1.01)
    plt.tight_layout()
    safe = method_name.replace(' ', '_').replace('.', '')
    plt.savefig(f'fig_dynamics_{safe}_{dt_ms}_{cfg.DATASET}.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_decision_scatter(method_name, dt_ms, encoder, W_ih, W_ho, mask, X_data, y_data,
                          n_hid, n_out, feat_x=0, feat_y=1, grid_resolution=30):
    """
    Scatter plot по двум признакам с вероятностными областями решений.
    Работает для Iris (4 признака). feat_x, feat_y – индексы признаков.
    """
    n_inp = W_ih.shape[0]
    n_steps = max(1, int(cfg.T_SIM / dt_ms))
    mask_float = mask.astype(np.float64)
    threads_per_block = 256

    feat_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
    class_names = ['setosa', 'versicolor', 'virginica']
    class_colors = ['#e74c3c', '#3498db', '#2ecc71']

    # Создаем сетку по двум выбранным признакам
    x_min, x_max = X_data[:, feat_x].min() - 0.1, X_data[:, feat_x].max() + 0.1
    y_min, y_max = X_data[:, feat_y].min() - 0.1, X_data[:, feat_y].max() + 0.1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_resolution),
        np.linspace(y_min, y_max, grid_resolution)
    )

    grid_points = np.zeros((grid_resolution * grid_resolution, X_data.shape[1]))
    # Остальные признаки – среднее
    for f in range(X_data.shape[1]):
        grid_points[:, f] = np.mean(X_data[:, f])
    grid_points[:, feat_x] = xx.ravel()
    grid_points[:, feat_y] = yy.ravel()

    # Предсказания для каждой точки сетки (усреднение по 3 прогона спайков)
    n_avg = 3
    all_preds = np.zeros((len(grid_points), n_out))

    for avg_run in range(n_avg):
        for bs in range(0, len(grid_points), 32):
            be = min(bs + 32, len(grid_points))
            batch = grid_points[bs:be]

            rates = encoder.encode(batch)
            inp_spikes = generate_spikes(rates, dt_ms, n_steps)

            d_inp = cuda.to_device(inp_spikes)
            d_W = cuda.to_device(W_ih.astype(np.float64))
            d_m = cuda.to_device(mask_float)
            d_Who = cuda.to_device(W_ho.astype(np.float64))

            bsz = be - bs
            d_hc = cuda.device_array((bsz, n_hid), dtype=np.float64)
            d_hl = cuda.to_device(np.zeros((bsz, n_steps, n_hid), dtype=np.float64))
            d_oc = cuda.device_array((bsz, n_out), dtype=np.float64)

            blk = (bsz * n_hid + threads_per_block - 1) // threads_per_block
            KERNELS[method_name][blk, threads_per_block](d_inp, d_W, d_m, dt_ms, n_steps, d_hc, d_hl)
            cuda.synchronize()

            blk_o = (bsz * n_out + threads_per_block - 1) // threads_per_block
            kernel_output[blk_o, threads_per_block](d_hl, d_Who, dt_ms, n_steps, d_oc)
            cuda.synchronize()

            all_preds[bs:be] += d_oc.copy_to_host()

    all_preds /= n_avg

    # Нормализуем в вероятности
    row_sums = all_preds.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    probs = all_preds / row_sums
    pred_classes = np.argmax(probs, axis=1)
    pred_grid = pred_classes.reshape(xx.shape)
    confidence = np.max(probs, axis=1).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Области решений
    from matplotlib.colors import ListedColormap
    cmap_bg = ListedColormap([c + '30' for c in class_colors[:n_out]])
    ax.contourf(xx, yy, pred_grid, levels=np.arange(-0.5, n_out), cmap=cmap_bg, alpha=0.4)
    ax.contour(xx, yy, pred_grid, levels=np.arange(0.5, n_out), colors='gray', linewidths=1, alpha=0.5)

    # Контуры уверенности
    cs = ax.contour(xx, yy, confidence, levels=[0.5, 0.7, 0.9],
                    colors='gray', linestyles=':', linewidths=0.8, alpha=0.5)
    ax.clabel(cs, fmt='%.1f', fontsize=7)

    # Точки данных
    for cls in range(n_out):
        mask_cls = y_data == cls
        ax.scatter(X_data[mask_cls, feat_x], X_data[mask_cls, feat_y],
                   c=class_colors[cls],
                   label=class_names[cls] if cls < len(class_names) else f'Класс {cls}',
                   edgecolors='black', linewidth=0.5, s=60, zorder=3)

    ax.set_xlabel(feat_names[feat_x] if feat_x < len(feat_names) else f'Признак {feat_x}', fontsize=12)
    ax.set_ylabel(feat_names[feat_y] if feat_y < len(feat_names) else f'Признак {feat_y}', fontsize=12)
    ax.set_title(f'{method_name}, dt={dt_ms}мс – области решений', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    safe = method_name.replace(' ', '_').replace('.', '')
    plt.savefig(f'fig_scatter_{safe}_{dt_ms}_{feat_x}v{feat_y}_{cfg.DATASET}.png',
                dpi=150, bbox_inches='tight')
    plt.show()

def print_table(results, dt_values, methods):
    """Печатает сводную таблицу."""
    print("\n" + "=" * 135)
    print(f"{'Метод':<28} {'dt':<8} {'Тест':>14} {'Обуч.':>14} "
          f"{'Время':>8} {'H-сп.':>10} {'O-сп.':>10} {'Прогонов':>8}")
    print("-" * 135)

    for group_name, group_methods in METHOD_GROUPS.items():
        gm = [m for m in group_methods if m in methods]
        if not gm:
            continue

        print(f"\n ── {group_name} ──")
        for m in gm:
            for d in dt_values:
                r = get_result(results, m, d)
                if r:
                    t_std = r.get('test_accuracy_std', 0)
                    tr_std = r.get('final_train_accuracy_std', 0)
                    t_str = f"{r['test_accuracy']:.3f}±{t_std:.3f}"
                    tr_str = f"{r['final_train_accuracy']:.3f}±{tr_std:.3f}"

                    print(f" {r['method']:<26} {r['dt']:<8.3f} {t_str:>14} "
                          f"{tr_str:>14} {r['train_time']:>8.1f} "
                          f"{r['avg_hidden_spikes']:>10.0f} {r['avg_output_spikes']:>10.0f} "
                          f"{r.get('n_runs', 1):>8}")

    print("\n" + "=" * 135)

# ============================================================
# MAIN: BASELINE-СТЕНД
# ============================================================

def get_baseline_setup(dataset_name):
    """
    Возвращает все параметры baseline-стенда, зависящие от датасета:
    - данные;
    - тип энкодера;
    - размеры сети;
    - число эпох;
    - размер батча;
    - список значений dt.
    """
    old_dataset = cfg.DATASET
    cfg.DATASET = dataset_name

    X_train, X_test, y_train, y_test, n_features, n_classes, encoding_type = load_dataset(cfg.DATASET)

    if encoding_type == 'gaussian':
        encoder = GaussianEncoder(n_features, cfg.N_PER_FEAT_IRIS, cfg.MAX_RATE)
        n_hid = cfg.N_HID
        conn_p = cfg.CONN_P
        n_stdp_ep = cfg.N_STDP_EP
        n_sup_ep = cfg.N_SUP_EP
        batch_size = cfg.BATCH_SIZE
        dt_values = [0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
    else:
        encoder = PoissonEncoder(n_features, cfg.MAX_RATE)
        n_hid = cfg.N_HID_MNIST
        conn_p = cfg.CONN_P_MNIST
        n_stdp_ep = cfg.N_STDP_EP_MNIST
        n_sup_ep = cfg.N_SUP_EP_MNIST
        batch_size = cfg.BATCH_SIZE_MNIST
        dt_values = [0.025, 0.1, 0.25, 0.5]

    cfg.DATASET = old_dataset

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'encoder': encoder,
        'n_hid': n_hid,
        'n_out': n_classes,
        'conn_p': conn_p,
        'n_stdp_ep': n_stdp_ep,
        'n_sup_ep': n_sup_ep,
        'batch_size': batch_size,
        'dt_values': dt_values,
        'encoding_type': encoding_type,
        'n_features': n_features,
        'n_classes': n_classes,
    }

def warmup_gpu():
    """
    Прогрев GPU перед основной серией экспериментов.
    Это уменьшает влияние первого запуска ядра на измерение времени.
    """
    print("\nПрогрев GPU...")
    dummy_rates = np.ones((4, 8), dtype=np.float64) * 20.0
    _ = generate_spikes(dummy_rates, 0.5, 10)
    cuda.synchronize()
    print("GPU готов.\n")

def main_baseline(dataset='iris',
                  run_visualization=True,
                  run_extra_visuals=True):
    """
    Главная функция запуска baseline-стенда.

    Параметры:
    ----------
    dataset : str
        'iris' или 'mnist'
    run_visualization : bool
        строить ли основные графики plot_all(...)
    run_extra_visuals : bool
        строить ли дополнительные графики динамики/областей решений
    """
    print("=" * 80)
    print(f"Запуск baseline-стенда | dataset={dataset}")
    print("=" * 80)

    # Переключаем датасет в конфиге для корректных подписей и имен файлов
    cfg.DATASET = dataset
    print_experiment_header(cfg)

    setup = get_baseline_setup(dataset)

    X_train = setup['X_train']
    X_test = setup['X_test']
    y_train = setup['y_train']
    y_test = setup['y_test']
    encoder = setup['encoder']
    n_hid = setup['n_hid']
    n_out = setup['n_out']
    conn_p = setup['conn_p']
    n_stdp_ep = setup['n_stdp_ep']
    n_sup_ep = setup['n_sup_ep']
    batch_size = setup['batch_size']
    dt_values = setup['dt_values']
    n_classes = setup['n_classes']

    methods = list(KERNELS.keys())

    print(f"  Входных нейронов: {encoder.n_input}")
    print(f"  Скрытых нейронов: {n_hid}")
    print(f"  Выходных нейронов: {n_out}")
    print(f"  Кодирование: {setup['encoding_type']}")
    print(f"  Методов: {len(methods)}")
    print(f"  dt values: {dt_values}")

    warmup_gpu()

    results = []
    total_experiments = len(methods) * len(dt_values)

    experiment_list = [(m, d) for m in methods for d in dt_values]

    for exp_num, (method, dt_val) in enumerate(experiment_list, start=1):
        print(f"\n[{exp_num}/{total_experiments}] {method}, dt = {dt_val} мс ({cfg.N_RUNS} прогонов)")

        res = run_experiment_averaged(
            method_name=method,
            dt_ms=dt_val,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            encoder=encoder,
            n_hid=n_hid,
            n_out=n_out,
            conn_p=conn_p,
            n_stdp_ep=n_stdp_ep,
            n_sup_ep=n_sup_ep,
            batch_size=batch_size,
            n_runs=cfg.N_RUNS,
            base_seed=cfg.SEED
        )

        results.append(res)

        print(f"  ✓ Тест: {res['test_accuracy']:.3f} ± {res['test_accuracy_std']:.3f}")
        print(f"  ✓ Обучение: {res['final_train_accuracy']:.3f} ± {res['final_train_accuracy_std']:.3f}")
        print(f"  ✓ Время: {res['train_time']:.1f} с")

    # Сохраняем результаты
    results_file = save_results(results, cfg)

    # Основная визуализация
    if run_visualization:
        plot_all(results, cfg.DATASET, dt_values, methods, cfg.N_RUNS)

    print_table(results, dt_values, methods)

    # Дополнительные визуализации – только для лучшей модели
    if run_extra_visuals and len(results) > 0:
        best_res = max(results, key=lambda r: r['test_accuracy'])
        best_method = best_res['method']
        best_dt = best_res['dt']

        print(f"\nОбучение лучшей модели для дополнительной визуализации:")
        print(f"  Метод: {best_method}")
        print(f"  dt: {best_dt}")

        model_res = run_experiment(
            method_name=best_method,
            dt_ms=best_dt,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            encoder=encoder,
            n_hid=n_hid,
            n_out=n_out,
            conn_p=conn_p,
            n_stdp_ep=n_stdp_ep,
            n_sup_ep=n_sup_ep,
            batch_size=batch_size,
            seed=cfg.SEED,
            return_model=True
        )

        print(f"  Точность модели: {model_res['test_accuracy']:.3f}")

        # Визуализация динамики нейронов
        plot_neuron_dynamics(
            best_method,
            best_dt,
            encoder,
            model_res['_W_ih'],
            model_res['_mask'],
            X_test,
            y_test,
            n_hid,
            n_classes,
            top_k=3
        )

        # Для Iris дополнительно рисуем области решений по парам признаков
        if dataset == 'iris':
            full_X = np.vstack([X_train, X_test])
            full_y = np.concatenate([y_train, y_test])

            plot_decision_scatter(
                best_method,
                best_dt,
                encoder,
                model_res['_W_ih'],
                model_res['_W_ho'],
                model_res['_mask'],
                full_X,
                full_y,
                n_hid,
                n_out,
                feat_x=2,
                feat_y=3,
                grid_resolution=40
            )

            plot_decision_scatter(
                best_method,
                best_dt,
                encoder,
                model_res['_W_ih'],
                model_res['_W_ho'],
                model_res['_mask'],
                full_X,
                full_y,
                n_hid,
                n_out,
                feat_x=0,
                feat_y=1,
                grid_resolution=40
            )

    print(f"\n✓ Все baseline-эксперименты завершены")
    print(f"✓ Результаты сохранены: {results_file}")

    return results, results_file

# 2. Резервуар

# ============================================================
# Импорт библиотек
# ============================================================
import os
import json
import time
import math
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# ============================================================
# 1. КОНФИГУРАЦИЯ
# ============================================================

@dataclass
class ReservoirConfig:
    """
    Конфигурация reservoir-стенда.

    Reservoir-архитектура отличается от baseline:
    - скрытый слой не обучается STDP;
    - резервуар фиксируется случайно;
    - признаки извлекаются из спайковой активности резервуара;
    - обучается внешний readout-классификатор.
    """
    DATASET: str = 'iris'
    N_RUNS: int = 3

    DT_VALUES_IRIS: tuple = (0.1, 0.2, 0.5)
    DT_VALUES_MNIST: tuple = (0.5, 1.0)

    MNIST_TRAIN_SUBSET: int = 3000
    MNIST_TEST_SUBSET: int = 1000

    N_RES_IRIS: int = 150
    N_RES_MNIST: int = 800

    INPUT_DENSITY: float = 0.2
    REC_DENSITY: float = 0.08
    EXC_RATIO: float = 0.8

    INPUT_SCALE: float = 10.0
    REC_SCALE: float = 4.0
    BIAS_CURRENT: float = 2.0

    TAU_SYN_RES: float = 8.0

    T_SIM_IRIS: float = 100.0
    T_SIM_MNIST: float = 100.0

    BATCH_SIZE_IRIS: int = 32
    BATCH_SIZE_MNIST: int = 64

    READOUT: str = 'ridge'  # 'logreg' | 'ridge' | 'linear_svm' | 'rbf_svm'

    USE_FEATURE_SELECTION: bool = True
    SELECT_K_IRIS: int = 40
    SELECT_K_MNIST: int = 400

    ENCODE_REPEATS_TRAIN: int = 1
    ENCODE_REPEATS_TEST: int = 1

    BASE_SEED: int = 42
    RESULTS_DIR: str = 'results_reservoir'
    FIGURES_DIR: str = 'figures_reservoir'

res_cfg = ReservoirConfig()
os.makedirs(res_cfg.RESULTS_DIR, exist_ok=True)
os.makedirs(res_cfg.FIGURES_DIR, exist_ok=True)

# ============================================================
# 2. МЕТАДАННЫЕ МЕТОДОВ
# ============================================================

RES_METHOD_GROUPS = {
    'Семейство Эйлера': [
        'Явный Эйлер',
        'Полуявный Эйлер',
        'Полунеявный Эйлер',
        'Неявный Эйлер',
    ],
    'Семейство средней точки': [
        'Средняя точка',
        'Полуявная ср. точка',
        'Полунеявная ср. точка',
    ],
}

RES_COLORS = {
    'Явный Эйлер': '#e74c3c',
    'Полуявный Эйлер': '#3498db',
    'Полунеявный Эйлер': '#9b59b6',
    'Неявный Эйлер': '#e67e22',
    'Средняя точка': '#2ecc71',
    'Полуявная ср. точка': '#1abc9c',
    'Полунеявная ср. точка': '#16a085',
}

RES_SHORT_NAMES = {
    'Явный Эйлер': 'EE',
    'Полуявный Эйлер': 'SE',
    'Полунеявный Эйлер': 'SIE',
    'Неявный Эйлер': 'IE',
    'Средняя точка': 'MP',
    'Полуявная ср. точка': 'SEMP',
    'Полунеявная ср. точка': 'SIMP',
}

# ============================================================
# 3. ЗАГРУЗКА ДАННЫХ
# ============================================================

def load_dataset_for_reservoir(dataset_name):
    """
    Загружает данные через уже существующий load_dataset(...).
    Для MNIST дополнительно применяет подвыборку, заданную в res_cfg.
    """
    old_dataset = cfg.DATASET
    cfg.DATASET = dataset_name
    data = load_dataset(dataset_name)
    cfg.DATASET = old_dataset

    X_train, X_test, y_train, y_test, n_features, n_classes, encoding_type = data

    if dataset_name == 'mnist':
        rng = np.random.RandomState(res_cfg.BASE_SEED)

        if res_cfg.MNIST_TRAIN_SUBSET is not None and res_cfg.MNIST_TRAIN_SUBSET < len(X_train):
            idx = rng.permutation(len(X_train))[:res_cfg.MNIST_TRAIN_SUBSET]
            X_train = X_train[idx]
            y_train = y_train[idx]

        if res_cfg.MNIST_TEST_SUBSET is not None and res_cfg.MNIST_TEST_SUBSET < len(X_test):
            idx = rng.permutation(len(X_test))[:res_cfg.MNIST_TEST_SUBSET]
            X_test = X_test[idx]
            y_test = y_test[idx]

    return X_train, X_test, y_train, y_test, n_features, n_classes, encoding_type

def get_reservoir_setup(dataset_name):
    """
    Возвращает набор объектов и параметров для выбранного датасета.
    """
    X_train, X_test, y_train, y_test, n_features, n_classes, encoding_type = load_dataset_for_reservoir(dataset_name)

    if encoding_type == 'gaussian':
        encoder = GaussianEncoder(n_features, cfg.N_PER_FEAT_IRIS, cfg.MAX_RATE)
        n_res = res_cfg.N_RES_IRIS
        batch_size = res_cfg.BATCH_SIZE_IRIS
        dt_values = list(res_cfg.DT_VALUES_IRIS)
        T_sim = res_cfg.T_SIM_IRIS
    else:
        encoder = PoissonEncoder(n_features, cfg.MAX_RATE)
        n_res = res_cfg.N_RES_MNIST
        batch_size = res_cfg.BATCH_SIZE_MNIST
        dt_values = list(res_cfg.DT_VALUES_MNIST)
        T_sim = res_cfg.T_SIM_MNIST

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'encoder': encoder,
        'n_res': n_res,
        'batch_size': batch_size,
        'dt_values': dt_values,
        'T_sim': T_sim,
        'n_out': n_classes,
        'encoding_type': encoding_type,
        'n_features': n_features,
        'n_classes': n_classes,
    }

# ============================================================
# 4. ВЕКТОРИЗОВАННЫЕ ШАГИ ИНТЕГРИРОВАНИЯ
# ============================================================

def step_explicit(v, u, I, dt):
    dv = 0.04 * v * v + 5.0 * v + 140.0 - u + I
    du = A_IZ * (B_IZ * v - u)
    return v + dt * dv, u + dt * du

def step_semi(v, u, I, dt):
    v_new = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I)
    u_new = u + dt * (A_IZ * (B_IZ * v_new - u))
    return v_new, u_new

def step_semi_implicit(v, u, I, dt):
    u_new = (u + dt * A_IZ * B_IZ * v) / (1.0 + dt * A_IZ)
    v_tmp = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u_new + I)
    v_new = v + dt * (0.04 * v_tmp * v_tmp + 5.0 * v_tmp + 140.0 - u_new + I)
    return v_new, u_new

def step_implicit(v, u, I, dt, max_iter=8, tol=1e-7):
    """
    Векторизованный неявный Эйлер с несколькими итерациями Ньютона.
    Для reservoir используется уменьшенное число итераций, чтобы не убить время.
    """
    v_new = v.copy()
    u_new = u.copy()

    for _ in range(max_iter):
        F1 = v_new - v - dt * (0.04 * v_new * v_new + 5.0 * v_new + 140.0 - u_new + I)
        F2 = u_new - u - dt * A_IZ * (B_IZ * v_new - u_new)

        if max(np.max(np.abs(F1)), np.max(np.abs(F2))) < tol:
            break

        J11 = 1.0 - dt * (0.08 * v_new + 5.0)
        J12 = dt
        J21 = -dt * A_IZ * B_IZ
        J22 = 1.0 + dt * A_IZ

        det = J11 * J22 - J12 * J21
        det = np.where(np.abs(det) < 1e-10, 1e-10, det)

        dv = -(J22 * F1 - J12 * F2) / det
        du = -(-J21 * F1 + J11 * F2) / det

        v_new = v_new + dv
        u_new = u_new + du

    return v_new, u_new

def step_midpoint(v, u, I, dt):
    half_dt = 0.5 * dt

    dv1 = 0.04 * v * v + 5.0 * v + 140.0 - u + I
    du1 = A_IZ * (B_IZ * v - u)

    v_mid = v + half_dt * dv1
    u_mid = u + half_dt * du1

    dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I
    du2 = A_IZ * (B_IZ * v_mid - u_mid)

    return v + dt * dv2, u + dt * du2

def step_midpoint_semi(v, u, I, dt):
    half_dt = 0.5 * dt

    v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I)
    u_mid = u + half_dt * (A_IZ * (B_IZ * v_mid - u))

    dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I
    du2 = A_IZ * (B_IZ * v_mid - u_mid)

    return v + dt * dv2, u + dt * du2

def step_midpoint_semi_implicit(v, u, I, dt):
    half_dt = 0.5 * dt

    u_mid = (u + half_dt * A_IZ * B_IZ * v) / (1.0 + half_dt * A_IZ)
    v_tmp = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u_mid + I)
    v_mid = v + half_dt * (0.04 * v_tmp * v_tmp + 5.0 * v_tmp + 140.0 - u_mid + I)

    dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I
    du2 = A_IZ * (B_IZ * v_mid - u_mid)

    return v + dt * dv2, u + dt * du2

RESERVOIR_STEPPERS = {
    'Явный Эйлер': step_explicit,
    'Полуявный Эйлер': step_semi,
    'Полунеявный Эйлер': step_semi_implicit,
    'Неявный Эйлер': step_implicit,
    'Средняя точка': step_midpoint,
    'Полуявная ср. точка': step_midpoint_semi,
    'Полунеявная ср. точка': step_midpoint_semi_implicit,
}

# ============================================================
# 5. ПОСТРОЕНИЕ RESERVOIR
# ============================================================

def build_reservoir(n_in, n_res, seed,
                    input_density=0.2,
                    rec_density=0.08,
                    exc_ratio=0.8,
                    input_scale=10.0,
                    rec_scale=4.0):
    """
    Создает фиксированный случайный reservoir.

    Входные связи:
    input neurons -> reservoir neurons.

    Рекуррентные связи:
    reservoir neurons -> reservoir neurons.

    Часть нейронов делается тормозной через знак исходящих связей.
    """
    rng = np.random.RandomState(seed)

    W_in = rng.uniform(0.2, 1.0, size=(n_in, n_res)).astype(np.float32)
    M_in = (rng.rand(n_in, n_res) < input_density).astype(np.float32)
    W_in *= M_in
    W_in *= input_scale

    signs = np.ones(n_res, dtype=np.float32)
    n_exc = int(round(n_res * exc_ratio))
    inh_idx = rng.permutation(n_res)[n_exc:]
    signs[inh_idx] = -1.0

    W_rec = rng.uniform(0.0, 1.0, size=(n_res, n_res)).astype(np.float32)
    M_rec = (rng.rand(n_res, n_res) < rec_density).astype(np.float32)
    np.fill_diagonal(M_rec, 0.0)

    W_rec *= M_rec
    W_rec *= signs[:, None]
    W_rec *= rec_scale

    return {
        'W_in': W_in.astype(np.float32),
        'W_rec': W_rec.astype(np.float32),
        'signs': signs.astype(np.float32),
    }

# ============================================================
# 6. СИМУЛЯЦИЯ RESERVOIR
# ============================================================

def simulate_reservoir_batch(inp_spikes,
                             dt,
                             method_name,
                             reservoir,
                             cfg_r,
                             return_spike_log=False):
    """
    Симулирует reservoir для batch входных spike train.

    Возвращает:
    - features: признаки для readout;
    - stats: статистику активности;
    - spike_counts: счетчики спайков нейронов reservoir;
    - spike_log: полный лог спайков [B, T, N_res], если return_spike_log=True.
    """
    W_in = reservoir['W_in']
    W_rec = reservoir['W_rec']

    B, T, _ = inp_spikes.shape
    n_res = W_rec.shape[0]

    v = np.full((B, n_res), C_IZ, dtype=np.float32)
    u = np.full((B, n_res), B_IZ * C_IZ, dtype=np.float32)

    syn = np.zeros((B, n_res), dtype=np.float32)
    prev_spikes = np.zeros((B, n_res), dtype=np.float32)

    spike_counts = np.zeros((B, n_res), dtype=np.float32)

    spike_log = None
    if return_spike_log:
        spike_log = np.zeros((B, T, n_res), dtype=np.float32)

    step_fn = RESERVOIR_STEPPERS[method_name]
    decay = math.exp(-dt / cfg_r.TAU_SYN_RES)

    for t in range(T):
        inp_current = inp_spikes[:, t, :] @ W_in
        rec_current = prev_spikes @ W_rec

        syn = syn * decay + inp_current + rec_current
        I = syn + cfg_r.BIAS_CURRENT

        v, u = step_fn(v, u, I, dt)

        bad = (~np.isfinite(v)) | (v > 500.0) | (v < -500.0)
        if np.any(bad):
            v[bad] = C_IZ
            u[bad] = B_IZ * C_IZ

        spikes = (v >= V_TH).astype(np.float32)

        if np.any(spikes):
            v = np.where(spikes > 0.5, C_IZ, v)
            u = np.where(spikes > 0.5, u + D_IZ, u)

        spike_counts += spikes
        prev_spikes = spikes

        if return_spike_log:
            spike_log[:, t, :] = spikes

    features = (spike_counts / max(1, T)).astype(np.float32)

    stats = {
        'mean_total_spikes': float(np.mean(np.sum(spike_counts, axis=1))),
        'mean_firing_neurons': float(np.mean(np.sum(spike_counts > 0, axis=1))),
    }

    return features, stats, spike_counts, spike_log

def extract_reservoir_features(X,
                               encoder,
                               dt,
                               T_sim,
                               method_name,
                               reservoir,
                               batch_size=64,
                               encode_repeats=1,
                               seed=42,
                               cfg_r=None):
    """
    Извлекает reservoir-признаки для всей выборки.
    """
    n_steps = max(1, int(T_sim / dt))
    rng = np.random.RandomState(seed)

    all_features = []
    all_spike_counts = []
    batch_stats = []

    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        X_batch = X[start:end]

        rates = encoder.encode(X_batch)

        features_repeats = []
        spike_counts_repeats = []
        stats_repeats = []

        for _ in range(encode_repeats):
            np.random.seed(rng.randint(0, 2**31 - 1))
            inp_spikes = generate_spikes(rates, dt, n_steps).astype(np.float32)

            features, stats, spike_counts, _ = simulate_reservoir_batch(
                inp_spikes=inp_spikes,
                dt=dt,
                method_name=method_name,
                reservoir=reservoir,
                cfg_r=cfg_r,
                return_spike_log=False
            )

            features_repeats.append(features)
            spike_counts_repeats.append(spike_counts)
            stats_repeats.append(stats)

        features_mean = np.mean(features_repeats, axis=0)
        spike_counts_mean = np.mean(spike_counts_repeats, axis=0)

        all_features.append(features_mean)
        all_spike_counts.append(spike_counts_mean)

        batch_stats.append({
            'mean_total_spikes': float(np.mean([s['mean_total_spikes'] for s in stats_repeats])),
            'mean_firing_neurons': float(np.mean([s['mean_firing_neurons'] for s in stats_repeats])),
        })

    summary = {
        'mean_total_spikes': float(np.mean([s['mean_total_spikes'] for s in batch_stats])),
        'mean_firing_neurons': float(np.mean([s['mean_firing_neurons'] for s in batch_stats])),
    }

    return (
        np.vstack(all_features).astype(np.float32),
        summary,
        np.vstack(all_spike_counts).astype(np.float32),
    )

def simulate_reservoir_single_sample(X_sample,
                                     encoder,
                                     dt,
                                     T_sim,
                                     method_name,
                                     reservoir,
                                     cfg_r,
                                     seed=42):
    """
    Симулирует один объект и возвращает полный spike_log reservoir.
    Нужно для raster plot.
    """
    n_steps = max(1, int(T_sim / dt))
    rates = encoder.encode(X_sample.reshape(1, -1))

    np.random.seed(seed)
    inp_spikes = generate_spikes(rates, dt, n_steps).astype(np.float32)

    features, stats, spike_counts, spike_log = simulate_reservoir_batch(
        inp_spikes=inp_spikes,
        dt=dt,
        method_name=method_name,
        reservoir=reservoir,
        cfg_r=cfg_r,
        return_spike_log=True
    )

    return {
        'features': features,
        'stats': stats,
        'spike_counts': spike_counts[0],
        'spike_log': spike_log[0],
        'inp_spikes': inp_spikes[0],
    }

# ============================================================
# 7. READOUT
# ============================================================

def make_readout(name='ridge'):
    """
    Создает readout-классификатор.
    """
    if name == 'logreg':
        return LogisticRegression(max_iter=700)

    if name == 'ridge':
        return RidgeClassifier(alpha=1.0)

    if name == 'linear_svm':
        return LinearSVC(C=1.0)

    if name == 'rbf_svm':
        return SVC(C=5.0, kernel='rbf', gamma='scale')

    raise ValueError(f'Unknown readout: {name}')

def fit_readout(Xtr, ytr, Xte, yte, cfg_r):
    """
    Обучает readout по reservoir-признакам.
    """
    steps = [('scaler', StandardScaler())]

    k_best = cfg_r.SELECT_K_IRIS if cfg_r.DATASET == 'iris' else cfg_r.SELECT_K_MNIST

    if cfg_r.USE_FEATURE_SELECTION and k_best < Xtr.shape[1]:
        steps.append(('select', SelectKBest(score_func=f_classif, k=k_best)))

    steps.append(('clf', make_readout(cfg_r.READOUT)))

    model = Pipeline(steps)
    model.fit(Xtr, ytr)

    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)

    return {
        'model': model,
        'train_accuracy': float(accuracy_score(ytr, pred_tr)),
        'test_accuracy': float(accuracy_score(yte, pred_te)),
        'pred_train': pred_tr,
        'pred_test': pred_te,
    }

# ============================================================
# 8. ОДИН ПРОГОН И УСРЕДНЕНИЕ
# ============================================================

def run_reservoir_experiment(method_name,
                             dt_ms,
                             X_train,
                             y_train,
                             X_test,
                             y_test,
                             encoder,
                             n_res,
                             n_out,
                             T_sim,
                             batch_size,
                             cfg_r,
                             seed=42,
                             verbose=True,
                             return_model=False):
    """
    Один полный прогон reservoir-стенда.
    """
    start_time = time.time()

    reservoir = build_reservoir(
        n_in=encoder.n_input,
        n_res=n_res,
        seed=seed,
        input_density=cfg_r.INPUT_DENSITY,
        rec_density=cfg_r.REC_DENSITY,
        exc_ratio=cfg_r.EXC_RATIO,
        input_scale=cfg_r.INPUT_SCALE,
        rec_scale=cfg_r.REC_SCALE,
    )

    Xtr_feat, tr_stats, tr_spike_counts = extract_reservoir_features(
        X=X_train,
        encoder=encoder,
        dt=dt_ms,
        T_sim=T_sim,
        method_name=method_name,
        reservoir=reservoir,
        batch_size=batch_size,
        encode_repeats=cfg_r.ENCODE_REPEATS_TRAIN,
        seed=seed + 111,
        cfg_r=cfg_r
    )

    Xte_feat, te_stats, te_spike_counts = extract_reservoir_features(
        X=X_test,
        encoder=encoder,
        dt=dt_ms,
        T_sim=T_sim,
        method_name=method_name,
        reservoir=reservoir,
        batch_size=batch_size,
        encode_repeats=cfg_r.ENCODE_REPEATS_TEST,
        seed=seed + 222,
        cfg_r=cfg_r
    )

    if verbose:
        print(f"      train mean spikes/sample = {tr_stats['mean_total_spikes']:.2f}")
        print(f"      test  mean spikes/sample = {te_stats['mean_total_spikes']:.2f}")
        print(f"      test  mean firing neurons = {te_stats['mean_firing_neurons']:.2f}")

    readout_res = fit_readout(Xtr_feat, y_train, Xte_feat, y_test, cfg_r)
    train_time = time.time() - start_time

    result = {
        'method': method_name,
        'dt': float(dt_ms),

        'test_accuracy': float(readout_res['test_accuracy']),
        'final_train_accuracy': float(readout_res['train_accuracy']),

        'train_time': float(train_time),

        'avg_hidden_spikes': float(te_stats['mean_total_spikes']),
        'avg_firing_neurons': float(te_stats['mean_firing_neurons']),
        'avg_output_spikes': 0.0,

        'train_accuracies': [],
    }

    if return_model:
        result['_reservoir'] = reservoir
        result['_readout'] = readout_res['model']
        result['_Xtr_feat'] = Xtr_feat
        result['_Xte_feat'] = Xte_feat
        result['_tr_spike_counts'] = tr_spike_counts
        result['_te_spike_counts'] = te_spike_counts
        result['_pred_test'] = readout_res['pred_test']

    return result

def run_reservoir_experiment_averaged(method_name,
                                      dt_ms,
                                      X_train,
                                      y_train,
                                      X_test,
                                      y_test,
                                      encoder,
                                      n_res,
                                      n_out,
                                      T_sim,
                                      batch_size,
                                      cfg_r,
                                      n_runs=3,
                                      base_seed=42):
    """
    Повторяет reservoir-эксперимент несколько раз и усредняет результаты.
    """
    all_test = []
    all_train = []
    all_times = []
    all_h_spikes = []
    all_firing_neurons = []

    for run in range(n_runs):
        seed = base_seed + run * 1009

        res = run_reservoir_experiment(
            method_name=method_name,
            dt_ms=dt_ms,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            encoder=encoder,
            n_res=n_res,
            n_out=n_out,
            T_sim=T_sim,
            batch_size=batch_size,
            cfg_r=cfg_r,
            seed=seed,
            verbose=True,
            return_model=False
        )

        all_test.append(res['test_accuracy'])
        all_train.append(res['final_train_accuracy'])
        all_times.append(res['train_time'])
        all_h_spikes.append(res['avg_hidden_spikes'])
        all_firing_neurons.append(res['avg_firing_neurons'])

        print(
            f"    run {run + 1}/{n_runs}: "
            f"test={res['test_accuracy']:.4f}, "
            f"train={res['final_train_accuracy']:.4f}, "
            f"time={res['train_time']:.1f}s"
        )

    return {
        'method': method_name,
        'dt': float(dt_ms),

        'test_accuracy': float(np.mean(all_test)),
        'test_accuracy_std': float(np.std(all_test)),
        'test_accuracy_all': [float(x) for x in all_test],

        'final_train_accuracy': float(np.mean(all_train)),
        'final_train_accuracy_std': float(np.std(all_train)),
        'final_train_accuracy_all': [float(x) for x in all_train],

        'train_time': float(np.mean(all_times)),

        'avg_hidden_spikes': float(np.mean(all_h_spikes)),
        'avg_firing_neurons': float(np.mean(all_firing_neurons)),
        'avg_output_spikes': 0.0,

        'train_accuracies': [],
        'train_accuracies_std': [],

        'n_runs': int(n_runs),
    }

# ============================================================
# 9. JSON: СОХРАНЕНИЕ, ПЕЧАТЬ, СКАЧИВАНИЕ, ЗАГРУЗКА
# ============================================================

def print_json_file(filename, max_chars=None):
    """
    Печатает содержимое JSON.
    """
    print("\n" + "=" * 80)
    print(f"СОДЕРЖИМОЕ JSON: {filename}")
    print("=" * 80)

    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    if max_chars is None:
        print(content)
    else:
        print(content[:max_chars])
        if len(content) > max_chars:
            print(f"\n... показано {max_chars} из {len(content)} символов")

    print("=" * 80)

def try_colab_download(filename):
    """
    Пытается скачать файл в Colab.
    В обычной среде просто не выполнится.
    """
    try:
        from google.colab import files
        files.download(filename)
        print(f"✓ Файл отправлен на скачивание: {filename}")
    except Exception as e:
        print(f"⚠ Автоскачивание не выполнено: {e}")
        print(f"  Файл сохранен локально: {filename}")

def save_results_reservoir(results,
                           config_dict,
                           filename=None,
                           print_content=True,
                           print_max_chars=None,
                           auto_download=True):
    """
    Сохраняет результаты reservoir-стенда в JSON.
    """
    if filename is None:
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(
            res_cfg.RESULTS_DIR,
            f"results_reservoir_{config_dict['dataset']}_{timestamp}.json"
        )

    payload = {
        'config': config_dict,
        'results': results,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Результаты reservoir-стенда сохранены: {filename}")

    if print_content:
        print_json_file(filename, max_chars=print_max_chars)

    if auto_download:
        try_colab_download(filename)

    return filename

def merge_reservoir_results(all_results):
    """
    Объединяет несколько результатов по ключу (method, dt).
    """
    grouped = defaultdict(list)

    for r in all_results:
        grouped[(r['method'], float(r['dt']))].append(r)

    merged = []

    for (method, dt), runs in grouped.items():
        all_test = []
        all_train = []
        all_times = []
        all_h_spikes = []
        all_firing_neurons = []

        for r in runs:
            if 'test_accuracy_all' in r:
                all_test.extend(r['test_accuracy_all'])
            else:
                all_test.append(r['test_accuracy'])

            if 'final_train_accuracy_all' in r:
                all_train.extend(r['final_train_accuracy_all'])
            else:
                all_train.append(r.get('final_train_accuracy', np.nan))

            all_times.append(r.get('train_time', np.nan))
            all_h_spikes.append(r.get('avg_hidden_spikes', np.nan))

            if r.get('avg_firing_neurons', None) is not None:
                all_firing_neurons.append(r['avg_firing_neurons'])

        merged.append({
            'method': method,
            'dt': float(dt),

            'test_accuracy': float(np.nanmean(all_test)),
            'test_accuracy_std': float(np.nanstd(all_test)),
            'test_accuracy_all': [float(x) for x in all_test],

            'final_train_accuracy': float(np.nanmean(all_train)),
            'final_train_accuracy_std': float(np.nanstd(all_train)),
            'final_train_accuracy_all': [float(x) for x in all_train if not np.isnan(x)],

            'train_time': float(np.nanmean(all_times)),

            'avg_hidden_spikes': float(np.nanmean(all_h_spikes)),
            'avg_firing_neurons': (
                float(np.nanmean(all_firing_neurons))
                if len(all_firing_neurons) > 0 else None
            ),
            'avg_output_spikes': 0.0,

            'train_accuracies': [],
            'train_accuracies_std': [],

            'n_runs': int(len(all_test)),
        })

    merged.sort(key=lambda r: (r['method'], r['dt']))
    return merged

def load_reservoir_results(filenames):
    """
    Загружает и объединяет один или несколько JSON-файлов.
    """
    if isinstance(filenames, str):
        filenames = [filenames]

    all_results = []
    configs = []

    for fn in filenames:
        with open(fn, 'r', encoding='utf-8') as f:
            data = json.load(f)

        configs.append(data.get('config', {}))
        all_results.extend(data.get('results', []))

        print(f"  Загружен: {fn} ({len(data.get('results', []))} записей)")

    merged = merge_reservoir_results(all_results)

    print(f"\n✓ Загружено файлов: {len(filenames)}")
    print(f"✓ Всего записей: {len(all_results)}")
    print(f"✓ Уникальных комбинаций (method, dt): {len(merged)}")

    return merged, configs[0] if configs else {}

# ============================================================
# 10. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ============================================================

def get_result_reservoir(results, method, dt):
    return next((r for r in results if r['method'] == method and float(r['dt']) == float(dt)), None)

def plot_reservoir_all(results,
                       dataset_name,
                       dt_values=None,
                       methods=None,
                       n_runs=None,
                       save_dir=None):
    """
    Подробная визуализация reservoir-стенда.

    Строит:
    1. Точность по каждому dt.
    2. Точность по семействам.
    3. Время обучения/извлечения признаков.
    4. Спайковую активность.
    5. Число активных нейронов.
    6. Heatmap точности.
    7. Heatmap времени.
    """
    if save_dir is None:
        save_dir = os.path.join(res_cfg.FIGURES_DIR, dataset_name)

    os.makedirs(save_dir, exist_ok=True)

    if dt_values is None:
        dt_values = sorted(set(float(r['dt']) for r in results))

    if methods is None:
        methods = list(RESERVOIR_STEPPERS.keys())

    if n_runs is None:
        n_runs = results[0].get('n_runs', 1) if results else 1

    active_methods = [
        m for m in methods
        if any(get_result_reservoir(results, m, d) for d in dt_values)
    ]

    # 1. Точность по каждому dt
    n_dt = len(dt_values)
    fig, axes = plt.subplots(1, n_dt, figsize=(5 * n_dt, 6), sharey=True)

    if n_dt == 1:
        axes = [axes]

    for ax_idx, dt_val in enumerate(dt_values):
        ax = axes[ax_idx]

        names, accs, stds, cols = [], [], [], []

        for method in active_methods:
            r = get_result_reservoir(results, method, dt_val)
            if r is None:
                continue

            names.append(RES_SHORT_NAMES.get(method, method))
            accs.append(r['test_accuracy'])
            stds.append(r.get('test_accuracy_std', 0.0))
            cols.append(RES_COLORS.get(method, '#888888'))

        bars = ax.bar(
            range(len(names)),
            accs,
            yerr=stds,
            capsize=3,
            color=cols,
            edgecolor='black',
            linewidth=0.5
        )

        for bar, acc, std in zip(bars, accs, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.01,
                f'{acc:.2f}',
                ha='center',
                fontsize=8,
                fontweight='bold'
            )

        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title(f'dt = {dt_val} мс')
        ax.set_ylim(0, 1.10)
        ax.grid(True, axis='y', alpha=0.3)

        if ax_idx == 0:
            ax.set_ylabel('Точность на тесте')

    plt.suptitle(f'Reservoir: точность по dt ({n_runs} прогонов) – {dataset_name.upper()}', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_accuracy_by_dt_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # 2. По семействам
    fig, axes = plt.subplots(1, len(RES_METHOD_GROUPS), figsize=(8 * len(RES_METHOD_GROUPS), 6), sharey=True)

    if len(RES_METHOD_GROUPS) == 1:
        axes = [axes]

    for ax, (group_name, group_methods) in zip(axes, RES_METHOD_GROUPS.items()):
        gm = [m for m in group_methods if m in active_methods]
        x = np.arange(len(dt_values))
        width = 0.8 / max(1, len(gm))

        for i, method in enumerate(gm):
            accs, stds = [], []

            for dt in dt_values:
                r = get_result_reservoir(results, method, dt)
                accs.append(r['test_accuracy'] if r else 0.0)
                stds.append(r.get('test_accuracy_std', 0.0) if r else 0.0)

            offset = (i - len(gm) / 2 + 0.5) * width

            ax.bar(
                x + offset,
                accs,
                width,
                yerr=stds,
                capsize=2,
                color=RES_COLORS.get(method, '#888888'),
                label=RES_SHORT_NAMES.get(method, method),
                edgecolor='black',
                linewidth=0.5
            )

        ax.set_xticks(x)
        ax.set_xticklabels([str(d) for d in dt_values])
        ax.set_xlabel('dt (мс)')
        ax.set_title(group_name)
        ax.set_ylim(0, 1.10)
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Точность на тесте')
    plt.suptitle(f'Reservoir: сравнение по семействам методов – {dataset_name.upper()}', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_accuracy_groups_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # 3. Время
    fig, axes = plt.subplots(1, len(RES_METHOD_GROUPS), figsize=(7 * len(RES_METHOD_GROUPS), 5), sharey=True)

    if len(RES_METHOD_GROUPS) == 1:
        axes = [axes]

    for ax, (group_name, group_methods) in zip(axes, RES_METHOD_GROUPS.items()):
        gm = [m for m in group_methods if m in active_methods]

        for method in gm:
            xs, ys = [], []

            for dt in dt_values:
                r = get_result_reservoir(results, method, dt)
                if r:
                    xs.append(dt)
                    ys.append(r['train_time'])

            ax.plot(
                xs,
                ys,
                'o-',
                color=RES_COLORS.get(method, '#888888'),
                label=RES_SHORT_NAMES.get(method, method),
                linewidth=2,
                markersize=7
            )

        ax.set_xlabel('dt (мс)')
        ax.set_title(group_name)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Время обучения / извлечения признаков (с, лог.)')
    plt.suptitle(f'Reservoir: вычислительная стоимость – {dataset_name.upper()}', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_time_groups_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # 4. Спайки
    fig, axes = plt.subplots(1, len(RES_METHOD_GROUPS), figsize=(7 * len(RES_METHOD_GROUPS), 5), sharey=True)

    if len(RES_METHOD_GROUPS) == 1:
        axes = [axes]

    for ax, (group_name, group_methods) in zip(axes, RES_METHOD_GROUPS.items()):
        gm = [m for m in group_methods if m in active_methods]

        for method in gm:
            xs, ys = [], []

            for dt in dt_values:
                r = get_result_reservoir(results, method, dt)
                if r:
                    xs.append(dt)
                    ys.append(r['avg_hidden_spikes'])

            ax.plot(
                xs,
                ys,
                'o-',
                color=RES_COLORS.get(method, '#888888'),
                label=RES_SHORT_NAMES.get(method, method),
                linewidth=2,
                markersize=7
            )

        ax.set_xlabel('dt (мс)')
        ax.set_title(group_name)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Среднее число спайков reservoir на объект')
    plt.suptitle(f'Reservoir: спайковая активность – {dataset_name.upper()}', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_hidden_spikes_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # 5. Активные нейроны
    has_firing = any(r.get('avg_firing_neurons', None) is not None for r in results)

    if has_firing:
        fig, axes = plt.subplots(1, len(RES_METHOD_GROUPS), figsize=(7 * len(RES_METHOD_GROUPS), 5), sharey=True)

        if len(RES_METHOD_GROUPS) == 1:
            axes = [axes]

        for ax, (group_name, group_methods) in zip(axes, RES_METHOD_GROUPS.items()):
            gm = [m for m in group_methods if m in active_methods]

            for method in gm:
                xs, ys = [], []

                for dt in dt_values:
                    r = get_result_reservoir(results, method, dt)
                    if r and r.get('avg_firing_neurons', None) is not None:
                        xs.append(dt)
                        ys.append(r['avg_firing_neurons'])

                ax.plot(
                    xs,
                    ys,
                    'o-',
                    color=RES_COLORS.get(method, '#888888'),
                    label=RES_SHORT_NAMES.get(method, method),
                    linewidth=2,
                    markersize=7
                )

            ax.set_xlabel('dt (мс)')
            ax.set_title(group_name)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)

        axes[0].set_ylabel('Среднее число активных нейронов reservoir')
        plt.suptitle(f'Reservoir: активные нейроны – {dataset_name.upper()}', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'reser-voir_firing_neurons_{dataset_name}.png'), dpi=150, bbox_inches='tight')
        plt.show()

    # 6. Heatmap accuracy
    heat_acc = np.full((len(active_methods), len(dt_values)), np.nan)

    for i, method in enumerate(active_methods):
        for j, dt in enumerate(dt_values):
            r = get_result_reservoir(results, method, dt)
            if r:
                heat_acc[i, j] = r['test_accuracy']

    fig, ax = plt.subplots(figsize=(len(dt_values) + 4, len(active_methods) * 0.7 + 2))
    im = ax.imshow(heat_acc, cmap='RdYlGn', aspect='auto', vmin=0.0, vmax=1.0)

    for i in range(len(active_methods)):
        for j in range(len(dt_values)):
            val = heat_acc[i, j]
            if not np.isnan(val):
                ax.text(
                    j,
                    i,
                    f'{val:.2f}',
                    ha='center',
                    va='center',
                    fontsize=8,
                    fontweight='bold',
                    color='black' if val > 0.5 else 'white'
                )

    ax.set_xticks(range(len(dt_values)))
    ax.set_xticklabels([str(d) for d in dt_values])
    ax.set_yticks(range(len(active_methods)))
    ax.set_yticklabels([RES_SHORT_NAMES.get(m, m) for m in active_methods])
    ax.set_xlabel('dt (мс)')
    ax.set_ylabel('Метод')
    ax.set_title(f'Reservoir: тепловая карта точности – {dataset_name.upper()}')
    plt.colorbar(im, ax=ax, label='Точность')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_heatmap_accuracy_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    # 7. Heatmap time
    heat_time = np.full((len(active_methods), len(dt_values)), np.nan)

    for i, method in enumerate(active_methods):
        for j, dt in enumerate(dt_values):
            r = get_result_reservoir(results, method, dt)
            if r:
                heat_time[i, j] = r['train_time']

    fig, ax = plt.subplots(figsize=(len(dt_values) + 4, len(active_methods) * 0.7 + 2))
    im = ax.imshow(heat_time, cmap='viridis', aspect='auto')

    for i in range(len(active_methods)):
        for j in range(len(dt_values)):
            val = heat_time[i, j]
            if not np.isnan(val):
                ax.text(
                    j,
                    i,
                    f'{val:.1f}',
                    ha='center',
                    va='center',
                    fontsize=8,
                    fontweight='bold',
                    color='white'
                )

    ax.set_xticks(range(len(dt_values)))
    ax.set_xticklabels([str(d) for d in dt_values])
    ax.set_yticks(range(len(active_methods)))
    ax.set_yticklabels([RES_SHORT_NAMES.get(m, m) for m in active_methods])
    ax.set_xlabel('dt (мс)')
    ax.set_ylabel('Метод')
    ax.set_title(f'Reservoir: тепловая карта времени – {dataset_name.upper()}')
    plt.colorbar(im, ax=ax, label='Время, с')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'reser-voir_heatmap_time_{dataset_name}.png'), dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n✓ Графики reservoir сохранены в папку: {save_dir}")

def print_table_reservoir(results, dt_values=None, methods=None):
    """
    Печатает таблицу reservoir-результатов.
    """
    if dt_values is None:
        dt_values = sorted(set(float(r['dt']) for r in results))

    if methods is None:
        methods = list(RESERVOIR_STEPPERS.keys())

    print("\n" + "=" * 140)
    print(
        f"{'Метод':<28} {'dt':<8} {'Тест':>14} {'Обуч.':>14} "
        f"{'Время':>10} {'H-spikes':>12} {'Act.neur.':>12} {'Прогонов':>10}"
    )
    print("-" * 140)

    for group_name, group_methods in RES_METHOD_GROUPS.items():
        gm = [m for m in group_methods if m in methods]
        if not gm:
            continue

        print(f"\n  ── {group_name} ──")

        for method in gm:
            for dt in dt_values:
                r = get_result_reservoir(results, method, dt)
                if r:
                    test_str = f"{r['test_accuracy']:.3f}±{r.get('test_accuracy_std', 0):.3f}"
                    train_str = f"{r['final_train_accuracy']:.3f}±{r.get('final_train_accuracy_std', 0):.3f}"

                    firing = r.get('avg_firing_neurons', None)
                    firing_str = f'{firing:.2f}' if firing is not None else '-'

                    print(
                        f"  {method:<26} {dt:<8.3f} {test_str:>14} {train_str:>14} "
                        f"{r['train_time']:>10.1f} {r['avg_hidden_spikes']:>12.2f} "
                        f"{firing_str:>12} {r.get('n_runs', 1):>10}"
                    )

    print("=" * 140)

# ============================================================
# 11. ВИЗУАЛИЗАЦИЯ АКТИВНОСТИ RESERVOIR ПО КЛАССАМ
# ============================================================

def train_single_reservoir_for_visualization(dataset='iris',
                                             method_name=None,
                                             dt_ms=None,
                                             seed=None):
    """
    Обучает один reservoir-прогон и возвращает модельные объекты
    для визуализации активности.

    Это отдельная функция, чтобы не сохранять тяжелые матрицы в JSON.
    """
    res_cfg.DATASET = dataset
    setup = get_reservoir_setup(dataset)

    X_train = setup['X_train']
    X_test = setup['X_test']
    y_train = setup['y_train']
    y_test = setup['y_test']
    encoder = setup['encoder']

    n_res = setup['n_res']
    batch_size = setup['batch_size']
    T_sim = setup['T_sim']
    n_out = setup['n_out']
    dt_values = setup['dt_values']

    if method_name is None:
        method_name = 'Явный Эйлер'

    if dt_ms is None:
        dt_ms = dt_values[0]

    if seed is None:
        seed = res_cfg.BASE_SEED

    print("=" * 80)
    print(f"Обучение reservoir для визуализации | {dataset}, {method_name}, dt={dt_ms}")
    print("=" * 80)

    res = run_reservoir_experiment(
        method_name=method_name,
        dt_ms=dt_ms,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        encoder=encoder,
        n_res=n_res,
        n_out=n_out,
        T_sim=T_sim,
        batch_size=batch_size,
        cfg_r=res_cfg,
        seed=seed,
        verbose=True,
        return_model=True
    )

    print(f"Точность test: {res['test_accuracy']:.3f}")
    print(f"Точность train: {res['final_train_accuracy']:.3f}")

    return {
        'result': res,
        'setup': setup,
        'method_name': method_name,
        'dt_ms': dt_ms,
        'seed': seed,
    }

def plot_reservoir_class_mean_activity(vis_pack,
                                       dataset='iris',
                                       top_neurons=80,
                                       save_dir=None):
    """
    Строит тепловую карту средней активности нейронов reservoir по классам.

    Логика:
    - по каждому классу усредняются spike counts нейронов;
    - выбираются top_neurons наиболее активных/информативных нейронов;
    - строится heatmap: классы x нейроны.
    """
    if save_dir is None:
        save_dir = os.path.join(res_cfg.FIGURES_DIR, dataset, 'ac-tivity')

    os.makedirs(save_dir, exist_ok=True)

    res = vis_pack['result']
    setup = vis_pack['setup']
    method_name = vis_pack['method_name']
    dt_ms = vis_pack['dt_ms']

    y_test = setup['y_test']
    spike_counts = res['_te_spike_counts']

    classes = np.unique(y_test)
    class_means = []

    for cls in classes:
        class_means.append(np.mean(spike_counts[y_test == cls], axis=0))

    class_means = np.vstack(class_means)

    # Нейроны сортируем по суммарной активности и различию между классами.
    activity_score = np.mean(class_means, axis=0)
    select_idx = np.argsort(activity_score)[-top_neurons:][::-1]

    heat = class_means[:, select_idx]

    fig, ax = plt.subplots(figsize=(max(10, top_neurons * 0.12), 4 + len(classes) * 0.25))

    im = ax.imshow(heat, aspect='auto', cmap='viridis')

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([str(c) for c in classes])
    ax.set_xlabel(f'Top-{top_neurons} нейронов reservoir')
    ax.set_ylabel('Класс')
    ax.set_title(
        f'Reservoir: средняя активность по классам\n'
        f'{dataset.upper()}, {method_name}, dt={dt_ms} мс'
    )

    plt.colorbar(im, ax=ax, label='Среднее число спайков')
    plt.tight_layout()

    filename = os.path.join(save_dir, f'reservoir_class_mean_heatmap_{dataset}_{dt_ms}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"✓ Сохранено: {filename}")

def plot_reservoir_class_pca(vis_pack,
                             dataset='iris',
                             save_dir=None):
    """
    PCA-визуализация reservoir-признаков для тестовой выборки.
    Показывает, разделяются ли классы в пространстве активности reservoir.
    """
    if save_dir is None:
        save_dir = os.path.join(res_cfg.FIGURES_DIR, dataset, 'activity')

    os.makedirs(save_dir, exist_ok=True)

    res = vis_pack['result']
    setup = vis_pack['setup']
    method_name = vis_pack['method_name']
    dt_ms = vis_pack['dt_ms']

    X_feat = res['_Xte_feat']
    y_test = setup['y_test']

    X_scaled = StandardScaler().fit_transform(X_feat)
    X_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))

    classes = np.unique(y_test)
    for cls in classes:
        mask = y_test == cls
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=35,
            alpha=0.8,
            edgecolors='black',
            linewidths=0.3,
            label=f'Класс {cls}'
        )

    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(
        f'Reservoir-признаки в PCA-проекции\n'
        f'{dataset.upper()}, {method_name}, dt={dt_ms} мс'
    )
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    filename = os.path.join(save_dir, f'reser-voir_pca_{dataset}_{dt_ms}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"✓ Сохранено: {filename}")

def plot_reservoir_raster_by_class(vis_pack,
                                   dataset='iris',
                                   max_neurons=80,
                                   save_dir=None):
    """
    Растер-графики активности reservoir для одного объекта каждого класса.

    Для каждого класса выбирается первый объект из test.
    Затем строится raster plot: время x нейроны.
    """
    if save_dir is None:
        save_dir = os.path.join(res_cfg.FIGURES_DIR, dataset, 'ac-tivity')

    os.makedirs(save_dir, exist_ok=True)

    res = vis_pack['result']
    setup = vis_pack['setup']
    method_name = vis_pack['method_name']
    dt_ms = vis_pack['dt_ms']
    seed = vis_pack['seed']

    X_test = setup['X_test']
    y_test = setup['y_test']
    encoder = setup['encoder']
    T_sim = setup['T_sim']

    reservoir = res['_reservoir']

    classes = np.unique(y_test)
    n_classes = len(classes)

    fig, axes = plt.subplots(n_classes, 1, figsize=(12, 3.0 * n_classes), sharex=True)

    if n_classes == 1:
        axes = [axes]

    for ax, cls in zip(axes, classes):
        idxs = np.where(y_test == cls)[0]
        if len(idxs) == 0:
            continue

        idx = idxs[0]

        sim = simulate_reservoir_single_sample(
            X_sample=X_test[idx],
            encoder=encoder,
            dt=dt_ms,
            T_sim=T_sim,
            method_name=method_name,
            reservoir=reservoir,
            cfg_r=res_cfg,
            seed=seed + 5000 + int(cls)
        )

        spike_log = sim['spike_log']  # [T, N_res]
        spike_counts = sim['spike_counts']

        # Берем наиболее активные нейроны для читаемости.
        neuron_idx = np.argsort(spike_counts)[-max_neurons:][::-1]
        raster = spike_log[:, neuron_idx].T

        ys, xs = np.where(raster > 0.5)
        t_ms = xs * dt_ms

        ax.scatter(t_ms, ys, s=4, marker='|')
        ax.set_ylabel(f'Класс {cls}\nнейроны')
        ax.set_ylim(-1, len(neuron_idx))
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel('Время, мс')

    plt.suptitle(
        f'Raster plot активности reservoir по классам\n'
        f'{dataset.upper()}, {method_name}, dt={dt_ms} мс',
        y=1.01
    )
    plt.tight_layout()

    filename = os.path.join(save_dir, f'reser-voir_raster_by_class_{dataset}_{dt_ms}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"✓ Сохранено: {filename}")

def plot_reservoir_activity_visualizations(vis_pack,
                                           dataset='iris',
                                           top_neurons=80,
                                           max_neurons_raster=80):
    """
    Строит все визуализации активности reservoir:
    - heatmap средней активности по классам;
    - PCA-проекция признаков;
    - raster plot для одного объекта каждого класса.
    """
    plot_reservoir_class_mean_activity(
        vis_pack,
        dataset=dataset,
        top_neurons=top_neurons
    )

    plot_reservoir_class_pca(
        vis_pack,
        dataset=dataset
    )

    plot_reservoir_raster_by_class(
        vis_pack,
        dataset=dataset,
        max_neurons=max_neurons_raster
    )

# ============================================================
# 12. MAIN
# ============================================================

def make_reservoir_config_dump(dataset, setup):
    """
    Формирует config-блок для JSON.
    """
    return {
        'stand': 'reservoir',
        'dataset': dataset,
        'n_runs': res_cfg.N_RUNS,

        'dt_values': setup['dt_values'],
        'methods': list(RESERVOIR_STEPPERS.keys()),

        'n_res': setup['n_res'],
        'T_sim': setup['T_sim'],

        'encoding_type': setup['encoding_type'],
        'n_features': setup['n_features'],
        'n_classes': setup['n_classes'],

        'readout': res_cfg.READOUT,

        'input_density': res_cfg.INPUT_DENSITY,
        'rec_density': res_cfg.REC_DENSITY,
        'exc_ratio': res_cfg.EXC_RATIO,

        'input_scale': res_cfg.INPUT_SCALE,
        'rec_scale': res_cfg.REC_SCALE,
        'bias_current': res_cfg.BIAS_CURRENT,
        'tau_syn_res': res_cfg.TAU_SYN_RES,

        'use_feature_selection': res_cfg.USE_FEATURE_SELECTION,
        'select_k_iris': res_cfg.SELECT_K_IRIS,
        'select_k_mnist': res_cfg.SELECT_K_MNIST,

        'encode_repeats_train': res_cfg.ENCODE_REPEATS_TRAIN,
        'encode_repeats_test': res_cfg.ENCODE_REPEATS_TEST,

        'mnist_train_subset': res_cfg.MNIST_TRAIN_SUBSET,
        'mnist_test_subset': res_cfg.MNIST_TEST_SUBSET,

        'base_seed': res_cfg.BASE_SEED,
    }

def main_reservoir(dataset='iris',
                   run_visualization=True,
                   run_activity_visualization=False,
                   activity_method=None,
                   activity_dt=None,
                   print_json=True,
                   print_json_max_chars=None,
                   auto_download_json=True):
    """
    Главная функция reservoir-стенда.

    Параметры:
    - run_visualization=True: строит графики по результатам всех методов;
    - run_activity_visualization=True: дополнительно обучает один reservoir
      и строит активность по классам;
    - activity_method/activity_dt: метод и dt для визуализации активности.
    """
    print("=" * 80)
    print(f"Запуск reservoir-стенда | dataset={dataset}")
    print("=" * 80)

    res_cfg.DATASET = dataset

    setup = get_reservoir_setup(dataset)

    X_train = setup['X_train']
    X_test = setup['X_test']
    y_train = setup['y_train']
    y_test = setup['y_test']
    encoder = setup['encoder']
    n_res = setup['n_res']
    batch_size = setup['batch_size']
    dt_values = setup['dt_values']
    T_sim = setup['T_sim']
    n_out = setup['n_out']

    methods = list(RESERVOIR_STEPPERS.keys())

    print(f"Классов: {setup['n_classes']}")
    print(f"Входных нейронов: {encoder.n_input}")
    print(f"Размер резервуара: {n_res}")
    print(f"Кодирование: {setup['encoding_type']}")
    print(f"Readout: {res_cfg.READOUT}")
    print(f"dt values: {dt_values}")

    if dataset == 'mnist':
        print(f"MNIST subset: train={len(X_train)}, test={len(X_test)}")

    results = []
    experiment_list = [(m, d) for m in methods for d in dt_values]
    total_experiments = len(experiment_list)

    for exp_num, (method, dt_val) in enumerate(experiment_list, start=1):
        print(f"\n[{exp_num}/{total_experiments}] {method}, dt = {dt_val} мс ({res_cfg.N_RUNS} прогонов)")

        res = run_reservoir_experiment_averaged(
            method_name=method,
            dt_ms=dt_val,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            encoder=encoder,
            n_res=n_res,
            n_out=n_out,
            T_sim=T_sim,
            batch_size=batch_size,
            cfg_r=res_cfg,
            n_runs=res_cfg.N_RUNS,
            base_seed=res_cfg.BASE_SEED
        )

        results.append(res)

        print(f"  ✓ Тест: {res['test_accuracy']:.3f} ± {res['test_accuracy_std']:.3f}")
        print(f"  ✓ Обучение: {res['final_train_accuracy']:.3f} ± {res['final_train_accuracy_std']:.3f}")
        print(f"  ✓ Время: {res['train_time']:.1f} с")
        print(f"  ✓ Спайки reservoir: {res['avg_hidden_spikes']:.2f}")
        print(f"  ✓ Активные нейроны reservoir: {res['avg_firing_neurons']:.2f}")

    config_dump = make_reservoir_config_dump(dataset, setup)

    results_file = save_results_reservoir(
        results,
        config_dump,
        print_content=print_json,
        print_max_chars=print_json_max_chars,
        auto_download=auto_download_json
    )

    if run_visualization:
        plot_reservoir_all(
            results=results,
            dataset_name=dataset,
            dt_values=dt_values,
            methods=methods,
            n_runs=res_cfg.N_RUNS,
            save_dir=os.path.join(res_cfg.FIGURES_DIR, dataset)
        )

    print_table_reservoir(results, dt_values, methods)

    if run_activity_visualization:
        if activity_method is None:
            best = max(results, key=lambda r: r['test_accuracy'])
            activity_method = best['method']
            activity_dt = best['dt'] if activity_dt is None else activity_dt

        if activity_dt is None:
            activity_dt = dt_values[0]

        vis_pack = train_single_reservoir_for_visualization(
            dataset=dataset,
            method_name=activity_method,
            dt_ms=activity_dt,
            seed=res_cfg.BASE_SEED
        )

        plot_reservoir_activity_visualizations(
            vis_pack,
            dataset=dataset,
            top_neurons=min(80, setup['n_res']),
            max_neurons_raster=min(80, setup['n_res'])
        )

    print(f"\n✓ Все reservoir-эксперименты завершены")
    print(f"✓ Результаты сохранены: {results_file}")
    print("\nДля повторной загрузки и построения графиков:")
    print(f"  results_loaded, cfg_loaded = load_reservoir_results('{results_file}')")
    print(f"  plot_reservoir_all(results_loaded, cfg_loaded['dataset'], cfg_loaded['dt_values'], cfg_loaded['methods'])")

    return results, results_file

# 3. Проверка порядка аппроксимации методов

# ============================================================
# Импорт библиотек
# ============================================================
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. КОНФИГУРАЦИЯ СТЕНДА ПРОВЕРКИ ПОРЯДКА АППРОКСИМАЦИИ
# ============================================================

@dataclass
class ConvergenceConfig:
    """
    Параметры для исследования порядка аппроксимации численных методов
    на подпороговой динамике модели Ижикевича.
    """
    A_IZ: float = 0.02
    B_IZ: float = 0.2
    C_IZ: float = -65.0
    D_IZ: float = 8.0
    V_TH: float = 30.0

    # Подпороговый ток
    I_SUB: float = 1.0

    # Длина моделирования
    T: float = 300.0

    # Начальные условия: отклонение от равновесия
    V0_SHIFT: float = -5.0

    # Пара шагов для оценки отношения ошибок
    DT_REF: float = 0.005
    H1: float = 0.05
    H2: float = 0.025

    # Серия шагов для log-log графика
    DT_REF_FINE: float = 0.001
    DT_SERIES: Tuple[float, ...] = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)

    SAVE_PREFIX: str = 'fig'

conv_cfg = ConvergenceConfig()

# ============================================================
# 2. ЧИСЛЕННЫЕ МЕТОДЫ
# ============================================================

def euler_explicit(v, u, I, dt, cfg=conv_cfg):
    """Явный метод Эйлера."""
    dv = 0.04 * v**2 + 5 * v + 140 - u + I
    du = cfg.A_IZ * (cfg.B_IZ * v - u)
    return v + dt * dv, u + dt * du

def euler_semi(v, u, I, dt, cfg=conv_cfg):
    """Полуявный метод Эйлера: u обновляется с использованием v_(n+1)."""
    v_new = v + dt * (0.04 * v**2 + 5 * v + 140 - u + I)
    u_new = u + dt * (cfg.A_IZ * (cfg.B_IZ * v_new - u))
    return v_new, u_new

def euler_semi_implicit(v, u, I, dt, cfg=conv_cfg):
    """
    Полунеявный метод Эйлера:
    - u вычисляется аналитически из неявной формулы;
    - v уточняется одной итерацией простой подстановки.
    """
    u_new = (u + dt * cfg.A_IZ * cfg.B_IZ * v) / (1 + dt * cfg.A_IZ)
    v_new = v + dt * (0.04 * v**2 + 5 * v + 140 - u_new + I)
    v_new = v + dt * (0.04 * v_new**2 + 5 * v_new + 140 - u_new + I)
    return v_new, u_new

def euler_implicit(v, u, I, dt, cfg=conv_cfg):
    """
    Неявный метод Эйлера.
    Система для (v_{n+1}, u_{n+1}) решается методом Ньютона.
    """
    max_iter = 20
    tol = 1e-10

    v_new = v
    u_new = u

    for _ in range(max_iter):
        F1 = v_new - v - dt * (0.04 * v_new**2 + 5 * v_new + 140 - u_new + I)
        F2 = u_new - u - dt * cfg.A_IZ * (cfg.B_IZ * v_new - u_new)

        norm = math.hypot(F1, F2)
        if norm < tol:
            break

        J11 = 1 - dt * (0.08 * v_new + 5)
        J12 = dt
        J21 = -dt * cfg.A_IZ * cfg.B_IZ
        J22 = 1 + dt * cfg.A_IZ

        det = J11 * J22 - J12 * J21
        if abs(det) < 1e-30:
            break

        inv_det = 1.0 / det
        v_new += -inv_det * (J22 * F1 - J12 * F2)
        u_new += -inv_det * (-J21 * F1 + J11 * F2)

    return v_new, u_new

def midpoint(v, u, I, dt, cfg=conv_cfg):
    """Классический метод средней точки."""
    dv1 = 0.04 * v**2 + 5 * v + 140 - u + I
    du1 = cfg.A_IZ * (cfg.B_IZ * v - u)

    v_mid = v + 0.5 * dt * dv1
    u_mid = u + 0.5 * dt * du1

    dv2 = 0.04 * v_mid**2 + 5 * v_mid + 140 - u_mid + I
    du2 = cfg.A_IZ * (cfg.B_IZ * v_mid - u_mid)

    return v + dt * dv2, u + dt * du2

def midpoint_semi(v, u, I, dt, cfg=conv_cfg):
    """Полуявный вариант метода средней точки."""
    v_mid = v + 0.5 * dt * (0.04 * v**2 + 5 * v + 140 - u + I)
    u_mid = u + 0.5 * dt * (cfg.A_IZ * (cfg.B_IZ * v_mid - u))

    v_new = v + dt * (0.04 * v_mid**2 + 5 * v_mid + 140 - u_mid + I)
    u_new = u + dt * (cfg.A_IZ * (cfg.B_IZ * v_mid - u_mid))
    return v_new, u_new

def midpoint_semi_implicit(v, u, I, dt, cfg=conv_cfg):
    """Полунеявный вариант метода средней точки."""
    u_mid = (u + 0.5 * dt * cfg.A_IZ * cfg.B_IZ * v) / (1 + 0.5 * dt * cfg.A_IZ)
    v_mid = v + 0.5 * dt * (0.04 * v**2 + 5 * v + 140 - u_mid + I)
    v_mid = v + 0.5 * dt * (0.04 * v_mid**2 + 5 * v_mid + 140 - u_mid + I)

    v_new = v + dt * (0.04 * v_mid**2 + 5 * v_mid + 140 - u_mid + I)
    u_new = u + dt * (cfg.A_IZ * (cfg.B_IZ * v_mid - u_mid))
    return v_new, u_new

CONVERGENCE_METHODS: Dict[str, Callable] = {
    'Явный Эйлер': euler_explicit,
    'Полуявный Эйлер': euler_semi,
    'Полунеявный Эйлер': euler_semi_implicit,
    'Неявный Эйлер': euler_implicit,
    'Средняя точка': midpoint,
    'Полуявная ср. точка': midpoint_semi,
    'Полунеявная ср. точка': midpoint_semi_implicit,
}

CONVERGENCE_GROUPS = {
    'Семейство Эйлера': [
        'Явный Эйлер',
        'Полуявный Эйлер',
        'Полунеявный Эйлер',
        'Неявный Эйлер',
    ],
    'Семейство средней точки': [
        'Средняя точка',
        'Полуявная ср. точка',
        'Полунеявная ср. точка',
    ],
}

conv_colors = {
    'Явный Эйлер': '#e74c3c',
    'Полуявный Эйлер': '#3498db',
    'Полунеявный Эйлер': '#9b59b6',
    'Неявный Эйлер': '#e67e22',
    'Средняя точка': '#2ecc71',
    'Полуявная ср. точка': '#1abc9c',
    'Полунеявная ср. точка': '#16a085',
}

# ============================================================
# 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def compute_subthreshold_equilibrium(cfg=conv_cfg):
    """
    Находит подпороговую точку равновесия модели Ижикевича
    для заданного постоянного тока I_SUB.
    """
    a_c = 0.04
    b_c = 5 - cfg.B_IZ
    c_c = 140 + cfg.I_SUB

    v_eq = (-b_c - np.sqrt(b_c**2 - 4 * a_c * c_c)) / (2 * a_c)
    u_eq = cfg.B_IZ * v_eq
    return v_eq, u_eq

def simulate_subthreshold(method_fn, dt, T, I_ext, v0, u0):
    """
    Моделирует подпороговую динамику без обработки спайка.
    Нужна именно для чистой оценки ошибки интегрирования.
    """
    n_steps = int(round(T / dt))
    V = np.zeros(n_steps + 1)
    V[0] = v0

    v, u = v0, u0
    for i in range(n_steps):
        v, u = method_fn(v, u, I_ext, dt)
        V[i + 1] = v

    return V

def compute_error_against_reference(method_fn, dt, dt_ref, T, I_ext, v0, u0):
    """
    Сравнивает решение с шагом dt с более точным эталоном,
    вычисленным с шагом dt_ref.
    """
    V_ref = simulate_subthreshold(method_fn, dt_ref, T, I_ext, v0, u0)
    V = simulate_subthreshold(method_fn, dt, T, I_ext, v0, u0)

    ratio = int(round(dt / dt_ref))
    V_ref_down = V_ref[::ratio]

    n = min(len(V), len(V_ref_down))
    err = np.abs(V[:n] - V_ref_down[:n])
    return err

# ============================================================
# 4. АНАЛИЗ ОТНОШЕНИЯ ОШИБОК
# ============================================================

def evaluate_error_ratio(cfg=conv_cfg):
    """
    Оценивает порядок точности по отношению ошибок
    для двух шагов h1 и h2.
    """
    v_eq, u_eq = compute_subthreshold_equilibrium(cfg)
    v0 = v_eq + cfg.V0_SHIFT
    u0 = u_eq

    print("=" * 65)
    print("  Проверка порядка аппроксимации численных методов")
    print("  Модель: Ижикевич | Подпороговый режим")
    print("=" * 65)

    print(f"\n  I = {cfg.I_SUB},  v_eq = {v_eq:.2f},  v0 = {v0:.2f},  u0 = {u0:.2f}")
    print(f"  h1 = {cfg.H1},  h2 = {cfg.H2},  h1/h2 = {cfg.H1 / cfg.H2:.0f}")
    print(f"  Ожидание: p=1 → ratio=2,  p=2 → ratio=4\n")

    print(f"  {'Метод':<26s}  {'max|err₁|':>12s}  {'max|err₂|':>12s}  {'ratio':>8s}  {'p≈':>6s}")
    print(f"  {'─' * 74}")

    ratio_results = {}

    for name, fn in CONVERGENCE_METHODS.items():
        err1 = compute_error_against_reference(fn, cfg.H1, cfg.DT_REF, cfg.T, cfg.I_SUB, v0, u0)
        err2 = compute_error_against_reference(fn, cfg.H2, cfg.DT_REF, cfg.T, cfg.I_SUB, v0, u0)

        me1 = np.max(err1)
        me2 = np.max(err2)

        ratio = me1 / me2 if me2 > 1e-15 else float('inf')
        p_est = np.log(ratio) / np.log(cfg.H1 / cfg.H2) if me2 > 1e-15 else float('nan')

        ratio_results[name] = {
            'err_h1': err1,
            'err_h2': err2,
            'max_err_h1': me1,
            'max_err_h2': me2,
            'ratio': ratio,
            'p_est': p_est,
        }

        print(f"  {name:<26s}  {me1:12.4e}  {me2:12.4e}  {ratio:8.2f}  {p_est:6.2f}")

    return ratio_results, (v_eq, u_eq)

def plot_error_curves(ratio_results, cfg=conv_cfg):
    """
    Строит графики ошибок интегрирования по группам методов.
    """
    for group_name, group_methods in CONVERGENCE_GROUPS.items():
        fig, axes = plt.subplots(
            len(group_methods), 1,
            figsize=(14, 3.2 * len(group_methods)),
            sharex=True
        )
        if len(group_methods) == 1:
            axes = [axes]

        for idx, name in enumerate(group_methods):
            res = ratio_results[name]
            err1 = res['err_h1']
            err2 = res['err_h2']

            ax = axes[idx]
            ax.semilogy(
                np.arange(len(err1)) * cfg.H1, err1 + 1e-16,
                color=conv_colors[name], linewidth=1.5, alpha=0.7,
                label=f'h={cfg.H1}, max={res["max_err_h1"]:.2e}'
            )
            ax.semilogy(
                np.arange(len(err2)) * cfg.H2, err2 + 1e-16,
                color=conv_colors[name], linewidth=1.5, linestyle='--',
                label=f'h={cfg.H2}, max={res["max_err_h2"]:.2e}'
            )
            ax.set_ylabel('|ошибка|')
            ax.set_title(f'{name}  →  ratio = {res["ratio"]:.2f},  порядок p ≈ {res["p_est"]:.2f}')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel('Время (мс)')
        plt.suptitle(f'{group_name} – ошибки интегрирования (I={cfg.I_SUB})', fontsize=14, y=1.01)
        plt.tight_layout()

        safe_name = group_name.replace(' ', '_')
        plt.savefig(f'{cfg.SAVE_PREFIX}_errors_{safe_name}.png', dpi=150, bbox_inches='tight')
        plt.show()

# ============================================================
# 5. LOG-LOG АНАЛИЗ СХОДИМОСТИ
# ============================================================

def evaluate_loglog_convergence(cfg=conv_cfg):
    """
    Строит зависимость max|V - V_ref| от dt в log-log масштабе
    и оценивает наклон прямой, соответствующий порядку точности.
    """
    v_eq, u_eq = compute_subthreshold_equilibrium(cfg)
    v0 = v_eq + cfg.V0_SHIFT
    u0 = u_eq

    print(f"\n  Итоговый порядок точности:")
    print(f"  {'Метод':<26s}  {'наклон (p)':>10s}")
    print(f"  {'─' * 42}")

    dt_arr = np.array(cfg.DT_SERIES)
    slope_results = {}

    fig, axes = plt.subplots(1, len(CONVERGENCE_GROUPS), figsize=(16, 7))
    if len(CONVERGENCE_GROUPS) == 1:
        axes = [axes]

    for ax, (group_name, group_methods) in zip(axes, CONVERGENCE_GROUPS.items()):
        for name in group_methods:
            fn = CONVERGENCE_METHODS[name]

            V_ref = simulate_subthreshold(fn, cfg.DT_REF_FINE, cfg.T, cfg.I_SUB, v0, u0)
            errs = []

            for dt in cfg.DT_SERIES:
                ratio = int(round(dt / cfg.DT_REF_FINE))
                V = simulate_subthreshold(fn, dt, cfg.T, cfg.I_SUB, v0, u0)
                V_ref_down = V_ref[::ratio]

                n = min(len(V), len(V_ref_down))
                errs.append(np.max(np.abs(V[:n] - V_ref_down[:n])))

            ax.loglog(
                cfg.DT_SERIES, errs, 'o-',
                color=conv_colors[name],
                label=name,
                linewidth=2,
                markersize=8
            )

            slope, _ = np.polyfit(np.log(cfg.DT_SERIES), np.log(errs), 1)
            slope_results[name] = slope
            print(f"  {name:<26s}  {slope:10.2f}")

        ax.loglog(dt_arr, 0.5 * dt_arr, '--', color='gray', alpha=0.5, label='O(h¹)')
        ax.loglog(dt_arr, 5 * dt_arr**2, ':', color='gray', alpha=0.5, label='O(h²)')

        ax.set_xlabel('dt (мс)', fontsize=12)
        ax.set_ylabel('max |V − V_ref|', fontsize=12)
        ax.set_title(group_name, fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, which='both', alpha=0.3)

    plt.suptitle('Сходимость методов интегрирования', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_convergence.png', dpi=150, bbox_inches='tight')
    plt.show()

    return slope_results

# ============================================================
# 6. ГЛАВНАЯ ФУНКЦИЯ СТЕНДА
# ============================================================

def main_convergence():
    """
    Полный запуск стенда проверки порядка аппроксимации:
    1. отношение ошибок для h1/h2;
    2. графики ошибок;
    3. log-log анализ сходимости.
    """
    ratio_results, equilibrium = evaluate_error_ratio(conv_cfg)
    plot_error_curves(ratio_results, conv_cfg)
    slope_results = evaluate_loglog_convergence(conv_cfg)

    print("\n✓ Графики: fig_errors_*.png, fig_convergence.png")

    return {
        'equilibrium': equilibrium,
        'ratio_results': ratio_results,
        'slope_results': slope_results,
    }

# 4. Вычислительный бенчмарк

# ============================================================
# Импорт библиотек
# ============================================================
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
import matplotlib.pyplot as plt

from numba import jit, cuda
from tqdm import tqdm

# ============================================================
# 1. КОНФИГУРАЦИЯ БЕНЧМАРКА
# ============================================================

@dataclass
class BenchmarkConfig:
    """
    Параметры стенда оценки вычислительной стоимости численных методов.
    """
    A_IZ: float = 0.02
    B_IZ: float = 0.2
    C_IZ: float = -65.0
    D_IZ: float = 8.0
    V_TH: float = 30.0

    T_SIM: float = 1000.0
    I_EXT: float = 10.0
    N_REPEATS: int = 100

    DT_VALUES: tuple = (0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0)
    SAVE_PREFIX: str = 'fig'

bench_cfg = BenchmarkConfig()

# ============================================================
# 2. ГЛОБАЛЬНЫЕ ЧИСЛОВЫЕ КОНСТАНТЫ ДЛЯ NUMBA
# ============================================================
# Numba нормально работает с простыми глобальными числами,
# но не с dataclass-объектами внутри @jit(nopython=True).

BM_A_IZ = bench_cfg.A_IZ
BM_B_IZ = bench_cfg.B_IZ
BM_C_IZ = bench_cfg.C_IZ
BM_D_IZ = bench_cfg.D_IZ
BM_V_TH = bench_cfg.V_TH

# ============================================================
# 3. CPU-РЕАЛИЗАЦИИ МЕТОДОВ
# ============================================================

@jit(nopython=True)
def simulate_euler_explicit(dt, T, I_ext):
    """Явный Эйлер – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0

    for _ in range(n_steps):
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + I_ext
        du = BM_A_IZ * (BM_B_IZ * v - u)

        v = v + dt * dv
        u = u + dt * du

        if v >= BM_V_TH:
            v = BM_C_IZ
            u = u + BM_D_IZ
            spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_euler_semi(dt, T, I_ext):
    """Полуявный Эйлер – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0

    for _ in range(n_steps):
        v_new = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_ext)
        u_new = u + dt * BM_A_IZ * (BM_B_IZ * v_new - u)

        v = v_new
        u = u_new

        if v >= BM_V_TH:
            v = BM_C_IZ
            u = u + BM_D_IZ
            spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_euler_semi_implicit(dt, T, I_ext):
    """Полунеявный Эйлер – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0
    denom_u = 1.0 + dt * BM_A_IZ

    for _ in range(n_steps):
        v_new = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_ext)
        u_new = (u + dt * BM_A_IZ * BM_B_IZ * v_new) / denom_u
        v_new = v + dt * (0.04 * v_new * v_new + 5.0 * v_new + 140.0 - u_new + I_ext)

        v = v_new
        u = u_new

        if v >= BM_V_TH:
            v = BM_C_IZ
            u = u + BM_D_IZ
            spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_euler_implicit(dt, T, I_ext):
    """Неявный Эйлер – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0

    max_newton_iter = 20
    tol = 1e-10

    for _ in range(n_steps):
        v_new = v
        u_new = u

        for _ in range(max_newton_iter):
            F1 = v_new - v - dt * (0.04 * v_new * v_new + 5.0 * v_new + 140.0 - u_new + I_ext)
            F2 = u_new - u - dt * BM_A_IZ * (BM_B_IZ * v_new - u_new)

            norm_F = math.sqrt(F1 * F1 + F2 * F2)
            if norm_F < tol:
                break

            J11 = 1.0 - dt * (0.08 * v_new + 5.0)
            J12 = dt
            J21 = -dt * BM_A_IZ * BM_B_IZ
            J22 = 1.0 + dt * BM_A_IZ

            det_J = J11 * J22 - J12 * J21
            if abs(det_J) < 1e-30:
                break

            inv_det = 1.0 / det_J
            dv = -inv_det * (J22 * F1 - J12 * F2)
            du = -inv_det * (-J21 * F1 + J11 * F2)

            v_new = v_new + dv
            u_new = u_new + du

        v = v_new
        u = u_new

        if v >= BM_V_TH:
            v = BM_C_IZ
            u = u + BM_D_IZ
            spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_midpoint(dt, T, I_ext):
    """Метод средней точки – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0

    for _ in range(n_steps):
        dv1 = 0.04 * v * v + 5.0 * v + 140.0 - u + I_ext
        du1 = BM_A_IZ * (BM_B_IZ * v - u)

        v_mid = v + 0.5 * dt * dv1
        u_mid = u + 0.5 * dt * du1

        spike_mid = False
        if v_mid >= BM_V_TH:
            v_mid = BM_C_IZ
            u_mid = u_mid + BM_D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_ext
        du2 = BM_A_IZ * (BM_B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + 0.5 * dt * dv2
            u = u_mid + 0.5 * dt * du2
            spike_count += 1
        else:
            v = v + dt * dv2
            u = u + dt * du2

            if v >= BM_V_TH:
                v = BM_C_IZ
                u = u + BM_D_IZ
                spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_midpoint_semi(dt, T, I_ext):
    """Полуявный метод средней точки – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0
    half_dt = 0.5 * dt

    for _ in range(n_steps):
        v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u + I_ext)
        u_mid = u + half_dt * (BM_A_IZ * (BM_B_IZ * v_mid - u))

        spike_mid = False
        if v_mid >= BM_V_TH:
            v_mid = BM_C_IZ
            u_mid = u_mid + BM_D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_ext
        du2 = BM_A_IZ * (BM_B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + half_dt * dv2
            u = u_mid + half_dt * du2
            spike_count += 1
        else:
            v = v + dt * dv2
            u = u + dt * du2

            if v >= BM_V_TH:
                v = BM_C_IZ
                u = u + BM_D_IZ
                spike_count += 1

    return spike_count

@jit(nopython=True)
def simulate_midpoint_semi_implicit(dt, T, I_ext):
    """Полунеявный метод средней точки – CPU/JIT."""
    n_steps = int(T / dt)
    v = BM_C_IZ
    u = BM_B_IZ * BM_C_IZ
    spike_count = 0
    half_dt = 0.5 * dt
    denom_u_half = 1.0 + half_dt * BM_A_IZ

    for _ in range(n_steps):
        u_mid = (u + half_dt * BM_A_IZ * BM_B_IZ * v) / denom_u_half
        v_mid = v + half_dt * (0.04 * v * v + 5.0 * v + 140.0 - u_mid + I_ext)
        v_mid = v + half_dt * (0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_ext)

        spike_mid = False
        if v_mid >= BM_V_TH:
            v_mid = BM_C_IZ
            u_mid = u_mid + BM_D_IZ
            spike_mid = True

        dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + I_ext
        du2 = BM_A_IZ * (BM_B_IZ * v_mid - u_mid)

        if spike_mid:
            v = v_mid + half_dt * dv2
            u = u_mid + half_dt * du2
            spike_count += 1
        else:
            v = v + dt * dv2
            u = u + dt * du2

            if v >= BM_V_TH:
                v = BM_C_IZ
                u = u + BM_D_IZ
                spike_count += 1

    return spike_count

BENCHMARK_METHODS: Dict[str, Callable] = {
    'Явный Эйлер': simulate_euler_explicit,
    'Полуявный Эйлер': simulate_euler_semi,
    'Полунеявный Эйлер': simulate_euler_semi_implicit,
    'Неявный Эйлер': simulate_euler_implicit,
    'Средняя точка': simulate_midpoint,
    'Полуявная ср. точка': simulate_midpoint_semi,
    'Полунеявная ср. точка': simulate_midpoint_semi_implicit,
}

bench_colors = {
    'Явный Эйлер': '#e74c3c',
    'Полуявный Эйлер': '#3498db',
    'Полунеявный Эйлер': '#9b59b6',
    'Неявный Эйлер': '#e67e22',
    'Средняя точка': '#2ecc71',
    'Полуявная ср. точка': '#1abc9c',
    'Полунеявная ср. точка': '#16a085',
}

bench_short_names = {
    'Явный Эйлер': 'EE',
    'Полуявный Эйлер': 'SE',
    'Полунеявный Эйлер': 'SIE',
    'Неявный Эйлер': 'IE',
    'Средняя точка': 'MP',
    'Полуявная ср. точка': 'SEMP',
    'Полунеявная ср. точка': 'SIMP',
}

# ============================================================
# 4. ПРОГРЕВ JIT
# ============================================================

def warmup_jit():
    """Первый вызов numba-компиляции."""
    print("\nПрогрев JIT-компиляции...")
    for _, fn in BENCHMARK_METHODS.items():
        _ = fn(0.1, 10.0, bench_cfg.I_EXT)
    print("JIT готов.\n")

# ============================================================
# 5. БЕНЧМАРК ВРЕМЕНИ
# ============================================================

def run_benchmark(cfg=bench_cfg):
    """
    Измеряет:
    - общее время выполнения симуляции;
    - время на один шаг интегрирования.
    """
    print("=" * 70)
    print("  Бенчмарк вычислительных затрат на моделирование одного нейрона")
    print(f"  GPU: {cuda.get_current_device().name}")
    print("=" * 70)

    warmup_jit()

    print("Запуск бенчмарка...")
    print(f"  T_SIM = {cfg.T_SIM} мс, N_REPEATS = {cfg.N_REPEATS}\n")

    results = {
        name: {'dt': [], 'time_total': [], 'time_per_step': [], 'n_steps': []}
        for name in BENCHMARK_METHODS
    }

    for dt in tqdm(cfg.DT_VALUES, desc="Шаги dt"):
        n_steps = int(cfg.T_SIM / dt)

        for name, fn in BENCHMARK_METHODS.items():
            times = []

            for _ in range(cfg.N_REPEATS):
                start = time.perf_counter()
                _ = fn(dt, cfg.T_SIM, cfg.I_EXT)
                end = time.perf_counter()
                times.append(end - start)

            avg_time = np.mean(times)
            time_per_step = avg_time / n_steps

            results[name]['dt'].append(dt)
            results[name]['time_total'].append(avg_time)
            results[name]['time_per_step'].append(time_per_step)
            results[name]['n_steps'].append(n_steps)

    return results

def compute_relative_cost(results):
    """
    Вычисляет относительные затраты методов по сравнению
    с базовой линией – явным Эйлером.
    """
    baseline = results['Явный Эйлер']['time_per_step']

    relative_cost = {}
    for name in BENCHMARK_METHODS:
        relative_cost[name] = [
            results[name]['time_per_step'][i] / baseline[i]
            for i in range(len(bench_cfg.DT_VALUES))
        ]

    return relative_cost

def print_benchmark_tables(results, relative_cost, cfg=bench_cfg):
    """
    Печатает сводные таблицы по абсолютным и относительным затратам.
    """
    print("\n" + "=" * 110)
    print("ВРЕМЯ НА ОДИН ШАГ ИНТЕГРИРОВАНИЯ (наносекунды)")
    print("=" * 110)

    print(f"{'dt (мс)':<10}", end="")
    for name in BENCHMARK_METHODS:
        print(f"{bench_short_names[name]:>12}", end="")
    print()
    print("-" * 110)

    for i, dt in enumerate(cfg.DT_VALUES):
        print(f"{dt:<10.3f}", end="")
        for name in BENCHMARK_METHODS:
            ns = results[name]['time_per_step'][i] * 1e9
            print(f"{ns:>12.1f}", end="")
        print()

    print("\n" + "=" * 110)
    print("ОТНОСИТЕЛЬНЫЕ ЗАТРАТЫ (базовая линия – Явный Эйлер = 1.0)")
    print("=" * 110)

    print(f"{'dt (мс)':<10}", end="")
    for name in BENCHMARK_METHODS:
        print(f"{bench_short_names[name]:>12}", end="")
    print()
    print("-" * 110)

    for i, dt in enumerate(cfg.DT_VALUES):
        print(f"{dt:<10.3f}", end="")
        for name in BENCHMARK_METHODS:
            print(f"{relative_cost[name][i]:>12.2f}", end="")
        print()

def compute_average_relative_cost(relative_cost):
    return {name: np.mean(relative_cost[name]) for name in BENCHMARK_METHODS}

def print_network_budget_table(avg_relative):
    print("\n" + "=" * 100)
    print("МАКСИМАЛЬНЫЙ РАЗМЕР СЕТИ ПРИ ФИКСИРОВАННОМ БЮДЖЕТЕ ВРЕМЕНИ")
    print("(Относительно Явного Эйлера = 1.0)")
    print("=" * 100)

    print(f"\n{'Метод':<24} {'Отн. затраты':>15} {'Макс. размер сети':>20}")
    print("-" * 60)

    for name in BENCHMARK_METHODS:
        rel = avg_relative[name]
        max_size = 1.0 / rel
        print(f"{name:<24} {rel:>15.2f}x {max_size:>20.2f}x")

def plot_benchmark_results(results, relative_cost, avg_relative, cfg=bench_cfg):
    """
    Строит все графики бенчмарка.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    for name in BENCHMARK_METHODS:
        ns = [t * 1e9 for t in results[name]['time_per_step']]
        ax.plot(cfg.DT_VALUES, ns, 'o-', color=bench_colors[name],
                label=name, linewidth=2, markersize=8)

    ax.set_xlabel('Шаг интегрирования dt (мс)', fontsize=12)
    ax.set_ylabel('Время на один шаг (наносекунды)', fontsize=12)
    ax.set_title('Вычислительные затраты на один шаг интегрирования', fontsize=14)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_time_per_step.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(15, 6))

    x = np.arange(len(cfg.DT_VALUES))
    width = 0.11
    n_methods = len(BENCHMARK_METHODS)

    for i, name in enumerate(BENCHMARK_METHODS):
        offset = (i - n_methods / 2 + 0.5) * width
        ax.bar(x + offset, relative_cost[name], width,
               color=bench_colors[name], label=name,
               edgecolor='black', linewidth=0.5)

    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{d} мс' for d in cfg.DT_VALUES])
    ax.set_xlabel('Шаг интегрирования dt', fontsize=12)
    ax.set_ylabel('Относительные затраты (EE = 1.0)', fontsize=12)
    ax.set_title('Относительные вычислительные затраты методов', fontsize=14)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_relative_cost.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))

    names_sorted = sorted(BENCHMARK_METHODS.keys(), key=lambda n: avg_relative[n])
    y_pos = np.arange(len(names_sorted))
    costs = [avg_relative[n] for n in names_sorted]
    cols = [bench_colors[n] for n in names_sorted]

    bars = ax.barh(y_pos, costs, color=cols, edgecolor='black', linewidth=0.5)
    for bar, cost in zip(bars, costs):
        width = bar.get_width()
        ax.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                f'{cost:.2f}x', va='center', fontsize=10)

    ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_sorted)
    ax.set_xlabel('Относительные затраты (Явный Эйлер = 1.0)', fontsize=12)
    ax.set_title('Средние вычислительные затраты методов', fontsize=14)
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_xlim(0, max(costs) + 1)
    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_avg_cost.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))

    max_sizes = [1.0 / avg_relative[n] for n in names_sorted]
    bars = ax.barh(y_pos, max_sizes, color=cols, edgecolor='black', linewidth=0.5)

    for bar, size in zip(bars, max_sizes):
        width = bar.get_width()
        ax.text(width + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{size:.2f}x', va='center', fontsize=10)

    ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_sorted)
    ax.set_xlabel('Относительный размер сети (Явный Эйлер = 1.0)', fontsize=12)
    ax.set_title('Максимальный размер сети при фиксированном бюджете времени', fontsize=14)
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_xlim(0, max(max_sizes) + 0.2)
    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_max_network_size.png', dpi=150, bbox_inches='tight')
    plt.show()

    theoretical_order = {
        'Явный Эйлер': 1,
        'Полуявный Эйлер': 1,
        'Полунеявный Эйлер': 1,
        'Неявный Эйлер': 1,
        'Средняя точка': 2,
        'Полуявная ср. точка': 2,
        'Полунеявная ср. точка': 2,
    }

    fig, ax = plt.subplots(figsize=(10, 7))

    for name in BENCHMARK_METHODS:
        ax.scatter(avg_relative[name], theoretical_order[name],
                   s=300, c=bench_colors[name], edgecolors='black',
                   linewidth=1.5, label=name, zorder=3)
        ax.annotate(
            bench_short_names[name],
            (avg_relative[name], theoretical_order[name]),
            xytext=(10, 5), textcoords='offset points',
            fontsize=10, fontweight='bold'
        )

    ax.set_xlabel('Относительные вычислительные затраты', fontsize=12)
    ax.set_ylabel('Порядок точности метода', fontsize=12)
    ax.set_title('Компромисс: точность vs. вычислительная стоимость', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(avg_relative.values()) + 1)
    ax.set_ylim(0, 5)

    ax.axhspan(1.5, 5, xmin=0, xmax=0.3, alpha=0.1, color='green')
    ax.text(0.5, 3.5, 'Идеальная\nобласть', fontsize=10, alpha=0.5, ha='center')

    plt.tight_layout()
    plt.savefig(f'{cfg.SAVE_PREFIX}_accuracy_vs_cost.png', dpi=150, bbox_inches='tight')
    plt.show()

def main_benchmark():
    """
    Полный запуск бенчмарка:
    1. измерение времени;
    2. расчет относительных затрат;
    3. вывод таблиц;
    4. построение графиков.
    """
    results = run_benchmark(bench_cfg)
    relative_cost = compute_relative_cost(results)
    avg_relative = compute_average_relative_cost(relative_cost)

    print_benchmark_tables(results, relative_cost, bench_cfg)
    print_network_budget_table(avg_relative)
    plot_benchmark_results(results, relative_cost, avg_relative, bench_cfg)

    print("\n" + "=" * 70)
    print("ИТОГОВАЯ СВОДКА ДЛЯ ВКР")
    print("=" * 70)
    print("\nВЫЧИСЛИТЕЛЬНЫЕ ЗАТРАТЫ (относительно Явного Эйлера):\n")

    for name in sorted(BENCHMARK_METHODS.keys(), key=lambda n: avg_relative[n]):
        print(f"   • {name}: {avg_relative[name]:.2f}x")

    return {
        'results': results,
        'relative_cost': relative_cost,
        'avg_relative': avg_relative,
    }

# 5. Сканирование параметров STDP

# ============================================================
# Импорт библиотек
# ============================================================
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ============================================================
# 1. КОНФИГУРАЦИЯ СКАНИРОВАНИЯ STDP
# ============================================================

@dataclass
class StdpScanConfig:
    """
    Параметры сканирования коэффициентов STDP.
    """
    DT_MS: float = 0.1

    AP_VALUES: tuple = (0.005, 0.01, 0.02, 0.04, 0.08)
    RATIO_VALUES: tuple = (0.8, 1.0, 1.25, 1.5, 2.0)

    SAVE_FIG: str = 'fig_stdp_scan.png'

stdp_scan_cfg = StdpScanConfig()

# ============================================================
# 2. ПОДГОТОВКА ДАННЫХ ДЛЯ STDP-СКАНИРОВАНИЯ
# ============================================================

def load_iris_for_stdp_scan():
    """
    Загружает Iris в том же формате, что и основной baseline-стенд.
    """
    iris = load_iris()
    X = MinMaxScaler().fit_transform(iris.data)
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=cfg.SEED,
        stratify=y
    )

    encoder = GaussianEncoder(
        n_features=4,
        n_per_feat=cfg.N_PER_FEAT_IRIS,
        max_rate=cfg.MAX_RATE
    )

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'encoder': encoder,
        'n_hid': cfg.N_HID,
        'n_out': 3,
        'conn_p': cfg.CONN_P,
        'batch_size': cfg.BATCH_SIZE,
    }

# ============================================================
# 3. СКАНИРОВАНИЕ ПАРАМЕТРОВ STDP
# ============================================================

def scan_stdp_params(X_train, y_train, X_test, y_test, encoder,
                     n_hid, n_out, conn_p, batch_size,
                     dt_ms=0.1, cfg_scan=stdp_scan_cfg):
    """
    Перебирает параметры STDP:
    - A+ (AP);
    - отношение A-/A+.

    Для каждой комбинации выполняет один baseline-прогон
    и сохраняет точность классификации.
    """
    scan_results = []

    for ap in cfg_scan.AP_VALUES:
        for ratio in cfg_scan.RATIO_VALUES:
            am = ap * ratio

            # Сохраняем старые значения и временно подменяем их
            old_ap, old_am = cfg.AP, cfg.AM
            cfg.AP, cfg.AM = ap, am

            res = run_experiment(
                method_name='Явный Эйлер',
                dt_ms=dt_ms,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                encoder=encoder,
                n_hid=n_hid,
                n_out=n_out,
                conn_p=conn_p,
                n_stdp_ep=cfg.N_STDP_EP,
                n_sup_ep=cfg.N_SUP_EP,
                batch_size=batch_size,
                seed=cfg.SEED
            )

            scan_results.append({
                'ap': ap,
                'am': am,
                'ratio': ratio,
                'test_accuracy': res['test_accuracy'],
                'avg_hidden_spikes': res['avg_hidden_spikes'],
                'train_time': res['train_time'],
            })

            print(f"  A⁺={ap:.3f}, A⁻/A⁺={ratio:.2f} → acc={res['test_accuracy']:.3f}")

            # Возвращаем старые параметры
            cfg.AP, cfg.AM = old_ap, old_am

    return scan_results

# ============================================================
# 4. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ STDP-СКАНИРОВАНИЯ
# ============================================================

def plot_stdp_scan(scan_results, cfg_scan=stdp_scan_cfg):
    """
    Строит график зависимости точности от A+ при разных отношениях A-/A+.
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    for ratio in cfg_scan.RATIO_VALUES:
        subset = [r for r in scan_results if r['ratio'] == ratio]

        ax.plot(
            [r['ap'] for r in subset],
            [r['test_accuracy'] for r in subset],
            'o-', linewidth=2, markersize=8,
            label=f'A⁻/A⁺ = {ratio}'
        )

    ax.set_xlabel('A⁺ (скорость потенциации)', fontsize=12)
    ax.set_ylabel('Точность на тесте', fontsize=12)
    ax.set_title('Влияние параметров STDP на качество классификации', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(cfg_scan.SAVE_FIG, dpi=150, bbox_inches='tight')
    plt.show()

def print_stdp_scan_table(scan_results):
    """
    Печатает компактную таблицу результатов сканирования.
    """
    print("\n" + "=" * 80)
    print(f"{'A+':>8} {'A-':>8} {'A-/A+':>8} {'Тест':>12} {'H-спайки':>14} {'Время':>10}")
    print("-" * 80)

    for row in scan_results:
        print(
            f"{row['ap']:>8.3f} {row['am']:>8.3f} {row['ratio']:>8.2f} "
            f"{row['test_accuracy']:>12.3f} {row['avg_hidden_spikes']:>14.1f} {row['train_time']:>10.1f}"
        )

    print("=" * 80)

# ============================================================
# 5. ГЛАВНАЯ ФУНКЦИЯ СКАНИРОВАНИЯ STDP
# ============================================================

def main_stdp_scan():
    """
    Полный запуск подбора параметров STDP на Iris.
    """
    print("=" * 70)
    print("  Сканирование параметров STDP")
    print("=" * 70)

    data = load_iris_for_stdp_scan()

    scan_results = scan_stdp_params(
        X_train=data['X_train'],
        y_train=data['y_train'],
        X_test=data['X_test'],
        y_test=data['y_test'],
        encoder=data['encoder'],
        n_hid=data['n_hid'],
        n_out=data['n_out'],
        conn_p=data['conn_p'],
        batch_size=data['batch_size'],
        dt_ms=stdp_scan_cfg.DT_MS,
        cfg_scan=stdp_scan_cfg
    )

    print_stdp_scan_table(scan_results)
    plot_stdp_scan(scan_results, stdp_scan_cfg)

    best = max(scan_results, key=lambda r: r['test_accuracy'])
    print("\nЛучший результат:")
    print(f"  A⁺ = {best['ap']:.3f}")
    print(f"  A⁻ = {best['am']:.3f}")
    print(f"  A⁻/A⁺ = {best['ratio']:.2f}")
    print(f"  test accuracy = {best['test_accuracy']:.3f}")

    return scan_results
