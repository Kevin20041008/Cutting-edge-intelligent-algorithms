import random
import math
import time
import matplotlib.pyplot as plt

# =========================
# 1. 最小时间间隔矩阵 S
# =========================
S = {
    1: {1:96, 2:200, 3:181, 4:228},
    2: {1:72, 2:80,  3:70,  4:110},
    3: {1:72, 2:100, 3:70,  4:130},
    4: {1:72, 2:80,  3:70,  4:90}
}

# =========================
# 2. 表2飞机数据
# =========================
plt_time = [
    0,79,144,204,264,320,528,635,730,766,
    790,920,1046,1106,1136,1166,1233,1642,
    1715,1770,2074,2168,2259,2427,2481,
    2679,2883,2982,3046,3091
]

types = [
    1,1,1,2,1,1,2,1,2,2,
    1,1,3,4,2,2,2,1,1,
    3,1,1,4,2,1,2,3,
    2,1,1
]

N = len(plt_time)

# =========================
# 3. 调度评价函数
# =========================
def evaluate_schedule(order):
    land = {}
    prev = None
    for i in order:
        if prev is None:
            land[i] = plt_time[i]
        else:
            land[i] = max(
                plt_time[i],
                land[prev] + S[types[prev]][types[i]]
            )
        prev = i
    wait = [land[i] - plt_time[i] for i in order]
    return sum(wait) / len(wait)

# =========================
# 4. FCFS
# =========================
def schedule_fcfs():
    return sorted(range(N), key=lambda x: plt_time[x])

# =========================
# 5. 贪心局部交换
# =========================
def greedy_local_swap(order):
    best = order[:]
    best_val = evaluate_schedule(best)
    improved = True
    while improved:
        improved = False
        for i in range(len(order)-1):
            new = best[:]
            new[i], new[i+1] = new[i+1], new[i]
            val = evaluate_schedule(new)
            if val < best_val:
                best, best_val = new, val
                improved = True
    return best, best_val

# =========================
# 6. 模拟退火（含收敛记录）
# =========================
def simulated_annealing(order, T0=100, alpha=0.95, Tmin=1e-3):
    current = order[:]
    best = current[:]
    best_val = evaluate_schedule(best)
    history = [best_val]

    T = T0
    while T > Tmin:
        i = random.randint(0, N-2)
        neighbor = current[:]
        neighbor[i], neighbor[i+1] = neighbor[i+1], neighbor[i]

        delta = evaluate_schedule(neighbor) - evaluate_schedule(current)
        if delta < 0 or random.random() < math.exp(-delta / T):
            current = neighbor
            val = evaluate_schedule(current)
            if val < best_val:
                best, best_val = current, val

        history.append(best_val)
        T *= alpha

    return best, best_val, history

# =========================
# 7. 遗传算法（含收敛记录）
# =========================
def genetic_algorithm(pop_size=50, generations=200):
    def random_ind():
        ind = list(range(N))
        random.shuffle(ind)
        return ind

    population = [random_ind() for _ in range(pop_size)]
    history = []

    for _ in range(generations):
        fitness = [evaluate_schedule(ind) for ind in population]
        history.append(min(fitness))

        elite_idx = sorted(range(pop_size), key=lambda x: fitness[x])[:pop_size//2]
        elite = [population[i] for i in elite_idx]

        offspring = []
        while len(offspring) < pop_size:
            p1, p2 = random.sample(elite, 2)
            cut = random.randint(1, N-2)
            child = p1[:cut] + [x for x in p2 if x not in p1[:cut]]
            offspring.append(child)

        population = offspring

    best = min(population, key=lambda x: evaluate_schedule(x))
    return best, evaluate_schedule(best), history

# =========================
# 8. 主实验流程
# =========================
if __name__ == "__main__":

    # ---- FCFS ----
    fcfs_order = schedule_fcfs()
    print("FCFS 平均等待时间:", evaluate_schedule(fcfs_order))

    # ---- Greedy ----
    greedy_order, greedy_val = greedy_local_swap(fcfs_order)
    print("贪心交换 平均等待时间:", greedy_val)

    # ---- SA ----
    sa_order, sa_val, sa_hist = simulated_annealing(fcfs_order)
    print("模拟退火 平均等待时间:", sa_val)

    # ---- GA ----
    ga_order, ga_val, ga_hist = genetic_algorithm()
    print("遗传算法 平均等待时间:", ga_val)

    # =========================
    # 9. 收敛曲线绘图
    # =========================
    plt.figure()
    plt.plot(sa_hist, label="SA")
    plt.plot(ga_hist, label="GA")
    plt.xlabel("Iteration / Generation")
    plt.ylabel("Average Waiting Time (s)")
    plt.legend()
    plt.grid(True)
    plt.savefig("compare_convergence.pdf")
    plt.close()

    # 单独曲线
    plt.figure()
    plt.plot(sa_hist)
    plt.xlabel("Iteration")
    plt.ylabel("Average Waiting Time (s)")
    plt.grid(True)
    plt.savefig("sa_convergence.pdf")
    plt.close()

    plt.figure()
    plt.plot(ga_hist)
    plt.xlabel("Generation")
    plt.ylabel("Average Waiting Time (s)")
    plt.grid(True)
    plt.savefig("ga_convergence.pdf")
    plt.close()

    # =========================
    # 10. 时间-解质量图
    # =========================
    results = []

    for name, func in [
        ("FCFS", lambda: evaluate_schedule(fcfs_order)),
        ("Greedy", lambda: greedy_val),
        ("SA", lambda: sa_val),
        ("GA", lambda: ga_val)
    ]:
        start = time.time()
        val = func()
        cost = time.time() - start
        results.append((name, cost, val))

    times = [r[1] for r in results]
    quality = [r[2] for r in results]
    labels = [r[0] for r in results]

    plt.figure()
    plt.plot(times, quality, marker='o')
    for i, label in enumerate(labels):
        plt.text(times[i], quality[i], label)
    plt.xlabel("Computation Time (s)")
    plt.ylabel("Average Waiting Time (s)")
    plt.grid(True)
    plt.savefig("time_vs_quality.pdf")
    plt.close()
