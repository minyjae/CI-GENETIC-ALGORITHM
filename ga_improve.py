"""
GA for MLP weights on WDBC
- Tournament selection (k=3)  [log parent indices & fitness]
- Uniform crossover (cx_rate=0.8, swap_prob=0.5)  [log swapped positions (sample)]
- Gaussian mutation (mut_prob=0.1, sigma=0.1)     [log mutated (child_idx,gene_idx,delta) sample]
- Fitness  : 1 / (1 + MSE)  (maximize)
- Validation: Stratified 10-fold Cross-Validation (~10% per fold)
- Verbose logs per generation: chromosomes, selection, crossover, mutation
"""

import random
import math
from typing import List, Tuple, Callable, Dict, Optional

# ---------- Types ----------
Vector = List[float]
Matrix = List[Vector]
Weights = List[Matrix]
Biases  = List[Vector]


# ---------- Data I/O ----------
def read_wdbc_data(path: str) -> Tuple[Matrix, List[int]]:
    X_raw: Matrix = []
    y_raw: List[int] = []

    def _to_float(x: str) -> float:
        return float(x.strip())

    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 32:
                raise ValueError(
                    f"บรรทัด {line_no}: คอลัมน์ = {len(parts)} (ต้อง 32) | เนื้อหา: {line[:80]}..."
                )
            diag = parts[1].strip()
            if diag == 'M':
                y_val = 1
            elif diag == 'B':
                y_val = 0
            else:
                raise ValueError(f"บรรทัด {line_no}: Diagnosis ไม่ใช่ 'M'/'B' แต่เป็น {diag!r}")

            try:
                feats = [_to_float(v) for v in parts[2:32]]
            except ValueError as e:
                raise ValueError(f"บรรทัด {line_no}: แปลง feature เป็น float ไม่ได้: {e}")

            if len(feats) != 30:
                raise ValueError(f"บรรทัด {line_no}: feature ไม่ใช่ 30 (ได้ {len(feats)})")

            X_raw.append(feats)
            y_raw.append(y_val)

    return X_raw, y_raw


# ---------- Min–Max per-feature ----------
def fit_minmax_per_feature(X: Matrix) -> Tuple[Vector, Vector]:
    if not X:
        raise ValueError("X ว่าง")
    d: int = len(X[0])
    mins: Vector = [float('inf')] * d
    maxs: Vector = [float('-inf')] * d
    for i, row in enumerate(X):
        if len(row) != d:
            raise ValueError(f"แถว {i}: จำนวนฟีเจอร์ไม่เท่ากัน")
        for j, v in enumerate(row):
            if v < mins[j]: mins[j] = v
            if v > maxs[j]: maxs[j] = v
    return mins, maxs

def normalization_per_feature(X: Matrix, mins: Vector, maxs: Vector, eps: float = 1e-12) -> Matrix:
    d: int = len(mins)
    Xn: Matrix = []
    for i, row in enumerate(X):
        if len(row) != d:
            raise ValueError(f"แถว {i}: จำนวนฟีเจอร์ไม่ตรงกับ mins/maxs")
        xn: Vector = []
        for j, v in enumerate(row):
            denom: float = maxs[j] - mins[j]
            xn.append(0.0 if denom <= eps else (v - mins[j]) / denom)
        Xn.append(xn)
    return Xn


# ---------- Forward-only MLP + MSE ----------
def sigmoid(x: float) -> float:
    if x > 60.0:
        return 1.0
    if x < -60.0:
        return 0.0
    if x >= 0:
        z = 1.0 + math.exp(-x)
        return 1.0 / z
    else:
        z = math.exp(x)
        return z / (1.0 + z)

def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))

def affine_forward(W: Matrix, b: Vector, x: Vector) -> Vector:
    return [dot(Wi, x) + bi for Wi, bi in zip(W, b)]

def mlp_forward_once(x: Vector, weights: Weights, biases: Biases) -> Vector:
    a: Vector = x[:]
    for l in range(len(weights)):
        z = affine_forward(weights[l], biases[l], a)
        a = [sigmoid(v) for v in z]
    return a

def mse_avg_over_dataset(X: Matrix, y: List[int], weights: Weights, biases: Biases) -> float:
    n: int = len(X)
    if n == 0:
        return 0.0
    total: float = 0.0
    for xi, yi in zip(X, y):
        y_pred: Vector = mlp_forward_once(xi, weights, biases)
        e: float = y_pred[0] - float(yi)
        total += e * e
    return total / n


# ---------- GA: encode/decode ----------
def count_params(layer_sizes: List[int]) -> int:
    total = 0
    for l in range(len(layer_sizes) - 1):
        fan_in  = layer_sizes[l]
        fan_out = layer_sizes[l + 1]
        total += fan_out * fan_in
        total += fan_out
    return total

def verify_chromosome(chrom: List[float], layer_sizes: List[int]) -> bool:
    return len(chrom) == count_params(layer_sizes)

def decode_chromosome_strict(chrom: List[float], layer_sizes: List[int]) -> Tuple[Weights, Biases]:
    if not verify_chromosome(chrom, layer_sizes):
        raise ValueError(f"Chromosome length mismatch: len={len(chrom)} expected={count_params(layer_sizes)}")
    weights: Weights = []
    biases: Biases = []
    idx = 0
    for l in range(len(layer_sizes) - 1):
        fan_in  = layer_sizes[l]
        fan_out = layer_sizes[l + 1]
        W: Matrix = []
        for _ in range(fan_out):
            row = chrom[idx: idx + fan_in]
            if len(row) != fan_in:
                raise ValueError(f"Decode error at layer {l}: weight row len={len(row)} expected={fan_in}")
            idx += fan_in
            W.append(row)
        weights.append(W)
        b = chrom[idx: idx + fan_out]
        if len(b) != fan_out:
            raise ValueError(f"Decode error at layer {l}: bias len={len(b)} expected={fan_out}")
        idx += fan_out
        biases.append(list(b))
    if idx != len(chrom):
        raise ValueError(f"Decode consumed {idx} but chrom has {len(chrom)}")
    return weights, biases


# ---------- GA: operators ----------
def fitness_from_mse(mse: float) -> float:
    return 1.0 / (1.0 + mse)

def evaluate_chromosome(
    chrom: List[float],
    layer_sizes: List[int],
    X: Matrix,
    y: List[int],
    forward_mse_fn: Callable[[Matrix, List[int], Weights, Biases], float],
) -> Tuple[float, float]:
    weights, biases = decode_chromosome_strict(chrom, layer_sizes)
    mse = forward_mse_fn(X, y, weights, biases)
    fit = fitness_from_mse(mse)
    return mse, fit

def tournament_select_idx(
    population: List[List[float]],
    fitnesses: List[float],
    k: int = 3
) -> int:
    """คืน 'index' ของผู้ชนะ เพื่อที่จะ log ว่าเลือกใคร"""
    best_idx = None
    for _ in range(k):
        idx = random.randrange(len(population))
        if best_idx is None or fitnesses[idx] > fitnesses[best_idx]:
            best_idx = idx
    return best_idx

def uniform_crossover(
    p1: List[float],
    p2: List[float],
    cx_rate: float = 0.8,
    swap_prob: float = 0.5
) -> Tuple[List[float], List[float], List[int], bool]:
    """
    คืน: (child1, child2, swapped_positions, did_cx)
    """
    if random.random() > cx_rate:
        return p1[:], p2[:], [], False
    c1 = p1[:]
    c2 = p2[:]
    swapped_pos: List[int] = []
    for i in range(len(p1)):
        if random.random() < swap_prob:
            c1[i], c2[i] = c2[i], c1[i]
            swapped_pos.append(i)
    return c1, c2, swapped_pos, True

def gaussian_mutation(
    chrom: List[float],
    mut_prob: float = 0.1,
    sigma: float = 0.1
) -> List[Tuple[int, float]]:
    """
    กลายพันธุ์แบบ Gaussian (in-place)
    คืนรายการ [(gene_idx, delta), ...] ที่ถูกปรับ เพื่อใช้ log
    """
    changes: List[Tuple[int, float]] = []
    for i in range(len(chrom)):
        if random.random() < mut_prob:
            u1 = max(1e-12, random.random())
            u2 = random.random()
            z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            delta = sigma * z0
            chrom[i] += delta
            changes.append((i, delta))
    return changes


# ---------- Utils for pretty printing ----------
def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def preview(ch: List[float], gene_preview: Optional[int] = 8) -> str:
    if gene_preview is None or gene_preview >= len(ch):
        return "[" + ", ".join(f"{v:.3f}" for v in ch) + "]"
    head = ", ".join(f"{v:.3f}" for v in ch[:gene_preview])
    return f"[{head}, ...] (len={len(ch)})"


# ---------- GA main loop with verbose logs ----------
def init_population(
    pop_size: int,
    chrom_len: int,
    lo: float = -0.5,
    hi: float = 0.5
) -> List[List[float]]:
    return [[lo + (hi - lo) * random.random() for _ in range(chrom_len)] for _ in range(pop_size)]

def run_ga(
    X: Matrix,
    y: List[int],
    layer_sizes: List[int],
    forward_mse_fn: Callable[[Matrix, List[int], Weights, Biases], float],
    seed: int = 1,
    pop_size: int = 30,
    generations: int = 20,
    tournament_k: int = 3,
    cx_rate: float = 0.8,
    swap_prob: float = 0.5,
    mut_prob: float = 0.1,
    mut_sigma: float = 0.1,
    elitism: int = 2,
    # ---- verbose logging ----
    log: bool = True,
    log_every: int = 1,
    verbose: bool = True,
    print_chrom_k: int = 3,
    gene_preview: Optional[int] = 8,
    log_pairs_limit: int = 5,
    log_mutations_limit: int = 10,
) -> Tuple[List[float], float, float]:
    """
    คืน: (best_chrom, best_mse, best_fitness)
    และพิมพ์: โครโมโซมตัวอย่าง, ขั้นตอน selection/crossover/mutation ของแต่ละเจน
    """
    if seed is not None:
        random.seed(seed)

    chrom_len = count_params(layer_sizes)
    population = init_population(pop_size, chrom_len, lo=-0.5, hi=0.5)

    # evaluate gen 0
    mses: List[float] = []
    fits: List[float] = []
    for chrom in population:
        mse, fit = evaluate_chromosome(chrom, layer_sizes, X, y, forward_mse_fn)
        mses.append(mse)
        fits.append(fit)

    best_idx = max(range(pop_size), key=lambda i: fits[i])
    best_chrom = population[best_idx][:]
    best_mse = mses[best_idx]
    best_fit = fits[best_idx]

    if log:
        print(f"[Gen 0] best_mse={best_mse:.6f} best_fit={best_fit:.6f} "
              f"| mean_mse={_mean(mses):.6f} mean_fit={_mean(fits):.6f}")
        if verbose:
            print("  Sample chromosomes (first K):")
            for i in range(min(print_chrom_k, len(population))):
                print(f"    idx={i:3d} fit={fits[i]:.6f} mse={mses[i]:.6f} chrom={preview(population[i], gene_preview)}")

    for gen in range(1, generations + 1):
        # ---------- logs for this generation ----------
        selection_logs: List[Tuple[int, int, float, float]] = []  # (p1_idx,p2_idx,fit1,fit2)
        crossover_logs: List[Tuple[int, int, int, List[int]]] = []  # (child_count, p1_idx, p2_idx, swapped_pos)
        mutation_logs: List[Tuple[int, int, float]] = []  # (child_global_idx, gene_idx, delta)

        tournaments_cnt = 0
        cx_pairs = 0
        mutated_genes_total = 0

        # 1) elitism
        ranked = sorted(range(len(population)), key=lambda i: fits[i], reverse=True)
        new_pop: List[List[float]] = [population[i][:] for i in ranked[:elitism]]

        # 2) offspring
        pair_count = 0
        while len(new_pop) < pop_size:
            p1_idx = tournament_select_idx(population, fits, k=tournament_k)
            p2_idx = tournament_select_idx(population, fits, k=tournament_k)
            tournaments_cnt += 2
            selection_logs.append((p1_idx, p2_idx, fits[p1_idx], fits[p2_idx]))

            p1 = population[p1_idx][:]
            p2 = population[p2_idx][:]
            c1, c2, swapped_pos, did_cx = uniform_crossover(p1, p2, cx_rate=cx_rate, swap_prob=swap_prob)
            if did_cx:
                cx_pairs += 1
                if pair_count < log_pairs_limit:
                    crossover_logs.append((pair_count, p1_idx, p2_idx, swapped_pos[:20]))  # limit show 20 positions
            pair_count += 1

            # mutation (collect logs)
            c1_changes = gaussian_mutation(c1, mut_prob=mut_prob, sigma=mut_sigma)
            c2_changes = gaussian_mutation(c2, mut_prob=mut_prob, sigma=mut_sigma)
            mutated_genes_total += len(c1_changes) + len(c2_changes)

            # map child index in next population (approx)
            if len(new_pop) < pop_size:
                child_global_idx = len(new_pop)
                for (gidx, delta) in c1_changes[:log_mutations_limit]:
                    mutation_logs.append((child_global_idx, gidx, delta))
                new_pop.append(c1)

            if len(new_pop) < pop_size:
                child_global_idx = len(new_pop)
                for (gidx, delta) in c2_changes[:log_mutations_limit]:
                    mutation_logs.append((child_global_idx, gidx, delta))
                new_pop.append(c2)

        population = new_pop

        # 3) evaluate
        mses = []
        fits = []
        for chrom in population:
            # guard decode/overflow via strict decoder & safe sigmoid already
            mse, fit = evaluate_chromosome(chrom, layer_sizes, X, y, forward_mse_fn)
            mses.append(mse)
            fits.append(fit)

        # 4) track best
        gen_best_idx = max(range(pop_size), key=lambda i: fits[i])
        gen_best_mse = mses[gen_best_idx]
        gen_best_fit = fits[gen_best_idx]
        if gen_best_fit > best_fit:
            best_fit = gen_best_fit
            best_mse = gen_best_mse
            best_chrom = population[gen_best_idx][:]

        # 5) logging
        if log and (gen % log_every == 0 or gen == generations):
            mean_mse = _mean(mses)
            mean_fit = _mean(fits)
            print(f"[Gen {gen}] Best mse={best_mse:.6f} fit={best_fit:.6f} | Mean mse={mean_mse:.6f} fit={mean_fit:.6f}")
            if verbose:
                # (A) show sample chromosomes
                print("  Sample chromosomes (first K):")
                for i in range(min(print_chrom_k, len(population))):
                    print(f"    idx={i:3d} fit={fits[i]:.6f} mse={mses[i]:.6f} chrom={preview(population[i], gene_preview)}")

                # (B) selection log (first few)
                print("  Selection examples (tournament winners):")
                for i, (i1, i2, f1, f2) in enumerate(selection_logs[:log_pairs_limit]):
                    print(f"    pair#{i}: p1_idx={i1} (fit={f1:.6f}), p2_idx={i2} (fit={f2:.6f})")

                # (C) crossover log (first few)
                print("  Crossover examples (uniform):")
                if not crossover_logs:
                    print("    (no crossover triggered)")
                else:
                    for pair_id, p1i, p2i, pos in crossover_logs:
                        pos_str = ", ".join(map(str, pos[:10]))
                        more = "" if len(pos) <= 10 else f" ... (+{len(pos)-10})"
                        print(f"    pair#{pair_id}: parents=({p1i},{p2i}) swapped_pos=[{pos_str}]{more}")

                # (D) mutation log (sample)
                print("  Mutation examples (gaussian):")
                if not mutation_logs:
                    print("    (no genes mutated)")
                else:
                    for j, (child_idx, gidx, delta) in enumerate(mutation_logs[:log_mutations_limit]):
                        print(f"    child_idx={child_idx:3d} gene={gidx:5d} delta={delta:+.4f}")
                    if len(mutation_logs) > log_mutations_limit:
                        print(f"    ... (+{len(mutation_logs) - log_mutations_limit} more)")

    return best_chrom, best_mse, best_fit


# ---------- Stratified 10-fold CV ----------
def stratified_kfold_indices(y: List[int], k: int, seed: int = 1) -> List[Tuple[List[int], List[int]]]:
    idx_class0: List[int] = [i for i, t in enumerate(y) if t == 0]
    idx_class1: List[int] = [i for i, t in enumerate(y) if t == 1]
    rnd = random.Random(seed)
    rnd.shuffle(idx_class0)
    rnd.shuffle(idx_class1)

    def chunk_indices(idxs: List[int], k: int) -> List[List[int]]:
        n = len(idxs)
        folds: List[List[int]] = []
        start = 0
        for f in range(k):
            size = (n // k) + (1 if f < (n % k) else 0)
            folds.append(idxs[start:start + size])
            start += size
        return folds

    folds0 = chunk_indices(idx_class0, k)
    folds1 = chunk_indices(idx_class1, k)

    folds: List[Tuple[List[int], List[int]]] = []
    for f in range(k):
        test_idx = folds0[f] + folds1[f]
        train_idx: List[int] = []
        for g in range(k):
            if g == f:
                continue
            train_idx.extend(folds0[g])
            train_idx.extend(folds1[g])
        rnd.shuffle(test_idx)
        rnd.shuffle(train_idx)
        folds.append((train_idx, test_idx))
    return folds

def predict_proba_batch(X: Matrix, weights: Weights, biases: Biases) -> List[float]:
    return [mlp_forward_once(xi, weights, biases)[0] for xi in X]

def accuracy_from_probs(probs: List[float], y_true: List[int], thresh: float = 0.5) -> float:
    correct = 0
    for p, yt in zip(probs, y_true):
        pred = 1 if p >= thresh else 0
        if pred == yt:
            correct += 1
    return correct / len(y_true) if y_true else 0.0

def cross_validate_10fold(
    X: Matrix,
    y: List[int],
    layer_sizes: List[int],
    seed: int = 1,
    pop_size: int = 30,
    generations: int = 20,
    tournament_k: int = 3,
    cx_rate: float = 0.8,
    swap_prob: float = 0.5,
    mut_prob: float = 0.1,
    mut_sigma: float = 0.1,
    elitism: int = 2,
    # inner GA logging:
    log_each_ga: bool = True,
    log_every_ga: int = 1,
    verbose_ga: bool = True,
) -> Dict[str, float]:
    k = 10
    folds = stratified_kfold_indices(y, k=k, seed=seed)

    train_best_mses: List[float] = []
    test_mses: List[float] = []
    test_accs: List[float] = []

    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test  = [X[i] for i in test_idx]
        y_test  = [y[i] for i in test_idx]

        mins, maxs = fit_minmax_per_feature(X_train)
        X_train_n = normalization_per_feature(X_train, mins, maxs)
        X_test_n  = normalization_per_feature(X_test,  mins, maxs)

        print(f"\n===== Fold {fold_id}/{k} =====")
        best_chrom, best_train_mse, best_fit = run_ga(
            X=X_train_n,
            y=y_train,
            layer_sizes=layer_sizes,
            forward_mse_fn=mse_avg_over_dataset,
            seed=seed + fold_id,
            pop_size=pop_size,
            generations=generations,
            tournament_k=tournament_k,
            cx_rate=cx_rate,
            swap_prob=swap_prob,
            mut_prob=mut_prob,
            mut_sigma=mut_sigma,
            elitism=elitism,
            log=log_each_ga,
            log_every=log_every_ga,
            verbose=verbose_ga,
            print_chrom_k=3,          # ปรับได้
            gene_preview=8,           # ปรับได้; None = พิมพ์ทุกยีน
            log_pairs_limit=5,        # ปรับได้
            log_mutations_limit=10,   # ปรับได้
        )

        train_best_mses.append(best_train_mse)

        W_best, b_best = decode_chromosome_strict(best_chrom, layer_sizes)
        test_mse = mse_avg_over_dataset(X_test_n, y_test, W_best, b_best)
        probs = predict_proba_batch(X_test_n, W_best, b_best)
        acc = accuracy_from_probs(probs, y_test, thresh=0.5)

        test_mses.append(test_mse)
        test_accs.append(acc)

        print(f"[Fold {fold_id}] train_best_mse={best_train_mse:.6f} | test_mse={test_mse:.6f} | test_acc={acc:.4f}")

    summary = {
        "train_best_mse_mean": _mean(train_best_mses),
        "test_mse_mean": _mean(test_mses),
        "test_acc_mean": _mean(test_accs),
    }
    return summary


# ---------- Main ----------
if __name__ == "__main__":
    X_raw, y_raw = read_wdbc_data("wdbc.data")
    layer_sizes = [30, 16, 8, 1]

    summary = cross_validate_10fold(
        X=X_raw,
        y=y_raw,
        layer_sizes=layer_sizes,
        seed=1,
        pop_size=30,         # ทำให้ log อ่านง่าย; เพิ่มได้ภายหลัง
        generations=20,      # ทำให้ log สั้นก่อน; เพิ่มได้ภายหลัง
        tournament_k=3,
        cx_rate=0.8,
        swap_prob=0.5,
        mut_prob=0.1,
        mut_sigma=0.1,
        elitism=2,
        log_each_ga=True,
        log_every_ga=1,      # log ทุกเจน
        verbose_ga=True,
    )

    print("\n=== 10-fold CV Summary ===")
    print(f"Mean Train-Best MSE : {summary['train_best_mse_mean']:.6f}")
    print(f"Mean Test MSE       : {summary['test_mse_mean']:.6f}")
    print(f"Mean Test Accuracy  : {summary['test_acc_mean']:.4f}")
