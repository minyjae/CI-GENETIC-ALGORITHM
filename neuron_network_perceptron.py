from utils import *

# คูณเมทริกซ์ 2D (แถว = นิวรอน) กับเวกเตอร์อินพุต แล้วบวกไบแส
# W: list[list[float]] ขนาด n_neurons × n_inputs
# b: list[float]       ขนาด n_neurons
def affine_forward(W, b, x):
    out = []
    for i in range(len(W)):
        out.append(dot(W[i], x) + b[i])
    return out

# ใช้กับหลายชั้น (hidden หลายชั้นก็ได้)
# weights: [W0, W1, ..., WL]   โดย Wk เป็น list[list[float]]
# biases : [b0, b1, ..., bL]   โดย bk เป็น list[float]
# hidden_activation: 'sigmoid' หรือ 'tanh' ก็เปลี่ยนได้ง่าย (ที่นี่ใช้ sigmoid ล้วนเพื่อเรียบง่าย)
def mlp_forward_only(x, weights, biases, hidden_activation='sigmoid', out_activation='sigmoid'):
    a = x[:]  # copy
    L = len(weights)  # จำนวนชั้นทั้งหมด (รวม output layer)
    for layer in range(L):
        z = affine_forward(weights[layer], biases[layer], a)
        # เลือก activation
        if layer < L - 1:  # hidden layers
            if hidden_activation == 'sigmoid':
                a = [sigmoid(v) for v in z]
            else:
                # fallback เป็น sigmoid
                a = [sigmoid(v) for v in z]
        else:  # output layer
            if out_activation == 'sigmoid':
                a = [sigmoid(v) for v in z]
            else:
                a = [sigmoid(v) for v in z]
    return a  # เวกเตอร์เอาต์พุตของชั้นสุดท้าย

# MSE แบบ เฉลี่ยต่อ sample และ (ถ้า output >1) เฉลี่ยข้ามมิติเอาต์พุตด้วย
def mse_avg_over_dataset(X, Y, weights, biases):
    n = len(X)
    if n == 0:
        return 0.0
    total = 0.0
    # ตรวจขนาดเอาต์พุตจากชั้นสุดท้าย
    out_dim = len(biases[-1])
    for i in range(n):
        y_true = Y[i]
        # รองรับทั้งกรณี y เป็นสเกลาร์ (0/1) หรือเป็นลิสต์ยาว out_dim
        if not isinstance(y_true, list):
            y_vec = [float(y_true)]
        else:
            y_vec = [float(v) for v in y_true]

        y_pred = mlp_forward_only(X[i], weights, biases)  # เวกเตอร์ความยาว out_dim
        # คำนวณ e^2
        if out_dim == 1:
            e = (y_pred[0] - y_vec[0])
            total += e * e
        else:
            sse = 0.0
            for k in range(out_dim):
                diff = (y_pred[k] - y_vec[k])
                sse += diff * diff
            total += (sse / out_dim)
    return total / n


# ============ ตัวช่วย: decode chromosome (ถ้า GA เก็บเป็นเวกเตอร์เดียว) ============
# hidden_sizes: เช่น [h] หรือ [h1, h2] ...
def decode_chromosome_to_params(chrom, input_size, hidden_sizes, output_size):
    """
    คืนค่า (weights, biases) พร้อมจัดรูปทรง:
      weights = [W0, W1, ..., WL]  (W0: hidden1×input, W1: hidden2×hidden1, ..., WL: out×hidden_last)
      biases  = [b0, b1, ..., bL]  (b0: hidden1, b1: hidden2, ..., bL: out)
    """
    sizes = [input_size] + hidden_sizes + [output_size]
    idx = 0
    weights = []
    biases = []
    for layer in range(len(sizes) - 1):
        fan_in = sizes[layer]
        fan_out = sizes[layer + 1]
        # ดึง weights fan_out * fan_in ค่า
        W = []
        for _ in range(fan_out):
            row = []
            for _ in range(fan_in):
                row.append(chrom[idx])
                idx += 1
            W.append(row)
        weights.append(W)
        # ดึง bias fan_out ค่า
        b = []
        for _ in range(fan_out):
            b.append(chrom[idx])
            idx += 1
        biases.append(b)
    # ตรวจว่าถอดครบ
    if idx != len(chrom):
        raise ValueError(f"ความยาวโครโมโซมไม่พอดีกับสถาปัตยกรรม: ใช้ไป {idx} จาก {len(chrom)}")
    return weights, biases

def chromosome_length(input_size, hidden_sizes, output_size):
    sizes = [input_size] + hidden_sizes + [output_size]
    total = 0
    for layer in range(len(sizes) - 1):
        fan_in = sizes[layer]
        fan_out = sizes[layer + 1]
        total += fan_out * fan_in  # weights
        total += fan_out           # biases
    return total
