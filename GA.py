"""
STEP !!!

MAIN = GA random weight and bias fit for nueron network => fitness func is avg error of neuron network perceptron (forward prop)
        => selection => crossover => mutation => next generation
1. ทำ fitness ฟังก์ชัน คือ nueron network preceptron ด้วย input 30 feature ใน wdbc.data 
    แล้วหาว่า weight และ bias (cromosome) ที่สุ่มได้นั้น ให้ค่า avg erorr เท่าไหร่ เมื่อเทียบกับ desired ใน wdbc.data 
"""
import random
from typing import List, Tuple

Vector = List[float]
Matrix = List[Vector]


def read_wdbc_data(path: str) -> Tuple[Matrix, List[int]]: # ตัด column id ออก เหลือ x 30 feature และ y class lable
    x_raw:Matrix = []
    y_raw:List[int] = []
    
    def _to_float(x) -> float:
        return float(x.strip())
    
    with open(path, 'r', encoding='utf-8') as f:
        line_no = 0
        for line in f:
            line_no += 1
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) != 32:
                raise ValueError(
                    f"บรรทัดที่ {line_no}: จำนวนคอลัมน์ = {len(parts)} (ต้องเป็น 32) | เนื้อหา: {line[:80]}..."
                )   
            
            diag = parts[1].strip()
            if diag == 'M':
                y_val = 1
            elif diag == 'B':
                y_val = 0
            else:
                raise ValueError(
                    f"บรรทัดที่ {line_no}: Diagnosis ไม่ใช่ 'M' หรือ 'B' แต่เป็น {diag!r}"
                )
                
            try:
                feature = [_to_float(v) for v in parts[2:32]]
            except ValueError as e:
                raise ValueError(
                    f"บรรทัดที่ {line_no}: แปลงค่า feature เป็น float ไม่ได้: {e}"
                )
            
            if len(feature) != 30:
                raise ValueError(
                    f"บรรทัดที่ {line_no}: จำนวน feature ไม่ใช่ 30 (ได้ {len(feature)})"
                )
            
            
            x_raw.append(feature)
            y_raw.append(y_val)
        
        
        return x_raw, y_raw
    
def fit_minmax_per_feature(X: Matrix) -> Tuple[Vector, Vector]:
    if not X:
        raise ValueError("none X")
    d = len(X[0])   
    mins: Vector = [float('inf')] * d
    maxs: Vector = [float('-inf')] * d
    
    for row in X:
        if len(row) != d:
            raise ValueError("จำนวน feature ไม่เท่ากัน")
        for j,v in enumerate(row):
            if v < mins[j]: mins[j] = v
            if v > maxs[j]: maxs[j] = v
    return mins, maxs

def normalization_per_feature(X:Matrix, mins:Vector, maxs:Vector) -> Matrix:
    d = len(mins)
    Xn: Matrix = []
    for i, row in enumerate(X):
        if len(row) != d:
            raise ValueError(f"แถว {i} มีจำนวนฟีเจอร์ไม่ตรงกับ mins/maxs")
        xn:Vector = []
        for j,v in enumerate(row):
            denom = maxs[j] - mins[j]
            xn.append(0.0 if denom <= 1e-12 else ((v-mins[j])/ denom))
        Xn.append(xn)
    
    return Xn

def neuron_network_perceptron(feature_norm:Matrix ,desired:List[int], layer_sizes:List[int], seed:int, weights:List[float], biases:List[float]):
    if seed is None :
        random.seed(seed)
    
# def selection():

# def crossover():
    
# def mutation():
    
def ga(feature_norm:Matrix, desired:List[int], layer_sizes:List[int], seed:int):
    if seed is None:
        random.seed(seed)
    lo, hi = (-0.5,0.5)
    bias_init = 0.0
    weights= []
    biases = []
    
    for l in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[l]
        fan_out = layer_sizes[l+1]
        
        w_layer = [[lo + (hi-lo)*random.random() for _ in range(fan_in)]for _ in range(fan_out)]
        b_layer = [bias_init for _ in range(fan_out)]
        
        weights.append(w_layer)
        biases.append(b_layer)
    
    err = neuron_network_perceptron(feature_norm, desired, layer_sizes, seed, weights, biases)
    # แบ่ง cross validation 10% ส่งเข้าไป
    
    # กำหนด population = 10% = n(training set)
    # random weight and bias for neuron networ
    
    selection()
    crossover()
    mutation()
    
    # next generation loop = new weight_bias_ga
    
if __name__ == "__main__":
    feature, desired = read_wdbc_data("wdbc.data")
    mins,maxs = fit_minmax_per_feature(feature)
    feature_norm = normalization_per_feature(feature,mins,maxs)
    layer_sizes = [30,16,8,1]
    seed = 1
    
    ga(feature_norm, desired, layer_sizes, seed)