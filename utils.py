def sigmoid(x):
    # ควรป้องกัน overflow เล็กน้อยถ้าข้อมูลแรงมาก (ในงานนี้ปกติไม่จำเป็น)
    if x >= 0:
        z = 1 + pow(2.718281828459045, -x)
        return 1.0 / z
    else:
        z = pow(2.718281828459045, x)
        return z / (1.0 + z)

def dot(vec_a, vec_b):
    s = 0.0
    for a, b in zip(vec_a, vec_b):
        s += a * b
    return s