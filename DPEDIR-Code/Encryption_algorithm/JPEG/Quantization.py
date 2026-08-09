import numpy as np

LUMA_Q50 = np.array([
    [16,11,10,16,24,40,51,61], [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56], [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77], [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101], [72,92,95,98,112,100,103,99],
], dtype=np.float32)

CHROMA_Q50 = np.array([
    [17,18,24,47,99,99,99,99], [18,21,26,66,99,99,99,99],
    [24,26,56,99,99,99,99,99], [47,66,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99], [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99], [99,99,99,99,99,99,99,99],
], dtype=np.float32)

def quality_table(quality: int, component: str = 'Y') -> np.ndarray:
    quality = int(np.clip(quality, 1, 100))
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    base = LUMA_Q50 if component == 'Y' else CHROMA_Q50
    table = np.floor((base * scale + 50.0) / 100.0)
    table = np.clip(table, 1, 255)
    return table.astype(np.float32)
