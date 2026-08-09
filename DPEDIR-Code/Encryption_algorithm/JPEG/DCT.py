import cv2
import numpy as np

def dct2(block: np.ndarray) -> np.ndarray:
    return cv2.dct(block.astype(np.float32))

def idct2(coeff: np.ndarray) -> np.ndarray:
    return cv2.idct(coeff.astype(np.float32))
