import numpy as np
from sklearn.neighbors import NearestNeighbors
from skimage import io, color, img_as_ubyte
import cv2

# === SET PARAMETERS HERE ===
ref_dir = "ref_images"        # Folder with reference color images
target_path = "target.jpg"    # Grayscale image
output_path = "colorized.png" # Output file name
samples_per_image = 2000
k = 5
patch_size = 3
apply_bilateral = True
# ============================

def load_rgb(path):
    img = io.imread(path)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    return img_as_ubyte(img)

def rgb2lab(img_uint8):
    return color.rgb2lab(img_uint8.astype(np.float64) / 255.0)

def lab2rgb_uint8(lab):
    rgb = color.lab2rgb(lab)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

def sample_reference_pixels():
    from glob import glob
    import os
    X_list, Y_list = [], []
    half = patch_size // 2
    for p in glob(f"{ref_dir}/*"):
        img = load_rgb(p)
        lab = rgb2lab(img)
        L, A, B = lab[...,0], lab[...,1], lab[...,2]
        h, w = L.shape
        num = min(samples_per_image, h*w)
        ys = np.random.randint(half, h-half, size=num)
        xs = np.random.randint(half, w-half, size=num)
        for y, x in zip(ys, xs):
            patch = L[y-half:y+half+1, x-half:x+half+1].flatten()
            feat = np.concatenate(([L[y,x], x/w, y/h], patch))
            X_list.append(feat)
            Y_list.append([A[y,x], B[y,x]])
    return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)

def build_knn(X):
    nn = NearestNeighbors(n_neighbors=k, algorithm='auto', n_jobs=-1)
    nn.fit(X)
    return nn

def construct_features_for_image(L):
    h, w = L.shape
    half = patch_size // 2
    padded = np.pad(L, pad_width=half, mode='reflect')
    feats = []
    for i in range(h):
        for j in range(w):
            patch = padded[i:i+patch_size, j:j+patch_size].flatten()
            feats.append(np.concatenate(([L[i,j], j/w, i/h], patch)))
    return np.array(feats, dtype=np.float32)

def colorize_image(nn, Y):
    tgt = load_rgb(target_path)
    L = rgb2lab(tgt)[...,0]
    feats = construct_features_for_image(L)
    neigh_idx = nn.kneighbors(feats, return_distance=False)
    ab_pred = Y[neigh_idx].mean(axis=1).reshape(L.shape[0], L.shape[1], 2)
    lab_out = np.zeros((*L.shape, 3))
    lab_out[...,0] = L
    lab_out[...,1:] = ab_pred
    rgb_out = lab2rgb_uint8(lab_out)
    if apply_bilateral:
        bgr = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)
        bgr = cv2.bilateralFilter(bgr, 7, 75, 75)
        rgb_out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    io.imsave(output_path, rgb_out)
    print(f"Saved colorized image as {output_path}")

# === MAIN EXECUTION ===
print("Sampling reference pixels...")
X, Y = sample_reference_pixels()
print(f"Collected {X.shape[0]} samples")
print("Building KNN...")
nn = build_knn(X)
print("Colorizing image...")
colorize_image(nn, Y)
