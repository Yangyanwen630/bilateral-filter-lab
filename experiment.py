"""图像滤波课堂实验。运行：python experiment.py

只依赖 NumPy、Pillow，不调用现成的滤波函数。
输入为讲义插图中裁出的 256×256 灰度图，输出保存在 results/。
"""
from pathlib import Path
import csv
import json
import platform
import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"


def to_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def histogram(image):
    counts = np.zeros(256, dtype=np.int64)
    for value in image.ravel():
        counts[int(value)] += 1
    return counts


def salt_pepper(image, density, seed=2026):
    rng = np.random.default_rng(seed)
    values = rng.random(image.shape)
    noisy = image.copy()
    noisy[values < density / 2] = 0
    noisy[values >= 1 - density / 2] = 255
    return noisy


def gaussian_noise(image, std=15, seed=2027):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, std, image.shape)
    return to_uint8(image.astype(np.float64) + noise)


def average_filter(image):
    # 和讲义相同的 3×3 加权模板，权重之和为 1。
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    src = image.astype(np.float64)
    result = src.copy()
    height, width = src.shape
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            patch = src[y - 1:y + 2, x - 1:x + 2]
            result[y, x] = np.sum(patch * kernel)
    return to_uint8(result)


def median_filter(image):
    result = image.copy()
    height, width = image.shape
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            values = sorted(image[y - 1:y + 2, x - 1:x + 2].ravel())
            result[y, x] = values[4]
    return result


def bilateral_filter(image, size=7, sigma_s=3.0, sigma_r=30.0):
    if size < 1 or size % 2 != 1 or sigma_s <= 0 or sigma_r <= 0:
        raise ValueError("窗口须为正奇数，两个 sigma 须大于 0")
    # 先转浮点，避免 uint8 相减时发生溢出。
    src = image.astype(np.float64)
    result = src.copy()
    radius = size // 2
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    spatial = np.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_s ** 2))
    height, width = src.shape
    # 边界处保持输入值；不在原图上边读边修改。
    for y in range(radius, height - radius):
        for x in range(radius, width - radius):
            patch = src[y-radius:y+radius+1, x-radius:x+radius+1]
            diff = patch - src[y, x]
            gray = np.exp(-(diff ** 2) / (2 * sigma_r ** 2))
            weights = spatial * gray
            result[y, x] = np.sum(weights * patch) / np.sum(weights)
    return to_uint8(result)


def measure(reference, image):
    # 统一排除最外侧 3 像素，避免不同窗口的边界处理影响比较。
    difference = reference[3:-3, 3:-3].astype(float) - image[3:-3, 3:-3]
    mse = float(np.mean(difference ** 2))
    psnr = float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")
    return mse, psnr


def font(size):
    for path in [Path("C:/Windows/Fonts/simsun.ttc"),
                 Path("C:/Windows/Fonts/msyh.ttc"),
                 Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")]:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def centered(draw, x, y, text, size=24):
    draw.text((x, y), text, fill="black", font=font(size), anchor="mt")


def save_grid(items, filename, columns=2, crop=None):
    side = 330
    cell_w, cell_h, gap = 365, 390, 18
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_w + gap, rows * cell_h + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, array) in enumerate(items):
        x = gap + (i % columns) * cell_w
        y = gap + (i // columns) * cell_h
        im = Image.fromarray(array)
        if crop is not None:
            im = im.crop(crop)
        im = im.resize((side, side), Image.Resampling.NEAREST)
        canvas.paste(im.convert("RGB"), (x + 9, y))
        centered(draw, x + 9 + side / 2, y + side + 14, label)
    canvas.save(OUT / filename)


def save_histogram(image, counts):
    canvas = Image.new("RGB", (1050, 430), "white")
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(image).resize((350, 350)).convert("RGB"), (20, 12))
    centered(draw, 195, 375, "原始灰度图像", 25)
    left, right, top, bottom = 480, 1020, 40, 340
    ymax = int(np.ceil(counts.max() / 100) * 100)
    for value in range(0, ymax + 1, 200):
        yy = bottom - value / ymax * (bottom - top)
        draw.line((left, yy, right, yy), fill=(220, 220, 220))
        draw.text((left - 12, yy), str(value), fill="black", font=font(19), anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill="black", width=2)
    points = [(left + i / 255 * (right-left), bottom - int(v) / ymax * (bottom-top))
              for i, v in enumerate(counts)]
    draw.line(points, fill="black", width=2)
    for v in [0, 64, 128, 192, 255]:
        xx = left + v / 255 * (right-left)
        draw.text((xx, bottom + 10), str(v), fill="black", font=font(19), anchor="mt")
    draw.text((left, 10), "像素数", fill="black", font=font(20))
    centered(draw, (left+right)/2, 375, "灰度级", 25)
    canvas.save(OUT / "01_histogram.png")


def main():
    OUT.mkdir(exist_ok=True)
    image = np.asarray(Image.open(BASE / "data" / "lena_gray.png").convert("L"))
    counts = histogram(image)
    save_histogram(image, counts)
    with (OUT / "histogram.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["gray_level", "pixel_count"])
        writer.writerows(enumerate(counts.tolist()))

    rows = []
    for density in [0.02, 0.05, 0.10]:
        noisy = salt_pepper(image, density)
        outputs = [("noisy", noisy), ("average", average_filter(noisy)),
                   ("median", median_filter(noisy)),
                   ("bilateral", bilateral_filter(noisy))]
        tag = f"sp_{int(density * 100):02d}"
        for name, output in outputs:
            Image.fromarray(output).save(OUT / f"{tag}_{name}.png")
            mse, psnr = measure(image, output)
            rows.append({"noise": tag, "method": name, "MSE": mse, "PSNR_dB": psnr})
        if density == 0.02:
            save_grid([("含噪图（2%椒盐）", noisy), ("3×3加权邻域平均", outputs[1][1]),
                       ("3×3中值滤波", outputs[2][1]), ("7×7双边滤波", outputs[3][1])],
                      "02_salt_pepper_compare.png")

    noisy = gaussian_noise(image)
    avg = average_filter(noisy)
    med = median_filter(noisy)
    bf = bilateral_filter(noisy)
    for name, output in [("noisy", noisy), ("average", avg), ("median", med), ("bilateral", bf)]:
        Image.fromarray(output).save(OUT / f"gaussian_15_{name}.png")
        mse, psnr = measure(image, output)
        rows.append({"noise": "gaussian_15", "method": name, "MSE": mse, "PSNR_dB": psnr})
    save_grid([("含噪图（高斯σ=15）", noisy), ("3×3加权邻域平均", avg),
               ("3×3中值滤波", med), ("7×7双边滤波", bf)], "03_gaussian_compare.png")

    params = []
    items = []
    for sigma_r in [10.0, 30.0, 60.0]:
        output = bilateral_filter(noisy, sigma_r=sigma_r)
        mse, psnr = measure(image, output)
        params.append({"size": 7, "sigma_s": 3, "sigma_r": sigma_r,
                       "MSE": mse, "PSNR_dB": psnr})
        items.append((f"σr={int(sigma_r)}", output))
    save_grid(items, "04_parameters.png", columns=3)
    save_grid([("原图局部", image), ("加权平均局部", avg), ("双边滤波局部", bf)],
              "05_detail.png", columns=3, crop=(135, 105, 215, 185))
    for filename, records in [("metrics.csv", rows), ("parameters.csv", params)]:
        with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = {"shape": list(image.shape), "pixels": int(counts.sum()),
               "min": int(image.min()), "max": int(image.max()),
               "mean": float(image.mean()), "peak_gray": int(counts.argmax()),
               "peak_count": int(counts.max()), "metrics": rows, "parameters": params,
               "runtime": {"Python": platform.python_version(), "NumPy": np.__version__,
                           "Pillow": pillow_version}}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
