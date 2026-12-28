"""程序化生成两张可复现的测试图(非真实巡检照片), 供端到端链路现场演示."""
import os
from PIL import Image, ImageDraw
import numpy as np

OUT = os.path.dirname(__file__)

def make_fire():
    w, h = 160, 120
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:] = (40, 45, 55)                       # 暗色墙体背景
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # 橙黄火焰色块(高R/中G/低B)
    d.polygon([(55, 110), (70, 40), (85, 75), (100, 25), (115, 110)], fill=(240, 120, 30))
    d.ellipse((70, 60, 105, 108), fill=(255, 170, 40))
    img.save(os.path.join(OUT, "sample_fire.png"))

def make_normal():
    w, h = 160, 120
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:] = (120, 140, 165)                    # 蓝天灰墙
    arr[80:, :] = (60, 130, 70)                 # 绿色植被
    Image.fromarray(arr).save(os.path.join(OUT, "sample_normal.png"))

if __name__ == "__main__":
    make_fire(); make_normal()
    print("generated sample_fire.png / sample_normal.png (合成测试图, 非真实巡检照片)")
