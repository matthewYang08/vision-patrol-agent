"""数据工程: 增强策略配置与清单(复盘2024 D:\\比赛\\数据集处理真实处理脚本).

诚实边界: 真实处理脚本为旋转/不带旋转、zac白化、降低亮度、改名字; 本模块只做
策略参数化、清单生成与校验, 不含真实图片读写(无原始样本/无cv2), 不冒充实际增强.
"""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class AugmentSpec:
    name: str
    rotate: bool = False
    angle_range: tuple = (0, 0)
    whiten: bool = False            # zac白化
    brightness: float = 1.0         # <1 降低亮度
    rename: bool = False

# 与真实处理脚本对应的增强项
SPECS = {
    "baseline": AugmentSpec("baseline"),
    "rotate": AugmentSpec("rotate", rotate=True, angle_range=(-15, 15), rename=True),
    "zac_whiten": AugmentSpec("zac_whiten", whiten=True, rename=True),
    "low_light": AugmentSpec("low_light", brightness=0.6, rename=True),
    "rotate_low_light": AugmentSpec("rotate_low_light", rotate=True,
                                    angle_range=(-15, 15), brightness=0.6, rename=True),
}

def validate(spec):
    """校验增强参数合法性, 返回错误列表(空=合法)."""
    errs = []
    if spec.brightness <= 0:
        errs.append("brightness 必须 > 0")
    if spec.rotate and spec.angle_range[0] > spec.angle_range[1]:
        errs.append("angle_range 下界不能大于上界")
    return errs

def manifest(modules, spec_names):
    """生成增强清单: 模块 x 增强策略, 供数据处理脚本核对覆盖."""
    unknown = [n for n in spec_names if n not in SPECS]
    if unknown:
        raise ValueError(f"未知增强策略: {unknown}")
    items = [{"module": m, "spec": asdict(SPECS[n]), "valid": not validate(SPECS[n])}
             for m in modules for n in spec_names]
    return {"modules": len(modules), "specs": len(spec_names),
            "total": len(items), "items": items}
