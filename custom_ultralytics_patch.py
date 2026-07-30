"""Runtime registration for this project's custom Ultralytics modules."""

import ast
import contextlib

import torch

from custom_modules.cbs import CBS
from custom_modules.cloatt import CloAtt
from custom_modules.d_c2f import DC2f
from custom_modules.flrdown import FLRDown
from custom_modules.lschn import LSCHN
from custom_modules.mda import MDA
from custom_modules.swin_block import SwinBlock


def patch_ultralytics():
    """Teach the installed Ultralytics package how to parse the custom YAML blocks."""
    import ultralytics.nn.tasks as tasks

    custom_modules = {
        "CBS": CBS,
        "CloAtt": CloAtt,
        "DC2f": DC2f,
        "FLRDown": FLRDown,
        "LSCHN": LSCHN,
        "MDA": MDA,
        "SwinBlock": SwinBlock,
    }
    tasks.__dict__.update(custom_modules)

    def parse_model(d, ch, verbose=True):
        legacy = True
        max_channels = float("inf")
        nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
        reg_max = d.get("reg_max", 16)
        depth, width, _ = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
        scale = d.get("scale")
        if scales:
            if not scale:
                scale = next(iter(scales.keys()))
                tasks.LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
            depth, width, max_channels = scales[scale]

        if act:
            tasks.Conv.default_act = eval(act)
            if verbose:
                tasks.LOGGER.info(f"{tasks.colorstr('activation:')} {act}")

        if verbose:
            tasks.LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")

        g = tasks.__dict__
        ch = [ch]
        layers, save, c2 = [], [], ch[-1]
        base_modules = frozenset(
            {
                g["Classify"],
                g["Conv"],
                g["ConvTranspose"],
                g["GhostConv"],
                g["Bottleneck"],
                g["GhostBottleneck"],
                g["SPP"],
                g["SPPF"],
                g["C2fPSA"],
                g["C2PSA"],
                g["DWConv"],
                g["Focus"],
                g["BottleneckCSP"],
                g["C1"],
                g["C2"],
                g["C2f"],
                g["C3k2"],
                g["RepNCSPELAN4"],
                g["ELAN1"],
                g["ADown"],
                g["AConv"],
                g["SPPELAN"],
                g["C2fAttn"],
                g["C3"],
                g["C3TR"],
                g["C3Ghost"],
                torch.nn.ConvTranspose2d,
                g["DWConvTranspose2d"],
                g["C3x"],
                g["RepC3"],
                g["PSA"],
                g["SCDown"],
                g["C2fCIB"],
                g["A2C2f"],
                CBS,
                FLRDown,
                DC2f,
                CloAtt,
                MDA,
                LSCHN,
                SwinBlock,
            }
        )
        repeat_modules = frozenset(
            {
                g["BottleneckCSP"],
                g["C1"],
                g["C2"],
                g["C2f"],
                g["C3k2"],
                g["C2fAttn"],
                g["C3"],
                g["C3TR"],
                g["C3Ghost"],
                g["C3x"],
                g["RepC3"],
                g["C2fPSA"],
                g["C2fCIB"],
                g["C2PSA"],
                g["A2C2f"],
            }
        )

        for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
            m = (
                getattr(torch.nn, m[3:])
                if "nn." in m
                else getattr(__import__("torchvision").ops, m[16:])
                if "torchvision.ops." in m
                else g[m]
            )
            for j, a in enumerate(args):
                if isinstance(a, str):
                    with contextlib.suppress(ValueError):
                        args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
            n = n_ = max(round(n * depth), 1) if n > 1 else n

            if m in base_modules:
                c1, c2 = ch[f], args[0]
                if c2 != nc:
                    c2 = tasks.make_divisible(min(c2, max_channels) * width, 8)
                if m is g["C2fAttn"]:
                    args[1] = tasks.make_divisible(min(args[1], max_channels // 2) * width, 8)
                    args[2] = int(
                        max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2]
                    )
                args = [c1, c2, *args[1:]]
                if m in repeat_modules:
                    args.insert(2, n)
                    n = 1
                if m is g["C3k2"]:
                    legacy = False
                    if scale in "mlx":
                        args[3] = True
                if m is g["A2C2f"]:
                    legacy = False
                    if scale in "lx":
                        args.extend((True, 1.2))
                if m is g["C2fCIB"]:
                    legacy = False
            elif m is g["AIFI"]:
                args = [ch[f], *args]
            elif m in frozenset({g["HGStem"], g["HGBlock"]}):
                c1, cm, c2 = ch[f], args[0], args[1]
                args = [c1, cm, c2, *args[2:]]
                if m is g["HGBlock"]:
                    args.insert(4, n)
                    n = 1
            elif m is g["ResNetLayer"]:
                c2 = args[1] if args[3] else args[1] * 4
            elif m is torch.nn.BatchNorm2d:
                args = [ch[f]]
            elif m is g["Concat"]:
                c2 = sum(ch[x] for x in f)
            elif m in frozenset(
                {
                    g["Detect"],
                    g["WorldDetect"],
                    g["YOLOEDetect"],
                    g["Segment"],
                    g["Segment26"],
                    g["YOLOESegment"],
                    g["YOLOESegment26"],
                    g["Pose"],
                    g["Pose26"],
                    g["OBB"],
                    g["OBB26"],
                }
            ):
                args.extend([reg_max, end2end, [ch[x] for x in f]])
                if m in {g["Segment"], g["YOLOESegment"], g["Segment26"], g["YOLOESegment26"]}:
                    args[2] = tasks.make_divisible(min(args[2], max_channels) * width, 8)
                if m in {
                    g["Detect"],
                    g["YOLOEDetect"],
                    g["Segment"],
                    g["Segment26"],
                    g["YOLOESegment"],
                    g["YOLOESegment26"],
                    g["Pose"],
                    g["Pose26"],
                    g["OBB"],
                    g["OBB26"],
                }:
                    m.legacy = legacy
            elif m is g["SemanticSegment"]:
                args.append([ch[x] for x in f])
            elif m is g["v10Detect"]:
                args.append([ch[x] for x in f])
            elif m is g["ImagePoolingAttn"]:
                args.insert(1, [ch[x] for x in f])
            elif m is g["RTDETRDecoder"]:
                args.insert(1, [ch[x] for x in f])
            elif m is g["CBLinear"]:
                c2 = args[0]
                c1 = ch[f]
                args = [c1, c2, *args[1:]]
            elif m is g["CBFuse"]:
                c2 = ch[f[-1]]
            elif m in frozenset({g["TorchVision"], g["Index"]}):
                c2 = args[0]
                args = [*args[1:]]
            else:
                c2 = ch[f]

            m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            if verbose:
                tasks.LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
        return torch.nn.Sequential(*layers), sorted(save)

    tasks.parse_model = parse_model
