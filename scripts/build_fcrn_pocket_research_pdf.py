"""Create the FcRn UCB-site Spiral-MD research report as a publication PDF."""

import csv
import json
from pathlib import Path
import re

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

import build_spiral_md_announcement_pdf as style


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/h100-fcrn-10ns-analysis-20261009"
SUMMARY = EVIDENCE / "fcrn-pocket-replicates-summary-20261011.json"
STRUCTURE = EVIDENCE / "pymol-render/overall-canary.png"
OVERVIEW = EVIDENCE / "fcrn-pocket-replicates-overview.png"
OUTPUT = ROOT / "output/pdf/FcRn_动态口袋研究_Spiral-MD_2026-10-11.pdf"

W, H = style.W, style.H
LEFT, RIGHT, CW = style.LEFT, style.RIGHT, style.CW
INK, TEAL, MUTED, LINE, PALE = style.INK, style.TEAL, style.MUTED, style.LINE, style.PALE
AMBER = HexColor("#B56B29")
AMBER_LIGHT = HexColor("#F9F1E9")
CORAL = HexColor("#C7553D")


def label(pdf, text, x, y, size=9, color=INK, bold=False):
    style.label(pdf, text, x, y, size, color, bold)


def right_label(pdf, text, x, y, size=9, color=INK, bold=False):
    style.right_label(pdf, text, x, y, size, color, bold)


def para(pdf, text, x, y, width=CW, size=9.3, leading=16, color=INK, after=0):
    pdf.setFillColor(color)
    pdf.setFont("YaHei", size)
    line = ""
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_./:+%-]*|[ \t]+|.", text):
        if pdfmetrics.stringWidth(token, "YaHei", size) > width:
            if line:
                pdf.drawString(x, y, line.rstrip())
                y -= leading
                line = ""
            for char in token:
                if line and pdfmetrics.stringWidth(line + char, "YaHei", size) > width:
                    pdf.drawString(x, y, line)
                    y -= leading
                    line = ""
                line += char
            continue
        candidate = line + token
        if line and pdfmetrics.stringWidth(candidate, "YaHei", size) > width:
            pdf.drawString(x, y, line.rstrip())
            y -= leading
            line = token.lstrip()
        else:
            line = candidate
    if line:
        pdf.drawString(x, y, line.rstrip())
        y -= leading
    return y - after


def rule(pdf, y):
    style.rule(pdf, y)


def header(pdf, page, section):
    label(pdf, "SPIRAL-MD  /  FcRn", LEFT, H - 38, 10, TEAL, True)
    right_label(pdf, "动态口袋研究  ·  非商业学术用途", W - RIGHT, H - 38, 8.4, MUTED)
    rule(pdf, H - 50)
    label(pdf, section, LEFT, H - 82, 16.5, INK, True)
    return H - 110


def footer(pdf, page):
    rule(pdf, 52)
    label(pdf, "FcRn UCB 位点  |  Spiral-MD  |  2026-10-11", LEFT, 35, 7.5, MUTED)
    right_label(pdf, f"{page} / 6", W - RIGHT, 35, 7.5, MUTED)


def section(pdf, text, y):
    label(pdf, text, LEFT, y, 11.2, TEAL, True)
    return y - 25


def note(pdf, n, title, body, y):
    pdf.setFillColor(style.TEAL_LIGHT)
    pdf.roundRect(LEFT, y - 12, 25, 25, 4, stroke=0, fill=1)
    label(pdf, str(n), LEFT + 8, y - 4, 10, TEAL, True)
    label(pdf, title, LEFT + 38, y - 2, 10.3, INK, True)
    y -= 30
    return para(pdf, body, LEFT + 38, y, CW - 38, 9.0, 15.5, after=13)


def draw_image_contain(pdf, path, x, y, width, height):
    image = ImageReader(str(path))
    iw, ih = image.getSize()
    scale = min(width / iw, height / ih)
    dw, dh = iw * scale, ih * scale
    pdf.drawImage(image, x + (width - dw) / 2, y + (height - dh) / 2,
                  width=dw, height=dh, mask="auto")


def core_averages(seed, peak_ps):
    path = (EVIDENCE / "apo" / f"seed-{seed}" /
            "cavity-analysis/core/ligand-anchor/ligand-anchor-canary.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for time in (0, peak_ps):
        values = [float(row["ligand_near_2p5A_A3"]) for row in rows
                  if int(row["time_ps"]) == time]
        if len(values) != 4:
            raise ValueError(f"Expected four crystal anchors at {seed}/{time}")
        result[time] = sum(values) / 4
    return result[0], result[peak_ps]


def load_data():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    peaks = {"20261021": 2800, "20261022": 700, "20261023": 6200}
    rows = []
    for seed, peak_ps in peaks.items():
        apo = data["apo"][seed]
        core_initial, core_peak = core_averages(seed, peak_ps)
        whole_delta = apo["volume_A3"]["max"] - apo["volume_A3"]["initial"]
        core_delta = core_peak - core_initial
        outer_fraction = 1 - core_delta / whole_delta
        rows.append({
            "seed": seed,
            "apo": apo,
            "holo": data["holo"][seed],
            "peak_ps": peak_ps,
            "core_initial": core_initial,
            "core_peak": core_peak,
            "whole_delta": whole_delta,
            "core_delta": core_delta,
            "outer_fraction": outer_fraction,
        })
    assert len(rows) == 3
    assert [round(row["outer_fraction"] * 100, 1) for row in rows] == [94.5, 87.8, 92.8]
    assert sum(row["apo"]["identified_frames"] for row in rows) == 303
    assert sum(row["holo"]["frames"] for row in rows) == 1503
    return data, rows


def cover(pdf):
    pdf.setFillColor(TEAL)
    pdf.rect(0, H - 12, W, 12, stroke=0, fill=1)
    label(pdf, "SPIRAL-MD  /  FcRn RESEARCH", LEFT, H - 57, 11, TEAL, True)
    right_label(pdf, "研究报告  ·  2026-10-11", W - RIGHT, H - 57, 8.5, MUTED)
    rule(pdf, H - 73)
    label(pdf, "FcRn 已知 UCB 位点的", LEFT, H - 135, 24, INK, True)
    label(pdf, "动态口袋研究", LEFT, H - 170, 27, INK, True)
    label(pdf, "Spiral-MD 六条 10 ns apo / ER7 holo 轨迹", LEFT, H - 204, 10.3, MUTED)

    pdf.setFillColor(PALE)
    pdf.rect(LEFT, 315, CW, 275, stroke=0, fill=1)
    draw_image_contain(pdf, STRUCTURE, LEFT + 16, 322, 320, 260)
    x = LEFT + 332
    label(pdf, "3 + 3", x, 525, 22, TEAL, True)
    label(pdf, "独立速度种子", x, 505, 8.5, MUTED)
    label(pdf, "10 ns", x, 455, 20, TEAL, True)
    label(pdf, "每条生产轨迹", x, 435, 8.5, MUTED)
    label(pdf, "H100", x, 382, 19, TEAL, True)
    label(pdf, "Spiral-MD v26", x, 362, 8.5, MUTED)
    label(pdf, "FcRn α 链(蓝) / β2m(橙) 与 UCB 邻域(绿)示意；不是腔体体积测量。",
          LEFT + 14, 324, 7.8, MUTED)

    y = 275
    label(pdf, "核心结论", LEFT, y, 11, TEAL, True)
    y -= 26
    y = para(pdf,
             "三条 apo 重复均出现已知 UCB 位点邻近连通空间的瞬时扩张，但峰值新增体积的 87.8%-94.5% 位于晶体配体投影核心之外。三条构造的 ER7 holo 轨迹在 10 ns 内保持局部起始位姿附近。结果支持外围空间的动态性，尚不证明整分子配体入口开放或 IgG 功能性变构。",
             LEFT, y, CW, 10.0, 18, INK, after=22)
    rule(pdf, y)
    y -= 25
    y = para(pdf,
             "研究定位：基于已知 α 链-β2m 界面的 UCB 结合位点，做假说生成级计算诊断；不是未知口袋盲搜、结合自由能测量或药效结论。",
             LEFT, y, CW, 8.8, 15.5, MUTED)
    assert y > 65, y
    footer(pdf, 1)
    pdf.showPage()


def methods(pdf):
    y = header(pdf, 2, "01  先验、体系与分析合同")
    y = section(pdf, "已知位点，不是重新发现", y)
    y = para(pdf,
             "6C98/6C99 晶体结构和原始 NMR/SPR 研究已支持 FcRn α 链-β2m 界面的 UCB-84/UCB-303 小分子结合位点；6C97 提供 apo 结构参考。本研究检验该已知位点周边在溶液模拟中的动态几何，而不是宣称发现新口袋。文献中的远端化学位移变化只提示潜在变构关联，不等于已证实 IgG 回收抑制。",
             LEFT, y, CW, 9.2, 16, INK, after=23)
    y = section(pdf, "模拟体系", y)
    y = note(pdf, 1, "apo 与构造的 holo",
             "apo 沿用 116,766 原子显式溶剂底座；holo 将 6C98 ER7 坐标投影至 apo 底座并置换重叠水，为 116,764 原子。蛋白 ff14SB/TIP3P，ER7 GAFF2/AM1-BCC；两项类比扭转参数高罚分，尚未 QM 复核。holo 不是直接溶剂化的完整 6C98 受体。", y)
    y = note(pdf, 2, "Spiral-MD 生产合同",
             "H100 单卡、v26 P6 / 80³ 网格、2 fs、300 K V-rescale、NVT、氢键 LINCS。apo/holo 各三种子 20261021/22/23；每臂 10 ps 热化后运行 5,000,000 步 (10 ns)。组内共享起始蛋白构象，只改变初速度和恒温器种子。", y)
    y = section(pdf, "操作性终点", y + 4)
    definitions = [
        ("整腔体", "22 个 UCB 邻域残基定位的连通腔体；pyKVFinder 0.6 Å 网格，1.4/4.0 Å 内/外探针，每 100 ps 一帧。"),
        ("配体核心", "四份晶体配体投影至同帧 apo 后，距任一配体重原子 2.5 Å 内的腔体格点体积，取四锚点平均。"),
        ("holo 位姿", "蛋白 Cα 对齐后的 ER7 20 个重原子 RMSD；参考为各臂热化后起始姿态，不是晶体坐标。"),
    ]
    for title, body in definitions:
        label(pdf, title, LEFT, y, 9.5, TEAL, True)
        y = para(pdf, body, LEFT + 66, y, CW - 66, 8.7, 15, INK, after=12)
    y = para(pdf,
             "采样与质量：apo 303 个 100 ps 几何帧、holo 1,503 个 20 ps 位姿帧。六条轨迹均完成并通过输出哈希与数值告警检查；但独立重复单位只有三个速度种子，逐帧数据不能当独立样本。",
             LEFT, y - 3, CW, 8.8, 15, MUTED)
    assert y > 65, y
    footer(pdf, 2)
    pdf.showPage()


def apo_results(pdf, rows):
    y = header(pdf, 3, "02  apo：大腔体峰主要发生在核心外")
    y = para(pdf,
             "三个 apo 速度重复在不同时间出现瞬时大体积峰。表中核心体积由四份晶体配体投影平均所得，按每条轨迹自己的 0 ns 与峰值比较。",
             LEFT, y, CW, 9.3, 16, INK, after=27)

    heads = ["种子", "中位体积", "峰值 @ ns", "核心起点→峰值", "核心外新增"]
    xs = [LEFT + 9, LEFT + 102, LEFT + 196, LEFT + 309, LEFT + 421]
    pdf.setFillColor(INK)
    pdf.rect(LEFT, y - 28, CW, 35, stroke=0, fill=1)
    for x, head in zip(xs, heads):
        label(pdf, head, x, y - 15, 8.3, HexColor("#FFFFFF"), True)
    y -= 28
    for i, row in enumerate(rows):
        pdf.setFillColor(PALE if i % 2 == 0 else HexColor("#FFFFFF"))
        pdf.rect(LEFT, y - 40, CW, 40, stroke=0, fill=1)
        apo = row["apo"]
        cells = [
            row["seed"], f"{apo['volume_A3']['median']:.1f} Å³",
            f"{apo['volume_A3']['max']:.1f} / {row['peak_ps']/1000:.1f}",
            f"{row['core_initial']:.1f}→{row['core_peak']:.1f}",
            f"{row['outer_fraction']*100:.1f}%",
        ]
        for j, cell in enumerate(cells):
            label(pdf, cell, xs[j], y - 25, 8.6, TEAL if j == 4 else INK, j in (0, 4))
        y -= 40
    rule(pdf, y - 2)
    y -= 45
    y = section(pdf, "峰值新增体积的空间归因", y)
    label(pdf, "晶体配体邻近核心", LEFT, y, 8.5, TEAL, True)
    label(pdf, "核心以外", LEFT + 148, y, 8.5, AMBER, True)
    y -= 31
    bar_x = LEFT + 92
    bar_width = CW - 110
    for row in rows:
        label(pdf, row["seed"][-2:], LEFT, y + 1, 9.2, INK, True)
        pdf.setFillColor(AMBER_LIGHT)
        pdf.rect(bar_x, y - 3, bar_width, 16, stroke=0, fill=1)
        pdf.setFillColor(TEAL)
        pdf.rect(bar_x, y - 3, bar_width * (1 - row["outer_fraction"]), 16,
                 stroke=0, fill=1)
        right_label(pdf, f"{row['outer_fraction']*100:.1f}% 外", W - RIGHT, y + 1,
                    8.8, AMBER, True)
        y -= 37
    y -= 8
    y = para(pdf,
             "三峰的整腔体新增量为 529-1,033 Å³，而配体邻近核心仅增加约 42-74 Å³。因此“整腔体变大”不能等同于“晶体配体核心大幅打开”。种子 20261022 的末帧核心还收缩至约 172 Å³，投影配体出现硬碰撞，显示局部构象并非始终适配。",
             LEFT, y, CW, 9.1, 16, INK, after=23)
    y = para(pdf,
             "17/303 个 100 ps 采样帧超过描述性 600 Å³ 筛查线。帧间高度相关，阈值非预注册开放态判据，不能据此计算稳态开放占据率、独立事件数或事件持续时间。",
             LEFT, y, CW, 8.8, 15, MUTED)
    assert y > 65, y
    footer(pdf, 3)
    pdf.showPage()


def holo_results(pdf, rows):
    y = header(pdf, 4, "03  holo：ER7 局部位姿与时间序列")
    y = para(pdf,
             "三条构造的 ER7 holo 轨迹中，配体相对各自热化后起始姿态的重原子 RMSD 中位数为 1.53-1.69 Å，最大值均低于 3 Å；没有 >3 Å 的采样帧。",
             LEFT, y, CW, 9.1, 16, INK, after=18)
    heads = ["种子", "中位 RMSD", "最大 RMSD", "终点 RMSD", ">3 Å 帧"]
    xs = [LEFT + 10, LEFT + 105, LEFT + 213, LEFT + 320, LEFT + 435]
    pdf.setFillColor(INK)
    pdf.rect(LEFT, y - 29, CW, 35, stroke=0, fill=1)
    for x, head in zip(xs, heads):
        label(pdf, head, x, y - 16, 8.1, HexColor("#FFFFFF"), True)
    y -= 29
    for i, row in enumerate(rows):
        h = row["holo"]["ligand_heavy_rmsd_to_initial_A"]
        pdf.setFillColor(PALE if i % 2 == 0 else HexColor("#FFFFFF"))
        pdf.rect(LEFT, y - 31, CW, 31, stroke=0, fill=1)
        cells = [row["seed"], f"{h['median']:.3f}", f"{h['max']:.3f}",
                 f"{h['final']:.3f}", f"{h['frames_gt_3_A']}/501"]
        for j, cell in enumerate(cells):
            label(pdf, cell, xs[j], y - 20, 8.6, TEAL if j == 4 else INK, j in (0, 4))
        y -= 31
    y -= 11
    label(pdf, "图 1  apo 连通腔体体积与 holo ER7 位姿 RMSD", LEFT, y, 9.2, TEAL, True)
    y -= 12
    image_height = 322
    draw_image_contain(pdf, OVERVIEW, LEFT, y - image_height, CW, image_height)
    y -= image_height + 13
    y = para(pdf,
             "三种颜色对应速度种子；上图为 apo 每 100 ps 采样，下图为 holo 每 20 ps 采样。600 Å³ 虚线仅为描述性筛查线；apo/holo 不构成逐帧因果配对。图由项目逐帧回执生成。",
             LEFT, y, CW, 7.9, 13.2, MUTED, after=9)
    y = para(pdf,
             "holo 结果只支持 10 ns 内局部位姿保持；未观察到自发进出事件，也不能据此计算结合自由能或 residence time。ER7 扭转参数尚待 QM 复核。",
             LEFT, y, CW, 8.5, 14.2, INK)
    assert y > 62, y
    footer(pdf, 4)
    pdf.showPage()


def pathways(pdf):
    y = header(pdf, 5, "04  通道线索与证据等级")
    y = section(pdf, "溶剂通道不等于配体入口", y)
    y = para(pdf,
             "旧 apo 单轨迹的 CAVER 固定起点分析识别出方向相差约 159.8° 的两侧溶剂探针出口候选；两侧瓶颈半径与整腔体体积的探索性相关仅 r=0.062/0.168。0.9/1.4 Å 球形探针的通道不能直接外推为完整 ER7/EQY 分子可通行。该协议尚未在新三条无配体重复上系统复跑。",
             LEFT, y, CW, 9.0, 16, INK, after=21)
    y = section(pdf, "受体构象影响启发式路径搜索，但不等于门控机制", y)
    y = para(pdf,
             "固定同一配体、前 20 片通道与参数的 CaverDock 双种子试验，在 0/1.2/9.3 ns 受体帧分别有 2/2、0/2、1/2 个种子找到晶体起点附近的前段连续几何路径。后续短释放复测未稳定复现初始差异。当前仅能说受体帧会影响该启发式搜索结果，不能推出全程通行、进入速率、PMF 或构象门控概率。",
             LEFT, y, CW, 9.0, 16, INK, after=27)
    y = section(pdf, "结论梯度", y)
    claims = [
        ("外部文献支持", "α 链-β2m 界面存在 UCB 小分子结合位点。"),
        ("本轮直接观察", "三个 apo 种子均有外围连通空间峰值；三个 holo 中 ER7 在 10 ns 内局部保持。"),
        ("探索性线索", "候选溶剂出口与受体帧依赖的前段 docking 几何路径。"),
        ("尚未证明", "整分子进出路径、稳态开放概率、亲和力/驻留时间、IgG/HSA 功能性变构。"),
    ]
    for i, (level, claim) in enumerate(claims):
        pdf.setFillColor(PALE if i % 2 == 0 else HexColor("#FFFFFF"))
        pdf.rect(LEFT, y - 57, CW, 57, stroke=0, fill=1)
        label(pdf, level, LEFT + 11, y - 21, 9.0,
              TEAL if i < 2 else (AMBER if i == 2 else CORAL), True)
        para(pdf, claim, LEFT + 112, y - 20, CW - 125, 8.6, 15, INK)
        y -= 57
    y -= 26
    y = para(pdf,
             "本轮没有 IgG 或 HSA 配对动力学和功能实验。文献远端 NMR 化学位移变化是机制假说线索，不应被重述为 Spiral-MD 已验证的功能抑制。",
             LEFT, y, CW, 9.0, 16, INK)
    assert y > 65, y
    footer(pdf, 5)
    pdf.showPage()


def conclusion(pdf):
    y = header(pdf, 6, "05  结论、限制与下一实验")
    y = section(pdf, "审慎结论", y)
    y = para(pdf,
             "FcRn 已知 UCB 结合位点的外围连通空间具有可重现的瞬时动态扩张；大腔体峰不主要发生于晶体配体邻近核心。构造的 ER7 holo 位姿在三个 10 ns 重复中局部保持。两者共同支持继续研究口袋入口与受体柔性，却尚不能证明“口袋开放使 ER7 进入”或“变构抑制 IgG”。",
             LEFT, y, CW, 9.2, 16, INK, after=22)
    y = section(pdf, "关键限制", y)
    y = para(pdf,
             "总生产采样为 30 ns apo + 30 ns holo，且每组同一蛋白起点、仅速度种子独立；NVT、固定质子化、无平衡充分性证明。6C97 的 pH 3 晶体条件不能等同于模拟溶液 pH；ER7 高罚分扭转参数未复核。H100 本批日志的约 196-210 ns/day 仅是运行回执，未做同批原生 GROMACS 性能对照。",
             LEFT, y, CW, 8.9, 15.5, INK, after=23)
    y = section(pdf, "下一步按可证伪顺序推进", y)
    steps = [
        ("1  先复算现有 apo 轨迹", "在三种子峰值及预设低体积对照帧，固定空间锚点跟踪两侧出口、半径剖面、配体核心到溶剂的连续性与探针敏感性；若跨种子不一致，应停止把整腔体峰当入口触发器。"),
        ("2  再检验整分子路径", "若几何门通过，先复核 ER7 参数，再冻结从结合态到充分溶剂化终点的反应坐标，以受体可松弛的显式溶剂多种子路径/增强采样估计不确定性；不得以 docking 分数代替 PMF。"),
        ("3  最后讨论条件与功能", "扩展起始构象、质子化集合和独立重复；加入 IgG/HSA 复合物或相应实验读数，预先定义结构与功能终点后才评估变构耦合。"),
    ]
    for title, body in steps:
        label(pdf, title, LEFT, y, 9.2, TEAL, True)
        y -= 19
        y = para(pdf, body, LEFT + 16, y, CW - 16, 8.6, 14.5, INK, after=15)
    rule(pdf, y + 2)
    y -= 20
    label(pdf, "来源与复核", LEFT, y, 9.5, TEAL, True)
    y -= 20
    y = para(pdf,
             "项目主报告：docs/FCRN_POCKET_SPIRAL_MD_RESEARCH_REPORT_20261011_ZH.md；机器回执：evidence/h100-fcrn-10ns-analysis-20261009/fcrn-pocket-replicates-summary-20261011.json；图 1 同目录 PNG。原始全原子轨迹保留在 H100，未随本 PDF 分发。",
             LEFT, y, CW, 7.7, 12.8, MUTED, after=11)
    y = para(pdf,
             "外部先验：Stöppler 等，PLoS Biology 2018，doi:10.1371/journal.pbio.2006192；RCSB PDB 6C97、6C98、6C99。",
             LEFT, y, CW, 7.8, 13, MUTED)
    assert y > 60, y
    footer(pdf, 6)
    pdf.showPage()


def main():
    style.setup_fonts()
    _, rows = load_data()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(OUTPUT), pagesize=style.A4, pageCompression=1)
    pdf.setTitle("FcRn 已知 UCB 位点的动态口袋研究 | Spiral-MD")
    pdf.setAuthor("Spiral-MD")
    pdf.setSubject("FcRn apo/holo 六条 10 ns 轨迹的动态口袋计算研究")
    cover(pdf)
    methods(pdf)
    apo_results(pdf, rows)
    holo_results(pdf, rows)
    pathways(pdf)
    conclusion(pdf)
    pdf.save()
    print(OUTPUT)


if __name__ == "__main__":
    main()
