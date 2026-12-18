"""Create the public-facing Spiral-MD research-preview announcement PDF."""

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "spiral_md/evidence/throughput/release-rebuild-summary.json"
OUTPUT = ROOT / "output/pdf/Spiral-MD_对外技术发布说明_2026-10-11.pdf"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

W, H = A4
LEFT, RIGHT = 49, 49
CW = W - LEFT - RIGHT
INK = HexColor("#172B31")
TEAL = HexColor("#087C74")
TEAL_LIGHT = HexColor("#EAF5F2")
CORAL = HexColor("#C7553D")
MUTED = HexColor("#51656C")
LINE = HexColor("#D9E3E2")
PALE = HexColor("#F5F8F7")


def setup_fonts():
    pdfmetrics.registerFont(TTFont("YaHei", FONT_REGULAR, subfontIndex=0))
    pdfmetrics.registerFont(TTFont("YaHei-Bold", FONT_BOLD, subfontIndex=0))


def label(pdf, value, x, y, size=9, color=MUTED, bold=False):
    pdf.setFillColor(color)
    pdf.setFont("YaHei-Bold" if bold else "YaHei", size)
    pdf.drawString(x, y, value)


def right_label(pdf, value, x, y, size=9, color=MUTED, bold=False):
    pdf.setFillColor(color)
    pdf.setFont("YaHei-Bold" if bold else "YaHei", size)
    pdf.drawRightString(x, y, value)


def rule(pdf, y, color=LINE, thickness=0.8):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(thickness)
    pdf.line(LEFT, y, W - RIGHT, y)


def wrap(value, width, size, font="YaHei"):
    lines = []
    current = ""
    for char in value:
        if char == "\n":
            lines.append(current)
            current = ""
            continue
        candidate = current + char
        if current and pdfmetrics.stringWidth(candidate, font, size) > width:
            lines.append(current.rstrip())
            current = char.lstrip()
        else:
            current = candidate
    if current:
        lines.append(current.rstrip())
    return lines


def three_decimals(value):
    return str(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def paragraph(pdf, value, x, y, width=CW, size=10, leading=17, color=INK,
              bold=False, after=0):
    font = "YaHei-Bold" if bold else "YaHei"
    pdf.setFont(font, size)
    pdf.setFillColor(color)
    for line in wrap(value, width, size, font):
        pdf.drawString(x, y, line)
        y -= leading
    return y - after


def page_header(pdf, number, section):
    label(pdf, "SPIRAL-MD", LEFT, H - 38, 10, TEAL, True)
    right_label(pdf, "技术发布说明  /  研究预览版", W - RIGHT, H - 38, 8.5, MUTED)
    rule(pdf, H - 50)
    label(pdf, section, LEFT, H - 83, 17, INK, True)
    return H - 110


def page_footer(pdf, number):
    rule(pdf, 52)
    label(pdf, "Spiral-MD  |  v0.1.0-rc1  |  2026-10-11", LEFT, 35, 7.5, MUTED)
    right_label(pdf, f"{number} / 4", W - RIGHT, 35, 7.5, MUTED)


def section_title(pdf, title, y):
    label(pdf, title, LEFT, y, 11.5, TEAL, True)
    return y - 26


def method_block(pdf, n, title, body, y):
    pdf.setFillColor(TEAL)
    pdf.roundRect(LEFT, y - 12, 24, 24, 4, stroke=0, fill=1)
    label(pdf, f"{n:02d}", LEFT + 4.5, y - 3, 11, HexColor("#FFFFFF"), True)
    label(pdf, title, LEFT + 37, y - 2, 12, INK, True)
    y -= 32
    y = paragraph(pdf, body, LEFT + 37, y, CW - 37, 9.5, 17, INK, after=13)
    pdf.setStrokeColor(LINE)
    pdf.line(LEFT + 37, y + 4, W - RIGHT, y + 4)
    return y - 24


def cover(pdf, summary):
    pdf.setFillColor(TEAL)
    pdf.rect(0, H - 12, W, 12, stroke=0, fill=1)
    label(pdf, "SPIRAL-MD", LEFT, H - 60, 15, TEAL, True)
    right_label(pdf, "RESEARCH PREVIEW  /  v0.1.0-rc1", W - RIGHT, H - 59, 8.5, MUTED)
    rule(pdf, H - 77)

    label(pdf, "Spiral-MD", LEFT, H - 154, 33, INK, True)
    label(pdf, "分子动力学的算法与 GPU 协同加速", LEFT, H - 197, 19, INK, True)
    label(pdf, "对外技术发布说明  ·  2026 年 10 月", LEFT, H - 228, 10.5, MUTED)

    pdf.setFillColor(PALE)
    pdf.rect(LEFT, 355, CW, 190, stroke=0, fill=1)
    label(pdf, "五靶点完整 MD 吞吐", LEFT + 22, 510, 10, MUTED, True)
    label(pdf, f"{summary['geometric_mean_spiral_over_stock']:.3f}x",
          LEFT + 20, 430, 57, TEAL, True)
    label(pdf, "相对指定原生 GROMACS 2026.3 合格配置", LEFT + 23, 399, 9, INK)
    pdf.setStrokeColor(LINE)
    pdf.line(LEFT + 22, 383, W - RIGHT - 22, 383)
    label(pdf, "单张 V100 PCIe 16 GB", LEFT + 22, 364, 8.5, MUTED)
    right_label(pdf, "5 个蛋白体系  ·  10,000 步 ABBA 配对",
                W - RIGHT - 22, 364, 8.5, MUTED)

    y = 319
    y = paragraph(
        pdf,
        "Spiral-MD 基于 GROMACS-ESP/GROMACS 的成熟分子动力学框架，将 PSWF/ESP 静电分裂、匹配短程力与 GPU 驻留执行协同设计。目标不是加快单个 CUDA kernel，而是在明确的力、能量和 Virial 误差门下提高完整 mdrun 的有效吞吐。",
        LEFT, y, CW, 10.5, 20, INK,
    )
    y -= 25
    rule(pdf, y)
    y -= 29
    label(pdf, "本次发布的核心事实", LEFT, y, 10.5, TEAL, True)
    y -= 27
    y = paragraph(pdf, "官方 2026.3 源码 + 19 文件覆盖层已在 V100-4 清洁重建；15 帧静态工程误差门与五靶点配对复测完成。公开候选包具备可校验的构建入口，完整第三方基准输入尚待发布。", LEFT, y, CW, 9.2, 16, INK)
    label(pdf, "研究预览版。非 GROMACS 官方发行版；不构成任意体系或硬件的普适性能承诺。",
          LEFT, 76, 8.3, MUTED)
    page_footer(pdf, 1)
    pdf.showPage()


def technology(pdf):
    y = page_header(pdf, 2, "01  技术路径")
    y = paragraph(pdf,
                  "Spiral-MD 保留 GROMACS 的拓扑处理、时间积分与约束体系，集中改造静电计算的数学近似、设备数据流和执行依赖。",
                  LEFT, y, CW, 10, 18, INK, after=28)
    y = method_block(pdf, 1, "PSWF/ESP 静电分裂",
                     "使用 prolate spheroidal wave functions (PSWF) 构造 ESP 粒子-网格窗函数，配合短程库仑修正。在相同物理误差筛选下，争取以更小倒空间网格降低 FFT 与数据搬运成本；这不是单纯放宽 PME 误差容限。", y)
    y = method_block(pdf, 2, "能量-力一致的短程表达",
                     "短程能量多项式和解析导数力来自同一表达，避免分别拟合能量与力造成的不一致。五靶点验证使用带电体系与零电荷体系之差的总静电力、静电能及 force Virial 进行静态筛选。", y)
    y = method_block(pdf, 3, "GPU 驻留与延迟状态核验",
                     "原生路径在 GPU 上执行短程非键、ESP reciprocal、PME 与 update；纯力步使用八槽 pinned-memory 环延后设备状态回读，并以 stream 事件衔接 PME force-ready。能量/Virial 步及生命周期边界仍同步核验。", y)
    y = section_title(pdf, "完整时间步的优化视角", y + 2)
    stages = ["粒子-网格映射", "倒空间求解", "短程相互作用", "积分与约束"]
    gap = 7
    step_w = (CW - 3 * gap) / 4
    for i, stage in enumerate(stages):
        x = LEFT + i * (step_w + gap)
        pdf.setFillColor(TEAL_LIGHT if i in (0, 1) else PALE)
        pdf.roundRect(x, y - 34, step_w, 40, 3, stroke=0, fill=1)
        center = x + step_w / 2
        pdf.setFont("YaHei-Bold", 8.5)
        pdf.setFillColor(INK)
        pdf.drawCentredString(center, y - 18, stage)
    y -= 63
    y = paragraph(pdf,
                  "价值来自算法工作量与设备依赖链的共同收缩。当前数据不能把吞吐提升全部归因于 ESP、小网格或延迟回读中的任一项；单项归因仍需要消融实验。",
                  LEFT, y, CW, 9.2, 16, MUTED)
    assert y > 65, y
    page_footer(pdf, 2)
    pdf.showPage()


def performance(pdf, summary):
    y = page_header(pdf, 3, "02  五靶点端到端性能")
    y = paragraph(pdf,
                  "下表采用官方 GROMACS 2026.3 源码清洁重建后的 Spiral-MD 结果。原生与 Spiral 分别使用通过同一静态误差筛选的配置；它们不是同一 TPR。数值为每条臂两次运行的吞吐中位数。",
                  LEFT, y, CW, 9.7, 17, INK, after=25)

    widths = [88, 80, 106, 113, 110]
    starts = [LEFT]
    for width in widths[:-1]:
        starts.append(starts[-1] + width)
    headers = ["体系", "原子数", "原生 ns/day", "Spiral ns/day", "吞吐比"]
    pdf.setFillColor(INK)
    pdf.rect(LEFT, y - 30, CW, 36, stroke=0, fill=1)
    for i, head in enumerate(headers):
        label(pdf, head, starts[i] + 9, y - 16, 8.7, HexColor("#FFFFFF"), True)
    y -= 30
    atoms = {"1S3V": 33420, "3PTB": 31578, "1OF6": 57275, "1HSG": 35945, "9NWY": 129347}
    for i, row in enumerate(summary["rows"]):
        pdf.setFillColor(PALE if i % 2 == 0 else HexColor("#FFFFFF"))
        pdf.rect(LEFT, y - 38, CW, 38, stroke=0, fill=1)
        cells = [row["target"], f"{atoms[row['target']]:,}",
                 three_decimals(row["stock_ns_per_day"]),
                 three_decimals(row["spiral_ns_per_day"]),
                 f"{three_decimals(row['spiral_over_stock'])}x"]
        for j, value in enumerate(cells):
            label(pdf, value, starts[j] + 9, y - 24, 9.2,
                  TEAL if j == 4 else INK, j in (0, 4))
        y -= 38
    rule(pdf, y - 1)
    y -= 45
    label(pdf, "几何平均", LEFT, y, 11, INK, True)
    right_label(pdf, f"{summary['geometric_mean_spiral_over_stock']:.3f}x",
                W - RIGHT, y - 5, 25, TEAL, True)
    y -= 43
    y = paragraph(pdf,
                  "协议：单张 V100 PCIe 16 GB、单 rank / 单 CPU 核、2 fs 步长，GPU nonbonded / PME / update、CPU bonded；每条臂 10,000 步，按 stock-Spiral-Spiral-stock (ABBA) 配对，前 1,000 步不计时。",
                  LEFT, y, CW, 9.2, 16, INK, after=22)
    y = section_title(pdf, "数字如何解读", y)
    y = paragraph(pdf,
                  "原始构建的五靶点几何平均为 1.668918x；清洁重建复测为 1.685494x。两组结果接近，但两次计时/臂不足以建立宽泛统计置信区间；原生配置也不代表所有可能的全局最优调参。此处宣称的是限定硬件与合格配置下的整步吞吐，不是“内核加速 1.685 倍”。",
                  LEFT, y, CW, 9.3, 17, INK, after=18)
    y = paragraph(pdf,
                  "证据索引：随发行包提供的 BENCHMARKS.md 与 evidence/throughput/ 目录。",
                  LEFT, y, CW, 8.2, 14, MUTED)
    assert y > 65, y
    page_footer(pdf, 3)
    pdf.showPage()


def validation(pdf, summary):
    y = page_header(pdf, 4, "03  数值边界、重建与发布状态")
    y = section_title(pdf, "先过误差门，再谈性能", y)
    y = paragraph(pdf,
                  "五个体系各取三份独立构象，以收敛参考对照 charged-minus-zero-charge 总静电力、能量与 force Virial。15/15 帧通过此前接受的工程门；更严格的名义 Virial 误差密度门为 14/15。9NWY seed 3 为 0.005179 kJ mol^-1 nm^-3，略高于名义 0.005；这一例外已保留在公开摘要中，不能表述为零误差或所有门槛全过。",
                  LEFT, y, CW, 9.2, 16, INK, after=22)
    y = section_title(pdf, "源码到二进制已闭合", y)
    y = paragraph(pdf,
                  "官方 GROMACS 2026.3 tarball 与完整 19 文件覆盖层在 V100-4 隔离构建；从公开候选 ZIP 解压后，包内脚本也完成全量编译。新 gmx 的 SHA-256 与历史基准可执行文件一致。3PTB P6 原生 GPU 100 步 smoke 正常结束，99/99 延迟状态检查回收。最终 ZIP 的源码与构建脚本和已测试候选逐字节相同。",
                  LEFT, y, CW, 9.2, 16, INK, after=22)
    y = section_title(pdf, "明确的已知限制", y)
    notes = [
        "公开包尚不含冻结 TPR、独立构象帧、收敛参考输出与基准驱动；第三方无法仅凭 ZIP 重放完整数值/性能实验。",
        "100 步 native GPU smoke 若显式设置 SPIRAL_GPU_BENCHMARK_STEPS=200，会在历史与新构建上段错误；不设置则通过。该缺陷仍待修复。",
        "原始二进制的五体系 50,000 步连续运行与 247,500 次延迟状态检查回收，不等于长期系综等价性证明；H100、多 GPU、膜体系及 FcRn 科学结论均不在本次性能声明内。",
    ]
    for note in notes:
        label(pdf, "•", LEFT, y, 10, CORAL, True)
        y = paragraph(pdf, note, LEFT + 17, y, CW - 17, 8.8, 15, INK, after=13)
    y -= 5
    rule(pdf, y)
    y -= 24
    label(pdf, "发布与归属", LEFT, y, 10.5, TEAL, True)
    y -= 24
    y = paragraph(pdf,
                  "Spiral-MD 是 GROMACS-ESP/GROMACS 派生研究项目，非官方 GROMACS 发行版。源码使用 LGPL-2.1-or-later，保留上游版权与引用要求。v0.1.0-rc1 归档已准备并校验；外部仓库与 Release 链接尚未创建，正式上线时应同步提供公开地址、归档 SHA-256 和完整许可文件。",
                  LEFT, y, CW, 8.8, 15, INK, after=13)
    y = paragraph(pdf,
                  "方法与来源：GROMACS-ESP 项目 (github.com/lu1and10/Ewald-Splitting-with-Prolates)；Liang 等，Accelerating Fast Ewald Summation with Prolates for Molecular Dynamics Simulations，arXiv:2505.09727。",
                  LEFT, y, CW, 7.9, 13, MUTED)
    assert y > 60, y
    page_footer(pdf, 4)
    pdf.showPage()


def main():
    setup_fonts()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["status"] == "FIVE_TARGET_REBUILD_VALIDATED"
    assert len(summary["rows"]) == 5
    assert summary["engineering_static_pass_count"] == 15
    assert summary["nominal_static_pass_count"] == 14
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(OUTPUT), pagesize=A4, pageCompression=1)
    pdf.setTitle("Spiral-MD 对外技术发布说明 | v0.1.0-rc1")
    pdf.setAuthor("Spiral-MD")
    pdf.setSubject("PSWF/ESP 与 GPU 协同加速的研究预览及五靶点验证")
    cover(pdf, summary)
    technology(pdf)
    performance(pdf, summary)
    validation(pdf, summary)
    pdf.save()
    print(OUTPUT)


if __name__ == "__main__":
    main()
