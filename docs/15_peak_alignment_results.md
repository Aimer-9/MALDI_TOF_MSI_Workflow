# 峰对齐结果与质量控制

本报告汇总十个小鼠脑切片的 MALDI-MSI 峰对齐结果。[峰对齐工作流程](04_peak_alignment.md) · [工作流总览](00_overview.md)

## 1,5-DAN 基质候选峰

![十个切片的 DAN 离子匹配像素比例和带符号质量误差](../results/archive/matrix_anchor_search/dan_candidate_qc.png)

左图比较相对校正前后各切片中 SNR ≥ 20 且落在 ±20 ppm 窗口内的像素比例。右图用 ±100 ppm 窗口检查相对校正后的带符号质量误差。m/z 305.08327 和 307.09892 在十个切片均达到强匹配的支持阈值。m/z 156.06930 校正后没有通过同一强匹配条件的像素。该批次缺少经核实的组织外或纯基质对照，确认可用于绝对校准的基质锚点为 0 个。[1,5-DAN 检索结果](../results/archive/matrix_anchor_search/README.md) · [逐切片匹配表](../results/archive/matrix_anchor_search/section_matches.tsv)

## 渐进式分箱的 SNR 梯度

![SNR 梯度下的跨切片共享率、像素邻域共检出率、质量残差和新增分箱数](../results/archive/progressive_alignment/snr_sweep.png)

比较跨切片共享率、8 邻域共检出率、质量残差和新增分箱数。SNR 12 位于复现性拐点，所有受支持分箱的残差 p90 为 19.25 ppm。逐箱筛选后仅有两个分箱达到 10 ppm 目标，分别出现在三个与两个切片中。[渐进式分箱结果](../results/archive/progressive_alignment/README.md)

## 自适应 KDE 与质量校准

![自适应 KDE 的留出锚点残差、复现性、峰谷比和导出门控诊断](../results/archive/adaptive_alignment/alignment_diagnostic_report.png)

四联图展示自适应分析试运行的留出锚点误差与 KDE 梯度。缺少经核实的组织外像素，无法计算组织富集和完整的诱饵比率。本次试运行未选择最终阈值，也未导出 H5AD。[自适应试运行结果](../results/archive/adaptive_alignment/README.md) · [逐峰对齐图集](../results/archive/peak_atlas/peak_alignment_atlas.pdf)

## 混合锚点检查

十个切片的[混合锚点检查](../results/archive/hybrid_alignment/README.md)包含候选基质匹配、44 个内源锚点及按来源区分的留出质控结果。

加入 $M+1$ 后，十个切片中共保留 44 个内源性母峰家族和 3 个内源性同位素参考。组织外像素仍未核实，未有基质同位素通过校准准入。[M+1 复查结果与锚点表](../results/archive/hybrid_isotope_alignment/README.md)

### 公式加权 M+1 与 TPS 复查

十个切片中保留了 41 个内源性 M+0 参考和 15 个内源性 M+1 参考。基质锚点仍缺少组织外验证，未有切片通过混合 TPS 校准。[来源分层残差与饱和补录图](../results/archive/formula_isotope_alignment/README.md)
