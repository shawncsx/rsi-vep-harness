# 结果汇总

## 主结果（跨 seed 均值 ± 标准差）

| 方法 | Dev macro-F1 | Test macro-F1 | Test AUROC | Test 相对 seed 提升 | 候选合法率 |
|---|---|---|---|---|---|
| full | 0.9252 ± 0.0023 | 0.9249 ± 0.0018 | 0.9771 | +0.0287 | 95.7% |
| full_agg | 0.9250 ± 0.0013 | 0.9234 ± 0.0012 | 0.9768 | +0.0273 | 100.0% |
| score_only | 0.9254 ± 0.0025 | 0.9237 ± 0.0022 | 0.9764 | +0.0276 | 100.0% |
| random | 0.9142 ± 0.0052 | 0.9128 ± 0.0075 | 0.9684 | +0.0167 | 93.3% |
| oneshot | 0.9100 ± 0.0037 | 0.9069 ± 0.0063 | 0.9637 | +0.0108 | 88.9% |

## 配对 bootstrap 检验

- full_best_vs_seed: ΔF1=+0.0306, 95%CI=+0.0260..+0.0353, p=0
- full_best_vs_gradient_boosting_all: ΔF1=-0.0010, 95%CI=-0.0032..+0.0013, p=0.426
- full_best_vs_mlp_std_all: ΔF1=-0.0026, 95%CI=-0.0051..-0.0001, p=0.0453
- full_best_vs_logistic_std_all: ΔF1=+0.0047, 95%CI=+0.0018..+0.0078, p=0.00133
- full_best_vs_logistic_derived: ΔF1=+0.0000, 95%CI=-0.0026..+0.0029, p=0.969
- full_best_vs_full_agg_best: ΔF1=+0.0027, 95%CI=+0.0005..+0.0050, p=0.0173
- full_best_vs_score_only_best: ΔF1=+0.0003, 95%CI=-0.0020..+0.0027, p=0.792
- full_best_vs_random_best: ΔF1=+0.0075, 95%CI=+0.0042..+0.0111, p=0
- full_best_vs_oneshot_best: ΔF1=+0.0109, 95%CI=+0.0073..+0.0146, p=0

## 染色体留出测试

- seed: F1=0.8997, AUROC=0.9607
- full_best: F1=0.9303, AUROC=0.9788
- score_only_best: F1=0.9306, AUROC=0.9799
- random_best: F1=0.9207, AUROC=0.9751
- gradient_boosting_all: F1=0.9317, AUROC=0.9801
- mlp_std_all: F1=0.9316, AUROC=0.9804
- logistic_std_all: F1=0.9232, AUROC=0.9772
