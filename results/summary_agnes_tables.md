# 结果汇总

## 主结果（跨 seed 均值 ± 标准差）

| 方法 | Dev macro-F1 | Test macro-F1 | Test AUROC | Test 相对 seed 提升 | 候选合法率 |
|---|---|---|---|---|---|
| full | 0.9286 ± 0.0003 | 0.9263 ± 0.0006 | 0.9784 | +0.0302 | 100.0% |
| full_agg | 0.9282 ± 0.0009 | 0.9259 ± 0.0012 | 0.9781 | +0.0298 | 100.0% |
| score_only | 0.9282 ± 0.0006 | 0.9267 ± 0.0007 | 0.9784 | +0.0306 | 97.7% |
| random | 0.9123 ± 0.0047 | 0.9092 ± 0.0073 | 0.9652 | +0.0131 | 95.0% |
| oneshot | 0.9233 ± 0.0019 | 0.9238 ± 0.0010 | 0.9765 | +0.0277 | 90.0% |

## 配对 bootstrap 检验

- full_best_vs_seed: ΔF1=+0.0309, 95%CI=+0.0265..+0.0357, p=0
- full_best_vs_gradient_boosting_all: ΔF1=-0.0006, 95%CI=-0.0020..+0.0008, p=0.435
- full_best_vs_mlp_std_all: ΔF1=-0.0023, 95%CI=-0.0045..-0.0001, p=0.0353
- full_best_vs_logistic_std_all: ΔF1=+0.0051, 95%CI=+0.0022..+0.0080, p=0.000667
- full_best_vs_logistic_derived: ΔF1=+0.0004, 95%CI=-0.0021..+0.0030, p=0.741
- full_best_vs_full_agg_best: ΔF1=+0.0007, 95%CI=-0.0019..+0.0032, p=0.591
- full_best_vs_score_only_best: ΔF1=+0.0014, 95%CI=-0.0011..+0.0040, p=0.301
- full_best_vs_random_best: ΔF1=+0.0079, 95%CI=+0.0046..+0.0113, p=0
- full_best_vs_oneshot_best: ΔF1=+0.0022, 95%CI=-0.0004..+0.0046, p=0.101

## 染色体留出测试

- seed: F1=0.8997, AUROC=0.9607
- full_best: F1=0.9310, AUROC=0.9801
- score_only_best: F1=0.9307, AUROC=0.9796
- random_best: F1=0.9207, AUROC=0.9751
- gradient_boosting_all: F1=0.9317, AUROC=0.9801
- mlp_std_all: F1=0.9316, AUROC=0.9804
- logistic_std_all: F1=0.9232, AUROC=0.9772
