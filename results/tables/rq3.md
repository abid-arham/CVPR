<!-- generated from rq3.csv; do not edit -->

| scope | model | source | dataset | mode | k_shot | temperature_source | variant | n_runs | temperature | ece_raw | ece_tscaled | nll_raw | nll_tscaled | brier_raw | aurc | acc_100 | acc_90 | acc_80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 0.0 | kshot10 | h0 | 5 | 3.0947 | 0.201 | 0.0844 | 1.3582 | 1.2634 | 0.7481 | 0.506 | 0.4033 | 0.4134 | 0.4192 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 0.0 | kshot20 | h0 | 5 | 2.56 | 0.201 | 0.0749 | 1.3582 | 1.2518 | 0.7481 | 0.506 | 0.4033 | 0.4134 | 0.4192 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 0.0 | kshot5 | h0 | 5 | 3.5593 | 0.201 | 0.0732 | 1.3582 | 1.2624 | 0.7481 | 0.506 | 0.4033 | 0.4134 | 0.4192 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 0.0 | validation | h0 | 5 | 0.8764 | 0.201 | 0.2375 | 1.3582 | 1.45 | 0.7481 | 0.506 | 0.4033 | 0.4134 | 0.4192 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 5.0 | validation | h0 | 5 | 0.6315 | 0.1191 | 0.2249 | 1.2535 | 1.3971 | 0.6993 | 0.5055 | 0.413 | 0.4245 | 0.4305 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 10.0 | validation | h0 | 5 | 0.7107 | 0.1152 | 0.2021 | 1.2108 | 1.3104 | 0.6753 | 0.457 | 0.4358 | 0.4497 | 0.4686 |
| cross_site | dino_probe | dermacon | skindisnet | source_plus_k | 20.0 | validation | h0 | 5 | 0.6215 | 0.0709 | 0.1566 | 1.1543 | 1.2298 | 0.6464 | 0.4304 | 0.4644 | 0.483 | 0.5011 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 0.0 | kshot10 | h0 | 5 | 3.2386 | 0.1724 | 0.0815 | 1.5691 | 1.2708 | 0.7318 | 0.4319 | 0.465 | 0.4832 | 0.4999 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 0.0 | kshot20 | h0 | 5 | 3.6288 | 0.1724 | 0.0851 | 1.5691 | 1.2714 | 0.7318 | 0.4319 | 0.465 | 0.4832 | 0.4999 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 0.0 | kshot5 | h0 | 5 | 2.4683 | 0.1724 | 0.0537 | 1.5691 | 1.2749 | 0.7318 | 0.4319 | 0.465 | 0.4832 | 0.4999 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 0.0 | validation | h0 | 5 | 1.1329 | 0.1724 | 0.138 | 1.5691 | 1.4495 | 0.7318 | 0.4319 | 0.465 | 0.4832 | 0.4999 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 5.0 | validation | h0 | 5 | 1.1315 | 0.1617 | 0.127 | 1.4737 | 1.3772 | 0.7059 | 0.4125 | 0.4801 | 0.4996 | 0.5165 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 10.0 | validation | h0 | 5 | 1.1278 | 0.1452 | 0.1112 | 1.4 | 1.3172 | 0.6858 | 0.3952 | 0.4906 | 0.5108 | 0.5296 |
| cross_site | dino_probe | skindisnet | dermacon | source_plus_k | 20.0 | validation | h0 | 5 | 1.0584 | 0.1149 | 0.0849 | 1.2795 | 1.238 | 0.6532 | 0.3672 | 0.5199 | 0.5437 | 0.5572 |
| in_domain | dino_probe | dermacon | dermacon | target_upper_bound | -1.0 | validation | h0 | 5 | 0.8338 | 0.086 | 0.0541 | 0.8581 | 0.8321 | 0.4655 | 0.1766 | 0.6669 | 0.6974 | 0.7225 |
| in_domain | dino_probe | skindisnet | skindisnet | target_upper_bound | -1.0 | validation | h0 | 5 | 1.6994 | 0.1652 | 0.0686 | 1.1845 | 1.072 | 0.63 | 0.3107 | 0.5309 | 0.5513 | 0.5714 |
| in_domain | dino_probe |  | dermacon | grouped |  | validation | h0 | 25 | 0.7853 | 0.0927 | 0.0544 | 1.3727 | 1.3485 | 0.6493 | 0.3686 | 0.5075 | 0.5328 | 0.5589 |
| in_domain | dino_probe |  | dermacon | leaky |  | validation | h0 | 25 | 0.832 | 0.0831 | 0.0527 | 1.3111 | 1.286 | 0.626 | 0.3437 | 0.525 | 0.5534 | 0.5777 |
| in_domain | dino_probe |  | dermacon | leaky_originals |  | validation | h0 | 25 | 0.832 | 0.0831 | 0.0527 | 1.3111 | 1.286 | 0.626 | 0.3437 | 0.525 | 0.5534 | 0.5777 |
| in_domain | dino_probe |  | skindiseasebd | leaky |  | validation | h0 | 25 | 0.4965 | 0.0711 | 0.0134 | 0.1429 | 0.0948 | 0.0579 | 0.004 | 0.9723 | 0.9911 | 0.9941 |
| in_domain | dino_probe |  | skindisnet | grouped |  | validation | h0 | 25 | 1.2907 | 0.1237 | 0.0851 | 1.4446 | 1.3629 | 0.6871 | 0.3782 | 0.4575 | 0.478 | 0.4988 |
| in_domain | dino_probe |  | skindisnet | leaky |  | validation | h0 | 25 | 0.7704 | 0.0693 | 0.0195 | 0.5741 | 0.5538 | 0.2929 | 0.0659 | 0.8018 | 0.8411 | 0.8764 |
| in_domain | dino_probe |  | skindisnet | leaky_originals |  | validation | h0 | 25 | 0.8111 | 0.0834 | 0.0618 | 0.8599 | 0.8471 | 0.4307 | 0.1378 | 0.6936 | 0.7319 | 0.7636 |
| in_domain | mobilenetv3_large_100 |  | dermacon | grouped |  | validation | h0 | 10 | 2.1341 | 0.2124 | 0.0363 | 1.4912 | 1.187 | 0.6444 | 0.2868 | 0.5515 | 0.5827 | 0.6065 |
| in_domain | mobilenetv3_large_100 |  | dermacon | leaky |  | validation | h0 | 10 | 2.0477 | 0.1878 | 0.0398 | 1.3765 | 1.1159 | 0.6021 | 0.259 | 0.5863 | 0.6148 | 0.6405 |
| in_domain | mobilenetv3_large_100 |  | skindisnet | grouped |  | validation | h0 | 10 | 4.5567 | 0.4012 | 0.0816 | 2.9518 | 1.3838 | 0.9086 | 0.4314 | 0.4493 | 0.4674 | 0.4813 |
| in_domain | mobilenetv3_large_100 |  | skindisnet | leaky |  | validation | h0 | 10 | 0.9216 | 0.0036 | 0.0043 | 0.0264 | 0.0272 | 0.0135 | 0.0002 | 0.991 | 0.9998 | 0.9999 |
