<!-- generated from rq2.csv; do not edit -->

| source | target | arm | k_shot | model | variant | n_seeds | n_test_groups | accuracy_mean | accuracy_std | balanced_accuracy_mean | balanced_accuracy_std | macro_f1_mean | macro_f1_std | ci_low_mean | ci_high_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dermacon | dermacon | target_upper_bound | -1 | dino_probe | h0 | 5 | 343 | 0.6669 | 0.0204 | 0.63 | 0.019 | 0.6289 | 0.0207 | 0.5843 | 0.6748 |
| dermacon | skindisnet | source_plus_k | 0 | dino_probe | h0 | 5 | 191 | 0.4033 | 0.0326 | 0.4399 | 0.0329 | 0.3936 | 0.05 | 0.3777 | 0.4994 |
| dermacon | skindisnet | source_plus_k | 5 | dino_probe | h0 | 5 | 191 | 0.413 | 0.0217 | 0.4534 | 0.0315 | 0.3999 | 0.0323 | 0.3883 | 0.5134 |
| dermacon | skindisnet | source_plus_k | 10 | dino_probe | h0 | 5 | 191 | 0.4358 | 0.0325 | 0.4737 | 0.0435 | 0.4292 | 0.0407 | 0.4077 | 0.5343 |
| dermacon | skindisnet | source_plus_k | 20 | dino_probe | h0 | 5 | 191 | 0.4644 | 0.0208 | 0.499 | 0.0321 | 0.4628 | 0.0277 | 0.4326 | 0.5622 |
| skindisnet | dermacon | source_plus_k | 0 | dino_probe | h0 | 5 | 343 | 0.465 | 0.0413 | 0.4355 | 0.0257 | 0.4106 | 0.0276 | 0.3945 | 0.4773 |
| skindisnet | dermacon | source_plus_k | 5 | dino_probe | h0 | 5 | 343 | 0.4801 | 0.0347 | 0.4482 | 0.021 | 0.4308 | 0.0194 | 0.406 | 0.491 |
| skindisnet | dermacon | source_plus_k | 10 | dino_probe | h0 | 5 | 343 | 0.4906 | 0.0346 | 0.4568 | 0.025 | 0.4431 | 0.0247 | 0.4143 | 0.4998 |
| skindisnet | dermacon | source_plus_k | 20 | dino_probe | h0 | 5 | 343 | 0.5199 | 0.0287 | 0.4818 | 0.0192 | 0.4684 | 0.0233 | 0.4394 | 0.5241 |
| skindisnet | skindisnet | target_upper_bound | -1 | dino_probe | h0 | 5 | 191 | 0.5309 | 0.0313 | 0.5622 | 0.0298 | 0.5383 | 0.0307 | 0.497 | 0.6216 |
