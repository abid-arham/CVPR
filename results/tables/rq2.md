<!-- generated from rq2.csv; do not edit -->

| source | target | arm | k_shot | model | variant | n_seeds | n_test_groups | accuracy_mean | accuracy_std | balanced_accuracy_mean | balanced_accuracy_std | macro_f1_mean | macro_f1_std | ci_low_mean | ci_high_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dermacon | dermacon | target_upper_bound | -1 | dino_probe | h0 | 5 | 343 | 0.6611 | 0.0101 | 0.6275 | 0.0105 | 0.6259 | 0.0121 | 0.5827 | 0.6732 |
| dermacon | skindisnet | source_plus_k | 0 | dino_probe | h0 | 5 | 191 | 0.4152 | 0.0308 | 0.4441 | 0.0309 | 0.3913 | 0.0436 | 0.3812 | 0.5026 |
| dermacon | skindisnet | source_plus_k | 5 | dino_probe | h0 | 5 | 191 | 0.4316 | 0.0157 | 0.4539 | 0.0103 | 0.4168 | 0.0357 | 0.3887 | 0.5131 |
| dermacon | skindisnet | source_plus_k | 10 | dino_probe | h0 | 5 | 191 | 0.4488 | 0.0073 | 0.4717 | 0.0115 | 0.4444 | 0.0171 | 0.404 | 0.5326 |
| dermacon | skindisnet | source_plus_k | 20 | dino_probe | h0 | 5 | 191 | 0.457 | 0.0185 | 0.4811 | 0.02 | 0.4569 | 0.0071 | 0.4127 | 0.5422 |
| skindisnet | dermacon | source_plus_k | 0 | dino_probe | h0 | 5 | 343 | 0.4335 | 0.038 | 0.4206 | 0.0277 | 0.3987 | 0.0272 | 0.3773 | 0.4667 |
| skindisnet | dermacon | source_plus_k | 5 | dino_probe | h0 | 5 | 343 | 0.4611 | 0.0157 | 0.4448 | 0.0135 | 0.4323 | 0.0241 | 0.401 | 0.4903 |
| skindisnet | dermacon | source_plus_k | 10 | dino_probe | h0 | 5 | 343 | 0.4765 | 0.0138 | 0.4568 | 0.0158 | 0.4499 | 0.0249 | 0.4123 | 0.5039 |
| skindisnet | dermacon | source_plus_k | 20 | dino_probe | h0 | 5 | 343 | 0.4947 | 0.0243 | 0.4712 | 0.0243 | 0.4647 | 0.0386 | 0.4264 | 0.5175 |
| skindisnet | skindisnet | target_upper_bound | -1 | dino_probe | h0 | 5 | 191 | 0.5592 | 0.0095 | 0.5791 | 0.0107 | 0.5701 | 0.0103 | 0.5155 | 0.6376 |
